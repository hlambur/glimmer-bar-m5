"""Check threadgroup ordering for broad prefill with bitwise verification."""

from __future__ import annotations
import statistics, argparse, itertools, random, json, time, sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
import mlx.core as mx
import metal


@lru_cache(None)
def build(unroll):
    body = (
        (ROOT / "runtime/m1.metal").read_text().replace("#pragma unroll 2", f"#pragma unroll {unroll}")
    )
    return mx.fast.metal_kernel(
        f"m1_layout_{unroll}",
        ["X", "w", "so", "S", "R"],
        ["Y"],
        header="#include <metal_simdgroup_matrix>\n#define LIFT 1\n",
        source="""
        uint lane=thread_index_in_simdgroup;
        uint slice=thread_position_in_grid.z;
        // Interleave adjacent row tiles in groups of SW.
        uint base_y=threadgroup_position_in_grid.y, group=threadgroup_position_in_grid.x;
        if constexpr(SW>1){
            uint index = group + (base_y % SW) * (N*4/STRIPS/TG);
            group=index/SW; base_y=base_y/SW*SW+index%SW;
        }
        uint tid=group*TG+thread_index_in_threadgroup;
        uint G=K/256, base=base_y*8*ROWS;
        auto x=X+base*K; auto xs=R+base; auto sums=S+base*G;
        auto meta=reinterpret_cast<device const half2 *>(so);
        auto out=Y+(base+slice*8)*N;
        """
        + body,
    )


def sweep(m, k, n, configs, reps):
    p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
    s = mx.random.uniform(0.0005, 0.003, (n, k // 256)).astype(mx.float16)
    o = mx.random.uniform(-9, -6, (n, k // 256)).astype(mx.float16)
    weights = metal.pack(p, s, o)
    x = mx.random.normal((m, k))
    mx.eval(x, weights)
    del p, s, o
    gold = metal.linear(x, weights)
    mx.eval(gold)
    h = min(26, k // 256)
    q, scale, sums = metal._quantize(
        inputs=[x],
        template=[("G", k // 256), ("T", h), ("GLU", False), ("TILED", True)],
        output_shapes=[(m, k), (m, 1), (m, k // 256)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
        grid=(m * h * 32, 1, 1),
        threadgroup=(h * 32, 1, 1),
    )
    mx.eval(q, scale, sums)

    def project(cfg):
        tile, tg, unroll = cfg
        assert m % (tile * 32) == 0 and n % tg == 0
        return build(unroll)(
            inputs=[q, *weights, sums, scale],
            template=[
                ("K", k),
                ("N", n),
                ("ROWS", 4),
                ("STRIPS", 4),
                ("TILED", True),
                ("NS", 1),
                ("SW", tile),
                ("TG", tg),
            ],
            output_shapes=[(m, n)],
            output_dtypes=[mx.float32],
            grid=(n, m // 32, 1),
            threadgroup=(tg, 1, 1),
        )[0]

    times = {}
    for cfg in configs:
        if m % (cfg[0] * 32) != 0:
            continue
        assert mx.array_equal(project(cfg), gold).item(), cfg
        times[cfg] = []
    rng = random.Random(537)
    for _ in range(reps):
        order = list(times)
        rng.shuffle(order)
        for cfg in order:
            t = time.perf_counter_ns()
            mx.eval(project(cfg))
            times[cfg].append((time.perf_counter_ns() - t) * 1e-6)
    order = sorted(times, key=lambda c: statistics.median(times[c]))
    for cfg in order:
        values = times[cfg]
        print(
            json.dumps(
                dict(
                    k=k,
                    n=n,
                    m=m,
                    layout=cfg,
                    ms=round(statistics.median(values), 4),
                    samples=[round(t, 4) for t in values],
                )
            ),
            flush=True,
        )
    print(
        m,
        k,
        n,
        "baseline",
        round(statistics.median(times[(1, 64, 2)]), 3),
        "best",
        [(k, round(statistics.median(times[k]), 3)) for k in order[:3]],
        file=sys.stderr,
        flush=True,
    )
    return order


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--shortlist", action="store_true")
    args = parser.parse_args()
    mx.set_cache_limit(512 << 20)
    mx.random.seed(175)
    shapes = [(6656, 39936), (19968, 6656), (6656, 8704), (4096, 6656)]
    layouts = list(itertools.product([1, 2, 4, 8, 16], [32, 64, 128, 256], [1, 2]))
    if args.shortlist:
        mx.random.seed(2332)
        for height in [512, 1024]:
            for k, n in shapes:
                sweep(height, k, n, [(1, 64, 2), (2, 64, 2), (4, 64, 2), (1, 128, 2)], 12)
    else:
        for k, n in shapes:
            sweep(args.rows, k, n, layouts, args.reps)
