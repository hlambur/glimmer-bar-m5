"""Development-only timing of candidate M1 packed projection layouts."""

import argparse, time, sys, itertools, json
from pathlib import Path
import mlx.core as mx
import statistics as stat
import random

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / ".sources/upstream"))
import metal as m2
from functools import lru_cache

base = (root / ".sources/upstream/verify.metal").read_text()


@lru_cache(None)
def build(unroll, strips, way):
    src = (
        base.replace("for(uint g=0;g<G;g++)", "for(uint g=G*slice/NS;g<G*(slice+1)/NS;g++)")
        .replace("#pragma unroll 2", f"#pragma unroll {unroll}")
        .replace("words[t]=w[word+t];", "words[t]=w[word+(t&3)+(t>>2)*G*1024];")
    )
    if way == 1:
        src = (
            src.replace("if(ROWS==1)", "if(TILED)")
            .replace(
                "half2 z=*reinterpret_cast<device const half2*>(x+off+r*stride+c);",
                """for (uint j=0; j<ROWS; j++){
                        half2 z=*reinterpret_cast<device const half2*>(x+8*K*j+off+r*stride+c);""",
            )
            .replace("a[0].thread_elements()[0]=z.x;", "a[j].thread_elements()[0]=z.x;")
            .replace("a[0].thread_elements()[1]=z.y;", "a[j].thread_elements()[1]=z.y;}")
        )
    if way == 2:
        src = src.replace("if(ROWS==1)", "if(false)")
    return mx.fast.metal_kernel(
        f"m1_tune_{unroll}_{strips}_{way}",
        ["X", "w", "so", "S", "R"],
        ["Y"],
        header="#include <metal_simdgroup_matrix>\n#define LIFT 1\n",
        source="""
        uint tid=thread_position_in_grid.x, lane=thread_index_in_simdgroup;
        uint G=K/256, base=thread_position_in_grid.y*8*ROWS;
        uint slice=thread_position_in_grid.z;
        auto x=X+base*K; auto xs=R+base; auto sums=S+base*G;
        auto meta=reinterpret_cast<device const half2 *>(so);
        auto out=Y+base*N+slice*M*N;
        """
        + src,
    )


def check(k, n, m, configurations, reps):
    p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
    so = mx.random.uniform(0.0005, 0.003, (n, k // 256)).astype(mx.float16)
    oo = mx.random.uniform(-9, -6, (n, k // 256)).astype(mx.float16)
    w = m2.pack(p, so, oo)
    x = mx.random.normal((m, k))
    mx.eval(x, w)
    del p, so, oo
    ref = m2.linear(x, w)
    mx.eval(ref)
    h = min(k // 256, 26)
    q, scale, sums = m2._quantize(
        inputs=[x],
        template=[("G", k // 256), ("T", h), ("GLU", False), ("TILED", True)],
        output_shapes=[(m, k), (m, 1), (m, k // 256)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
        grid=(m * h * 32, 1, 1),
        threadgroup=(h * 32, 1, 1),
    )
    mx.eval(q, scale, sums)

    def project(cfg):
        strips, rows, slices, tg, unroll, way = cfg
        fn = build(unroll, strips, way)
        (out,) = fn(
            inputs=[q, *w, sums, scale],
            template=[
                ("K", k),
                ("N", n),
                ("M", m),
                ("STRIPS", strips),
                ("ROWS", rows),
                ("TILED", True),
                ("NS", slices),
            ],
            output_shapes=[(slices, m, n)],
            output_dtypes=[mx.float32],
            grid=(n * 4 // strips, m // (8 * rows), slices),
            threadgroup=(tg, 1, 1),
        )
        return out[0] if slices == 1 else out.sum(axis=0)

    iters = 16 if m <= 16 else (4 if m <= 64 else 1)
    runs = {}
    rng = random.Random(1201)
    for cfg in configurations:
        candidate = project(cfg)
        err = mx.max(mx.abs(candidate - ref)).item()
        if err > 0.0005:
            raise ValueError((cfg, err))
        runs[cfg] = []
    for r in range(reps):
        rng.shuffle(configurations)
        for cfg in configurations:
            batch = [project(cfg) for _ in range(iters)]
            t = time.perf_counter_ns()
            mx.eval(batch)
            ms = (time.perf_counter_ns() - t) / (iters * 1e6)
            runs[cfg].append(ms)
    for cfg, t in runs.items():
        print(
            json.dumps(
                dict(
                    k=k,
                    n=n,
                    m=m,
                    layout=cfg,
                    ms=round(stat.median(t), 5),
                    series=[round(x, 5) for x in t],
                )
            ),
            flush=True,
        )
    print(
        "k,n,m",
        k,
        n,
        m,
        "top 3",
        sorted((round(stat.median(t), 4), cfg) for cfg, t in runs.items())[:3],
        "base",
        round(stat.median(next(iter(runs.values()))), 4),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["small", "large", "large2", "small2"], default="small")
    p.add_argument("--reps", type=int, default=6)
    a = p.parse_args()
    mx.set_cache_limit(512 << 20)
    mx.random.seed(42)
    shapes = [(6656, 39936), (19968, 6656), (6656, 8704), (4096, 6656)]
    if a.phase == "small":
        cfg = [(4, 1, 1, 64, 2, 0)] + list(
            itertools.product([4, 8], [1], [1, 2, 4, 8, 16], [32, 128], [2], [0])
        )
        m = 8
    elif a.phase == "large":
        cfg = [(4, 4, 1, 64, 2, 0)] + list(
            itertools.product([4], [2, 4, 8], [1], [32, 128], [1, 2], [0, 1])
        )
        m = 256
    elif a.phase == "small2":
        cfg = [(4, 1, 1, 64, 2, 0)] + list(
            itertools.product([4, 8], [1], [2, 8], [64], [1, 2, 4, 8], [0, 2])
        )
        m = 8
    else:
        cfg = [(4, 4, 1, 64, 2, 0)] + list(
            itertools.product([2, 4, 8], [2, 4, 8], [1], [64], [1, 2, 4], [0])
        )
        m = 128
    cfg = [x for x in cfg if x[0] * x[1] <= 16 and (x[0] * x[1] * x[4] <= 32 or x[1] == 1)]
    for k, n in shapes:
        check(k, n, m, cfg[:], a.reps)
