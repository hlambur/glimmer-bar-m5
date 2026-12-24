"""GPU diagnostics for the same global attention operation at M1 context depths.

Uses the current exact implementation as the independent operator reference.
Report application-level speed only with bench/verify.py against Meta.
"""

import argparse
from functools import lru_cache
from pathlib import Path
import random
import statistics
import time
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
import mlx.core as mx
import branch_metal as b

LAYOUTS = ("lane", "plain", "vector", "strip")


def reduce_shader(causal, *, phase=3):
    src = Path(__file__).with_name("tree_reference.metal").read_text()
    if causal:
        src = src.replace("(branch_col >= 0 && !Tree[r * W + branch_col])", "branch_col > r")
        # Keep every tile in the final partial group that crosses a head.
        src = src.replace(
            "const int kb_end = tiles * (split + 1) / PARTS;",
            """int kb_end = tiles * (split + 1) / PARTS;
          if ((W%BQ)==0) kb_end = min(kb_end,(n-W+tq%W+BQ+BK-1)/BK);""",
        )
    if phase >= 1:
        src = src.replace(
            "    Stile.template row_reduce<MaxOp>(&new_max);",
            """
    STEEL_PRAGMA_UNROLL
    for(short j=0;j<TK;j++) {
        float2 z=Stile.frag_at(0,j);
        new_max=max(new_max,max(z.x,z.y));
    }
    new_max=max(new_max,simd_shuffle_xor(new_max,ushort(1)));
    new_max=max(new_max,simd_shuffle_xor(new_max,ushort(8)));
""",
        )
        src = src.replace(
            "    Stile.template row_reduce<SumOp>(&sum_score_tmp);",
            """
    float2 subsum=0;
    STEEL_PRAGMA_UNROLL
    for(short j=0;j<TK;j++) subsum+=Stile.frag_at(0,j);
    sum_score_tmp=subsum.x+subsum.y;
""",
        )
        src = src.replace(
            "  AccumType keep =",
            """
  sum_score+=simd_shuffle_xor(sum_score,ushort(1));
  sum_score+=simd_shuffle_xor(sum_score,ushort(8));
  AccumType keep =""",
        )
    if phase >= 2:
        src = src.replace(
            """    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TVh; id++)""",
            """    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TVh; id++)""",
        )
    if phase >= 3:
        a = src.index("    if (!align_K", src.index("constexpr auto neg_inf"))
        z = src.index("    if ((kb + 1)", a)
        src = src[:a] + src[z:]
    if phase >= 4:
        # Glimmer has ungained RMS-normalized full-attention Q and K.
        # Accumulate the unshifted exponentials in FP32. A zero peak in
        # every partition makes the original merge perform a plain sum.
        a = src.index("    AccumType new_max")
        z = src.index("    STEEL_PRAGMA_UNROLL\n    for (short id = 0; id < TVh; id++)", a)
        src = (
            src[:a]
            + """
    float2 tmp=0;
    STEEL_PRAGMA_UNROLL
    for(short j=0;j<TK;j++){
        float2 prob=fast::exp2(Stile.frag_at(0,j));
        tmp+=prob;
        Stile.frag_at(0,j)=prob;
    }
    sum_score += tmp.x + tmp.y;
"""
            + src[z:]
        )
        src = src.replace(
            "AccumType max_score = Limits<AccumType>::finite_min;", "AccumType max_score = 0.0f;"
        )
    if phase >= 5:
        src = src.replace("AccumType sum_score = 0;", "float2 lane_sum=0;")
        src = src.replace("sum_score += tmp.x + tmp.y;", "lane_sum += tmp;")
        src = src.replace(
            "  sum_score+=simd_shuffle_xor(sum_score,ushort(1));",
            "  float sum_score=lane_sum.x+lane_sum.y;\n  sum_score+=simd_shuffle_xor(sum_score,ushort(1));",
        )
    return src


def options(mode):
    phase, _, fields = mode[6:].partition("p")
    pad, _, vec = fields.partition("v")
    return int(phase or "3"), int(pad or "8"), int(vec or "0")


def variant(mode, causal):
    phase, pad, vec = options(mode)
    src = reduce_shader(causal, phase=phase)
    src = src.replace("16 / sizeof(T);", f"{pad};")
    if vec:
        src = src.replace("kLoadThreads>;", f"kLoadThreads, {vec}>;")
    return src


@lru_cache(None)
def kernel(mode, causal):
    reduced = mode.startswith("shared")
    header = b._header() if reduced else "#include <metal_simdgroup_matrix>\n"
    if reduced:
        source = variant(mode, causal)
    else:
        source = Path(__file__).with_name("qkv.metal").read_text()
    return mx.fast.metal_kernel(
        name="m1_qkv_" + mode + str(int(causal)),
        input_names=["Q", "Keys", "Values", "Tree"],
        output_names=["Partials", "Sums", "Peaks"],
        source=source,
        header=header,
        ensure_row_contiguous=False,
    )


@lru_cache(None)
def sentinel():
    return mx.zeros((1,), dtype=mx.bool_)


def arrangement(mode):
    pad, _, vec = mode[5:].partition("v")
    return int(pad or 8), int(vec or 0)


def allowed(mode, rows, bk):
    if mode.startswith("global"):
        return rows in (32, 64) and bk == 32
    if mode.startswith("fixed"):
        from bounded import valid

        return valid(rows, bk, *arrangement(mode))
    if mode.startswith("shared"):
        if rows not in (16, 32, 48, 64, 80, 96, 112, 128) or bk not in (16, 24, 32, 40, 48, 56, 64):
            return False
        _, pad, vec = options(mode)
        shared = max((bk + pad) * 128, bk * (128 + pad)) + bk * (128 + pad)
        loaders = 256 if rows >= 64 else (128 if rows >= 32 else rows * 4)
        vec = vec or bk * 128 // loaders
        return (
            pad in (0, 2, 4, 8, 12, 16)
            and shared <= 16384
            and vec > 0
            and 128 % vec == 0
            and (bk * 128) % (loaders * vec) == 0
        )
    if rows not in (16, 32, 64) or bk not in (16, 32, 64):
        return False
    return True


def run(q, k, v, tree, mode, rows, bk, parts):
    width, n = q.shape[2], k.shape[2]
    if mode.startswith("global"):
        from global_metal import normalized_attention

        static = {"global": None, "globaldyn": False, "globalstatic": True}[mode]
        return normalized_attention(q, k, v, tree, rows=rows, parts=parts, static=static)
    if mode.startswith("fixed"):
        import bounded

        pad, vec = arrangement(mode)
        return bounded.apply(q, k, v, tree, parts=parts, rows=rows, bk=bk, pad=pad, vec=vec)
    if mode == "ref":
        if tree is None:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask="causal")
        mode, rows, bk, parts = "shared0", 32, 32, 64 if n >= 65536 else 32
    parts = min(parts, (n + bk - 1) // bk)
    count = 32 * width
    threads = 4 * rows
    groups = (width * 16 + rows - 1) // rows
    template = [("PARTS", parts), ("BK", bk), ("BQ", rows)]
    import kv_packing

    if kv_packing.supports(mode):
        kv = kv_packing.prepare(k, v)
        buffers = kv_packing.partial(
            q, k, kv, sentinel() if tree is None else tree, rows, bk, parts, mode, tree is None
        )
    else:
        if mode.startswith("shared"):
            template.extend([("W", width), ("WN", 1)])
        else:
            template.extend([("CAUSAL", tree is None), ("LAYOUT", LAYOUTS.index(mode))])
        buffers = kernel(mode, tree is None)(
            inputs=[mx.contiguous(q), k, v, sentinel() if tree is None else tree],
            template=template,
            grid=(threads * groups * parts, 2, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(count, parts, 128), (count, parts), (count, parts)],
            output_dtypes=[mx.float32] * 3,
        )
    _, finish = b._kernels()
    return finish(
        inputs=buffers,
        template=[("PARTS", parts)],
        grid=(32 * count, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def compare(n, width, configs, reps, causal):
    rng = random.Random(n + width)
    mx.random.seed(n + width + 490)
    k, v = [mx.random.normal((1, 2, n + 57, 128), dtype=mx.float16)[:, :, :n] for _ in range(2)]
    q = (mx.random.normal((1, 32, width, 128)) * 3.87).astype(mx.float16)
    if causal:
        tree = None
    else:
        paths = [[0]]
        for r in range(1, width):
            paths.append(paths[(r - 1) // 2] + [r])
        tree = mx.array([[i in branch for i in range(width)] for branch in paths])
    mx.eval(q, k, v, tree)
    reference = ("ref", 32, 32, 1 if causal else 64)

    def calc(cfg):
        return run(q, k, v, tree, *cfg)

    gold = calc(reference).astype(mx.float32)
    mx.eval(gold)
    times = {}
    errors = {}
    for cfg in [reference, *configs]:
        if cfg in times:
            continue
        err = mx.abs(calc(cfg).astype(mx.float32) - gold)
        peak = mx.max(err).item()
        rms = mx.sqrt(mx.mean(mx.square(err))).item()
        if not (peak <= 0.006 and rms <= 0.0003):
            raise ValueError((n, width, cfg, peak, rms))
        errors[cfg] = (peak, rms)
        times[cfg] = []
    for _ in range(reps):
        order = list(times)
        rng.shuffle(order)
        for cfg in order:
            before = time.perf_counter_ns()
            mx.eval(calc(cfg))
            times[cfg].append(round((time.perf_counter_ns() - before) * 1e-6, 5))
    order = sorted(times, key=lambda c: statistics.median(times[c]))
    for cfg in order:
        print(
            json.dumps(
                dict(
                    keys=n,
                    width=width,
                    causal=causal,
                    config=cfg,
                    peak=errors[cfg][0],
                    rms=errors[cfg][1],
                    ms=statistics.median(times[cfg]),
                    samples=times[cfg],
                )
            ),
            flush=True,
        )
    print(
        n,
        width,
        "tree" if not causal else "causal",
        round(statistics.median(times[reference]), 4),
        [(cfg, round(statistics.median(times[cfg]), 4)) for cfg in order[:4]],
        file=sys.stderr,
        flush=True,
    )
    mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keys", default="32769,130561,258049")
    p.add_argument("--widths", default="4,6,8")
    p.add_argument("--modes", default="shared1,shared2,shared,lane,plain,vector,strip")
    p.add_argument("--parts")
    p.add_argument("--tiles", default="32x32,64x32,64x64,32x64")
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--causal", action="store_true")
    opt = p.parse_args()
    mx.set_cache_limit(768 << 20)
    for n in map(int, opt.keys.split(",")):
        for width in map(int, opt.widths.split(",")):
            defaults = [1, 2] if opt.causal else [64 if n >= 65536 else 32]
            splits = list(map(int, opt.parts.split(","))) if opt.parts else defaults
            tiles = [tuple(map(int, t.split("x"))) for t in opt.tiles.split(",")]
            cfgs = [
                (m, rows, bk, parts)
                for m in opt.modes.split(",")
                for rows, bk in tiles
                for parts in splits
                if allowed(m, rows, bk)
            ]
            compare(n, width, cfgs, opt.reps, opt.causal)
