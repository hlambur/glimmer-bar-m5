"""Screen Metal scheduling alternatives with identical full-prefix data and interleaved trials."""

from functools import lru_cache
from pathlib import Path
from statistics import median
import argparse, json, sys, time, random
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
import branch_metal as b


def replace(src, before, after):
    if src.count(before) != 1:
        raise RuntimeError((before, src.count(before)))
    return src.replace(before, after)


def shader(flags, causal=False):
    src = Path(__file__).with_name("reference.metal").read_text()
    if "v" in flags:  # Bring the V tile in together with its K tile.
        src = replace(src, "threadgroup T* Vs = KV_smem;", "threadgroup T Vs[tgp_mem_1];")
        lo = src.index(
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    if (loads) {\n      if (!align_K"
        )
        hi = src.index("    AccumType new_max", lo)
        code = src[src.index("    if (loads)", lo) : hi]
        src = replace(src, src[lo:hi], "")
        src = replace(src, "    Stile.clear();", code + "    Stile.clear();")
    if "r" in flags:  # Accumulate V over adjacent channels of the same key tile.
        src = replace(
            src,
            """for (short id = 0; id < TVh; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {""",
            """for (short ik = 0; ik < TK; ik++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TVh; id++) {""",
        )
    if "s" in flags:  # Allow register loads to move across matrix multiplies.
        assert src.count("simdgroup_barrier(mem_flags::mem_none);") == 4
        src = src.replace("simdgroup_barrier(mem_flags::mem_none);", "")
    if "f" in flags:
        src = replace(
            src,
            "    Otile.template row_bin_op<MulOp>(&factor);",
            "    if (simd_any(factor != 1.0f)) Otile.template row_bin_op<MulOp>(&factor);",
        )
    if "h" in flags:  # Keep the sums and the output in float. Only the V multiplier is half.
        src = replace(
            src,
            "    Otile.template row_bin_op<MulOp>(&factor);"
            if "f" not in flags
            else "    if (simd_any(factor != 1.0f)) Otile.template row_bin_op<MulOp>(&factor);",
            """    MMATile<T,1,TK,MMAFrag_in_t> Phalf;
    STEEL_PRAGMA_UNROLL
    for(short i=0;i<TK;i++) Phalf.frag_at(0,i)=half2(Stile.frag_at(0,i));
    """
            + ("if (simd_any(factor != 1.0f)) " if "f" in flags else "")
            + "Otile.template row_bin_op<MulOp>(&factor);",
        )
        src = replace(src, "            Stile.frag_at(0, ik),", "            Phalf.frag_at(0, ik),")
    if causal:
        src = replace(src, "(branch_col >= 0 && !Tree[r * W + branch_col])", "branch_col > r")
        src = replace(
            src,
            "const int kb_end = tiles * (split + 1) / PARTS;",
            "const int kb_end = min(tiles,(n-W+(tq%W)+BQ+BK-1)/BK);",
        )
        src = (
            src[: src.index("  if (d_half == 0 && sn == 0)")]
            + """
      device half* out = Out + idx * BD + d_half * BVh + sn;
      STEEL_PRAGMA_UNROLL
      for (short id=0; id<TVh; ++id){
          STEEL_PRAGMA_UNROLL
          for(short j=0; j<2; ++j)
              out[id * kFragSize + j] = half(Otile.frag_at(0,id)[j]/sum_score);
      }
    """
        )
    return src


@lru_cache(None)
def kernel(flags, causal):
    first = mx.fast.metal_kernel(
        name="attention_test_" + flags + str(int(causal)),
        input_names=["Q", "Keys", "Values"] + ([] if causal else ["Tree"]),
        output_names=["Out"] if causal else ["Partials", "Sums", "Peaks"],
        source=shader(flags, causal),
        header=b._header(),
        ensure_row_contiguous=False,
    )
    return first


def attention(q, k, v, tree, flags, bq, wn, bk, parts):
    causal = tree is None
    if flags == "reference":
        if causal:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask="causal")
        flags = ""
    fn = kernel(flags, causal)
    w = q.shape[2]
    count = 32 * w
    threads = 32 * wn * bq // 8
    groups = (16 * w + bq - 1) // bq
    if causal:
        assert w % bq == 0 and parts == 1
    buffers = fn(
        inputs=[q, k, v] + ([] if causal else [tree]),
        template=[("W", w), ("PARTS", parts), ("BK", bk), ("BQ", bq), ("WN", wn)],
        grid=(threads * parts * groups, 2, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[q.shape] if causal else [(count, parts, 128), (count, parts), (count, parts)],
        output_dtypes=[q.dtype] if causal else [mx.float32] * 3,
    )
    if causal:
        return buffers[0]
    _, final = b._kernels()
    return final(
        inputs=buffers,
        template=[("PARTS", parts)],
        grid=(32 * count, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def compare(configs, n, w, reps, causal=False):
    rng = random.Random(n + 359)
    k, v = [mx.random.normal((1, 2, n + 19, 128), dtype=mx.float16)[:, :, :n] for _ in range(2)]
    q = mx.random.normal((1, 32, w, 128), dtype=mx.float16) * mx.array(3.87, dtype=mx.float16)
    tree = (
        None
        if causal
        else mx.array([[j == 0 or j == i or j == (i - 1) // 2 for j in range(w)] for i in range(w)])
    )
    mx.eval(q, k, v, tree)
    ref = ("reference", 32, 2, 32, 1 if causal else 64)

    def perform(cfg):
        return attention(q, k, v, tree, *cfg)

    reference = perform(ref).astype(mx.float32)
    mx.eval(reference)
    series = {}
    errors = {}
    for cfg in [ref] + configs:
        if cfg in series:
            continue
        test = perform(cfg).astype(mx.float32)
        d = mx.abs(test - reference)
        diff = mx.max(d).item(), mx.sqrt(mx.mean(d * d)).item()
        if not (diff[0] < 0.006 and diff[1] < 0.0003):
            raise ValueError((cfg, diff))
        series[cfg] = []
        errors[cfg] = diff
    for _ in range(reps):
        keys = list(series)
        rng.shuffle(keys)
        for cfg in keys:
            t = time.perf_counter_ns()
            mx.eval(perform(cfg))
            series[cfg].append((time.perf_counter_ns() - t) * 1e-6)
    order = sorted(series, key=lambda cfg: median(series[cfg]))
    for cfg in order:
        print(
            json.dumps(
                dict(
                    keys=n,
                    width=w,
                    causal=causal,
                    layout=cfg,
                    ms=round(median(series[cfg]), 4),
                    peak_diff=errors[cfg][0],
                    rms=errors[cfg][1],
                    samples=[round(x, 4) for x in series[cfg]],
                )
            ),
            flush=True,
        )
    print(
        n,
        w,
        "control",
        round(median(series[ref]), 3),
        "best",
        [(c, round(median(series[c]), 3)) for c in order[:4]],
        file=sys.stderr,
        flush=True,
    )
    return [cfg for cfg in order if cfg != ref]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--shortlist", action="store_true")
    args = ap.parse_args()
    mx.set_cache_limit(512 << 20)
    mx.random.seed(762)
    flags = [
        "",
        "v",
        "r",
        "s",
        "f",
        "h",
        "vs",
        "vr",
        "rs",
        "vrs",
        "hr",
        "hs",
        "hv",
        "hvrs",
        "hvr",
        "fvs",
    ]
    shapes = [(16, 1, 32), (32, 2, 32), (32, 1, 32), (16, 2, 32)]
    options = [(f, *shape, 1 if args.prompt else 64) for shape in shapes for f in flags]
    if args.shortlist:
        mx.random.seed(713)
        for keys, widths, reps in [
            ([8193, 16385, 65537], [8, 16], 13),
            ([130561, 258049], [4, 6, 8, 16, 32], 10),
        ]:
            for n in keys:
                for w in widths:
                    candidates = [
                        (name, 32, wn, 32, num)
                        for num in (32, 64)
                        for name, wn in [("v", 2), ("vs", 1), ("fvs", 1), ("vrs", 1)]
                    ]
                    compare(candidates, n, w, reps)
    elif args.prompt:
        best = compare(options, 32769, 128, 3, True)
        shortlist = [c for c in best if "h" not in c[0]][:5] + [c for c in best if "h" in c[0]][:4]
        best = compare(shortlist, 131073, 256, 5, True)
        compare(best[:4], 258048, 512, 5, True)
    else:
        best = compare(options, 131073, 8, 5)
        shortlist = [c for c in best if "h" not in c[0]][:6] + [c for c in best if "h" in c[0]][:4]
        best = compare(shortlist, 258049, 8, 12)
        compare(best[:6], 258049, 6, 10)
        compare(best[:6], 258049, 16, 7)
