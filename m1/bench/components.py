"""Time representative FP16 attention and INT4 linear operations on this Mac."""

import argparse, json, statistics, sys, time
from pathlib import Path
import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer


def timed(f, reps=5, warmup=2):
    for _ in range(warmup):
        mx.eval(f())
    times = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        mx.eval(f())
        times.append((time.perf_counter_ns() - t) / 1e6)
    return {"ms": round(statistics.median(times), 4), "min": round(min(times), 4)}


def line(**kwargs):
    print(json.dumps(kwargs), flush=True)


def attn(n, widths, methods, reps):
    k, v = [mx.random.normal((1, 2, n + 256, 128), dtype=mx.float16)[:, :, :n] for _ in range(2)]
    mx.eval(k, v)
    for w in widths:
        q = mx.random.normal((1, 32, w, 128), dtype=mx.float16)
        mask = mx.tril(mx.ones((w, w), dtype=mx.bool_))
        full = mx.pad(mask, ((0, 0), (n - w, 0)), constant_values=True)
        mx.eval(q, mask, full)
        base = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask="causal")
        reference = base()
        mx.eval(reference)
        tests = {"causal": base}
        if w <= 32:
            tiled = mx.tile(full, (16, 1))
            mx.eval(tiled)
            tests.update(
                masked=lambda: glimmer.masked_attention(q, k, v, full),
                fused=lambda: mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=128**-0.5, mask=full, force_fused=True
                ),
                grouped=lambda: mx.fast.scaled_dot_product_attention(
                    q.reshape(1, 2, 16 * w, 128), k, v, scale=128**-0.5, mask=tiled, force_fused=True
                ).reshape(q.shape),
            )
            for name in methods:
                if not name.startswith("split"):
                    continue
                from branch_metal import branch_attention

                kwargs = dict(zip(("parts", "bk", "rows", "wn"), map(int, name.split("-")[1:])))
                tests[name] = lambda kw=kwargs: branch_attention(q, k, v, mask, **kw)
        for name, f in tests.items():
            if name not in methods:
                continue
            try:
                err = mx.abs(f().astype(mx.float32) - reference)
                line(
                    op="attention",
                    keys=n,
                    rows=w,
                    method=name,
                    max_diff=mx.max(err).item(),
                    rms=mx.sqrt(mx.mean(err**2)).item(),
                    **timed(f, reps),
                )
            except Exception as ex:
                line(op="attention", keys=n, rows=w, method=name, error=str(ex)[:300])
        mx.clear_cache()


def linear(widths, methods, reps):
    import importlib.util

    src = Path(__file__).resolve().parents[1] / ".sources/m5/m5/runtime/metal.py"
    spec = importlib.util.spec_from_file_location("baseline_metal", src)
    metal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metal)
    for k, n in [(6656, 39936), (19968, 6656), (6656, 8704), (4096, 6656)]:
        p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
        scale = mx.full((n, k // 256), 0.003, mx.float16)
        offset = mx.full((n, k // 256), -7.888, mx.float16)
        mx.eval(p, scale, offset)
        for name in methods:
            metal.MODE = name.rstrip("0123456789")
            metal.GROUP = 64 if name.endswith("64") else 128
            metal.SKIP_SUMS = 1
            weights = metal.pack(p, scale, offset)
            mx.eval(weights)
            for m in widths:
                x = mx.random.normal((m, k), dtype=mx.float32)
                mx.eval(x)
                t = timed(lambda weights=weights: metal.linear(x, weights), reps)
                line(op="linear", k=k, n=n, rows=m, method=name, **t)
            del weights
            mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["linear", "attention"])
    ap.add_argument("--methods", default=None)
    ap.add_argument("--widths", default="8,16,512")
    ap.add_argument("--keys", default="8192,65536,258049")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    mx.random.seed(24)
    mx.set_cache_limit(512 << 20)
    widths = list(map(int, a.widths.split(",")))
    if a.op == "linear":
        linear(widths, (a.methods or "native128,metal,native64").split(","), a.reps)
    else:
        for n in map(int, a.keys.split(",")):
            attn(n, widths, (a.methods or "causal,masked,fused,grouped").split(","), a.reps)
