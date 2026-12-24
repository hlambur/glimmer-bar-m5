"""Tune partial prompt and verification batches, including layouts off 32 boundaries.

Each operator trial quantizes a real shaped input, executes the complete
projection (including any smaller separate dispatches), trims, and checks
the result against a direct high-precision reference for sampled columns.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from statistics import median

import mlx.core as mx
import numpy as np
import packed

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
import metal


def schedules(m):
    rows = (m + 7) // 8
    # tile shape (number of M fragments per simdgroup, output fragments)
    # More than 16 accumulator tiles caused heavy register spills and
    # eventually a Metal interactivity timeout on this GPU.
    for height in (1, 2, 3, 4):
        if rows % height:
            continue
        for strips in (2, 4, 8, 16):
            if 4 <= height * strips <= 16:
                yield height, strips, 0
    rem = rows % 4
    if rows > 4 and rem:
        yield 4, 4, rem
        yield 4, 4, -1  # pad the final group


def invoke(x, w, shape, variant):
    m, k = x.shape
    n = w[0].shape[0]
    height, strips, rem = shape
    multiple = 32 if rem == -1 else 8
    pad = (-m) % multiple
    if pad:
        x = mx.pad(x, [(0, pad), (0, 0)])
    if rem > 0:
        first, tail = mx.split(x, [len(x) - 8 * rem], axis=0)
        a = invoke(first, w, (height, strips, 0), variant)
        b = invoke(tail, w, (rem, 4 if rem > 1 else 8, 0), variant)
        return mx.concatenate([a, b])[:m]
    rows = x.shape[0]
    tiled = "x" in variant or height in (1, 4)
    t = min(26, k // 256)
    q, scale, sums = metal._quantize(
        inputs=[x],
        template=[("G", k // 256), ("T", t), ("GLU", False), ("TILED", tiled)],
        output_shapes=[(rows, k), (rows, 1), (rows, k // 256)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
        grid=(rows * t * 32, 1, 1),
        threadgroup=(t * 32, 1, 1),
    )
    groups = (n + 8 * strips - 1) // (8 * strips)
    assert n % (8 * strips) == 0 or strips == 16
    assert rows % (8 * height) == 0
    tg = 64 if groups % 2 == 0 else 32
    out = packed.kernel(variant)(
        inputs=[q, *w, sums, scale],
        template=[
            ("K", k),
            ("N", n),
            ("STRIPS", strips),
            ("ROWS", height),
            ("TILED", tiled),
            ("NS", 1),
        ],
        output_shapes=[(rows, n)],
        output_dtypes=[mx.float32],
        grid=(groups * 32, rows // (height * 8), 1),
        threadgroup=(tg, 1, 1),
    )[0]
    return out[:m]


def make(k, n):
    p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
    sc = mx.random.uniform(0.0001, 0.002, (n, k // 256)).astype(mx.float16)
    offset = mx.random.uniform(-14, -1, (n, k // 256)).astype(mx.float16)
    w = metal.pack(p, sc, offset)
    ix = np.arange(0, n, max(1, n // 83)).tolist()
    small = mx.array(ix)
    codes = np.asarray(p[small])
    dense = np.stack([codes & 15, codes >> 4], axis=2).astype("f").reshape(len(ix), -1, 256)
    dense = (dense + np.asarray(offset[small]).astype("f")[:, :, None]) * np.asarray(sc[small]).astype(
        "f"
    )[:, :, None]
    mx.eval(w)
    return w, ix, dense.reshape(len(ix), -1)


def trial(k, n, rows, options, reps, seed):
    rng = random.Random(seed)
    mx.random.seed(seed)
    w, ix, gold = make(k, n)
    for m in rows:
        x = mx.random.normal((m, k))
        host = np.asarray(x)
        scale = (np.max(abs(host), axis=1, keepdims=True) / 127).astype("f2").astype("f")
        q = np.clip(np.rint(host / scale), -127, 127) * scale
        exact = q @ gold.T
        configs = [
            (tag, *shape)
            for shape in schedules(m)
            for tag in options
            if "t" not in tag or shape[1] >= 4
        ]
        times = {cfg: [] for cfg in configs}
        for cfg in configs:
            val = invoke(x, w, cfg[1:], cfg[0])
            np.testing.assert_allclose(
                np.asarray(val[:, mx.array(ix)]), exact, rtol=2e-4, atol=8e-5, err_msg=str(cfg)
            )
        iters = 6 if m <= 64 else 1
        for _ in range(reps):
            rng.shuffle(configs)
            for cfg in configs:
                batch = [invoke(x, w, cfg[1:], cfg[0]) for _ in range(iters)]
                t = time.perf_counter_ns()
                mx.eval(batch)
                times[cfg].append(round((time.perf_counter_ns() - t) / (iters * 1e6), 6))
                del batch
        order = sorted(times, key=lambda cfg: median(times[cfg]))
        for cfg in order:
            print(
                json.dumps(dict(k=k, n=n, m=m, layout=cfg, ms=median(times[cfg]), samples=times[cfg])),
                flush=True,
            )
        print(
            k, n, m, [(x, round(median(times[x]), 4)) for x in order[:3]], file=sys.stderr, flush=True
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--widths", default="16,24,32,34,46,56,64,128")
    ap.add_argument("--shapes", default="ff,down,attention,out")
    ap.add_argument("--modes", default="o")
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    shapes = dict(ff=(6656, 39936), down=(19968, 6656), attention=(6656, 8704), out=(4096, 6656))
    mx.set_cache_limit(512 << 20)
    for name in args.shapes.split(","):
        k, n = shapes[name]
        trial(
            k, n, list(map(int, args.widths.split(","))), args.modes.split(","), args.reps, 1331 + k + n
        )
        mx.clear_cache()
