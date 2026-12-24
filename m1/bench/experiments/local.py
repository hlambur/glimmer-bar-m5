"""Probe local target layers with strided FP16 caches and window/candidate masks.

Each timing submits a batch of attention operations together so CPU sync cost
does not obscure small kernels. No context pruning is allowed here. Compare
every candidate with a separately masked FP32 reference before inclusion.
"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import mlx.core as mx

RUNTIME = Path(__file__).resolve().parents[2] / "runtime"
sys.path.insert(0, str(RUNTIME))
import glimmer as g
import global_metal as glob


def compare(width, branch, reps):
    n = 2047 + width
    mx.random.seed(width + 822)
    rng = random.Random(width + 47)

    def normal(shape, sc=1):
        return (g.norm(mx.random.normal(shape)) * sc).astype(mx.float16)

    q = normal((1, width, 32, 128), 3.87).swapaxes(1, 2)
    k = normal((1, 2, n + 13, 128))[:, :, :n]
    v = mx.random.normal((1, 2, n + 13, 128)).astype(mx.float16)[:, :, :n]
    if branch:
        paths = [[0]]
        for r in range(1, width):
            paths.append(paths[(r - 1) // 2] + [r])
        mask = mx.array([[j in p for j in range(width)] for p in paths])
        depth = mx.array([len(p) - 1 for p in paths])
        keep = mx.concatenate(
            [depth[:, None] - mx.arange(-2047, 0) < 2048, mask], axis=1
        )
    else:
        diff = mx.arange(n - width, n)[:, None] - mx.arange(n)
        keep = (diff >= 0) & (diff < 2048)
    mask = keep if branch else None
    mx.eval(q, k, v, keep, mask)

    def sdpa(force=False):
        return mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=128**-0.5,
            mask=keep if (branch or width <= 8) else "causal",
            force_fused=force,
            **(dict(window_size=2048) if not branch and width > 8 else {}),
        )

    def op(cfg):
        if cfg == "mlx":
            return sdpa()
        if cfg == "matmul":
            return g.masked_attention(q, k, v, keep)
        if cfg == "grouped":
            return mx.fast.scaled_dot_product_attention(
                q.reshape(1, 2, width * 16, 128),
                k,
                v,
                scale=128**-0.5,
                mask=mx.tile(keep, (16, 1)),
                force_fused=True,
            ).reshape(q.shape)
        return glob.normalized_attention(
            q, k, v, mask, window=2048, rows=cfg[0], parts=cfg[1]
        )

    qf = q.astype(mx.float32).reshape(1, 2, width * 16, 128)
    scores = (qf @ k.astype(mx.float32).swapaxes(-1, -2)).reshape(1, 32, width, n) * (
        128**-0.5
    )
    p = mx.softmax(mx.where(keep, scores, -mx.inf), axis=-1, precise=True)
    ref = (p.reshape(1, 2, -1, n) @ v.astype(mx.float32)).reshape(q.shape)
    mx.eval(ref)
    ids = ["mlx"] + (["matmul", "grouped"] if width <= 8 else [])
    count = 16 if width <= 8 else (8 if width < 64 else 3)
    ids += [
        (rows, parts)
        for rows in [32, 64]
        for parts in ([1, 2, 4, 8, 16, 32] if width < 64 else [1, 2, 4])
    ]
    times = {}
    errs = {}
    for cfg in ids:
        diff = mx.abs(op(cfg).astype(mx.float32) - ref)
        peak = diff.max().item()
        rms = mx.sqrt(mx.mean(mx.square(diff))).item()
        if not peak < 0.025 or not rms < 0.0016:
            raise ValueError((cfg, width, peak, rms))
        errs[cfg] = peak, rms
        times[cfg] = []
    for _ in range(reps):
        rng.shuffle(ids)
        for cfg in ids:
            ops = [op(cfg) for _ in range(count)]
            t = time.perf_counter_ns()
            mx.eval(ops)
            times[cfg].append(round((time.perf_counter_ns() - t) / count / 1e3, 3))
    order = sorted(ids, key=lambda c: median(times[c]))
    for cfg in order:
        print(
            json.dumps(
                dict(
                    width=width,
                    branch=branch,
                    layout=cfg,
                    peak=errs[cfg][0],
                    rms=errs[cfg][1],
                    us=median(times[cfg]),
                    samples=times[cfg],
                )
            ),
            flush=True,
        )
    print(
        width,
        branch,
        [
            (key, round(median(times[key]), 1))
            for key in order
            if key in order[:2] or isinstance(key, str)
        ],
        file=sys.stderr,
        flush=True,
    )
    mx.clear_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="4,6,8,32,47,64,512")
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    mx.set_cache_limit(512 << 20)
    for w in map(int, args.widths.split(",")):
        if w <= 8:
            compare(w, True, args.reps)
        compare(w, False, args.reps)
