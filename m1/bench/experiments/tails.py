"""Profile whole model calls on identical synthetic global histories.

A real 2K prefix supplies each layer's K and V. Only for profiling, repeat
those rows at full size to avoid re-reading a 258K file for every candidate.
Do not report synthetic histories as application performance or quality.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "bench")]
os.environ["HF_HUB_OFFLINE"] = "1"
import prefill
import workload


@contextmanager
def selection(mx, mode):
    import glimmer

    prior = glimmer.NORMALIZED_AT
    if mode in ("native", "global"):
        glimmer.NORMALIZED_AT = 8192 if mode == "global" else -1
        try:
            yield
        finally:
            glimmer.NORMALIZED_AT = prior
        return
    import branch_metal
    import bounded

    rows, bk, pad, parts = map(int, mode.split("/"))
    native = mx.fast.scaled_dot_product_attention
    branch = branch_metal.branch_attention

    def use(q, k, v, tree):
        split = parts or max(1, min(64, round(512 / q.shape[2])))
        return bounded.apply(q, k, v, tree, parts=split, rows=rows, bk=bk, pad=pad)

    def causal(q, k, v, *args, **kwargs):
        if (
            k.shape[2] >= 8192
            and q.shape[2] > 1
            and q.shape[1] == 32
            and k.shape[1] == 2
            and kwargs.get("mask") == "causal"
        ):
            return use(q, k, v, None)
        return native(q, k, v, *args, **kwargs)

    def masked(q, k, v, tree, **kwargs):
        return use(q, k, v, tree)

    try:
        glimmer.NORMALIZED_AT = -1
        mx.fast.scaled_dot_product_attention = causal
        branch_metal.branch_attention = masked
        yield
    finally:
        glimmer.NORMALIZED_AT = prior
        mx.fast.scaled_dot_product_attention = native
        branch_metal.branch_attention = branch


def original(g, mx, weights, text):
    kv = {}
    history = []
    for pos in range(0, 2048, 512):
        _, hidden = g.target(weights[0], mx.array(text[pos : pos + 512]), kv, pos)
        g.trim(kv, 0)
        history.append(hidden.astype(mx.float16))
        mx.eval(history, kv)
    feat = mx.concatenate(history)[1:]
    mx.eval(feat)
    return kv, feat


def rewind(kv, depth):
    for i in range(3, 52, 4):
        kv[i].storage["high"] = depth


def run(g, mx, weights, ids, depth, width, proposed, mode, cache):
    rewind(cache, depth)
    state = cache.copy()
    with selection(mx, mode):
        paths = (
            ([[0]] + ([[0, 1]] if width >= 2 else []) + [[0, i] for i in range(2, width)])
            if proposed
            else None
        )
        tic = time.perf_counter_ns()
        logits, hidden = g.target(weights[0], ids, state, depth, paths)
        picked = mx.argmax(logits, axis=-1)
        mx.eval(state, hidden, picked)
        elapsed = (time.perf_counter_ns() - tic) / 1e6
        return elapsed, picked.tolist()


def profile(g, mx, weights, text, kv, depth, opt):
    widths = list(map(int, opt.widths.split(",")))
    cache = prefill.global_cache(g, mx, kv, depth, max(widths))
    mx.reset_peak_memory()
    randomizer = random.Random(324 + depth)
    modes = opt.modes.split(",")
    for width in widths:
        proposals = opt.verify
        if proposals and width > 32:
            raise ValueError("Need a compact verification tree")
        ids = mx.array(text[2338 : 2338 + width])
        mx.eval(ids)
        samples = {m: [] for m in modes}
        predictions = {}
        for lap in range(-1, opt.reps):
            order = modes[:]
            randomizer.shuffle(order)
            for m in order:
                ms, tops = run(g, mx, weights, ids, depth, width, proposals, m, cache)
                if lap < 0:
                    predictions[m] = tops
                    continue
                assert predictions[m] == tops, (m, depth, width, lap)
                samples[m].append(round(ms, 4))
        order = sorted(modes, key=lambda m: statistics.median(samples[m]))
        for m in order:
            print(
                json.dumps(
                    dict(
                        depth=depth,
                        synthetic=True,
                        verify=proposals,
                        width=width,
                        mode=m,
                        ms=statistics.median(samples[m]),
                        samples=samples[m],
                        top=predictions[m],
                        peak=mx.get_peak_memory(),
                    )
                ),
                flush=True,
            )
        print(
            depth,
            width,
            "verify" if proposals else "prompt",
            [(m, round(statistics.median(samples[m]), 2)) for m in order],
            file=sys.stderr,
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths", default="24,34,47,56,96,128")
    p.add_argument("--depths", default="258048")
    p.add_argument("--modes", default="native,global")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    env = json.loads((ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ.update(GLIMMER_CONTEXT="262144", BAR_ARCHIVE_AT="0", BAR_SEEK="0", BAR_TRACE="0")
    import glimmer as g
    import mlx.core as mx

    mx.set_cache_limit(int(os.environ["BAR_CACHE_MB"]) << 20)
    text = workload.encode(workload.fixture(8192, 83)[0])
    weights = g.load(), g.load(True)
    old = mx.set_wired_limit(mx.get_array_buffer_size(*weights))
    try:
        kv, _ = original(g, mx, weights, text)
        for depth in map(int, opt.depths.split(",")):
            profile(g, mx, weights, text, kv, depth, opt)
    finally:
        mx.set_wired_limit(old)


if __name__ == "__main__":
    main()
