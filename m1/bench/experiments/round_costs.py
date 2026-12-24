"""Size the adaptive proposal tree from measured work in a single decoding round.

Run with the active M1 profile. Each considered width pays for one real DFlash
pass, one target evaluation and one cache commit. Replay the same hidden rows
and synthetic KV prefix to separate the scheduling cost from acceptance rate.
These times are for scheduler calibration only.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time


def paths(width, branch):
    if not branch:
        return [list(range(i + 1)) for i in range(width)]
    result = [[0]]
    for i in range(1, width):
        result.append([*result[(i - 1) // 2], i])
    return result


def fit(records):
    import numpy as np

    pts = [
        (r["depth"] * r["width"] / 1e6, median(r["total"]))
        for r in records
        if r["branch"] and r["depth"] >= 65536 and r["width"] in (4, 6, 8)
    ]
    if len(set(x for x, _ in pts)) < 2:
        raise ValueError("Need multiple history sizes or widths")
    x, y = np.array(pts).T
    matrix = np.stack([np.ones_like(x), x], axis=1)
    b, a = np.linalg.lstsq(matrix, y, rcond=None)[0]
    if not (b > 0 and a > 0):
        raise ValueError("Measured timings did not support a positive linear cost model")
    error = np.abs(b + a * x - y)
    return {
        "base_ms": float(b),
        "row_ns": float(a),
        "median_error_ms": float(median(error)),
        "max_error_ms": float(error.max()),
    }


def calibrate(g, mx, opt, weights, text, base, features, depth):
    import prefill
    import tails

    widths = [int(v) for v in opt.widths.split(",")]
    cache = prefill.global_cache(g, mx, base, depth, max(widths))
    draft = {}
    context = features[-4:]
    g.propose(*weights, text[2044], features[:-4], draft, depth - len(context))
    mx.eval(context, cache, draft)
    mx.reset_peak_memory()
    rng = random.Random(190 + depth)
    schedules = [(w, branch) for w in widths for branch in (True, False) if not branch or w > 2]
    results = {
        cfg: dict(
            depth=depth,
            width=cfg[0],
            branch=cfg[1],
            synthetic=True,
            total=[],
            propose=[],
            verify=[],
            commit=[],
        )
        for cfg in schedules
    }
    original, budget, auto = g.DRAFT_WIDTH, g.WIDTH, g.AUTO_MS
    for lap in range(-1, opt.reps):
        rng.shuffle(schedules)
        for width, branch in schedules:
            wide = opt.wide and width > 8
            g.DRAFT_WIDTH = 16 if wide else original
            g.WIDTH, g.AUTO_MS = (16, 0) if wide else (budget, auto)
            tails.rewind(cache, depth)
            trial, proposal = cache.copy(), draft.copy()
            # Fix tree geometry to compare widths independently of the prompt.
            sequence = text[2048 : 2048 + width]
            trace = paths(width, branch)
            kept = trace[-1]
            before = time.perf_counter_ns()
            g.propose(*weights, sequence[0], context, proposal, depth)
            proposed = time.perf_counter_ns()
            logits, hidden = g.target(weights[0], mx.array(sequence), trial, depth, paths=trace)
            choices = mx.argmax(logits, axis=-1)
            mx.eval(choices, hidden, trial, proposal)
            choices = choices.tolist()
            checked = time.perf_counter_ns()
            rows = None if not branch else mx.array(kept) - width
            g.trim(trial, width - len(kept), rows=rows, verified=True, width=width)
            mx.eval(trial)
            done = time.perf_counter_ns()
            bucket = results[(width, branch)]
            if lap < 0:
                bucket["first_id"] = choices[0]
                continue
            assert bucket["first_id"] == choices[0]
            for key, interval in [
                ("total", done - before),
                ("propose", proposed - before),
                ("verify", checked - proposed),
                ("commit", done - checked),
            ]:
                bucket[key].append(round(interval / 1e6, 4))
    g.DRAFT_WIDTH, g.WIDTH, g.AUTO_MS = original, budget, auto
    for row in results.values():
        row["draft_width"] = 16 if opt.wide and row["width"] > 8 else original
        row.update(peak=mx.get_peak_memory())
        print(json.dumps(row), flush=True)
    print(
        depth,
        {str(c): round(median(r["total"]), 2) for c, r in results.items()},
        file=sys.stderr,
        flush=True,
    )
    return list(results.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depths", default="32768,65536,130560,196608,258048")
    p.add_argument("--widths", default="2,4,6,8")
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--read", type=Path)
    p.add_argument(
        "--wide", action="store_true", help="Time 16-row proposals with verification widths above eight"
    )
    opt = p.parse_args()
    if opt.read:
        print(json.dumps(fit(list(map(json.loads, opt.read.read_text().splitlines()))), indent=2))
        return
    import tails

    env = json.loads((tails.ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ.update(GLIMMER_CONTEXT="262144", BAR_SEEK="0", BAR_TRACE="0", BAR_ARCHIVE_AT="0")
    import glimmer as g
    import mlx.core as mx

    mx.set_cache_limit(int(os.environ["BAR_CACHE_MB"]) << 20)
    text = tails.workload.encode(tails.workload.fixture(8192, 92)[0])
    weights = g.load(), g.load(True)
    prior = mx.set_wired_limit(mx.get_array_buffer_size(*weights))
    try:
        base, feat = tails.original(g, mx, weights, text)
        data = []
        for depth in map(int, opt.depths.split(",")):
            data.extend(calibrate(g, mx, opt, weights, text, base, feat, depth))
        print("Measured round coefficients", fit(data), file=sys.stderr, flush=True)
    finally:
        mx.set_wired_limit(prior)


if __name__ == "__main__":
    main()
