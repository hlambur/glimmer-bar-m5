"""Replay DFlash decisions using a matrix of measured costs for chains and trees.

Every state has the assistant proposals recorded by proposals.py. Move ahead
by the actual accepted path at that position. This is a scheduling diagnostic,
with no inference speed claims. Costs are normalized to the original schedule.
Select on the first four tasks and report agreement on the remaining tasks.
"""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import tree_fit


def path_cost(steps, work, starts=8):
    if len(steps) != len(work) or len(steps) == 0 or np.any(steps <= 0):
        raise ValueError("Each verification must commit a nonempty path")
    spent = 0.0
    delivered = 0
    for start in range(min(len(steps), starts)):
        j = start
        while j < len(steps):
            spent += work[j]
            j += int(steps[j])
        # Credit the whole final block. The probe excludes the last seven
        # positions so every recorded acceptance is still inside the file.
        delivered += j - start
    return float(spent / delivered)


def estimated(depth, widths, slope, six):
    widths = np.array(widths)
    return 100.0 + slope * depth * np.where(widths == 6, six, widths) / 1e6


def expand(tokens, ids, scores, temp, bias):
    probs = tree_fit.distribution(scores, temp, temp, 0, 0)
    return tree_fit.paths(tokens, ids, probs, bias=bias, chains=True)


def measured(paths):
    grouped = defaultdict(list)
    for path in paths:
        with path.open() as f:
            for r in map(json.loads, f):
                if r["depth"] >= 65536:
                    grouped[r["depth"], r["width"], r["branch"]].extend(r["total"])
    result = {}
    for depth, width, branch in sorted(grouped):
        result.setdefault(depth, {})[width, branch] = median(grouped[depth, width, branch])
    if not result:
        raise ValueError("No long context round measurements")
    return result


def evaluate(data, groups, real, depth, settings):
    counts, mass, chains = data
    widths, slope, six = settings
    costs = estimated(depth, widths, slope, six)
    ix = np.array(widths) - 1
    chosen = ix[np.argmax(mass[:, ix] / costs, axis=1)]
    rows = np.arange(len(chosen))
    times = np.array(
        [[real[k, False] for k in widths], [real.get((k, True), real[k, False]) for k in widths]]
    )
    chosen_cols = np.searchsorted(ix, chosen)
    branches = ~chains[rows, chosen]
    runtime = times[branches.astype(int), chosen_cols]
    deltas = counts[rows, chosen]
    return np.array([path_cost(deltas[i], runtime[i]) for i in groups])


def policies():
    yield [4, 6, 8], 39, 6
    for widths in ([4, 6, 8], [2, 4, 6, 8], [4, 8], [8]):
        for slope in [0] if len(widths) == 1 else [12, 16, 20, 24, 26, 28, 32, 36, 39, 44, 48]:
            for six in (6, 6.5, 7) if 6 in widths else [6]:
                if (widths, slope, six) != ([4, 6, 8], 39, 6):
                    yield widths, slope, six


def replay(source, timings):
    tokens, ids, scores, split = tree_fit.load(source)
    groups = [np.where(split == idx)[0] for idx in np.unique(split)]
    assert len(groups) >= 8
    original = None
    for temp, bias in product((1.5, 1.25, 1.75, 2.0), (1.0, 0.9, 1.1)):
        data = expand(tokens, ids, scores, temp, bias)
        for setting in policies():
            values = np.stack([evaluate(data, groups, timings[d], d, setting) for d in sorted(timings)])
            if original is None:
                original = values
            ratios = values / original
            tasks = ratios.mean(0)
            yield dict(
                temperature=temp,
                bias=bias,
                widths=setting[0],
                row_ns=setting[1],
                six=setting[2],
                fit_work=tasks[:4].mean(),
                other_work=tasks[4:].mean(),
                by_task=tasks.tolist(),
                by_depth=ratios.mean(1).tolist(),
                held_out_by_depth=ratios[:, 4:].mean(1).tolist(),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("timings", nargs="+", type=Path)
    args = parser.parse_args()
    timings = measured(args.timings)
    rows = list(replay(args.trace, timings))
    for row in rows:
        print(json.dumps(row, allow_nan=False))
    print("depths", list(timings), file=sys.stderr)
    for batch in (rows, [r for r in rows if r["temperature"] == 1.5 and r["bias"] == 1]):
        print("training winner", min(batch, key=lambda r: r["fit_work"]), file=sys.stderr)
