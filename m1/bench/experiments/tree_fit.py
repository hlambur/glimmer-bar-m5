"""Offline calibration of Glimmer proposal probabilities.

Replay recorded, synthetic DFlash inputs from proposals.py. No wall time or
answer score is estimated. Split tasks, never adjacent token rows, for fitting
and validation. The target still checks every actual proposal.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np


def tasks(archive):
    return range(sum(key.startswith("t") and key[1:].isdigit() for key in archive.files))


def load(file):
    with np.load(file) as z:
        tokens = []
        ids = []
        scores = []
        splits = []
        for i in tasks(z):
            ref = z[f"t{i}"]
            tokens.append(np.lib.stride_tricks.sliding_window_view(ref, 8)[:, 1:])
            ids.append(z[f"c{i}"][:-7])
            scores.append(z[f"s{i}"][:-7])
            splits.extend([i] * (len(ref) - 7))
    return np.concatenate(tokens), np.concatenate(ids), np.concatenate(scores), np.array(splits)


def distribution(s, early, late, future, other):
    # A brief transition lookahead can alter the ordering of equally likely
    # paths. Farther predictions also carry more risk of missing the top 16.
    a = s / np.linspace(early, late, s.shape[1], dtype="f")[None, :, None, None]
    if future:
        for d in range(s.shape[1] - 1, 0, -1):
            v = a[:, d]
            hi = v.max(axis=-1)
            z = hi + np.log(np.exp(v - hi[:, :, None]).sum(-1))
            a[:, d - 1] += future * (z - z.max(-1, keepdims=True))[:, None]
    p = np.exp(a - a.max(-1, keepdims=True))
    return p / (p.sum(-1, keepdims=True) + other * p.min(-1, keepdims=True))


def paths(tokens, ids, probs, bias=1.0, *, chains=False):
    n, width = len(tokens), tokens.shape[1] + 1
    assert ids.shape == (n, width - 1, 16) and probs.shape == (n, width - 1, 16, 16)
    i = np.arange(n)
    # Open children, best-first like the runtime, across every position.
    live = np.zeros((n, width, 16), dtype=bool)
    weights = np.full((n, width, 16), -1.0, dtype="f")
    depth = np.zeros((n, width), dtype=np.int32)
    true = np.ones(n, dtype=bool)
    mass = np.ones(n, dtype="f")
    pos = np.zeros(n, dtype=np.int32)
    predictor = np.zeros(n, dtype=np.int32)
    count = np.ones((n, width), dtype=np.int32)
    reach = np.ones((n, width), dtype="f")
    linear = np.ones((n, width), dtype=bool) if chains else None
    for j in range(width - 1):
        weights[:, j] = probs[i, pos, predictor] * mass[:, None]
        live[:, j] = (ids[i, pos] == tokens[i, pos, None]) & true[:, None]
        depth[:, j] = pos + 1
        at = weights.reshape(n, -1).argmax(-1)
        parent, predictor = at // 16, at % 16
        true = live[i, parent, predictor]
        pos = depth[i, parent]
        if chains:
            linear[:, j + 1] = pos == j + 1
        weight = weights[i, parent, predictor]
        mass = weight * bias
        weights[i, parent, predictor] = -1.0
        count[:, j + 1] = count[:, j] + true
        reach[:, j + 1] = reach[:, j] + weight / np.power(bias, pos - 1)
    return (count, reach, linear) if chains else (count, reach)


def utility(count, reach, split, widths, fixed=100, variable=10):
    widths = np.array(widths)
    costs = fixed + variable * widths
    choice = (reach[:, widths - 1] / costs).argmax(1)
    selected = widths[choice]
    delivered = count[np.arange(len(count)), selected - 1]
    average = []
    for ix in np.unique(split):
        rows = split == ix
        average.append(float(delivered[rows].sum() * fixed / costs[choice[rows]].sum()))
    return np.array(average), np.bincount(selected, minlength=9).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    tokens, ids, scores, split = load(args.file)
    controls = {}
    for early, late, future, other in product(
        [1.0, 1.25, 1.5, 1.75, 2.0],
        [1.25, 1.5, 1.75, 2.0, 2.5],
        [-0.15, 0, 0.15, 0.35],
        [0.0, 4.0, 16.0],
    ):
        probs = distribution(scores, early, late, future, other)
        count, reach = paths(tokens, ids, probs)
        for widths in ([8], [4, 6, 8], [2, 4, 6, 8]):
            values, chosen = utility(count, reach, split, widths)
            params = [early, late, future, other]
            row = dict(
                params=params,
                widths=widths,
                training=float(values[:4].mean()),
                validation=float(values[4:].mean()),
                tasks=values.tolist(),
                selected=chosen,
            )
            key = tuple(widths)
            controls.setdefault(key, []).append(row)
            print(json.dumps(row))
    for width, options in controls.items():
        best = max(options, key=lambda r: r["training"])
        original = next(r for r in options if r["params"] == [1.5, 1.5, 0.0, 0.0])
        print(
            width,
            "training choice",
            best["params"],
            "separate task utility",
            round(best["validation"], 5),
            "nominal",
            round(original["validation"], 5),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
