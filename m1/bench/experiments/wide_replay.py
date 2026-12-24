"""Compare 8- and 16-row proposals on the same synthetic coding continuations.

Choose the width before consulting the target's recorded answer. A 16-row
proposal may still be verified with eight rows, but it cannot avoid the extra
draft projection cost. Keep this separate from measured user API results.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

import tree_fit


def decide(reach, chain, table, extra, *, fixed=False):
    # A linear chain and a branching tree have different mask costs.
    n = reach.shape[0]
    options = [8] if reach.shape[1] == 8 else ([16] if fixed else [8, 16])
    work = np.empty((n, len(options)))
    for i, w in enumerate(options):
        work[:, i] = np.where(chain[:, w - 1], table[w, False], table[w, True])
        if w == 8:
            work[:, i] += extra
    choice = (reach[:, np.array(options) - 1] / work).argmax(1)
    return np.array(options)[choice], work[np.arange(n), choice]


def walk(narrow, wide, threshold, starts=8):
    visited = used = 0
    seconds = 0.0
    assert len(narrow[0]) == len(wide[0])
    for initial in range(min(starts, len(narrow[0]))):
        j = initial
        prior = 0
        while j < len(narrow[0]):
            if prior >= threshold:
                steps, cost = wide
                used += 1
            else:
                steps, cost = narrow
            prior = int(steps[j])
            assert 1 <= prior <= 16
            seconds += cost[j]
            j += prior
        visited += j - initial
    return float(seconds / visited), used


def costs(path):
    data = defaultdict(list)
    for row in map(json.loads, path.read_text().splitlines()):
        w = row["width"]
        if w in (8, 16):
            assert w == row["draft_width"]
            data[row["depth"]].append(row)
    for depth, rows in data.items():
        table = {(r["width"], r["branch"]): median(r["total"]) for r in rows}
        assert len(table) == 4
        overhead = {
            n: median(v for r in rows if r["width"] == n for v in r["propose"]) for n in [8, 16]
        }
        yield depth, table, max(0, overhead[16] - overhead[8])


def inspect_trace(path):
    with np.load(path) as archive:
        for task in tree_fit.tasks(archive):
            ids = archive[f"t{task}"]
            # Truncate positioning only, retain the 15-token target tail.
            windows = np.lib.stride_tricks.sliding_window_view(ids, 16)[:, 1:]
            n = len(windows)
            result = {}
            for width, label in [(8, ""), (16, "wide_")]:
                top = archive[f"{label}c{task}"][:n]
                scores = archive[f"{label}s{task}"][:n]
                p = tree_fit.distribution(scores, 1.5, 1.5, 0.0, 0.0)
                result[width] = tree_fit.paths(windows[:, : width - 1], top, p, chains=True)
            yield result


def paired(traces, table, extra, threshold, *, fixed=False):
    work = []
    usage = []
    for trace in traces:

        def policy(w):
            count, reach, chain = trace[w]
            selection, cost = decide(reach, chain, table, extra if w == 16 else 0, fixed=fixed)
            return count[np.arange(len(selection)), selection - 1], cost

        narrow, wide = policy(8), policy(16)
        before, _ = walk(narrow, narrow, 17)
        after, used = walk(narrow, wide, threshold)
        work.append(after / before)
        usage.append(used)
    return dict(
        fit=float(np.mean(work[:4])),
        check=float(np.mean(work[4:])),
        by_task=work,
        wide_choices=usage,
        trigger=threshold,
        fixed=fixed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("costs", type=Path)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--depth", type=int, default=4096)
    p.add_argument("--budget", type=int, default=160)
    a = p.parse_args()
    if a.collect:
        import proposals

        if a.trace.exists() or a.trace.suffix != ".npz":
            p.error("Use a new .npz")
        proposals.collect(a.trace, a.depth, a.budget, both=True)
    traces = list(inspect_trace(a.trace))
    assert len(traces) >= 8
    for d, table, extra in costs(a.costs):
        outcomes = []
        for cut in (0, 3, 4, 5, 6, 7, 8, 17):
            for fixed in [False, True]:
                row = paired(traces, table, extra, cut, fixed=fixed)
                outcomes.append(row)
                print(json.dumps(dict(depth=d, draft_extra_ms=extra, **row)))
        choice = min(outcomes, key=lambda r: r["fit"])
        print(
            d,
            "fit choice",
            choice["trigger"],
            choice["fixed"],
            choice["fit"],
            choice["check"],
            file=sys.stderr,
            flush=True,
        )
