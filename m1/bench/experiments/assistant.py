"""Calibrate the proposal side separately. No generated answer is scored here.

Measure the actual DFlash proposal, including the candidate selector, transfer
and branch selection. Verify proposed IDs and tree structure over multiple
input histories and a held-out prefix. The target always rechecks guesses.
"""

import argparse
from contextlib import contextmanager
import json
import os
import random
from statistics import median
import sys
import time

import tails


def shortlist(logits):
    import mlx.core as mx

    groups = logits.reshape(len(logits), -1, 64)
    keep = mx.sort(mx.argpartition(-groups.max(axis=-1), kth=15, axis=-1)[:, :16])
    candidates = (keep[:, :, None] * 64 + mx.arange(64)).flatten(1)
    row = mx.arange(len(logits))[:, None]
    values = logits[row, candidates]
    best = mx.argsort(-values)[:, :16]
    return candidates[row, best], values[row, best]


def options(g, mx):
    orig = g.conv_input, g.convolve, g.top16
    compiled = tuple(map(mx.compile, orig))
    faster = mx.compile(shortlist)
    import metal

    @contextmanager
    def variant(key):
        g.conv_input, g.convolve = compiled[:2] if "c" in key else orig[:2]
        g.top16 = faster if "a" in key else (compiled[2] if "s" in key else orig[2])
        metal.DRAFT_SPLIT = int("d" in key)
        try:
            yield
        finally:
            g.conv_input, g.convolve, g.top16 = orig
            metal.DRAFT_SPLIT = 0

    return variant


def trial(g, mx, weights, steps, blocks, opt):
    cfgs = opt.modes.split(",")
    variant = options(g, mx)
    rng = random.Random(4250)
    by = {}
    answers = {}
    for i, (anchor, state, hidden, n, pos) in enumerate(steps):
        by[n] = {key: [] for key in cfgs}
        for r in range(-1, opt.reps):
            order = cfgs[:]
            rng.shuffle(order)
            for key in order:
                with variant(key):
                    draft = state.copy()
                    t = time.perf_counter_ns()
                    ids, paths = g.propose(*weights, anchor, hidden, draft, pos)
                    mx.eval(draft)
                    elapsed = (time.perf_counter_ns() - t) / 1e6
                    if r < 0:
                        answers[i, key] = (ids, paths)
                    else:
                        assert answers[i, key] == (ids, paths)
                        by[n][key].append(round(elapsed, 4))
        order = sorted(cfgs, key=lambda k: median(by[n][k]))
        for key in order:
            equal = answers[i, key] == answers[i, "o"]
            print(
                json.dumps(
                    dict(
                        rows=n,
                        mode=key,
                        equal=equal,
                        ms=median(by[n][key]),
                        samples=by[n][key],
                    )
                ),
                flush=True,
            )
        print(
            n,
            round(median(by[n]["o"]), 3),
            [(k, round(median(by[n][k]), 3)) for k in order[:3]],
            file=sys.stderr,
            flush=True,
        )
    checks = {k: 0 for k in cfgs}
    for anchor, hidden in blocks:
        outputs = {}
        for key in cfgs:
            with variant(key):
                outputs[key] = g.propose(*weights, anchor, hidden, {}, len(hidden))
        for k, v in outputs.items():
            checks[k] += int(v == outputs["o"])
    print(json.dumps(dict(held_out=len(blocks), same_tree=checks)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=16)
    p.add_argument("--modes", default="o,d,c,s,a,cs,ca,dc,dcs,dca")
    a = p.parse_args()
    env = json.loads((tails.ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ.update(
        GLIMMER_CONTEXT="262144",
        BAR_TRACE="0",
        BAR_ARCHIVE_AT="0",
        BAR_DRAFT_COMPILE="0",
        BAR_DRAFT_SPLIT="0",
    )
    import glimmer as g
    import mlx.core as mx

    mx.set_cache_limit(int(os.environ["BAR_CACHE_MB"]) << 20)
    text = tails.workload.encode(tails.workload.fixture(4096, 91)[0])
    weights = g.load(), g.load(True)
    old = mx.set_wired_limit(mx.get_array_buffer_size(*weights))
    try:
        _, hidden = tails.original(g, mx, weights, text)
        steps = []
        for n in (1, 2, 4, 6, 8, 24, 47, 192):
            draft = {}
            g.propose(*weights, text[2047 - n], hidden[:-n], draft, 2047 - n)
            features = hidden[-n:]
            mx.eval(features, draft)
            steps.append((text[2047], draft, features, n, 2047))
        blocks = [(text[600 + i * 97], hidden[517 + i * 97 : 600 + i * 97]) for i in range(14)]
        trial(g, mx, weights, steps, blocks, a)
    finally:
        mx.set_wired_limit(old)


if __name__ == "__main__":
    main()
