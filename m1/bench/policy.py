"""Evaluate decoder policies at several depths on a single growing real KV cache.

This harness uses synthetic code and one GPU. It never runs generated code.
It times continuations in process, separately from the public HTTP benchmark.
"""

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
os.environ["HF_HUB_OFFLINE"] = "1"
import workload

PROMPTS = [
    workload.FOLLOW,
    "Implement a Python script using argparse and pathlib to check each module for missing manifests and report duplicate values. Include type hints and a short example. Return only Python code.",
    "Write a TypeScript validator for a routing job with a region ID, a priority from 0 to 100 and a boolean ready flag. Include detailed errors, a typed return object and some tests. Code only.",
    "Create a Rust function for calculating the weighted route with a deterministic tie-break, index bounds checks and tests for an empty input. Source code only.",
]


def select(g, policy, depth):
    g.AUTO_MS = 0
    g.CHAIN_AT = -1
    g.TREE_TEMPERATURE = g.TREE_LATE = 1.5
    g.TREE_BIAS = 1.0
    g.DRAFT_WIDTH = 8
    g.LONG_AT = 0
    g.LONG_WIDTH = 8
    g.TREE_COST = {}
    g.BRANCH_AT = 8192
    if policy == "masked":
        g.BRANCH_AT = -1
    elif policy.startswith("chain"):
        g.CHAIN_AT = 0
        g.CHAIN_WIDTH = int(policy[5:])
    elif policy.startswith("tree"):
        shape = policy[4:].split("d")
        g.LONG_WIDTH = int(shape[0])
        g.DRAFT_WIDTH = int(shape[-1]) if len(shape) > 1 else min(max(8, g.LONG_WIDTH), 16)
    elif policy.startswith("temp"):
        g.TREE_TEMPERATURE = g.TREE_LATE = float(policy[4:])
    elif policy.startswith("auto"):
        g.LONG_WIDTH = 0
        g.WIDTH = 8
        g.TREE_COST = {w: float(policy[4:]) + 0.000039 * depth * w for w in (4, 6, 8)}
    else:
        raise ValueError(policy)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depths", default="32768,131072,258048")
    ap.add_argument("--policies", default="tree8,tree6,tree4,tree16,chain8,tree8d16,auto100")
    ap.add_argument("--seed", type=int, default=57)
    ap.add_argument("--budget", type=int, default=96)
    ap.add_argument("--prompts", type=int, default=3, choices=range(1, len(PROMPTS) + 1))
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    env = json.loads((ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ.update(GLIMMER_CONTEXT="262144", BAR_ARCHIVE_AT="0", BAR_SEEK="0", BAR_TRACE="0")
    os.environ.update(dict(pair.split("=", 1) for pair in args.set))
    import glimmer as g
    import mlx.core as mx

    mx.set_cache_limit(int(os.environ["BAR_CACHE_MB"]) << 20)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    depths = list(map(int, args.depths.split(",")))
    snapshot, answers = workload.fixture(max(depths), args.seed)
    source = snapshot.partition("\nEnd of snapshot.")[0]
    full = workload.encode("<|begin_of_text|><|start|>user<|message|>" + source + " #" + " x" * 256)
    assert len(full) >= max(depths)
    suffixes = [
        workload.encode("\n\nEnd of snapshot. " + task + "<|eot|><|start|>assistant to=user<|message|>")
        for task in PROMPTS[: args.prompts]
    ]
    w, d = g.load(), g.load(True)
    wired = mx.set_wired_limit(mx.get_array_buffer_size(w, d))
    try:
        prefix = {}
        for depth in depths:
            ids = full[:depth]
            select(g, "tree8", depth)
            start = time.perf_counter()
            gen = g.generate(w, d, ids, 0, prefix, thinking=False, limit=1)
            for block in gen:
                if block:
                    break
            gen.close()
            snap = prefix["entries"][0][1]
            assert snap[0] == ids
            print(
                json.dumps(
                    dict(
                        depth=depth,
                        phase="prefill",
                        cached=prefix["reused"],
                        seconds=time.perf_counter() - start,
                        active=mx.get_active_memory(),
                        peak=mx.get_peak_memory(),
                    )
                ),
                flush=True,
            )
            rng = random.Random(depth + args.seed)
            for which, suffix in enumerate(suffixes):
                test_ids = ids + suffix
                policies = args.policies.split(",")
                rng.shuffle(policies)
                for policy in policies:
                    select(g, policy, depth)
                    # Every new trial takes ownership of only the prefix. Drop
                    # all snapshots for earlier replies before reusing storage.
                    state = {"entries": deque([[None, snap, None]], maxlen=2)}
                    g.own_prefix(state, snap[1], depth)
                    state["entries"].append([None, snap, None])
                    new = []
                    accepted = []
                    tic = time.perf_counter()
                    gen = g.generate(w, d, test_ids, 0, state, thinking=False, limit=args.budget)
                    for block in gen:
                        if not block:
                            continue
                        if not new:
                            first = time.perf_counter()
                            assert state["reused"] == depth, (state["reused"], depth)
                        else:
                            accepted.append(len(block))
                        for token in block:
                            if token in (200001, 200008):
                                break
                            new.append(token)
                            if len(new) == args.budget:
                                break
                        if token in (200001, 200008) or len(new) >= args.budget:
                            break
                    gen.close()
                    mx.synchronize()
                    end = time.perf_counter()
                    print(
                        json.dumps(
                            dict(
                                phase="decode",
                                depth=depth,
                                policy=policy,
                                task=which,
                                tokens=len(new),
                                ttft=first - tic,
                                elapsed=end - tic,
                                tps=(len(new) - 1) / (end - first),
                                rounds=len(accepted),
                                accepted=accepted,
                                sha256=hashlib.sha256(str(new).encode()).hexdigest(),
                                content=workload.tok().decode(new),
                                peak=mx.get_peak_memory(),
                            )
                        ),
                        flush=True,
                    )
                    del state, gen
            # The old partial replies are dead. Growing the original prompt can
            # append into the same global tensors.
            g.own_prefix(prefix, snap[1], depth)
            prefix["entries"].appendleft([None, snap, None])
    finally:
        mx.set_wired_limit(wired)


if __name__ == "__main__":
    main()
