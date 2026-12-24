"""Measure the DFlash tree on actual code continuations at every possible step.

Separate target generation, assistant lattice scoring and CPU tree decisions.
This screens proposals, not wall-clock speed or response quality.
"""

import json, sys, argparse, os, itertools
from pathlib import Path
from collections import deque
from heapq import heappush, heappop
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "bench")]
os.environ["HF_HUB_OFFLINE"] = "1"
import workload as w

TASKS = [
    "Write a Python function that scans these routing files and checks that each manifest is a valid uppercase 8-character string. Include tests. Code only.",
    "Implement a TypeScript method to group these source files by region. Include well-typed inputs, output, and a stable sort, with no dependencies. Output source code only.",
    "Write a Rust iterator over job instances that emits their weighted shard ID and module path. Include validation and basic examples. Return only code.",
    "Create a Python standard library regular expression scanner for manifests in a folder with a nondestructive preview mode and an optional file list. Python only.",
    "Implement job routing from the examples in Java with a record for job, resource and route. Include two concrete weighted route examples. No prose.",
    "Create a C++17 function for checking that a job is ready and computing its shard with integer bounds checks. Include an example, a test, and necessary headers. Code only.",
    "Provide a Python class that keeps cumulative request counts for each route. Support arbitrary route names, hourly quota windows, hit rates, and deterministic JSON. Return code only.",
    "Write a JavaScript test suite for checking manifest rows of modules read from strings. Use strict assertions, import only built-in libraries, and return JavaScript code only.",
]


def collect(dest, depth=8192, budget=160, *, both=False):
    profile = json.loads((ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in profile.items()})
    os.environ.update(BAR_ARCHIVE_AT="0", BAR_SEEK="0", GLIMMER_CONTEXT="262144")
    import mlx.core as mx
    import glimmer as g

    mx.set_cache_limit(768 << 20)
    main, draft = g.load(), g.load(True)
    old = mx.set_wired_limit(mx.get_array_buffer_size(main, draft))
    try:
        prompt = w.fixture(depth, 87)[0].partition("End of snapshot.")[0]
        inp = w.encode("<|begin_of_text|><|start|>user<|message|>" + prompt)
        depth = len(inp)
        initial = {}
        it = g.generate(main, draft, inp, 0, initial, thinking=False, limit=1)
        for block in it:
            if block:
                break
        it.close()
        base = initial["entries"][0][1]
        output = {}
        for idx, question in enumerate(TASKS):
            suffix = w.encode(
                "\nEnd of snapshot. " + question + "<|eot|><|start|>assistant to=user<|message|>"
            )
            state = {"entries": deque(maxlen=2)}
            g.own_prefix(state, base[1], depth)
            state["entries"].append([None, base, None])
            it = g.generate(main, draft, inp + suffix, 0, state, thinking=False, limit=budget)
            tokens = []
            for block in it:
                if not block:
                    continue
                tokens.extend(block)
                if len(tokens) >= budget or tokens[-1] in (200001, 200008):
                    break
            it.close()
            assert state["reused"] == depth
            del it, state
            g.own_prefix(initial, base[1], depth)
            cache = base[1].copy()
            # One replay gives a hidden feature for every accepted input token.
            _, hidden = g.target(main, mx.array(suffix + tokens[:-1]), cache, depth)
            hidden = hidden.astype(mx.float16)
            first = mx.concatenate([*base[2], hidden[: len(suffix)]])[1 - g.WINDOW :]
            hidden = mx.contiguous(hidden[len(suffix) :])
            mx.eval(hidden, first)
            del cache
            # Same target rows and anchor tokens for every proposal width.
            output[f"t{idx}"] = np.array(tokens)
            for width in [8, 16] if both else [8]:
                original = g.DRAFT_WIDTH
                g.DRAFT_WIDTH = width
                try:
                    prefix = "" if width == 8 else "wide_"
                    rolling = {}
                    ids = []
                    scores = []
                    for j, anchor in enumerate(tokens):
                        feat = first if j == 0 else hidden[j - 1 : j]
                        a, b = g.propose(
                            main,
                            draft,
                            anchor,
                            feat,
                            rolling,
                            depth + len(suffix) + j,
                            return_lattice=True,
                        )
                        mx.eval(a, b, rolling)
                        ids.append(np.asarray(a))
                        scores.append(np.asarray(b))
                    output[f"{prefix}c{idx}"] = np.stack(ids)
                    output[f"{prefix}s{idx}"] = np.stack(scores)
                finally:
                    g.DRAFT_WIDTH = original
            print("Captured", idx, len(tokens), "target tokens", file=sys.stderr, flush=True)
        np.savez_compressed(dest, **output)
    finally:
        mx.set_wired_limit(old)


def expected(tokens, top, scores, temp, late, bias):
    denom = temp + (late - temp) * np.arange(scores.shape[1], dtype="f") / 7
    probs = scores / denom[None, :, None, None]
    np.subtract(probs, probs.max(axis=-1, keepdims=True), out=probs)
    np.exp(probs, out=probs)
    probs /= probs.sum(axis=-1, keepdims=True)
    # Best-first expansion with the same 16 successors as the runtime. For a
    # fixed target sequence we can check the accepted branch without inference.
    a = np.zeros((len(tokens), 8), dtype=np.uint8)
    mass = np.zeros((len(tokens), 8), dtype=np.float32)
    for j, (options, p) in enumerate(zip(top, probs.tolist())):
        queue = [(-1.0, [], 0, True)]
        correct = 0
        total = 0.0
        for node in range(8):
            wt, parent, k, live = heappop(queue)
            correct += int(live)
            a[j, node] = correct
            d = len(parent)
            total -= wt / (bias**d)
            mass[j, node] = total
            if node < 7 and d < 7:
                lineage = parent + [node]
                truth = tokens[j + 1 + d] if live and j + 1 + d < len(tokens) else -1
                for slot, prob in enumerate(p[d][k]):
                    heappush(queue, (wt * prob * bias, lineage, slot, options[d][slot] == truth))
    return a, mass


def screen(path):
    with np.load(path) as data:
        states = [
            (data[f"t{i}"].tolist(), data[f"c{i}"].tolist(), data[f"s{i}"])
            for i in range(len(data.files) // 3)
        ]
    candidates = list(
        itertools.product(
            [1.25, 1.5, 1.75, 1.8, 2.0, 2.25, 2.5], [1.25, 1.5, 1.8, 2.25, 2.75], [0.85, 1.0, 1.15]
        )
    )
    for params in candidates:
        results = [expected(*state, *params) for state in states]
        blocks = [a for a, mass in results]
        stats = []
        for m in [4, 6, 8]:
            samples = []
            percase = []
            for b in blocks:
                j = 0
                rounds = 0
                while j < len(b) - 1:
                    j += int(b[j, m - 1])
                    rounds += 1
                samples.append(float(np.mean(b[:-8, m - 1])))
                percase.append((len(b) - 1) / rounds)
            stats.append(dict(rows=m, mean=np.mean(samples), seq=np.mean(percase), tasks=samples))
        long = []
        # Fit 120 ms fixed + 0.000039 ms per row per key from depth.jsonl.
        widths = np.array([4, 6, 8])
        costs = 120.0 + 0.000039 * 258048 * widths
        for cost in [6, 8, 70, 100, 120, 150]:
            ratio = []
            usage = []
            projected = []
            for a, mass in results:
                if cost < 10:
                    choices = np.full(len(a), cost // 2 - 2)
                else:
                    assumed = cost + 0.000039 * 258048 * widths
                    choices = (mass[:, widths - 1] / assumed).argmax(axis=1)
                accepted = a[np.arange(len(a)), widths[choices] - 1]
                durations = costs[choices]
                ratio.append(float(accepted[:-8].sum() / durations[:-8].sum() * 1000))
                usage.append(np.bincount(choices, minlength=3).tolist())
                j = 0
                dt = 0
                while j < len(a) - 1:
                    dt += durations[j]
                    j += int(accepted[j])
                projected.append((len(a) - 1) * 1000 / dt)
            long.append(
                dict(
                    control=cost,
                    mean=np.mean(ratio),
                    stride=np.mean(projected),
                    counts=np.sum(usage, axis=0).tolist(),
                    tasks=ratio,
                )
            )
        print(json.dumps(dict(params=params, stats=stats, simulation=long)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    ap.add_argument("--only-score", action="store_true")
    args = ap.parse_args()
    if not args.only_score:
        if args.dest.exists() or args.dest.suffix != ".npz":
            ap.error("supply the path of a new .npz file")
        collect(args.dest)
    screen(args.dest)
