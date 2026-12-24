"""Screen prompt chunk sizes at known depths without repeated hour-long reads.

This is a timing experiment, never a retrieval or correctness test. A real
2K prefill supplies each target layer's K/V values. Repeat only global K/V to
the desired depth. Each trial consumes the same additional text, retaining
the full target, assistant weights, and normal fp16 buffer layout.
"""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
os.environ["HF_HUB_OFFLINE"] = "1"
import workload


def global_cache(g, mx, kv, depth, room):
    from buffer_kv import History

    cap = math.ceil((depth + room) / g.BUFFER_STEP) * g.BUFFER_STEP
    full = kv.copy()
    for layer, pair in kv.items():
        if layer % 4 != 3:
            continue
        assert cap % pair[0].shape[2] == 0
        copies = cap // pair[0].shape[2]
        arrays = [mx.tile(x, (1, 1, copies, 1)) for x in pair]
        mx.eval(arrays)
        full[layer] = History(dict(arrays=arrays, high=depth), depth)
    return full


def measure(g, mx, weights, originals, text, depth, args):
    kv, features = originals
    cache = global_cache(g, mx, kv, depth, args.tokens)
    ids = (text * math.ceil((depth + args.tokens) / len(text)))[: depth + args.tokens]
    checkpoint = (ids[:depth], cache, [features], {})
    rng = random.Random(depth + args.seed)
    sizes = list(map(int, args.chunks.split(",")))
    rates = {size: [] for size in sizes}
    assert all(size % 128 == 0 and 128 <= size <= 2048 and args.tokens % size == 0 for size in sizes)
    for run in range(args.reps):
        rng.shuffle(sizes)
        for size in sizes:
            g.PREFILL = size
            for i in range(3, 52, 4):
                cache[i].storage["high"] = depth
            prefix = {"entries": deque([[None, checkpoint, None]], maxlen=2)}
            mx.synchronize()
            mx.reset_peak_memory()
            start = time.perf_counter()
            gen = g.generate(*weights, ids, 0, prefix, thinking=False, limit=1)
            for block in gen:
                if block:
                    break
            gen.close()
            mx.synchronize()
            sec = time.perf_counter() - start
            assert prefix["reused"] == depth
            assert prefix["entries"][0][1][0] == ids
            print(
                json.dumps(
                    dict(
                        depth=depth,
                        synthetic_prefix=True,
                        extra=args.tokens,
                        chunk=size,
                        run=run,
                        seconds=sec,
                        tps=args.tokens / sec,
                        peak=mx.get_peak_memory(),
                        active=mx.get_active_memory(),
                    )
                ),
                flush=True,
            )
            rates[size].append(args.tokens / sec)
            del gen, prefix
    print(
        f"{depth:,} simulated previous tokens",
        {n: round(statistics.median(t), 2) for n, t in rates.items()},
        file=sys.stderr,
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depths", default="16384,130560,258048")
    ap.add_argument("--chunks", default="128,256,512,1024")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=93)
    args = ap.parse_args()
    env = json.loads((ROOT / "profiles.json").read_text())["default"]
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ.update(GLIMMER_CONTEXT="262144", BAR_ARCHIVE_AT="0", BAR_SEEK="0", BAR_TRACE="0")
    import glimmer as g
    import mlx.core as mx

    mx.set_cache_limit(int(os.environ["BAR_CACHE_MB"]) << 20)
    text = workload.encode(workload.fixture(4096, args.seed)[0])
    weights = g.load(), g.load(True)
    previous = mx.set_wired_limit(mx.get_array_buffer_size(*weights))
    try:
        kv = {}
        for pos in range(0, 2048, 512):
            _, features = g.target(weights[0], mx.array(text[pos : pos + 512]), kv, pos)
            g.trim(kv, 0)
            features = features.astype(mx.float16)
            mx.eval(kv, features)
        features = mx.concatenate([features] * 4)[-2047:]
        mx.eval(features)
        for depth in map(int, args.depths.split(",")):
            assert 2048 <= depth <= g.CONTEXT - args.tokens
            measure(g, mx, weights, (kv, features), text, depth, args)
    finally:
        mx.set_wired_limit(previous)


if __name__ == "__main__":
    main()
