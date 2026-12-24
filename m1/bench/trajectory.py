"""Pair only observed progress markers during the initial source read.

These are cumulative, internal server timings. The HTTP time to first visible
text in verify.py includes additional overhead and is the primary result.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def meta(log):
    rows = {}
    task = None
    for item in re.finditer(
        r"task +(\d+) \| prompt processing, n_tokens = +(\d+), progress = [\d.]+, t = +([\d.]+) s", log
    ):
        if task is None:
            task = item[1]
        if item[1] == task:
            rows[int(item[2])] = float(item[3])
    return rows


def m1(log):
    read = log.split("Reading prompt (258049 tokens, 0 reused)", 1)[-1].partition(
        "Read 258049 new tokens in"
    )[0]
    return {int(m[1]): float(m[2]) for m in re.finditer(r"(\d+)/258049 tokens \(([\d.]+) s,", read)}


def common(a, b):
    previous = (0, 0)
    for n in sorted(a.keys() & b.keys()):
        if a[n] <= previous[0] or b[n] <= previous[1]:
            raise ValueError(f"Non-increasing time at {n}")
        yield n, a[n], b[n]
        previous = a[n], b[n]


def last_shared(a, b):
    paired = list(common(a, b))
    if not paired:
        raise ValueError("No common progress markers")
    tokens, left, right = paired[-1]
    return dict(
        markers=len(paired), tokens=tokens, meta_seconds=left, m1_seconds=right, read_ratio=left / right
    )


def memory_error(log, client):
    return (
        "kIOGPUCommandBufferCallbackErrorOutOfMemory" in log
        and "failed to process speculative batch" in log
        and "'code': 500" in client
        and "failed to process speculative batch" in client
    )


def failure(stem):
    """Reconstruct the input from the invocation. No reply or timing is imputed."""
    import hashlib
    import workload as w
    import meta as baseline

    log = stem.with_suffix(".log").read_text()
    client = stem.with_name(stem.name + "-client.log").read_text()
    if not memory_error(log, client):
        raise ValueError("The Metal error and the client failure must both be recorded")
    completed = list(map(json.loads, stem.with_suffix(".jsonl").read_text().splitlines()))
    assert [row["case"] for row in completed] == ["warm"]
    assert completed[0]["profile"] == "meta-auto"
    source, _ = w.fixture(258048, 13)
    ids = w.encode(w.render([w.user(source)]))
    assert f"pos = [{len(ids)}, +inf)" in log
    baseline.validate(completed[0]["settings"], length=len(ids) + 64)
    checkpoints = meta(log)
    last = max(checkpoints)
    assert last <= len(ids) and len(ids) - last <= 512
    return dict(
        status="Metal out of memory",
        error_code=500,
        command="bench/run.py meta/vanilla-long meta-auto near long-followups --seed 13",
        completed=False,
        seed=13,
        budget=64,
        reconstructed_tokens=len(ids),
        reconstructed_ids=hashlib.sha256(str(ids).encode()).hexdigest(),
        last_report_tokens=last,
        last_report_seconds=checkpoints[last],
        first_text=None,
        follow_tps=None,
        code_tps=None,
    )


def first(path):
    with path.open() as f:
        record = next(json.loads(s) for s in f if json.loads(s)["case"] == "fresh258048")
    assert record["cached"] == 0 and record["prompt"] == 258049 and record["ids"]
    return record


def compare(folder, checkpoint=False, partial=False):
    left = folder / "meta" / "vanilla-long"
    right = (folder if checkpoint else folder / "final") / "m1-256k"
    a = meta(left.with_suffix(".log").read_text())
    b = m1(right.with_suffix(".log").read_text())
    if not partial:
        rb = first(right.with_suffix(".jsonl"))
        diagnostic = left.with_name(left.name + "-failure.json")
        if diagnostic.exists():
            detail = failure(left)
            assert detail == json.loads(diagnostic.read_text())
            assert detail["reconstructed_ids"][:16] == rb["ids"]
        else:
            ra = first(left.with_suffix(".jsonl"))
            assert ra["ids"] == rb["ids"] and ra["profile"] == "meta-auto"
        assert len(a) >= 120 and len(b) >= 500
    return common(a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.record_memory_error:
        stem = args.results / "meta" / "vanilla-long"
        data = failure(stem)
        with stem.with_name(stem.name + "-failure.json").open("x") as fp:
            print(json.dumps(data, indent=2), file=fp)
        raise SystemExit(0)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["tokens", "meta_default_seconds", "m1_seconds"])
    writer.writerows(compare(args.results, args.checkpoint, args.partial))
