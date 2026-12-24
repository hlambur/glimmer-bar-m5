"""Freeze all public problems before loading either model. No code execution."""

import gzip
import hashlib
import json
import random
from collections import Counter

from paths import BASE

import workload as w  # isort: skip


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def make_task(task, prompt, budget=2048):
    messages = [w.user(prompt)]
    tokens = w.encode(w.render(messages))
    return dict(
        task=task,
        messages=messages,
        tokens=len(tokens),
        input_hash=sha(str(tokens).encode()),
        budget=budget,
    )


PUBLIC = {
    "HumanEvalPlus": (
        164,
        "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    ),
    "MbppPlus": (
        378,
        "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    ),
}


def main():
    data = PUBLIC
    batches = [[] for i in range(20)]
    rng = random.Random(52380280)
    for name, (count, digest) in data.items():
        file = BASE / "data" / (name + ".jsonl.gz")
        assert sha(file.read_bytes()) == digest
        tasks = []
        for q in map(json.loads, gzip.open(file, "rt")):
            entry = q["entry_point"]
            prompt = (
                f"Write a complete Python 3 implementation of the function `{entry}` for the task below. "
                "Use the given function name and argument order. Include all needed imports and helper functions. "
                "Use only the Python standard library. Return the complete source in a single Python code block, "
                "without tests, print statements, or explanation.\n\n"
                + q["prompt"].strip()
            )
            tasks.append(make_task(q["task_id"], prompt))
        assert len(tasks) == count
        rng.shuffle(tasks)
        for ix, t in enumerate(tasks):
            batch = (ix + (0 if count == 164 else 4)) % 20
            batches[batch].append(t)
    for i, ls in enumerate(batches):
        rng.shuffle(ls)
        for j, t in enumerate(ls):
            t.update(batch=i, index=j)
    all_records = sum(batches, [])
    assert len(set(x["task"] for x in all_records)) == 542
    print(
        "Unique inputs",
        len(set(x["input_hash"] for x in all_records)),
        "min/max prompt tokens",
        min(x["tokens"] for x in all_records),
        max(x["tokens"] for x in all_records),
    )
    print(Counter(t["batch"] for t in all_records))
    freeze("primary", all_records)


def freeze(suite, rows):
    path = BASE / "plan" / (suite + ".jsonl")
    payload = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in rows).encode()
    if path.exists():
        if payload != path.read_bytes():
            raise ValueError(f"Changed plan for {suite}. Use a new --name.")
    else:
        path.write_bytes(payload)
    print(suite, len(rows), "planned", sha(payload))
