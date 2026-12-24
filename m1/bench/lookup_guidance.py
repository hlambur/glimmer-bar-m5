"""Check source recall on the edited full project after its restore.

All three question styles use the same 36 held-out values. No answer is
included in the question. The default Mac control rejected this input size,
so this diagnostic checks answers only, without timing or speed ratios.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import signal

import capacity
import installed
from run import ROOT, fingerprint
import workload as w


def cases():
    source, first = w.fixture(258048, installed.SEED)
    base = capacity.fixture(installed.SEED, True, 262016)[:2]
    tasks = []
    for i, mode, task, names, answers in installed.questions(source, " ".join(first)):
        if not i or mode != "symbol":
            continue
        tasks.append(("symbol", tuple(names), base + [w.user(task)], answers))
        for name, answer in zip(names, answers, strict=True):
            prefix = w.record(int(name)).split("MANIFEST_", 1)[0].strip()
            line = f"MANIFEST_{name} = '{answer}'"
            assert prefix + "\n" + line in base[0]["content"]
            request = f"Return only the exact value assigned to MANIFEST_{name}. No quotes or labels."
            location = (
                "Find these lines in the original snapshot.\n\n" + prefix + "\n\n"
                "Read the line immediately following them. " + request
            )
            for style, question in [("single", request), ("location", location)]:
                assert answer not in question
                tasks.append((style, (name,), base + [w.user(question)], [answer]))
    # Branch independently from the same pair of messages each time. Do not
    # feed one attempt or its expected output into a later question.
    random.Random(4482).shuffle(tasks)
    yield from tasks


def score(content, expected, finish):
    values = content.split()
    if len(values) != len(expected) or finish not in ("stop", "eos"):
        return 0, False
    return sum(a == b for a, b in zip(values, expected)), content.strip() == " ".join(expected)


def run(path):
    digest = installed.service()
    signal.signal(signal.SIGALRM, installed_timeout)
    with path.open("x") as out:
        for i, (style, names, msgs, answers) in enumerate(cases(), 1):
            signal.alarm(120 if i == 1 else 30)
            try:
                row = w.measure(8000, "bar", msgs, 64, timeout=120)
            finally:
                signal.alarm(0)
            assert row["cached"] >= 250000 and not row["tools"]
            keep = {k: row[k] for k in ("prompt", "cached", "ids", "content", "finish")}
            keep.update(style=style, names=names, source=digest)
            print(json.dumps(keep), file=out, flush=True)
            if i % 12 == 0:
                print(i, "checks completed", flush=True)
    assert installed.service() == digest


def installed_timeout(*_):
    raise TimeoutError("Expected the edited project to be available in the live cache")


def verify(path):
    digest = fingerprint(ROOT / "runtime")
    counts = {key: Counter() for key in ("symbol", "single", "location")}
    with path.open() as stream:
        for row, (key, names, msgs, expected) in zip(map(json.loads, stream), cases(), strict=True):
            assert key == row["style"] and tuple(row["names"]) == names and row["source"] == digest
            ids = w.encode(w.render(msgs))
            assert row["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16]
            assert row["prompt"] == len(ids) and 250000 <= row["cached"] < len(ids)
            right, exact = score(row["content"], expected, row["finish"])
            counts[key].update(values=len(expected), correct=right, requests=1, exact=int(exact))
    assert all(c["values"] == 36 for c in counts.values())
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a Python process with assertions enabled")
    if args.check:
        print(json.dumps(verify(args.path), indent=2))
    else:
        run(args.path)
