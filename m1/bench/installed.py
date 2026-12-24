"""Check the installed 256K service with a repeat read and new identifier prompts.

Uses only a synthetic repository. The predeclared independent sample excludes
every key from the first long trial. Never executes generated code.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from urllib.request import urlopen

os.environ["HF_HUB_OFFLINE"] = "1"
from run import ROOT, fingerprint
import workload as w
import followups
import coding_tasks

APP = Path.home() / "Library" / "Application Support" / "Glimmer M1 Max"
SEED = 13


def questions(source, first, sample=12):
    """Item zero repeats the earlier miss and stays out of the independent sample."""
    records = dict(re.findall(r"MANIFEST_(\d{5}) = '([A-F0-9]{8})'", source))
    earlier = set(first.split())
    for name, messages, _, answers in followups.cases(SEED, first):
        earlier.update(answers)
        if name == "long_lookup_3":
            repeat = messages[-1]["content"]
            names = re.findall(r"\b\d{5}\b", repeat)
    available = [n for n, v in records.items() if v not in earlier]
    rng = random.Random(14271)
    picks = rng.sample(available, 3 * sample)
    assert len(set(records[n] for n in picks)) == len(picks)
    groups = [names] + [picks[i : i + 3] for i in range(0, len(picks), 3)]
    for index, ids in enumerate(groups):
        generic = (
            "Now return the exact manifest strings for modules " + ", ".join(ids) + " in that order. "
            "Output only the three values separated by spaces, no labels or quotes."
        )
        if index == 0:
            assert generic == repeat
        literal = (
            "Read the exact values assigned to "
            + ", ".join("MANIFEST_" + n for n in ids)
            + " in that order. Output only the three values separated by spaces, no labels or quotes."
        )
        pair = [("module", generic), ("symbol", literal)]
        if index and rng.randrange(2):
            pair.reverse()
        for mode, task in pair:
            yield index, mode, task, ids, [records[n] for n in ids]
    yield (
        0,
        "single",
        "Return only the exact value assigned to MANIFEST_13978. No quotes or labels.",
        ["13978"],
        [records["13978"]],
    )


def service():
    digest = fingerprint(APP / "runtime")
    assert digest == fingerprint(ROOT / "runtime")
    for f in ("profiles.json", "launch.py", "uv.lock", "run-m1"):
        assert (APP / f).read_bytes() == (ROOT / f).read_bytes()
    with urlopen("http://127.0.0.1:8000/health", timeout=12) as response:
        state = json.load(response)
    assert state["model"] == "glimmer-1.5" and state["context_length"] == 262144 and not state["busy"]
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Send the same first turn again to reuse an active cache."
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Include the paired coding prompts, edits and capacity checks.",
    )
    args = p.parse_args()
    if args.full:
        scripts = Path(__file__).resolve().parent
        edits = args.out.with_name("source-edits.jsonl")
        host = args.out.with_name("source-edits-host.jsonl")
        correction = args.out.with_name("installed-correction.jsonl")
        if any(path.exists() for path in (edits, host, correction)):
            p.error("Select a new results directory for --full")
    digest = service()
    settings = json.loads((ROOT / "profiles.json").read_text())["default"]
    source, keys = w.fixture(258048, SEED)
    original = " ".join(keys)
    probes = list(questions(source, original))
    with args.out.open("x") as stream:

        def emit(row):
            row.update(
                seed=SEED,
                profile="installed",
                source=digest,
                settings=settings,
                sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
            )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
            print(
                row["case"],
                row["prompt"],
                row["cached"],
                row["tokens"],
                round(row["elapsed"], 3),
                row.get("correct", ""),
                row.get("hits", ""),
                flush=True,
            )

        if not args.resume:
            w.run(8000, "bar", "warm", 0, emit)
        results = []

        def observe(row):
            results.append(row)
            emit(row)

        w.run(8000, "bar", "fresh258048", SEED, observe)
        base = [w.user(source), w.reply(original)]
        assert results[1]["cached"] >= 258048
        if args.full:
            # Match Meta's request order through the entire comparison.
            followups.run(8000, SEED, results[0]["content"], emit)
        for index, mode, text, ids, answers in probes:
            row = w.measure(8000, "bar", base + [w.user(text)], 64, timeout=180)
            exact = row["content"].strip() == " ".join(answers)
            row.update(
                case=f"lookup_{index:02}_{mode}",
                mode=mode,
                group=index,
                modules=ids,
                answers=answers,
                hits=sum(k in row["content"] for k in answers),
                correct=exact,
            )
            emit(row)
            assert row["cached"] >= 258048
        for name, messages, budget, kind, expected in coding_tasks._cases(w.user, w.reply):
            row = w.measure(8000, "bar", base + messages, budget, timeout=240)
            result = (
                not row["tools"]
                and row["finish"] not in ("length", "limit")
                and coding_tasks._check(row["content"], kind, expected)
            )
            row.update(case="installed_" + name, expected=expected, check=kind, correct=result)
            emit(row)
            assert row["cached"] >= 258048
        if args.full:
            import capacity
            import branch_checks

            # Keep the long prefix alive for these diagnostics, then edit the
            # source itself and test the final token of the context budget.
            subprocess.run(
                [
                    sys.executable,
                    scripts / "measure_host.py",
                    host,
                    scripts / "source_edits.py",
                    args.out,
                    edits,
                ],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-u", scripts / "effort.py", args.out, correction], check=True
            )
            branch_checks.boundary(8000, "bar", SEED, emit)
            w.run(8000, "bar", "lateedit258048", SEED, emit)
            capacity.run(8000, SEED, emit)
    assert service() == digest


if __name__ == "__main__":
    main()
