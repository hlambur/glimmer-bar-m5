"""Separate CI diagnostics using the same prompt and strict JSON scorer."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import coding_tasks as task
import workload as w


def run(port, seed, emit):
    row = w.measure(port, "bar", [w.user(task.TRIAGE)], 288)
    row.update(case="triage_off", seed=seed, correct=task._check(row["content"], "json", task.FAILURES))
    emit(row)
    for effort in ("low", "medium"):
        extra = {"reasoning_effort": effort, "chat_template_kwargs": {"reasoning_effort": effort}}
        row = w.measure(port, "bar", [w.user(task.TRIAGE)], 1024, native=True, extra=extra)
        row.update(
            case=f"triage_{effort}",
            seed=seed,
            correct=task._check(row["content"], "json", task.FAILURES),
        )
        emit(row)


CORRECTION = (
    "Your previous array included passing jobs. Remove every object whose error is PASS. "
    "Return only the corrected JSON array, under the original rules."
)


def original_report():
    """Freeze the actual prior answer so both timings use identical input tokens."""
    data = Path(__file__).resolve().parents[1] / "results" / "before-cache" / "installed-256k.jsonl"
    return next(
        r for r in map(json.loads, data.read_text().splitlines()) if r["case"] == "installed_triage"
    )


def correction(prior, out):
    """Replay the earlier correction using the exact same failed report on each build."""
    from installed import SEED, service

    digest = service()
    rows = {r["case"]: r for r in map(json.loads, prior.read_text().splitlines())}
    initial, current = rows["fresh258048"], rows["installed_triage"]
    assert initial["source"] == current["source"] == digest and initial["seed"] == SEED
    failed = original_report()
    assert failed["ids"] == current["ids"] and not failed["correct"] and '"PASS"' in failed["content"]
    print("Replaying the recorded pre-change CI answer for the paired correction.", flush=True)
    source, _ = w.fixture(258048, SEED)
    messages = [
        w.user(source),
        w.reply(initial["content"]),
        w.user(task.TRIAGE),
        w.reply(failed["content"]),
        w.user(CORRECTION),
    ]
    original_ids = hashlib.sha256(str(w.encode(w.render(messages))).encode()).hexdigest()[:16]
    assert original_ids == "2a826aabb1786746"
    with out.open("x") as stream:
        row = w.measure(8000, "bar", messages, 208, timeout=180)
        row.update(
            case="installed_correction",
            seed=SEED,
            profile="installed",
            source=digest,
            settings=initial["settings"],
            question=CORRECTION,
            history_answer_sha256=failed["sha256"],
            expected=task.FAILURES,
            sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
            correct=task._check(row["content"], "json", task.FAILURES),
        )
        print(json.dumps(row, allow_nan=False), file=stream)
        print(row["case"], row["cached"], row["tokens"], round(row["elapsed"], 3), row["correct"])
        assert row["cached"] >= 258048


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=correction.__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    correction(args.prior, args.out)
