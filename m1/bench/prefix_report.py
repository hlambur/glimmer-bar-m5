"""Rebuild the direct text requests from fixtures and compare actual cache hits.

Uses only the local tokenizer and recorded answers. The reference prefix is
the prompt and visible text of the immediately preceding turn, without an
assumed stop token. Another saved checkpoint can legitimately match more.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from installed import SEED, questions, w
from analyze import load
import capacity
import coding_tasks
import effort
import followups
import source_edits


def common(previous, current):
    # Independent linear scan, excluding the last input needed to seed the reply.
    end = min(len(previous), len(current) - 1)
    return next((i for i in range(end) if previous[i] != current[i]), end)


def summary(rows):
    shared = [r for r in rows if r["shared"]]
    return dict(
        shared_requests=len(shared),
        fully_reused=sum(r["cached"] >= r["shared"] for r in shared),
        shortfall={r["case"]: r["shared"] - r["cached"] for r in shared if r["cached"] < r["shared"]},
        additional_reuse={
            r["case"]: r["cached"] - r["shared"] for r in shared if r["cached"] > r["shared"]
        },
    )


def edits(suite, prefix=None):
    # Reuse the fixture builders without sending HTTP requests or scoring the
    # placeholder. Each of these edit prompts is independent of its reply.
    requests = []

    def capture(port, engine, messages, budget, **kwargs):
        requests.append(messages)
        return {"content": ""}

    with patch.object(w, "measure", capture):
        w.run(0, "bar", suite, SEED, lambda _: None, edit_prefix=prefix)
    return requests


def messages(rows):
    text, keys = w.fixture(258048, SEED)
    answer = " ".join(keys)
    base = [w.user(text), w.reply(answer)]
    yield "fresh258048", base[:1]
    yield "follow258048", [base[0], w.reply(rows["fresh258048"]["content"]), w.user(w.FOLLOW)]
    for name, msgs, _, _ in followups.cases(SEED, answer):
        yield name, msgs
    yield "long_fileedit", edits("fileedit", base)[0]
    for index, mode, question, _, _ in questions(text, " ".join(keys)):
        yield f"lookup_{index:02}_{mode}", base + [w.user(question)]
    for name, turns, *_ in coding_tasks._cases(w.user, w.reply):
        yield "installed_" + name, base + turns
    for name, mode, request, _ in source_edits.schedule(text):
        yield f"edit_{name}_{mode}", base + [w.user(request)]
    if "installed_correction" in rows:
        yield (
            "installed_correction",
            base
            + [
                w.user(coding_tasks.TRIAGE),
                w.reply(effort.original_report()["content"]),
                w.user(effort.CORRECTION),
            ],
        )
    if "unmodified262144" in rows:
        yield "unmodified262144", capacity.fixture(SEED, False, 262016)
    late, earlier = edits("lateedit258048")
    yield "lateedit_tail258048", late
    yield "lateedit_earlier258048", earlier
    yield "capacity262144", capacity.fixture(SEED, True, 262016)


def replay(folder):
    primary = load(folder / "m1-256k.jsonl")
    extra = load(folder / "source-edits.jsonl")
    retry = folder / "installed-correction.jsonl"
    if retry.exists():
        extra.extend(load(retry))
    n = 4 if any(r["case"] == "unmodified262144" for r in primary) else 3
    ordered = primary[1:-n] + extra + primary[-n:]
    by_name = {r["case"]: r for r in ordered}
    assert primary[0]["case"] == "warm" and len(ordered) == len(by_name)
    previous = []
    for r, (name, chat) in zip(ordered, messages(by_name), strict=True):
        ids = w.encode(w.render(chat))
        assert name == r["case"] and len(ids) == r["prompt"], name
        assert hashlib.sha256(str(ids).encode()).hexdigest()[:16] == r["ids"], name
        yield dict(case=name, prompt=len(ids), shared=common(previous, ids), cached=r["cached"])
        previous = ids + w.encode(r["content"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    records = list(replay(args.folder))
    if args.detail:
        for item in records:
            print(json.dumps(item))
    else:
        print(json.dumps(summary(records), indent=2))
