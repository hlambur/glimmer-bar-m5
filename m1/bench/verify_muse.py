"""Audit the native API pairing separately from the raw-token GGUF recipe."""

import argparse
import hashlib
import json
import math
import re
from statistics import median
from pathlib import Path

import muse
from run import ROOT, fingerprint
from analyze import load, generation


def checked(path, engine, size):
    rows = {}
    source = None
    settings = None
    stock = engine.startswith("muse")
    for row, case in zip(load(path), muse.cases("muse" if stock else "m1", size=size), strict=True):
        name, msgs, limit, extra, answers = case
        assert row["case"] == name and row["profile"] == engine and name not in rows
        assert row["requested_effort"] == extra.get("reasoning_effort")
        assert row["budget"] == limit and 0 < row["tokens"] <= limit
        assert (
            row["messages_sha256"]
            == hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
        )
        assert row["sha256"] == hashlib.sha256(row["content"].encode()).hexdigest()
        assert 0 < row["ttft"] <= row["elapsed"] and 0 <= row["cached"] <= row["prompt"]
        assert row["visible"] is None or row["ttft"] <= row["visible"] <= row["elapsed"]
        assert math.isclose(
            row["tps"], (row["tokens"] - 1) / max(1e-6, row["elapsed"] - row["ttft"]), rel_tol=1e-6
        )
        if answers:
            assert row["answers"] == answers and row["correct"] == (
                row["content"].strip() == " ".join(answers)
            )
        if settings is None:
            source, settings = row["source"], row["settings"]
            if stock:
                muse.validate(settings, fixed=(engine == "muse-256k"))
                assert (
                    settings["artifacts"]["wheel"] == source
                    and settings["artifacts"]["version"] == muse.RELEASE
                )
            else:
                assert settings == json.loads((ROOT / "profiles.json").read_text())["default"]
                assert source == fingerprint(ROOT / "runtime")
        assert row["source"] == source and row["settings"] == settings
        rows[name] = row
    return rows


def summarize(rows):
    shown = [r for r in rows if r["visible"] is not None]
    return dict(
        cases=[r["case"] for r in rows],
        prompt_tokens=[r["prompt"] for r in rows],
        tokens=sum(r["tokens"] for r in rows),
        generated_tps=generation(rows),
        median_first=median(r["ttft"] for r in rows),
        visible_answers=len(shown),
        median_visible=median(r["visible"] for r in shown) if shown else None,
        visible_characters=sum(len(r["content"]) for r in rows),
        reasoning_characters=sum(r["reason_chars"] for r in rows),
        elapsed=sum(r["elapsed"] for r in rows),
        finishes=[r["finish"] for r in rows],
        cached=[r["cached"] for r in rows],
    )


def compare(left, right):
    assert list(left) == list(right)
    for name, a in left.items():
        b = right[name]
        assert a["messages_sha256"] == b["messages_sha256"] and a["budget"] == b["budget"]
    result = {}
    for group in (
        "default",
        "same_template",
        "low",
        "snapshot",
        "follow",
        "default_edit",
        "same_template_edit",
    ):
        names = [k for k in left if k.startswith(group) and (k == group or not k.endswith("_edit"))]
        if not names:
            continue
        a = [left[k] for k in names]
        b = [right[k] for k in names]
        meta = summarize(a)
        m1 = summarize(b)
        data = dict(
            muse=meta,
            m1=m1,
            same_prompt_counts=meta["prompt_tokens"] == m1["prompt_tokens"],
            same_output_counts=[r["tokens"] for r in a] == [r["tokens"] for r in b],
            generation_ratio=m1["generated_tps"] / meta["generated_tps"]
            if meta["generated_tps"]
            else None,
            elapsed_ratio=meta["elapsed"] / m1["elapsed"],
        )
        if group == "snapshot" or group.endswith("_edit"):
            data.update(muse_correct=a[0]["correct"], m1_correct=b[0]["correct"])
        result[group] = data
    return result


def report(folder, size):
    from verify import memory

    first = checked(folder / "vanilla.jsonl", "muse", size)
    challenger = checked(folder / "m1.jsonl", "m1", size)
    matched = []
    for name, rendered in zip(first, load(folder / "prompts.jsonl"), strict=True):
        assert rendered["case"] == name
        assert first[name]["prompt"] == rendered["muse_tokens"], name
        assert challenger[name]["prompt"] == rendered["m1_tokens"], name
        if not name.startswith("default_"):
            assert rendered["muse_sha256"] == rendered["m1_sha256"], name
            if name != "warm":
                matched.append(name)
    limit = json.loads((folder / "vanilla-limit.json").read_text())
    assert limit["status"] == 400 and "context" in json.dumps(limit["body"]).lower()
    error = limit["body"]["error"]
    assert error["code"] == "context_length_exceeded"
    rejected = re.search(r"request has (\d+) prompt tokens", error["message"])
    assert "131072" in error["message"] and rejected and 258048 <= int(rejected[1]) < 258560
    groups = compare(first, challenger)
    for result in groups.values():
        result["matched_inputs"] = all(k in matched for k in result["muse"]["cases"])
        if not result["matched_inputs"] or not result["same_output_counts"]:
            result["generation_ratio"] = None
    return dict(
        baseline="muse-inference serve",
        worker=muse.worker_config((folder / "vanilla.log").read_text()),
        settings=first["warm"]["settings"],
        limit=limit,
        matched_inputs=matched,
        memory=dict(
            muse=memory(folder / "vanilla-host.jsonl"), m1=memory(folder / "m1-host.jsonl")
        ),
        groups=groups,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "results/muse")
    p.add_argument("--size", type=int, default=muse.SNAPSHOT_TOKENS)
    a = p.parse_args()
    if not __debug__:
        raise SystemExit("Use a Python process with assertions enabled")
    print(json.dumps(report(a.folder, a.size), indent=2))
