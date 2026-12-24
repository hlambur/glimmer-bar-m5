"""Paired source snapshot when a default engine cannot complete the 256K trial.

Keep the command, engines, weights, cache, reply budgets and generation tasks.
Change only the synthetic source length. No extrapolation to a failed size.
"""

import hashlib
import json
from pathlib import Path
import argparse
from statistics import median

import followups
import workload as w
import coding_tasks
import source_edits


def cases(size, seed):
    text, keys = w.fixture(size, seed)
    base = [w.user(text), w.reply(" ".join(keys))]
    yield "fresh", base[:1], 64, dict(answers=keys)
    yield "follow", base + [w.user(w.FOLLOW)], 128, {}
    for name, history, limit, answers in followups.cases(seed, " ".join(keys), size):
        yield name, history, limit, dict(answers=answers) if answers else {}
    for name, extra, limit, kind, expected in coding_tasks._cases(w.user, w.reply):
        yield "coding_" + name, base + extra, limit, dict(check=kind, expected=expected)
    for name, mode, prompt, expected in source_edits.schedule(text):
        yield f"edit_{name}_{mode}", base + [w.user(prompt)], 96, dict(expected=expected)


def score(row):
    if "answers" in row:
        answers = row["answers"]
        return dict(
            correct=row["content"].strip() == " ".join(answers),
            hits=sum(k in row["content"] for k in answers),
        )
    if row["case"].startswith("coding_"):
        return dict(
            correct=(
                not row["tools"]
                and row["finish"] in ("eos", "stop")
                and coding_tasks._check(row["content"], row["check"], row["expected"])
            )
        )
    if row["case"].startswith("edit_"):
        return dict(correct=source_edits.exact(row, row["expected"]))
    return {}


def run(port, engine, size, seed, emit):
    for name, history, limit, tags in cases(size, seed):
        row = w.measure(port, engine, history, limit)
        row.update(case=name, seed=seed, token_budget=limit, **tags)
        row.update(score(row))
        emit(row)
    text, keys = w.fixture(size, seed)
    w.run(port, engine, "fileedit", seed, emit, edit_prefix=[w.user(text), w.reply(" ".join(keys))])


def summary(rows):
    from verify import generation, quality

    tasks = [r for name, r in rows.items() if name.startswith("long_write_")]
    keys = [r for _, r in rows.items() if "answers" in r]
    edits = {k: r for k, r in rows.items() if k.startswith("edit_")}
    coding = {k: r for k, r in rows.items() if k.startswith("coding_")}
    assert (len(tasks), len(keys), len(edits), len(coding)) == (8, 5, 24, 4)
    fresh, follow, file = rows["fresh"], rows["follow"], rows["long_fileedit"]
    return dict(
        prompt=fresh["prompt"],
        fresh_cached=fresh["cached"],
        first_text=fresh["visible"],
        fresh_correct=fresh["correct"],
        follow_cached=follow["cached"],
        follow_ttft=follow["ttft"],
        follow_tps=follow["tps"],
        follow_elapsed=follow["elapsed"],
        code_tps=generation(tasks),
        code_tokens=sum(r["tokens"] for r in tasks),
        code_ttft_median=median(r["ttft"] for r in tasks),
        code_median=median(r["elapsed"] for r in tasks),
        code_total=sum(r["elapsed"] for r in tasks),
        min_cached=min(r["cached"] for r in tasks),
        hits=sum(r["hits"] for r in keys),
        possible=sum(len(r["answers"]) for r in keys),
        edits=quality(edits),
        edit_median=median(r["elapsed"] for r in edits.values()),
        edit_total=sum(r["elapsed"] for r in edits.values()),
        coding=quality(coding),
        file_seconds=file["elapsed"],
        file_correct=file["correct"],
        file_tokens=file["tokens"],
        file_generated=file["elapsed"] - file["ttft"],
    )


def report(root, size=65536, seed=13):
    from verify import ROOT, audit, matched, fingerprint, ratio, memory
    import meta

    build = json.loads((root / "meta/build.json").read_text())
    assert build["commit"] == meta.LLAMA
    records = {}
    data = {"baseline": "meta-auto", "target_size": size}
    for engine, source in (("meta", build["binary_sha256"]), ("m1", fingerprint(ROOT / "runtime"))):
        base = root / "final" / f"{engine}-paired{size // 1024}"
        rows = audit(base.with_suffix(".jsonl"), engine, source)
        rows.pop("warm")
        assert len(rows) == 43 and rows["fresh"]["cached"] == 0
        records[engine] = rows
        data[engine] = summary(rows)
        data[engine]["memory"] = memory(base.with_name(base.name + "-host.jsonl"))
    left, right = records["meta"], records["m1"]
    names = []
    for name, history, limit, tags in cases(size, seed):
        names.append(name)
        a, b = left[name], right[name]
        matched(a, b, limit if name == "follow" or name.startswith("long_write_") else None)
        ids = w.encode(w.render(history))
        assert (
            a["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16] and len(ids) == a["prompt"]
        )
        for r in (a, b):
            assert r["tokens"] <= limit and r["token_budget"] == limit and r["seed"] == seed
            assert all(r[k] == v for k, v in {**tags, **score(r)}.items())
    matched(left["long_fileedit"], right["long_fileedit"])
    names.append("long_fileedit")
    assert list(left) == list(right) == names
    data.update(
        same_inputs=len(names), same_outputs=sum(left[k]["sha256"] == right[k]["sha256"] for k in names)
    )
    data["speedup"] = ratio(
        data["meta"],
        data["m1"],
        rates=("code_tps", "follow_tps"),
        times=(
            "first_text",
            "follow_ttft",
            "follow_elapsed",
            "code_ttft_median",
            "code_median",
            "code_total",
            "edit_median",
            "edit_total",
            "file_seconds",
            "file_generated",
        ),
    )
    return data


if __name__ == "__main__":
    from run import ROOT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--size", type=int, choices=(32768, 65536, 131072), default=65536)
    a = p.parse_args()
    if not __debug__:
        raise SystemExit("Do not disable checks")
    print(json.dumps(report(a.results, a.size), indent=2))
