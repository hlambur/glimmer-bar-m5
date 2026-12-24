"""Recalculate the local report from actual HTTP replies. Does not load the model."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from analyze import load, generation
from run import fingerprint, upstream, ROOT

MIX = ("fresh2048", "follow2048", "code", "prose")
NAMES = ("upstream", "m1")
BEFORE_CACHE = "ed025b6e2f58a1b1a7cb98c3156a8ca6a8ee6a5535d2276b338e55685709e254"


def audit(path, label, source, *, warm=True):
    rows = load(path)
    assert rows and (not warm or rows[0]["case"] == "warm"), path
    settings = json.loads((ROOT / "profiles.json").read_text())["default"] if label == "m1" else {}
    by_case = {}
    for r in rows:
        assert r["case"] not in by_case, r["case"]
        assert 0 <= r["cached"] < r["prompt"] < 262144, r["case"]
        assert r["prompt"] + r["tokens"] <= 262144
        assert 0 < r["ttft"] <= r["elapsed"]
        assert math.isclose(
            r["tps"], (r["tokens"] - 1) / max(1e-6, r["elapsed"] - r["ttft"]), rel_tol=1e-6
        )
        assert r["source"] == source, (path, "Runtime changed since this trial")
        assert r["settings"] == settings, (path, "Different profile")
        assert hashlib.sha256(r["content"].encode()).hexdigest() == r["sha256"]
        if r.get("answers"):
            hits = sum(a in r["content"] for a in r["answers"])
            if "hits" in r:
                assert hits == r["hits"]
            if r["case"] == "fresh258048":
                assert r["exact"] == (r["content"].strip() == " ".join(r["answers"]))
            elif r["case"].startswith(("long_lookup_", "lateedit_")):
                assert r["correct"] == (r["content"].strip() == " ".join(r["answers"]))
        by_case[r["case"]] = r
    return by_case


def memory(path):
    rows = load(path)
    assert len(rows) >= 2
    return dict(
        observations=len(rows),
        pressure=max(x["pressure"] for x in rows),
        additional_swap_mib=(rows[-1]["swap_out"] - rows[0]["swap_out"]) / 2**20,
        max_wired_gib=max(x["wired"] for x in rows) / 2**30,
        ac=all(x["ac"] for x in rows),
    )


def quality(rows):
    checks = {name: r["correct"] for name, r in rows.items() if "correct" in r}
    return dict(
        passed=sum(checks.values()), scored=len(checks), failed=[c for c, r in checks.items() if not r]
    )


def read_long(folder, label, digest):
    rows = audit(folder / f"{label}-256k.jsonl", label, digest)
    fresh = rows["fresh258048"]
    turn = rows["follow258048"]
    assert fresh["prompt"] == 258049 and not fresh["cached"]
    assert turn["cached"] >= 258048 and turn["tokens"] == 128
    code = [r for name, r in rows.items() if name.startswith("long_write_")]
    lookups = [r for name, r in rows.items() if name.startswith("long_lookup_")]
    assert len(code) == 8 and len(lookups) == 4
    assert min(r["cached"] for r in code + lookups) >= 250000
    edit = rows["long_fileedit"]
    assert edit["cached"] >= 250000
    report = dict(
        fileedit={k: edit[k] for k in ("tokens", "cached", "correct", "ttft", "elapsed", "tps")},
        first_text=fresh["visible"],
        fresh_exact=fresh["exact"],
        fresh_hits=fresh["hits"],
        follow_tps=turn["tps"],
        follow_ttft=turn["ttft"],
        follow_elapsed=turn["elapsed"],
        reused=turn["cached"],
        code_tps=generation(code),
        code_tokens=sum(r["tokens"] for r in code),
        code_ttft_median=median(r["ttft"] for r in code),
        code_median=median(r["elapsed"] for r in code),
        lookup_exact=sum(r["correct"] for r in lookups),
        lookup_hits=sum(r["hits"] for r in lookups),
        memory=memory(folder / f"{label}-256k-host.jsonl"),
    )
    if label == "m1":
        for case in ["lateedit_tail258048", "lateedit_earlier258048"]:
            row = rows[case]
            assert row["cached"] <= row["base_prefix"]
            report[case] = {
                key: row[key]
                for key in ("prompt", "base_prefix", "cached", "correct", "ttft", "elapsed")
            }
        full = rows["capacity262144"]
        assert full["prompt"] == 262016 and full["tokens"] == 128 and full["correct"]
        assert "400 Bad Request" in (folder / "m1-256k.log").read_text()
        report["capacity"] = {key: full[key] for key in ("prompt", "tokens", "cached", "elapsed")}
    return report, rows


def installed(folder, digest):
    import coding_tasks
    from installed import SEED, questions, w

    rows = audit(folder / "m1-256k.jsonl", "m1", digest)
    previous = audit(folder / "before-cache" / "installed-256k.jsonl", "m1", BEFORE_CACHE)
    first = rows["fresh258048"]
    second = rows["follow258048"]
    assert len(rows) == 50 and all(r["seed"] == SEED for r in rows.values())
    assert first["ids"] == previous["fresh258048"]["ids"] and not first["cached"]
    assert second["ids"] == previous["follow258048"]["ids"] and second["tokens"] == 128
    assert first["heartbeats"] and second["cached"] >= 258048
    assert rows["lookup_00_module"]["ids"] == rows["long_lookup_3"]["ids"]
    source, keys = w.fixture(258048, SEED)
    assert keys == first["answers"]
    for group, mode, _, names, answers in questions(source, " ".join(keys)):
        r = rows[f"lookup_{group:02}_{mode}"]
        assert r["group"] == group and r["mode"] == mode and r["cached"] >= 258048
        assert r["modules"] == names and r["answers"] == answers
        assert r["correct"] == (r["content"].strip() == " ".join(answers))
    for task, _, limit, kind, expected in coding_tasks._cases(w.user, w.reply):
        r = rows["installed_" + task]
        assert r["expected"] == expected and r["cached"] >= 258048 and r["tokens"] <= limit
        assert r["correct"] == (
            not r["tools"]
            and r["finish"] not in ("length", "limit")
            and coding_tasks._check(r["content"], kind, expected)
        )
    summary = dict(
        time_to_first=first["ttft"],
        first_exact=first["exact"],
        heartbeats=first["heartbeats"],
        longest_gap=first["longest_prefill_gap"],
        follow_reused=second["cached"],
        follow_ttft=second["ttft"],
        follow_matches=second["sha256"] == previous["follow258048"]["sha256"],
        follow_tps=second["tps"],
        follow_seconds=second["elapsed"],
        memory=memory(folder / "m1-256k-host.jsonl"),
        coding=quality({c: r for c, r in rows.items() if c.startswith("installed_")}),
    )
    held_out = {k for r in rows.values() if "group" not in r for k in r.get("answers", [])}
    assert summary["coding"]["scored"] == 4
    for mode in ("module", "symbol"):
        cases = [rows[f"lookup_{i:02}_{mode}"] for i in range(1, 13)]
        keys = {k for r in cases for k in r["answers"]}
        assert len(keys) == 36 and keys.isdisjoint(held_out)
        summary[mode] = dict(
            hits=sum(r["hits"] for r in cases),
            exact=sum(r["correct"] for r in cases),
            queries=len(cases),
            keys=len(keys),
        )
    summary["repeats"] = {
        mode: rows["lookup_00_" + mode]["correct"] for mode in ("module", "symbol", "single")
    }
    return summary


def source_edits(folder, digest):
    import coding_tasks
    from effort import CORRECTION
    from source_edits import SEED, exact, schedule, w

    rows = audit(folder / "source-edits.jsonl", "m1", digest, warm=False)
    prior = audit(folder / "m1-256k.jsonl", "m1", digest)
    queried = {key for r in prior.values() for key in r.get("answers", [])}
    source, _ = w.fixture(258048, SEED)
    base = [w.user(source), w.reply(prior["fresh258048"]["content"])]
    for row, (name, mode, task, expected) in zip(rows.values(), schedule(source), strict=True):
        assert row["module"] == name and row["mode"] == mode and row["seed"] == SEED
        assert w.key(int(name)) not in queried
        assert row["case"] == f"edit_{name}_{mode}" and row["cached"] >= 258048
        ids = w.encode(w.render(base + [w.user(task)]))
        assert row["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16]
        assert row["prompt"] == len(ids) and row["expected"] == expected
        assert row["correct"] == exact(row, expected)
    result = {"memory": memory(folder / "source-edits-host.jsonl")}
    for mode in ("path", "excerpt"):
        group = {name: r for name, r in rows.items() if r["mode"] == mode}
        assert len(group) == 12
        result[mode] = dict(
            **quality(group),
            median_new_tokens=median(r["prompt"] - r["cached"] for r in group.values()),
            median_elapsed=median(r["elapsed"] for r in group.values()),
            median_ttft=median(r["ttft"] for r in group.values()),
        )
    previous = audit(folder / "before-cache" / "installed-256k.jsonl", "m1", BEFORE_CACHE)
    failed = previous["installed_triage"]
    assert not failed["correct"] and '"PASS"' in failed["content"]
    assert failed["ids"] == prior["installed_triage"]["ids"]
    retry = audit(folder / "installed-correction.jsonl", "m1", digest, warm=False)
    r = retry["installed_correction"]
    assert r["history_answer_sha256"] == failed["sha256"]
    history = base + [w.user(coding_tasks.TRIAGE), w.reply(failed["content"]), w.user(CORRECTION)]
    ids = w.encode(w.render(history))
    assert r["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16]
    assert r["question"] == CORRECTION and r["cached"] >= 258048
    assert r["correct"] == coding_tasks._check(r["content"], "json", coding_tasks.FAILURES)
    old = audit(folder / "before-cache" / "installed-correction.jsonl", "m1", BEFORE_CACHE, warm=False)[
        "installed_correction"
    ]
    assert old["ids"] == r["ids"] and old["prompt"] == r["prompt"]
    assert old["correct"] == coding_tasks._check(old["content"], "json", coding_tasks.FAILURES)
    fields = ("correct", "elapsed", "tokens", "prompt", "cached", "ttft")
    result["filter_correction"] = dict(
        before={k: old[k] for k in fields},
        after={k: r[k] for k in fields},
        same_output=old["sha256"] == r["sha256"],
    )
    return result


def compare(folder, pairs, first, prefix="", only="all"):
    with tempfile.TemporaryDirectory() as path:
        control = fingerprint(upstream(Path(path)).parent)
        if only in ("all", "installed", "edits"):
            old = Path(path) / "runtime"
            shutil.copytree(ROOT / "runtime", old, ignore=shutil.ignore_patterns("__pycache__"))
            patch = ROOT / "bench" / "experiments" / "cache-change.patch"
            subprocess.run(["git", "apply", "-p0", "--reverse", str(patch)], cwd=path, check=True)
            assert fingerprint(old) == BEFORE_CACHE, "Earlier decoder does not match the comparison"
    sources = dict(m1=fingerprint(ROOT / "runtime"), upstream=control)
    summary = {"sources": sources}
    if only in ("all", "short"):
        short = {}
        for label in NAMES:
            runs = [
                audit(folder / f"{prefix}{label}-mix-{n}.jsonl", label, sources[label])
                for n in range(first, first + pairs)
            ]
            short[label] = runs
            mix_seconds = [sum(r[case]["elapsed"] for case in MIX) for r in runs]
            edits = [r["fileedit"] for r in runs if "fileedit" in r]
            write = [r for run in runs for name, r in run.items() if name.startswith("write_")]
            assert len(edits) == min(pairs, 3) and len(write) == 8
            summary[label + "_short"] = dict(
                mixed_median=median(mix_seconds),
                times=mix_seconds,
                code_tps=generation(write),
                edit_median=median(r["elapsed"] for r in edits),
                edits_correct=sum(r["correct"] for r in edits),
                mix_retrieval=sum(r["fresh2048"]["correct"] for r in runs),
            )
        pairs_text = [(l[c], r[c]) for l, r in zip(*short.values()) for c in MIX]
        summary["mixed_equal_answers"] = sum(a["sha256"] == b["sha256"] for a, b in pairs_text)
        summary["mixed_total_answers"] = len(pairs_text)
        summary["mixed_equal_inputs"] = sum(a["ids"] == b["ids"] for a, b in pairs_text)
        summary["mixed_m1_faster"] = sum(
            a > b for a, b in zip(summary["upstream_short"]["times"], summary["m1_short"]["times"])
        )
    if only in ("all", "qa"):
        for label in NAMES:
            rows = audit(folder / f"{label}-qa.jsonl", label, sources[label])
            summary[label + "_qa"] = quality(rows)
            assert summary[label + "_qa"]["scored"] == 31
        retry = audit(folder / "m1-retry.jsonl", "m1", sources["m1"])["interrupted_retry"]
        assert 0 < retry["cached"] < retry["prompt"] - 1 and retry["correct"]
        summary["retry"] = {k: retry[k] for k in ("cached", "prompt", "correct", "ping_seconds")}
        diagnostic = audit(folder / "m1-effort.jsonl", "m1", sources["m1"])
        summary["effort"] = {
            c: {"correct": r["correct"], "seconds": r["elapsed"]}
            for c, r in diagnostic.items()
            if "correct" in r
        }
    if only in ("all", "installed"):
        summary["installed"] = installed(folder, sources["m1"])
    if only in ("all", "edits"):
        import prefix_report

        summary["source_edits"] = source_edits(folder, sources["m1"])
        summary["prefix_reuse"] = prefix_report.summary(list(prefix_report.replay(folder)))
    if only in ("all", "long"):
        observations = {}
        for label in NAMES:
            summary[label + "_long"], observations[label] = read_long(folder, label, sources[label])
        left, right = observations.values()
        assert left["fresh258048"]["ids"] == right["fresh258048"]["ids"]
        summary["long_equal_inputs"] = [
            k for k in left if k != "warm" and k in right and left[k]["ids"] == right[k]["ids"]
        ]
        summary["long_equal_answers"] = [
            k for k in left if k != "warm" and k in right and left[k]["sha256"] == right[k]["sha256"]
        ]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--first", type=int, default=21)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--prefix", default="")
    parser.add_argument(
        "--only", choices=("all", "short", "qa", "long", "installed", "edits"), default="all"
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O so all checks execute")
    print(json.dumps(compare(args.results, args.pairs, args.first, args.prefix, args.only), indent=2))
