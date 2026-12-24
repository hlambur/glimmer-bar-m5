"""Recalculate the local report from actual HTTP replies. Does not load the model."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from analyze import load, generation
from run import fingerprint, meta, ROOT

MIX = ("fresh2048", "follow2048", "code", "prose")
CHECKPOINT = "ba0c2fc69feea70e6ce83b1d9705d880d13c342d08835db2ad670b501cc3abca"


def matched(a, b, budget=None):
    """Only pair direct text runs with the same ID sequence and full capped outputs."""
    if not a["ids"] or any(a[k] != b[k] for k in ("case", "ids", "prompt")):
        raise ValueError(f"Unmatched text inputs for {a['case']}")
    if budget is not None and (a["tokens"] != budget or b["tokens"] != budget):
        raise ValueError(f"Unequal generation budgets for {a['case']}")


def audit(path, label, source, *, warm=True):
    rows = load(path)
    assert rows and (not warm or rows[0]["case"] == "warm"), path
    profile = ROOT / "checkpoints/profile.json" if source == CHECKPOINT else ROOT / "profiles.json"
    settings = json.loads(profile.read_text())["default"]
    recipe = rows[0]["settings"]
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
        if label == "meta":
            assert r["profile"] == "meta-auto" and r["settings"] == recipe
            meta.validate(r["settings"], length=r["prompt"] + r["tokens"])
        else:
            assert label == "m1" and r["profile"] in ("default", "installed")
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
    name = "vanilla-long" if label == "meta" else "m1-256k"
    rows = audit(folder / f"{name}.jsonl", label, digest)
    fresh = rows["fresh258048"]
    turn = rows["follow258048"]
    assert fresh["prompt"] == 258049 and not fresh["cached"]
    assert turn["tokens"] == 128
    if label == "m1":
        assert turn["cached"] >= 258048
    code = [r for name, r in rows.items() if name.startswith("long_write_")]
    lookups = [r for name, r in rows.items() if name.startswith("long_lookup_")]
    assert len(code) == 8 and len(lookups) == 4
    edit = rows["long_fileedit"]
    if label == "m1":
        assert min(r["cached"] for r in [*code, *lookups, edit]) >= 250000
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
        code_min_cached=min(r["cached"] for r in code),
        code_total=sum(r["elapsed"] for r in code),
        code_times=[r["elapsed"] for r in code],
        code_tokens=sum(r["tokens"] for r in code),
        code_ttft_median=median(r["ttft"] for r in code),
        code_median=median(r["elapsed"] for r in code),
        lookup_exact=sum(r["correct"] for r in lookups),
        lookup_hits=sum(r["hits"] for r in lookups),
        memory=memory(folder / f"{name}-host.jsonl"),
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
    first = rows["fresh258048"]
    second = rows["follow258048"]
    assert len(rows) == 50 + ("unmodified262144" in rows) and all(
        r["seed"] == SEED for r in rows.values()
    )
    assert not first["cached"] and first["prompt"] == 258049
    assert second["tokens"] == 128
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
    source, keys = w.fixture(258048, SEED)
    base = [w.user(source), w.reply(" ".join(keys))]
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
    from effort import original_report

    failed = original_report()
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
    result["filter_correction"] = {
        k: r[k] for k in ("correct", "elapsed", "tokens", "prompt", "cached", "ttft")
    }
    return result


def compare_short(folder, engine, source, first, pairs):
    runs = [
        audit(folder / f"{engine}-mix-{seed}.jsonl", engine, source)
        for seed in range(first, first + pairs)
    ]
    seconds = [sum(run[k]["elapsed"] for k in MIX) for run in runs]
    edits = [r["fileedit"] for r in runs if "fileedit" in r]
    writing = [r for run in runs for name, r in run.items() if name.startswith("write_")]
    decoded = [run[k] for run in runs for k in MIX[1:]]
    assert len(writing) == 8 and len(edits) == min(pairs, 3)
    report = dict(
        mixed_median=median(seconds),
        times=seconds,
        mixed_tps=generation(decoded),
        code_tps=generation(writing),
        fresh_median=median(r["fresh2048"]["visible"] for r in runs),
        follow_median=median(r["follow2048"]["visible"] for r in runs),
        edit_median=median(r["elapsed"] for r in edits),
        edits_correct=sum(r["correct"] for r in edits),
        mix_retrieval=sum(r["fresh2048"]["correct"] for r in runs),
    )
    if "plain_chat" in runs[0]:
        report["plain_chat"] = {
            k: runs[0]["plain_chat"][k]
            for k in ("tokens", "prompt", "ttft", "visible", "reason_chars", "elapsed", "tps")
        }
    return report, runs


def ratio(vanilla, custom, *, rates, times):
    return {**{k: custom[k] / vanilla[k] for k in rates}, **{k: vanilla[k] / custom[k] for k in times}}


def task_stats(records):
    return dict(
        **quality({r["case"]: r for r in records}),
        median_cached=median(r["cached"] for r in records),
        median_ttft=median(r["ttft"] for r in records),
        median_elapsed=median(r["elapsed"] for r in records),
        total_elapsed=sum(r["elapsed"] for r in records),
    )


def check_refactors(left, right):
    import refactor
    import workload as w

    cases = list(refactor.cases())
    names = [c[0] for c in cases]
    assert list(left) == list(right) == names
    for name, history, limit, expected in cases:
        a, b = left[name], right[name]
        matched(a, b)
        ids = w.encode(w.render(history))
        assert a["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16]
        assert a["prompt"] == len(ids)
        for row in (a, b):
            assert row["token_budget"] == limit and row["tokens"] <= limit
            assert row["expected"] == expected and row["seed"] == 43
            assert row["correct"] == refactor.exact(row, expected)
    report = {"same_inputs": len(names)}
    for name, trial in (("meta", left), ("m1", right)):
        rows = list(trial.values())
        report[name] = dict(
            **quality(trial),
            times=[r["elapsed"] for r in rows],
            total_elapsed=sum(r["elapsed"] for r in rows),
            total_generation=sum(r["elapsed"] - r["ttft"] for r in rows),
            median_elapsed=median(r["elapsed"] for r in rows),
            tps=generation(rows),
        )
    report["speedup"] = ratio(
        report["meta"],
        report["m1"],
        rates=("tps",),
        times=("total_elapsed", "total_generation", "median_elapsed"),
    )
    return report


def refactors(folder, sources):
    rows = []
    for engine in ("meta", "m1"):
        trial = audit(folder / f"{engine}-refactor.jsonl", engine, sources[engine])
        trial.pop("warm")
        rows.append(trial)
    return check_refactors(*rows)


def switch_report(rows):
    order = "a_open title status label a_return b_open a_switch b_switch a_again b_again".split()
    assert [k for k in rows if k != "warm"] == order
    for r in rows.values():
        if r.get("answers"):
            assert r["correct"] == (r["content"].strip() == " ".join(r["answers"]))
    turns = [rows[name] for name in order[-4:]]
    result = quality(rows)
    assert result["scored"] == 7
    return dict(
        **result,
        elapsed=sum(rows[name]["elapsed"] for name in order),
        open_elapsed=rows["a_open"]["elapsed"] + rows["b_open"]["elapsed"],
        return_ttft=rows["a_return"]["ttft"],
        return_cached=rows["a_return"]["cached"],
        switch_ttft=median(r["ttft"] for r in turns),
        switch_elapsed=median(r["elapsed"] for r in turns),
        switch_reuse=sum(r["cached"] >= 32768 for r in turns),
        switch_cached=[r["cached"] for r in turns],
    )


def switches(folder, sources):
    import switches as changes
    import workload as w

    rows, reports = {}, {}
    for engine in ("meta", "m1"):
        name = f"{engine}-switch"
        rows[engine] = audit(folder / f"{name}.jsonl", engine, sources[engine])
        reports[engine] = switch_report(rows[engine])
        reports[engine]["memory"] = memory(folder / f"{name}-host.jsonl")
    for name, history, answers in changes.cases(41):
        a, b = rows["meta"][name], rows["m1"][name]
        matched(a, b)
        assert a["seed"] == b["seed"] == 41
        assert a.get("answers", []) == b.get("answers", []) == answers
        assert a["ids"] == hashlib.sha256(str(w.encode(w.render(history))).encode()).hexdigest()[:16]
    reports["same_inputs"] = 10
    reports["speedup"] = ratio(
        reports["meta"],
        reports["m1"],
        rates=(),
        times=("elapsed", "open_elapsed", "return_ttft", "switch_ttft", "switch_elapsed"),
    )
    return reports


def extended(folder, optimized, sources, checkpoint):
    import branch_checks
    import workload as w

    left = audit(folder / "meta" / "vanilla-long.jsonl", "meta", sources["meta"])
    right = audit(optimized / "m1-256k.jsonl", "m1", sources["m1"])
    for stem in ("source-edits", "installed-correction"):
        extra = audit(optimized / (stem + ".jsonl"), "m1", sources["m1"], warm=False)
        assert set(right).isdisjoint(extra)
        right.update(extra)
    _, keys = w.fixture(258048, 13)
    checks = []
    for name, messages, budget, attrs in branch_checks.questions(13, " ".join(keys)):
        a, b = left[name], right[name]
        matched(a, b)
        assert a["ids"] == hashlib.sha256(str(w.encode(w.render(messages))).encode()).hexdigest()[:16]
        assert a["seed"] == b["seed"] == 13 and a["token_budget"] == budget
        for row in (a, b):
            assert row["tokens"] <= budget and all(row[k] == v for k, v in attrs.items())
            assert row["correct"] == branch_checks.correct(row)
        checks.append(name)
    assert len(checks) == 56
    revisions = []
    if not checkpoint:
        matched(left["unmodified262144"], right["unmodified262144"], 128)
        for row in (left, right):
            assert row["unmodified262144"]["prompt"] == 262016
        revisions.append("unmodified262144")
    for name in ("lateedit_tail258048", "lateedit_earlier258048"):
        if name in left:
            matched(left[name], right[name])
            assert left[name]["cached"] <= left[name]["base_prefix"]
            revisions.append(name)
    result = {"same_inputs": len(checks) + len(revisions)}
    for engine, rows in (("meta", left), ("m1", right)):
        score = {}
        for mode in ("module", "symbol"):
            group = [rows[f"lookup_{i:02}_{mode}"] for i in range(1, 13)]
            score[mode] = dict(**task_stats(group), keys=36, hits=sum(r["hits"] for r in group))
        for mode in ("path", "excerpt"):
            score[mode] = task_stats(
                [rows[k] for k in checks if k.startswith("edit_") and k.endswith("_" + mode)]
            )
            assert score[mode]["scored"] == 12
        score["edits"] = task_stats([rows[k] for k in checks if k.startswith("edit_")])
        score["coding"] = task_stats(
            [rows[k] for k in checks if k.startswith("installed_") and k != "installed_correction"]
        )
        score["correction"] = task_stats([rows["installed_correction"]])
        for name in revisions:
            score[name] = {
                k: rows[name][k] for k in ("ttft", "tokens", "elapsed", "correct", "cached", "tps")
            }
        result[engine] = score
    result["speedup"] = {}
    for name, report in result["m1"].items():
        if name in revisions:
            rates = ("tps",) if name == "unmodified262144" else ()
            times = ("ttft", "elapsed")
        else:
            rates = ()
            times = ("median_ttft", "median_elapsed", "total_elapsed")
        result["speedup"][name] = ratio(result["meta"][name], report, rates=rates, times=times)
    return result


def failed_long(folder, optimized, sources, checkpoint):
    import trajectory

    stem = folder / "meta" / "vanilla-long"
    rows = audit(stem.with_suffix(".jsonl"), "meta", sources["meta"])
    assert list(rows) == ["warm"]
    status = trajectory.failure(stem)
    status["memory"] = memory(folder / "meta" / "vanilla-long-host.jsonl")
    challenger, _ = read_long(optimized, "m1", sources["m1"])
    pairs = list(trajectory.compare(folder, checkpoint))
    marker = trajectory.last_shared({n: x for n, x, _ in pairs}, {n: y for n, _, y in pairs})
    return dict(
        meta=status, m1=challenger, paired_completions=0, speedup=None, common_prompt_progress=marker
    )


def compare(folder, pairs, first, only, checkpoint=False):
    paired = folder / "final"
    optimized = folder if checkpoint else paired
    record = json.loads((folder / "meta" / "build.json").read_text())
    assert record["commit"] == meta.LLAMA
    sources = dict(
        meta=record["binary_sha256"], m1=CHECKPOINT if checkpoint else fingerprint(ROOT / "runtime")
    )
    summary = {"sources": sources, "baseline": "meta-auto"}
    if only in ("all", "short"):
        left, ms = compare_short(paired, "meta", sources["meta"], first, pairs)
        right, cm = compare_short(optimized, "m1", sources["m1"], first, pairs)
        answer_matches = 0
        inputs = 0
        for a, b in zip(ms, cm, strict=True):
            for name in a:
                if name in ("warm", "plain_chat"):
                    continue
                cap = 128 if name in MIX[1:] else 192 if name.startswith("write_") else None
                matched(a[name], b[name], cap)
                inputs += 1
                answer_matches += a[name]["sha256"] == b[name]["sha256"]
        summary["short"] = dict(
            meta=left,
            m1=right,
            same_inputs=inputs,
            same_outputs=answer_matches,
            faster_trials=sum(a > b for a, b in zip(left["times"], right["times"], strict=True)),
            speedup=ratio(
                left,
                right,
                rates=("mixed_tps", "code_tps"),
                times=("mixed_median", "follow_median", "fresh_median", "edit_median"),
            ),
        )
    if only in ("all", "qa"):
        summary["qa"] = {}
        for label, root in (("meta", paired), ("m1", optimized)):
            data = audit(root / f"{label}-qa.jsonl", label, sources[label])
            result = quality(data)
            assert result["scored"] == 31
            result["tool_loop_seconds"] = sum(
                r["elapsed"] for k, r in data.items() if k.startswith("agent_")
            )
            summary["qa"][label] = result
    incomplete = (folder / "meta" / "vanilla-long-failure.json").exists()
    if incomplete and only in ("all", "long", "extended"):
        summary["long"] = failed_long(folder, optimized, sources, checkpoint)
        summary["extended"] = dict(paired=False, reason="Vanilla request ended in a Metal memory error")
    elif only in ("all", "long"):
        left, ml = read_long(folder / "meta", "meta", sources["meta"])
        right, cl = read_long(optimized, "m1", sources["m1"])
        common = []
        for name, r in ml.items():
            if name not in ("fresh258048", "follow258048", "long_fileedit") and not name.startswith(
                ("long_lookup_", "long_write_")
            ):
                continue
            cap = 128 if name == "follow258048" else 192 if name.startswith("long_write_") else None
            matched(r, cl[name], cap)
            common.append(name)
        assert len(common) == 15
        summary["long"] = dict(
            meta=left,
            m1=right,
            same_inputs=len(common),
            same_outputs=[name for name in common if ml[name]["sha256"] == cl[name]["sha256"]],
            speedup=ratio(
                left,
                right,
                rates=("follow_tps", "code_tps"),
                times=(
                    "first_text",
                    "follow_ttft",
                    "follow_elapsed",
                    "code_median",
                    "code_ttft_median",
                    "code_total",
                ),
            ),
            file_speedup=left["fileedit"]["elapsed"] / right["fileedit"]["elapsed"],
        )
    if not incomplete and only in ("all", "extended"):
        summary["extended"] = extended(folder, optimized, sources, checkpoint)
    if only in ("all", "refactor") and not checkpoint:
        summary["refactor"] = refactors(paired, sources)
    if only in ("all", "switch") and not checkpoint:
        summary["switch"] = switches(paired, sources)
    if only in ("all", "installed"):
        summary["installed"] = installed(optimized, sources["m1"])
    if only in ("all", "edits"):
        import prefix_report

        summary["source_edits"] = source_edits(optimized, sources["m1"])
        summary["prefix_reuse"] = prefix_report.summary(list(prefix_report.replay(optimized)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--first", type=int, default=21)
    parser.add_argument(
        "--only",
        choices=("all", "short", "qa", "long", "installed", "edits", "switch", "extended", "refactor"),
        default="all",
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Use the saved M1 revision as the challenger to vanilla Meta",
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O so all checks execute")
    print(
        json.dumps(compare(args.results, args.pairs, args.first, args.only, args.checkpoint), indent=2)
    )
