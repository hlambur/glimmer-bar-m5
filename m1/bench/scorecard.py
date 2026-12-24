"""Rebuild the Mac control comparisons and the separate 256K capability checks.

This is a read-only audit unless --write is passed. No model is loaded. The
same Mac default launch, artifact, worker, tokenizer and template are required
throughout. Measured speedups never combine the two different stock recipes.
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from run import ROOT, fingerprint
import muse
import native_jobs
import trajectory
import verify
import verify_jobs
import verify_muse

PROBES = {"native": 32768, "near-limit": 126976}
PACKS = (
    "plain",
    *native_jobs.EFFORTS,
    "plain-xhigh",
    "repos",
    "repos-xhigh",
    "default",
    "xhigh",
    "edits",
    "project",
    "switch",
)


def reference(report):
    # Only process startup time is expected to vary.
    return {
        "baseline": report["baseline"],
        "settings": {k: v for k, v in report["settings"].items() if k != "startup"},
        "worker": report["worker"],
    }


def check_controls(reports):
    first = reference(next(iter(reports.values())))
    if first["baseline"] != "muse-inference serve" or first["settings"]["command"] != [
        "muse-inference",
        "serve",
    ]:
        raise ValueError("Expected the first-party Mac launcher with no flags")
    for key, report in reports.items():
        if reference(report) != first:
            raise ValueError(f"Changed standard configuration or package in {key}")
    return first


def boundary(row):
    if not (
        row["prompt"] == 262016
        and row["tokens"] == 128
        and 250000 <= row["cached"] < row["prompt"]
        and row["correct"]
    ):
        raise ValueError("Missing a verified full-capacity reply")
    return {k: row[k] for k in ("prompt", "cached", "tokens")}


def summarize(group):
    result = {
        k: group[k]
        for k in (
            "matched_inputs",
            "elapsed_ratio",
            "generation_ratio",
            "both_passed",
            "elapsed_ratio_on_successes",
            "m1_finished_sooner",
            "median_case_ratio",
            "same_text",
        )
        if k in group
    }
    for name in ("muse", "m1"):
        details = group[name]
        outcome = group.get(name + "_correct")
        result[name] = {
            **{
                k: details[k]
                for k in (
                    "elapsed",
                    "median_elapsed",
                    "median_first",
                    "median_visible",
                    "visible_answers",
                    "tokens",
                    "generated_tps",
                    "reasoning_characters",
                    "failed",
                    "hits",
                    "possible",
                )
                if k in details
            },
            "cases": len(details["cases"]),
            "limited": sum(r in ("length", "limit") for r in details["finishes"]),
            "passed": int(outcome) if outcome is not None else details.get("passed"),
            "scored": 1 if outcome is not None else details.get("scored"),
        }
    return result


def detail(pack, left, right, matched):
    """Export all measured response pairs, with no generated text in the CSV."""
    if left["case"] != right["case"] or left["budget"] != right["budget"]:
        raise ValueError("Different cases or reply budgets")
    entry = dict(
        suite=pack,
        case=left["case"],
        matched_token_ids=matched,
        reply_cap=left["budget"] if left["budget"] is not None else "server default",
        meta_effort=left["requested_effort"] or "default (xhigh)",
        m1_effort=right["requested_effort"] or "default (off)",
    )
    for column, key in [
        ("prompt", "prompt"),
        ("cached", "cached"),
        ("generated", "tokens"),
        ("reasoning_characters", "reason_chars"),
        ("first_s", "ttft"),
        ("visible_s", "visible"),
        ("elapsed_s", "elapsed"),
        ("generated_per_second", "tps"),
        ("finish", "finish"),
        ("correct", "correct"),
    ]:
        for who, response in [("meta", left), ("m1", right)]:
            value = response.get(key)
            entry[f"{who}_{column}"] = round(value, 6) if isinstance(value, float) else value
    entry["meta_minus_m1_s"] = round(left["elapsed"] - right["elapsed"], 6)
    entry["meta_over_m1_time"] = round(left["elapsed"] / right["elapsed"], 6)
    for who, response in [("meta", left), ("m1", right)]:
        # A response that exhausted the budget before any text appeared
        # has no first-visible timestamp or defined hidden-to-visible gap.
        entry[f"{who}_first_to_visible_s"] = (
            round(response["visible"] - response["ttft"], 6)
            if response["visible"] is not None
            else None
        )
    return entry


def pairs(base, reports):
    for pack, report in reports.items():
        control = native_jobs.CONTROL.get(pack, pack)
        stock = base if control == "native" else base / control
        tuned = base if pack == "native" else base / pack
        a, b = verify.load(stock / "vanilla.jsonl"), verify.load(tuned / "m1.jsonl")
        matched = report["matched_inputs"] if pack in PROBES else report["matched"]
        for left, right in zip(a, b, strict=True):
            if left["case"] == "warm":
                continue
            yield detail(pack, left, right, left["case"] in matched)


def native(folder, outputs):
    base = folder / "muse"
    reports = {}
    groups = {}
    memory = {}
    for pack in (*PROBES, *PACKS):
        root = base if pack == "native" else base / pack
        if pack in PROBES:
            observed = verify_muse.report(root, PROBES[pack])
        else:
            observed = verify_jobs.report(base, pack, native_jobs.SIZE)
        outputs[root / "report.json"] = observed
        reports[pack] = observed
        groups[pack] = {k: summarize(v) for k, v in observed["groups"].items()}
        memory[pack] = observed["memory"]
    control = check_controls(reports)
    muse.validate(control["settings"])
    details = list(pairs(base, reports))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(details[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(details)
    outputs[base / "comparisons.csv"] = buf.getvalue()
    return dict(
        **control,
        paired_requests=len(details),
        recorded_meta_requests=sum(r["suite"] not in native_jobs.CONTROL for r in details),
        tuned_source=fingerprint(ROOT / "runtime"),
        tuned_profile=json.loads((ROOT / "profiles.json").read_text())["default"],
        stock_limit=reports["near-limit"]["limit"],
        groups=groups,
        memory=memory,
    )


def installed(folder, outputs):
    import installed_resume
    import prefix_report

    final = folder / "final"
    digest = fingerprint(ROOT / "runtime")
    paired = verify.compare(folder, 8, 21, "long")
    checkpoint = verify.compare(folder, 8, 21, "long", checkpoint=True)
    assert paired["sources"]["m1"] == digest
    assert paired["sources"]["meta"] == checkpoint["sources"]["meta"]
    rows = verify.audit(final / "m1-256k.jsonl", "m1", digest)
    assert all(r["profile"] == "installed" for r in rows.values())
    checks = verify.installed(final, digest)
    checks["windows"] = [boundary(rows[name]) for name in ("unmodified262144", "capacity262144")]
    checks["source_edits"] = verify.source_edits(final, digest)
    details = list(prefix_report.replay(final))
    checks["prefix_reuse"] = prefix_report.summary(details)
    checks["restore"] = installed_resume.verify(final / "restore.jsonl", final / "restore.log")
    if (final / "recall.jsonl").is_file():
        import lookup_guidance

        checks["recall"] = lookup_guidance.verify(final / "recall.jsonl")
        outputs[final / "recall.json"] = checks["recall"]
    retry = verify.audit(final / "m1-retry.jsonl", "m1", digest)["interrupted_retry"]
    assert retry["correct"] and 512 <= retry["cached"] < retry["prompt"] - 1
    assert retry["content"].strip() == " ".join(retry["answers"])
    checks["retry"] = {k: retry[k] for k in ("prompt", "cached", "correct")}
    qa = verify.audit(final / "m1-qa.jsonl", "m1", digest)
    checks["quality"] = verify.quality(qa)
    assert checks["quality"]["scored"] == 31
    for label, data in [("gguf", paired), ("installed", checks), ("restore", checks["restore"])]:
        outputs[final / (label + ".json")] = data
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(["tokens", "vanilla_gguf_seconds", "checkpoint_seconds", "m1_seconds"])
    for a, b in zip(trajectory.compare(folder, True), trajectory.compare(folder), strict=True):
        assert a[:2] == b[:2]
        table.writerow([*a, b[2]])
    outputs[final / "trajectory.csv"] = buf.getvalue()
    outputs[final / "prefix-reuse.jsonl"] = "".join(json.dumps(row) + "\n" for row in details)
    return dict(gguf=paired["long"], checkpoint_gguf=checkpoint["long"], installed_checks=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--only", choices=("native", "installed", "all"), default="all")
    p.add_argument(
        "--write", action="store_true", help="Save regenerated reports, leaving raw data alone"
    )
    opt = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    result, outputs = {}, {}
    if opt.only in ("native", "all"):
        result["mac"] = native(opt.results, outputs)
    if opt.only in ("installed", "all"):
        result.update(installed(opt.results, outputs))
    if opt.write:
        if opt.only == "all":
            outputs[opt.results / "final/scorecard.json"] = result
        for path, value in outputs.items():
            path.write_text(
                value
                if isinstance(value, str)
                else json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
        print("Verified and wrote", len(outputs), "derived reports in", opt.results)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
