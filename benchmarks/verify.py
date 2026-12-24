"""Recompute the published comparisons from CSV. Python 3.10+ and no other dependencies."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
ENGINES = ("meta", "m5", "bar-ref", "bar")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def close(a, b, label, tol=1e-6):
    require(
        math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-9),
        f"{label} differs, got {a}, expected {b}",
    )


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_sources():
    manifest = json.loads((HERE / "manifest.json").read_text())
    files = {ROOT / "m5/runtime" / n: v for n, v in manifest["tuned"].items()}
    files.update(
        {
            ROOT / "m5/profiles.json": manifest["profiles"],
            HERE / "original/bench.py": manifest["bench_sha256"],
            HERE / "limit-only.patch": manifest["context_patch"],
            HERE / "fixtures/compare.py.txt": manifest["compare_fixture"],
            ROOT / "llama/m5.patch": manifest["llama_patch"],
        }
    )
    for f, expected in files.items():
        require(hashlib.sha256(f.read_bytes()).hexdigest() == expected, f"Source changed: {f.name}")
    doc = (HERE / "original/docs/notes.md").read_text()
    for kind, end in [
        ("standard", "| Prefix tokens"),
        ("long", "### Earlier speculative decoding comparison"),
    ]:
        text = doc[doc.index("Each target KV head") : doc.index(end)].strip()
        require(
            hashlib.sha256(text.encode()).hexdigest() == manifest["passages"][kind],
            f"Changed {kind} passage",
        )


def grouped(rows, limit):
    trials = defaultdict(dict)
    for r in rows:
        label, case = r["label"], r["case"]
        require(case not in trials[label], f"Duplicate {label}/{case}")
        require(
            0 <= int(r["cached"]) < int(r["prompt"])
            and 0 < int(r["tokens"]) <= limit - int(r["prompt"]),
            f"Invalid context use {label}/{case}",
        )
        first, elapsed = float(r["ttft"]), float(r["elapsed"])
        require(0 < first <= elapsed and math.isfinite(elapsed), f"Invalid timing {label}/{case}")
        if r["kind"] != "friend":
            close((int(r["tokens"]) - 1) / max(1e-6, elapsed - first), r["tps"], label)
        trials[label][case] = r
    return trials


def wall(trial, names=None):
    return sum(float(trial[k]["elapsed"]) for k in (names or trial))


def check_mixed(trial):
    require(
        list(trial) == ["fresh2048", "follow2048", "code", "prose"], "Incomplete mixed sequence"
    )
    fresh = trial["fresh2048"]
    require(fresh["exact"] == "True" and fresh["cached"] == "0", "Fresh retrieval failed")
    require(
        all(int(trial[k]["tokens"]) == 128 for k in ("follow2048", "code", "prose")),
        "Different generation budgets",
    )


def check64():
    tables = {n: records(f"64k/{n}.csv") for n in ("friend", "mixed", "additional", "pairs")}
    runs = grouped(tables["friend"] + tables["mixed"] + tables["additional"], 65536)
    require(len(runs) == 70 and len(tables["pairs"]) == 16, "Incomplete 64K results")
    for suite, cases in [
        ("friend", ["python", "js", "prose", "copy"]),
        ("mixed", ["fresh2048", "follow2048", "code", "prose"]),
    ]:
        rows = [p for p in tables["pairs"] if p["suite"] == suite]
        first = [p["first"] for p in rows]
        require(
            len(rows) == 8
            and first.count("original") == 4
            and all(x != y for x, y in zip(first, first[1:])),
            "Unbalanced pairs",
        )
        samples = defaultdict(list)
        for p in rows:
            n = int(p["run"])
            ref = runs[f"{suite}-original-{n:02}"]
            for role in ("original", "tuned", "ordered"):
                trial = runs[f"{suite}-{role}-{n:02}"]
                if suite == "mixed":
                    check_mixed(trial)
                    require(
                        all(trial[k]["request_sha256"] == ref[k]["request_sha256"] for k in cases),
                        "Different mixed inputs",
                    )
                else:
                    require(list(trial) == cases + ["long", "repeat"], "Missing upstream tasks")
                    require(
                        all(
                            trial[k]["sha256"] == ref[k]["sha256"]
                            for k in ("python", "js", "copy", "long", "repeat")
                        ),
                        "Code or copy differs",
                    )
                if role == "ordered":
                    require(
                        all(trial[k]["sha256"] == ref[k]["sha256"] for k in cases),
                        "Reference-order mismatch",
                    )
                samples[role].append(wall(trial, cases))
                if role != "ordered":
                    close(samples[role][-1], p[role + "_s"], suite)
            close(samples["original"][-1] / samples["tuned"][-1], p["speedup"], suite)
        a, b, c = [median(samples[k]) for k in ("original", "tuned", "ordered")]
        wins = sum(x > y for x, y in zip(samples["original"], samples["tuned"]))
        print(
            f"64K {suite:9} {a:.3f} -> {b:.3f} s  {a / b:.2f}x  {wins}/8 wins  reference order {c:.3f} s"
        )
    code_pair = [
        median(wall(runs[f"friend-{role}-{n:02}"], ["python", "js"]) for n in range(1, 9))
        for role in ("original", "tuned")
    ]
    close(code_pair[0], 5.045, "Python+JS original")
    close(code_pair[1], 2.275, "Python+JS M5")
    reduction = 100 * (1 - code_pair[1] / code_pair[0])
    print(
        f"64K Python+JS  {code_pair[0]:.3f} -> {code_pair[1]:.3f} s  {reduction:.1f}% less time, 16/16 matching"
    )
    for case in ("python", "js", "prose", "copy", "long", "repeat"):
        a, b = [
            median(
                float(r["tps"]) for r in tables["friend"] if r["role"] == k and r["case"] == case
            )
            for k in ("original", "tuned")
        ]
        print(f"    {case:9} {a:.1f} -> {b:.1f} tok/s  {b / a:.2f}x")
    scores = []
    for role in ("original", "tuned", "ordered"):
        trial = runs[f"checks-{role}-37"]
        scores.append({k: r["correct"] for k, r in trial.items() if r["correct"]})
        require(
            len(scores[-1]) == 31 and list(scores[-1].values()).count("True") == 28, "Quality count"
        )
        rows = runs[f"writing-{role}-00"]
        require(
            len(rows) == 8 and all(r["tokens"] == "192" for r in rows.values()),
            "Wrong writing length",
        )
        if role == "ordered":
            require(
                all(
                    r["sha256"] == runs["writing-original-00"][k]["sha256"] for k, r in rows.items()
                ),
                "Reference-order code mismatch",
            )
    require(scores[0] == scores[1] == scores[2], "Quality outcomes changed")
    a, b = runs["deep-original-13"], runs["deep-tuned-13"]
    require(len(a) == len(b) == 4 and a.keys() == b.keys(), "Missing near-full test")
    for k, r in a.items():
        require(r["ids"] and r["ids"] == b[k]["ids"], "Near-full input mismatch")
        if not k.startswith("follow"):
            require(
                r["sha256"] == b[k]["sha256"] and r["correct"] == b[k]["correct"] == "True",
                "Different near-full answer",
            )
        x, y = float(r["elapsed"]), float(b[k]["elapsed"])
        print(f"    {k:23} {x:.2f} -> {y:.2f} s  {x / y:.2f}x")


def check256():
    rows = records("256k/requests.csv")
    runs = grouped(rows, 262144)
    totals = records("256k/mixed.csv")
    require(len(runs) == 78 and len(totals) == 32, "Incomplete 256K sample")
    for r in totals:
        trial = runs[r["label"]]
        check_mixed(trial)
        close(wall(trial), r["seconds"], r["label"])
        stock = runs["final-meta-s" + r["seed"]]
        require(
            all(t["ids"] and t["ids"] == stock[k]["ids"] for k, t in trial.items()),
            "Mixed input IDs differ",
        )
    answers = {}
    for engine in ENGINES:
        selected = [r for r in totals if r["engine"] == engine]
        require(sorted(int(r["seed"]) for r in selected) == list(range(21, 29)), "Mixed seeds")
        mixed = median(float(r["seconds"]) for r in selected)
        long = runs[f"long-{engine}"]
        first, reply = long["fresh258048"], long["follow258048"]
        require(
            (first["prompt"], reply["prompt"], reply["tokens"]) == ("258049", "258111", "128"),
            "Unexpected long request",
        )
        if engine in ("bar", "m5"):
            for edit in ("lateedit_tail258048", "lateedit_earlier258048"):
                require(long[edit]["correct"] == "True", "Failed long edit")
        for k in ("fresh258048", "follow258048"):
            require(
                long[k]["ids"] == runs["long-meta"][k]["ids"], f"Unequal 258K inputs on {engine}"
            )
        require(
            first["exact"] == "True" and first["cached"] == "0" and reply["cached"] == "258064",
            "Different long retrieval or reuse",
        )
        code = list(runs[f"writing-{engine}"].values())
        require(len(code) == 8 and all(r["tokens"] == "192" for r in code), "Code length mismatch")
        rate = sum(int(r["tokens"]) - 1 for r in code) / sum(
            float(r["elapsed"]) - float(r["ttft"]) for r in code
        )
        checks = [r for r in runs[f"quality-{engine}"].values() if r["correct"]]
        require(len(checks) == 31, "Incomplete quality data")
        passed = sum(r["correct"] == "True" for r in checks)
        answers[engine] = {r["case"]: r["correct"] for r in checks}
        require(passed == (28 if engine.startswith("bar") else 29), "Changed task outcome")
        print(
            f"256K {engine:7}  mixed {mixed:.2f} s  new code {rate:.1f} tok/s  "
            f"258K first {float(first['ttft']):.1f} s  follow {float(reply['elapsed']):.2f} s  "
            f"decode {float(reply['tps']):.2f} tok/s  checks {passed}/31"
        )
    require(
        answers["bar"] == answers["bar-ref"] and answers["meta"] == answers["m5"],
        "Changed individual checks",
    )
    require(
        runs["long-meta"]["follow258048"]["sha256"] == runs["long-m5"]["follow258048"]["sha256"],
        "Unequal GGUF answers",
    )


def check_steps():
    trials = grouped(records("experiments/trials.csv"), 262144)
    steps = records("experiments/impact.csv")
    require(len(steps) == 18 and len(trials) == 96, "Incomplete ablations")
    ablations = set()
    for step in steps:
        deltas, pct = [], []
        for seed in range(41, 45):
            a, b = [trials[step[k].replace("*", str(seed))] for k in ("before", "after")]
            ablations.update(x["fresh2048"]["label"] for x in (a, b))
            check_mixed(a)
            check_mixed(b)
            require(all(a[k]["ids"] == b[k]["ids"] for k in a), "Different step inputs")
            deltas.append(wall(a) - wall(b))
            pct.append(100 * deltas[-1] / wall(a))
        close(median(deltas), step["saved_s"], step["name"])
        close(median(pct), step["saved_pct"], step["name"])
        require(sum(d > 0 for d in deltas) == int(step["wins"]), "Different win count")
    require(len(ablations) == 80, "Missing paired trials")
    print("Verified 18 steps from 80 ablation trials.")
    flag = json.loads((DATA / "experiments/flag-only.json").read_text())
    series = []
    for seed in range(91, 95):
        left, right = [trials[f"flag-only-{draft}-s{seed}"] for draft in (15, 7)]
        for sample in (left, right):
            check_mixed(sample)
        require(
            all(
                left[k]["ids"] == right[k]["ids"] and left[k]["sha256"] == right[k]["sha256"]
                for k in left
            ),
            "Different stock outputs",
        )
        require(wall(left) > wall(right), "Stock flag result changed")
        series.append((wall(left), wall(right)))
    for pair, key in zip(zip(*series), ("before_s", "after_s")):
        close(median(pair), flag[key], key)
    ref = grouped(records("256k/requests.csv"), 262144)
    order = json.loads((DATA / "experiments/confirm-order-unrolled.json").read_text())
    optional = []
    for seed in range(21, 29):
        role = trials[f"confirm-order-unrolled-s{seed}"]
        base = ref[f"final-bar-ref-s{seed}"]
        check_mixed(role)
        require(
            all(
                role[k]["ids"] == base[k]["ids"] and role[k]["sha256"] == base[k]["sha256"]
                for k in base
            ),
            "Ordered mismatch",
        )
        optional.append(wall(role))
    close(median(optional), order["seconds"], "Reference order")
    print("Verified 16 stock single-flag answers and 32 reference-order mixed answers.")


if __name__ == "__main__":
    check_sources()
    check64()
    check256()
    check_steps()
