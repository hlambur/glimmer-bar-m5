"""Paired task counts and request costs. No model code is executed here."""

import math
import statistics as st
from collections import defaultdict, Counter
from recordings import ENGINES as engines, SUITES, TOOL_SUITES, load, read_archive, sha

DRAWS = 200_000
SEED = 919673


def distribution(counts):
    n = sum(counts.values())
    a = counts[1]
    b = counts[-1]
    m = a + b
    pval = (
        1.0
        if m == 0
        else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(a, b) + 1)) / (2**m))
    )
    return dict(n=n, bar_only=a, meta_only=b, paired_p=pval, delta_pp=100 * (a - b) / n)


def compare(rows, metric="pass_all", ci=True):
    assert rows
    strata = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        diff = int(row["bar"][metric]) - int(row["meta"][metric])
        counts[diff] += 1
        strata[row["group"]][diff] += 1
    stats = distribution(counts)
    n = stats["n"]
    both = [r for r in rows if all(r[e][metric] for e in engines)]
    stats["both"] = len(both)
    stats["neither"] = n - stats["both"] - stats["bar_only"] - stats["meta_only"]
    if ci and stats["bar_only"] + stats["meta_only"] > 0:
        import numpy as np

        rng = np.random.default_rng(SEED)
        draws = np.zeros(DRAWS, dtype=np.int32)
        for k, d in sorted(strata.items()):
            size = sum(d.values())
            z = rng.multinomial(size, np.array([d[1], d[-1], d[0]]) / size, size=DRAWS)
            draws += z[:, 0] - z[:, 1]
        stats["ci_pp"] = [
            float(x) * 100 / n for x in np.quantile(draws, [0.025, 0.975])
        ]
    else:
        stats["ci_pp"] = None
    stats["identical"] = sum(
        r["bar"]["d"]["content"] == r["meta"]["d"]["content"] for r in rows
    )
    stats["n_quality_diff"] = sum(r["bar"][metric] != r["meta"][metric] for r in rows)
    assert stats["n_quality_diff"] == stats["bar_only"] + stats["meta_only"]
    for e in engines:
        ok = sum(r[e][metric] for r in rows)
        assert ok == stats["both"] + stats[e + "_only"]
        elapsed = sum(r[e]["seconds"] for r in rows)
        answer_tokens = sum(r[e]["tokens"] for r in rows)
        times = [r[e]["seconds"] for r in rows]
        s = dict(
            solved=ok,
            pct=100 * ok / n,
            requests=sum(r[e].get("requests", 1) for r in rows),
            seconds=elapsed,
            correct_per_hour=3600 * ok / elapsed,
            seconds_per_correct=elapsed / ok if ok else None,
            median_seconds=st.median(times),
            p95_seconds=st.quantiles(times, n=100, method="inclusive")[94]
            if len(times) > 1
            else times[0],
            both_seconds=sum(r[e]["seconds"] for r in both),
            tokens=answer_tokens,
            truncations=sum(
                r[e]["g"]["outcome"] == "base/Length"
                or r[e]["g"]["outcome"] == "Length"
                for r in rows
            ),
            outcomes=dict(Counter(r[e]["g"]["outcome"] for r in rows)),
            repairs_passed=sum("first" in r[e] and r[e][metric] for r in rows),
        )
        stats[e] = s
    stats["time_ratio"] = stats["meta"]["seconds"] / stats["bar"]["seconds"]
    stats["productivity_ratio"] = (
        stats["bar"]["correct_per_hour"] / stats["meta"]["correct_per_hour"]
        if stats["meta"]["solved"]
        else None
    )
    stats["both_ratio"] = (
        stats["meta"]["both_seconds"] / stats["bar"]["both_seconds"] if both else None
    )
    stats["median_both_ratio"] = (
        st.median(r["meta"]["seconds"] / r["bar"]["seconds"] for r in both)
        if both
        else None
    )
    stats["median_pair_ratio"] = st.median(
        r["meta"]["seconds"] / r["bar"]["seconds"] for r in rows
    )
    return stats


def require(ok, why):
    if not ok:
        raise ValueError(why)


def all_pairs(rows):
    by_task = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        s, task, e, step = (row[k] for k in ("suite", "task", "engine", "step"))
        require(
            s in SUITES and e in engines and step in ("answer", "read", "edit"),
            "Unknown request",
        )
        require(row["outcome"] != "infrastructure", f"Incomplete run at {task}")
        seconds = float(row["seconds"])
        require(
            math.isfinite(seconds)
            and 0 <= float(row["ttft"]) <= seconds
            and seconds > 0,
            task,
        )
        require(0 <= int(row["cached"]) <= int(row["prompt"]), task)
        require(0 < int(row["tokens"]) <= (384 if step == "read" else 2048), task)
        require(int(row["prompt"]) + int(row["tokens"]) <= 262144, task)
        group = by_task[s][task].setdefault(e, {})
        require(step not in group, f"Duplicate input {task} {e} {step}")
        group[step] = row

    def item(s, steps):
        if s in TOOL_SUITES:
            require("read" in steps and "answer" not in steps, s)
            require(
                ("edit" in steps) == (steps["read"]["outcome"] == "pass"),
                "Unexpected edit",
            )
            last = steps.get("edit", steps["read"])
            require(
                all(x["input_sha256"] == last["input_sha256"] for x in steps.values()),
                s,
            )
        else:
            require(set(steps) == {"answer"}, s)
            last = steps["answer"]
        outcome = last["outcome"]
        return dict(
            pass_all=outcome == "pass",
            base=not outcome.startswith("base/"),
            seconds=sum(float(x["seconds"]) for x in steps.values()),
            requests=len(steps),
            tokens=sum(int(x["tokens"]) for x in steps.values()),
            g=dict(outcome=outcome),
            d=dict(content=last["output_sha256"]),
            last=last,
        )

    result = {}
    for s, tasks in by_task.items():
        if s in ("repair", "fixrepair"):
            continue
        out = []
        for key, attempts in tasks.items():
            require(set(attempts) == set(engines), f"Missing pair {s} {key}")
            r = {e: item(s, a) for e, a in attempts.items()}
            m, b = (r[e]["last"] for e in engines)
            for k in ("input_sha256", "group", "batch", "order", "source_positions"):
                require(m[k] == b[k], f"Different {k} on {key}")
            if s not in TOOL_SUITES:
                require(m["prompt"] == b["prompt"], key)
            out.append(dict(r, task=key, group=m["group"]))
        result[s] = out

    for s, extra, view in [
        ("primary", "repair", "after"),
        ("fix", "fixrepair", "fix_after"),
    ]:
        if extra not in by_task:
            continue
        after = []
        used = set()
        for r in result[s]:
            new = dict(r)
            for e in engines:
                current = r[e]
                key = r["task"]
                retry = by_task[extra].get(key, {}).get(e)
                eligible = not current["base" if s == "primary" else "pass_all"]
                require(
                    bool(retry) == eligible,
                    f"Incorrect feedback eligibility on {s} {key} {e}",
                )
                if retry:
                    updated = item(extra, retry)
                    for field in ("seconds", "tokens", "requests"):
                        updated[field] += current[field]
                    new[e] = dict(updated, first=current)
                    used.add((key, e))
                elif s == "fix":
                    outcome = current["last"]["expanded"]
                    require(outcome, "Missing expanded check")
                    new[e] = dict(
                        current, pass_all=outcome == "pass", g=dict(outcome=outcome)
                    )
            after.append(new)
        require(
            used == {(k, e) for k, row in by_task[extra].items() for e in row},
            "Orphan retry",
        )
        result[view] = after
    return result


def analyze(rows, bootstrap):
    pairs = all_pairs(rows)
    report = {}

    def add(name, subset, metric="pass_all", ci=True):
        if subset:
            report[name] = compare(subset, metric, ci=ci and bootstrap)

    for name, subset in pairs.items():
        add(
            name,
            subset,
            ci=name
            in ("primary", "after", "fix", "debug", "edits", "toolfix", "agent"),
        )
    if "primary" in pairs:
        p = pairs["primary"]
        for name in ("HumanEval", "Mbpp"):
            add(name, [r for r in p if r["group"] == name])
        for parity, label in enumerate(("stock_first", "tuned_first")):
            add(label, [r for r in p if int(r["meta"]["last"]["batch"]) % 2 == parity])
        add("basic_tests", p, "base")
        if "after" in pairs:
            add("after_base", pairs["after"], "base")
        add("without_root", [r for r in p if r["task"] != "HumanEval/32"])
        add(
            "no_truncation",
            [
                r
                for r in p
                if all(r[e]["g"]["outcome"] != "base/Length" for e in engines)
            ],
        )
        add(
            "no_shared_timeout",
            [
                r
                for r in p
                if not all("TimeLimit" in r[e]["g"]["outcome"] for e in engines)
            ],
        )
    if "fix" in pairs:
        add("fix_basic", pairs["fix"], "base")
        if all(r[e]["last"]["expanded"] for r in pairs["fix"] for e in engines):
            add(
                "fix_expanded",
                [
                    dict(
                        r,
                        **{
                            e: dict(
                                r[e],
                                pass_all=r[e]["last"]["expanded"] == "pass",
                                g={"outcome": r[e]["last"]["expanded"]},
                            )
                            for e in engines
                        },
                    )
                    for r in pairs["fix"]
                ],
            )
    if "toolfix" in pairs and "agent" in pairs:
        add("tools_combined", pairs["toolfix"] + pairs["agent"], ci=False)
    if "context" in pairs:
        first = [r for r in pairs["context"] if r["meta"]["last"]["order"] == "0"]
        warm = [r for r in pairs["context"] if r["meta"]["last"]["order"] != "0"]
        add("cold", first, ci=False)
        add("follow", warm, ci=False)
        for e in engines:
            a = report["follow"][e]
            a["median_ttft"] = st.median(float(x[e]["last"]["ttft"]) for x in warm)
            a["cached_range"] = [
                f(int(x[e]["last"]["cached"]) for x in warm) for f in (min, max)
            ]
        require(
            {r["task"] for r in pairs["brief"]}
            == {r["task"] for r in pairs["context"]},
            "Different context tasks",
        )
    for s, again in [("primary", "replica"), ("fix", "repeatfix")]:
        if again not in pairs:
            continue
        controls = {r["task"]: r for r in pairs[s]}
        replay = pairs[again]
        changed = {
            k
            for k, r in controls.items()
            if r["meta"]["pass_all"] != r["bar"]["pass_all"]
        }
        require(changed <= {r["task"] for r in replay}, "Missing disagreement")
        for e in engines:
            require(
                all(
                    controls[r["task"]][e]["last"]["input_sha256"]
                    == r[e]["last"]["input_sha256"]
                    for r in replay
                ),
                "Prompt drift",
            )
            report[again][e]["same_response"] = sum(
                controls[r["task"]][e]["d"] == r[e]["d"] for r in replay
            )
    return report


def validate_recording(folder):
    manifest = load(folder / "manifest.json")
    for filename in ("attempts.csv", "answers.json.gz"):
        require(
            sha((folder / filename).read_bytes())
            == manifest["results_sha256"][filename],
            f"{filename} has changed",
        )
    return manifest


def summarize(folder, bootstrap=False, published=True):
    if published:
        manifest = validate_recording(folder)
    rows, answers = read_archive(folder)
    report = analyze(rows, bootstrap)
    if published:
        require(len(rows) == manifest["measured_requests"], "Wrong number of requests")
        blocks = {(r["suite"], r["engine"], r["batch"]) for r in rows}
        require(
            len(blocks) == manifest["server_starts"], "Wrong number of server blocks"
        )
        for name, facts in manifest["checks"].items():
            r = report[name]
            values = [
                r["n"],
                r["meta"]["solved"],
                r["bar"]["solved"],
                r["meta_only"],
                r["bar_only"],
                round(r["meta"]["seconds"], 3),
                round(r["bar"]["seconds"], 3),
            ]
            require(values == facts, f"Totals changed in {name}")
        if bootstrap:
            for name, limits in manifest["intervals"].items():
                require(
                    [round(x, 3) for x in report[name]["ci_pp"]] == limits,
                    f"Interval changed in {name}",
                )
    print(f"{len(rows)} requests. {len(answers)} distinct answer payloads verified.")
    print("Rate is tuned ÷ stock passing solutions per inference hour.")
    print(
        "                         tasks   stock   tuned   stock s  tuned s     rate   tuned − stock (pp)"
    )
    for key, r in report.items():
        stock, tuned = r["meta"], r["bar"]
        ratio = r["productivity_ratio"]
        ci = r["ci_pp"]
        interval = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
        speed = f"{ratio:.2f}x" if ratio is not None else "n/a"
        print(
            f"{key:23} {r['n']:6} {stock['solved']:7} {tuned['solved']:7} {stock['seconds']:9.2f} {tuned['seconds']:8.2f} {speed:>8} {r['delta_pp']:+6.2f}{interval}"
        )
    if "primary" in report:
        p = report["primary"]
        print(
            f"\nFirst attempts  ·  {p['both']} both passed  ·  {p['neither']} both failed  ·  "
            f"{p['meta_only']} stock only  ·  {p['bar_only']} tuned only"
        )
        print(
            f"{p['identical']} identical answers. Exact paired p = {p['paired_p']:.4g}. "
            f"Passing solutions per hour  ·  stock {p['meta']['correct_per_hour']:.1f}  ·  "
            f"tuned {p['bar']['correct_per_hour']:.1f}"
        )
    if "cold" in report and "follow" in report:
        for name, label in (("cold", "first requests"), ("follow", "follow-ups")):
            r = report[name]
            print(
                f"Full snapshot, median time for {r['n']} {label}  ·  "
                f"stock {r['meta']['median_seconds']:.2f} s  ·  "
                f"tuned {r['bar']['median_seconds']:.2f} s"
            )
    return report
