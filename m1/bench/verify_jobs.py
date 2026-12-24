"""Audit task quality, emitted content, cache reuse and native client time."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from analyze import load
import muse
import native_jobs as jobs
from run import ROOT, fingerprint
from verify import memory, quality
from verify_muse import summarize


def match(left, right, obs, pack):
    if not all(left[k] == right[k] for k in ("case", "budget", "messages_sha256")):
        raise ValueError("Client prompts or reply budgets differ")
    if (
        left["case"] != obs["case"]
        or left["prompt"] != obs["muse_tokens"]
        or right["prompt"] != obs["m1_tokens"]
    ):
        raise ValueError(
            f"Worker token totals disagree with rendered input for {obs['case']}"
        )
    same = obs["muse_sha256"] == obs["m1_sha256"]
    if not same and pack not in jobs.MATCHED and pack not in jobs.EFFORTS:
        raise ValueError(f"Different prompt token IDs in {obs['case']}")
    return same


def rendered(pack, size):
    from native_prompts import pairs

    yield from pairs(
        list(jobs.cases("muse", pack, size)), list(jobs.cases("m1", pack, size))
    )


def checked(folder, engine, pack, size, *, options=None):
    stock = engine == "muse"
    filename = "vanilla" if stock else "m1"
    expected_pack = jobs.CONTROL.get(pack, pack) if stock else pack
    rows = {}
    settings = None
    for r, (k, msgs, cap, extra, tags) in zip(
        load(folder / f"{filename}.jsonl"), jobs.cases(engine, pack, size), strict=True
    ):
        assert r["pack"] == expected_pack and r["profile"] == engine
        assert r["case"] == k and k not in rows
        assert r["budget"] == cap and 0 < r["tokens"] <= (16384 if cap is None else cap)
        assert r["messages_sha256"] == jobs.messages_digest(msgs)
        assert r["sha256"] == hashlib.sha256(r["content"].encode()).hexdigest()
        assert r["requested_effort"] == extra.get("reasoning_effort")
        assert 0 < r["ttft"] <= r["elapsed"] and 0 <= r["cached"] <= r["prompt"]
        assert r["visible"] is None or r["ttft"] <= r["visible"] <= r["elapsed"]
        assert math.isclose(
            r["tps"],
            (r["tokens"] - 1) / max(1e-6, r["elapsed"] - r["ttft"]),
            rel_tol=1e-6,
        )
        assert all(r[x] == v for x, v in tags.items())
        checked_tags = jobs.score(r)
        assert set(checked_tags) == (set(r) & {"correct", "hits"})
        assert all(r[x] == v for x, v in checked_tags.items())
        if settings is None:
            settings, source = r["settings"], r["source"]
            if stock:
                muse.validate(settings)
                assert settings["artifacts"]["wheel"] == source
                assert settings["artifacts"]["version"] == muse.RELEASE
            else:
                assert settings == json.loads((ROOT / "profiles.json").read_text())[
                    "default"
                ] | (options or {})
                assert source == fingerprint(ROOT / "runtime")
        assert source == r["source"] and settings == r["settings"]
        rows[k] = r
    return rows


def group(k):
    for key, prefix in [
        ("writing", "long_write_"),
        ("lookups", "long_lookup_"),
        ("coding", "coding_"),
        ("refactors", "refactor_"),
    ]:
        if k.startswith(prefix):
            return key
    if k.startswith("edit_"):
        return "edit_" + k.split("_")[-1]
    if k.endswith(("_switch", "_again")):
        return "switches"
    if k in ("title", "status", "label"):
        return "interruptions"
    return k


def metrics(rows):
    scores = quality({r["case"]: r for r in rows})
    return dict(
        **summarize(rows),
        **scores,
        median_elapsed=median(r["elapsed"] for r in rows),
        hits=sum(r.get("hits", 0) for r in rows),
        possible=sum(len(r.get("answers", [])) for r in rows),
    )


def paired_scores(left, right):
    ratios = []
    successes = []
    for a, b in zip(left, right, strict=True):
        if a["case"] != b["case"]:
            raise ValueError("Different scoring order")
        ratios.append(a["elapsed"] / b["elapsed"])
        if a.get("correct") and b.get("correct"):
            successes.append((a, b))
    meta = sum(a["elapsed"] for a, b in successes)
    m1 = sum(b["elapsed"] for a, b in successes)
    return dict(
        both_passed=[a["case"] for a, b in successes],
        elapsed_ratio_on_successes=meta / m1 if successes else None,
        m1_finished_sooner=sum(r > 1 for r in ratios),
        faster_and_both_passed=sum(a["elapsed"] > b["elapsed"] for a, b in successes),
        median_case_ratio=median(ratios),
    )


def report(base, pack, size):
    vanilla = base / jobs.CONTROL.get(pack, pack)
    challenger = base / pack
    a = checked(vanilla, "muse", pack, size)
    b = checked(challenger, "m1", pack, size)
    common = []
    grouped = defaultdict(list)
    assert list(a) == list(b)
    for key, obs in zip(a, load(challenger / "prompts.jsonl"), strict=True):
        same = match(a[key], b[key], obs, pack)
        if key == "warm":
            continue
        if same:
            common.append(key)
        grouped[group(key)].append(key)
        grouped["session"].append(key)
        if key.startswith("edit_"):
            grouped["edits"].append(key)
    result = dict(
        baseline="muse-inference serve",
        worker=muse.worker_config((vanilla / "vanilla.log").read_text()),
        settings=a["warm"]["settings"],
        pack=pack,
        matched=common,
        inputs=len(a) - 1,
        memory=dict(
            muse=memory(vanilla / "vanilla-host.jsonl"),
            m1=memory(challenger / "m1-host.jsonl"),
        ),
        groups={},
    )
    for label, keys in grouped.items():
        left, right = ([side[k] for k in keys] for side in (a, b))
        x, y = metrics(left), metrics(right)
        out = dict(
            muse=x,
            m1=y,
            elapsed_ratio=x["elapsed"] / y["elapsed"],
            matched_inputs=all(k in common for k in keys),
            equal_output_tokens=[r["tokens"] for r in left]
            == [r["tokens"] for r in right],
            same_text=sum(a[k]["content"] == b[k]["content"] for k in keys),
            **paired_scores(left, right),
        )
        if out["matched_inputs"] and out["equal_output_tokens"] and x["generated_tps"]:
            out["generation_ratio"] = y["generated_tps"] / x["generated_tps"]
        result["groups"][label] = out
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", choices=jobs.PACKS)
    p.add_argument("--base", type=Path, default=ROOT / "results/muse")
    p.add_argument("--size", type=int, default=jobs.SIZE)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if a.render:
        for r in rendered(a.pack, a.size):
            print(json.dumps(r))
    else:
        print(json.dumps(report(a.base, a.pack, a.size), indent=2))
