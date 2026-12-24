"""An allowlist of reproducible observations, separated from machine-specific logs."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

ENGINES = ("meta", "bar")
TOOL_SUITES = ("agent", "toolfix")
SUITES = (
    "primary",
    "fix",
    "edits",
    "agent",
    "brief",
    "fixrepair",
    "repair",
    "replica",
    "repeatfix",
    "debug",
    "context",
    "toolfix",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload_hash(body):
    if isinstance(body, str):
        return sha(body.encode())
    return sha(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


def load(path):
    return json.loads(path.read_bytes())


def requests(base, suite):
    for line in (base / "plan" / (suite + ".jsonl")).read_text().splitlines():
        t = json.loads(line)
        for e in ENGINES:
            if e == t.get("for_engine", e):
                yield t, e


def key(suite, t, e, step):
    return suite, t.get("original", t["task"]), e, step


def row_key(row):
    return tuple(row[k] for k in ("suite", "task", "engine", "step"))


def canonical_calls(chunks):
    # Retain only what the parser uses. Strip transient IDs and transport fields.
    if not chunks:
        return []
    if any(c.get("index", 0) != 0 for c in chunks):
        return [
            dict(
                index=c.get("index", 0),
                function={
                    k: c.get("function", {}).get(k) or "" for k in ("name", "arguments")
                },
            )
            for c in chunks
        ]
    return [
        dict(
            index=0,
            function={
                k: "".join(c.get("function", {}).get(k) or "" for c in chunks)
                for k in ("name", "arguments")
            },
        )
    ]


def export(base, phases, folder):
    rows = []
    answers = {}
    for suite in phases:
        for t, e in requests(base, suite):
            suffix = Path(suite) / e / (t["task"].replace("/", "-") + ".json")
            d = load(base / "results" / suffix)
            grade = load(base / "grading" / suffix)
            assert (
                d["engine"] == grade["engine"] == e
                and d["task"] == grade["task"] == t["task"]
            )
            assert (
                d["input_hash"] == t["input_hash"]
                and d["output_hash"] == grade["output_hash"]
            )
            if suite in TOOL_SUITES:
                assert payload_hash(d["calls"]) == d["output_hash"]
            else:
                assert sha(d["content"].encode()) == d["output_hash"]
            expanded = ""
            if suite == "fix" and "fixrepair" in phases:
                extra = load(base / "grading/expandedfix" / e / suffix.name)
                assert extra["output_hash"] == grade["output_hash"]
                expanded = extra["outcome"]
            for step, r in d.get("calls", {"answer": d}).items():
                content = (
                    r["content"] if step == "answer" else canonical_calls(r["tools"])
                )
                h = payload_hash(content)
                answers[h] = content
                outcome = (
                    "pass"
                    if step == "read" and "edit" in d["calls"]
                    else grade["outcome"]
                )
                assert outcome != "infrastructure"
                rows.append(
                    dict(
                        suite=suite,
                        task=t.get("original", t["task"]),
                        engine=e,
                        step=step,
                        outcome=outcome,
                        expanded=expanded,
                        batch=t["batch"],
                        order=t["index"],
                        group=t.get("project", t["task"].split("/")[0])
                        if "original" not in t
                        else t["original"].split("/")[0],
                        prompt=r["prompt"],
                        cached=r["cached"],
                        tokens=r["tokens"],
                        finish=r["finish"],
                        ttft=r["ttft"],
                        seconds=r["elapsed"],
                        input_sha256=t["input_hash"],
                        output_sha256=h,
                        source_positions=" ".join(
                            str(v) for v in t.get("positions", {}).values()
                        ),
                    )
                )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "attempts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    packed = json.dumps(
        answers, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()
    (folder / "answers.json.gz").write_bytes(gzip.compress(packed, mtime=0))
    return rows


def read_archive(folder):
    with (folder / "attempts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    answers = json.loads(gzip.decompress((folder / "answers.json.gz").read_bytes()))
    if len(rows) != len(set(map(row_key, rows))):
        raise ValueError("Duplicate recorded request")
    if set(answers) != {r["output_sha256"] for r in rows}:
        raise ValueError("Recorded answers do not match the request list")
    for h, body in answers.items():
        if payload_hash(body) != h:
            raise ValueError(f"Wrong answer digest {h}")
    return rows, answers


class Replay:
    """Reconstitute only the request fields needed by the graders and exporter."""

    def __init__(self, folder):
        rows, self.answers = read_archive(folder)
        self.rows = {row_key(r): r for r in rows}

    def response(self, suite, t, e):
        from native import H

        result = dict(engine=e, task=t["task"], input_hash=t["input_hash"])
        calls = {}
        for step in ("read", "edit") if suite in TOOL_SUITES else ("answer",):
            k = key(suite, t, e, step)
            r = self.rows[k]
            if (
                t["input_hash"] != r["input_sha256"]
                or int(r["batch"]) != t["batch"]
                or int(r["order"]) != t["index"]
            ):
                raise ValueError(
                    f"Different input or task order for {k}. See reproduction notes."
                )
            observation = dict(
                finish=r["finish"],
                prompt=int(r["prompt"]),
                cached=int(r["cached"]),
                tokens=int(r["tokens"]),
                elapsed=float(r["seconds"]),
                ttft=float(r["ttft"]),
            )
            body = self.answers[r["output_sha256"]]
            if step == "answer":
                assert observation["prompt"] == t["tokens"] and isinstance(body, str)
                return dict(
                    result,
                    **observation,
                    content=body,
                    budget=t["budget"],
                    output_hash=r["output_sha256"],
                )
            assert isinstance(body, list)
            calls[step] = dict(observation, tools=body)
            if step == "read" and r["outcome"] != "pass":
                break
        return dict(result, calls=calls, output_hash=H(calls))

    def materialize(self, base, suite):
        from grade import save, sid

        seen = set()
        for t, e in requests(base, suite):
            d = self.response(suite, t, e)
            seen.update(
                key(suite, t, e, step) for step in d.get("calls", {"answer": d})
            )
            save(base / "results" / suite / e / (sid(t["task"]) + ".json"), d)
        if seen != {k for k in self.rows if k[0] == suite}:
            raise ValueError(f"Different task set for {suite}. Check the prior grades.")
