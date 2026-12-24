"""Trusted supervisor. Only the sandboxed worker interprets benchmark/model code."""

import ctypes
import gzip
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter

from paths import BASE as HERE
from paths import SRC

WORK = HERE / "work"
ENV = dict(
    PYTHONHASHSEED="0",
    LC_ALL="C",
    LANG="C",
    PYTHONUTF8="1",
    OPENBLAS_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    OMP_NUM_THREADS="1",
    TZ="UTC",
)
COMMAND = [sys.executable, "-s", "-B", "-P", "-Wignore", str(SRC / "worker.py")]
engines = ("meta", "bar")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sid(task):
    return task.replace("/", "-")


def read(path):
    return json.loads(path.read_text())


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n")
    tmp.replace(path)


def check():
    if sys.platform != "darwin" or not __debug__:
        raise RuntimeError("Grading requires macOS and assertions enabled.")


def identity():
    return digest(
        b"".join(
            (SRC / f).read_bytes()
            for f in ["grade.py", "isolate.py", "worker.py", "oracles.py"]
        )
    )


def problems(suite):
    if suite in ("primary", "repair"):
        tasks = {}
        for file in ["HumanEvalPlus", "MbppPlus"]:
            for d in map(
                json.loads, gzip.open(HERE / "data" / (file + ".jsonl.gz"), "rt")
            ):
                tasks[d["task_id"]] = {
                    k: d[k]
                    for k in (
                        "task_id",
                        "prompt",
                        "entry_point",
                        "canonical_solution",
                        "base_input",
                        "plus_input",
                        "atol",
                    )
                }
        assert len(tasks) == 542
        return tasks
    return {d["task_id"]: d for d in records(HERE / "data" / (suite + ".jsonl"))}


def probe():
    check()
    p = subprocess.run(
        [*COMMAND, "--probe"], cwd=WORK, env=ENV, capture_output=True, timeout=12
    )
    if p.returncode:
        raise RuntimeError(("Failed sandbox", p.returncode, p.stderr[:800]))
    r = json.loads(p.stdout)
    assert set(r) == {"read", "write", "fork", "network-bind", "directory"}
    print("Denied", ", ".join(sorted(r)), "grader", identity()[:16], flush=True)


def worker(q, source):
    # Cap resident memory in addition to OS limits. Never deserialize pickle.
    mem = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    buf = (ctypes.c_uint64 * 32)()
    start = time.monotonic()
    payload = json.dumps(dict(problem=q, source=source), ensure_ascii=True).encode()
    large_range = q["task_id"] == "Mbpp/599"
    cmd = COMMAND + (["--large-range"] if large_range else [])
    max_rss = 2450 if q["task_id"] == "Mbpp/255" else 850
    with subprocess.Popen(
        cmd,
        cwd=WORK,
        env=ENV,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as p:
        while True:
            try:
                out, err = p.communicate(payload, timeout=0.045)
                break
            except subprocess.TimeoutExpired:
                payload = None
                rss = buf[1] if mem(p.pid, 4, 0, buf, ctypes.sizeof(buf)) >= 16 else 0
                if (
                    time.monotonic() - start > (108 if large_range else 27)
                    or rss > max_rss * 1024**2
                ):
                    p.kill()
                    p.communicate()
                    return {"infrastructure": "worker-limit", "rss": rss}
    if p.returncode != 0 or len(out) > 16384:
        return {
            "infrastructure": "worker-error",
            "returncode": p.returncode,
            "stderr": err[:600].decode(errors="replace"),
        }
    try:
        r = json.loads(out)
    except (ValueError, UnicodeDecodeError):
        return {"infrastructure": "worker-protocol"}
    if "infrastructure" in r:
        return r
    for g in ["base", "plus"]:
        assert type(r[g]["ok"]) is bool
        if not r[g]["ok"]:
            break
        assert r[g]["n"] == len(q[g + "_input"])
    return r


def selftest():
    probe()
    q = dict(
        task_id="Control/0",
        entry_point="double",
        canonical_solution="def double(x):return x*2",
        base_input=[[2], [3]],
        plus_input=[[-1], [0]],
        pure=True,
    )
    tests = [
        (q["canonical_solution"], "pass"),
        ("def double(x):return 2*abs(x)", "plus/Mismatch"),
        ("def double(n):return 0", "base/Mismatch"),
        ("def double(x):x =", "base/SyntaxError"),
        ("def other(x):return x", "base/MissingEntry"),
        ("def double(x):return 1/0", "base/ZeroDivisionError"),
        ("import subprocess\ndef double(x):return x*2", "base/PolicyError"),
        ("def double(x):\n while True:pass", "base/TimeLimitExceeded"),
    ]
    for src, expected in tests:
        result = worker(q, src)
        if "infrastructure" in result:
            raise RuntimeError(result)
        assert outcome(result) == expected, (expected, result)
    print("Passed", len(tests), "positive and negative controls")


def outcome(r):
    if "infrastructure" in r:
        return "infrastructure"
    for g in ("base", "plus"):
        if not r[g]["ok"]:
            return g + "/" + r[g]["kind"]
    return "pass"


def extract(d):
    text = d["content"].strip()
    if (
        d["finish"] in ("limit", "length", "max_tokens")
        or d["tokens"] >= d["budget"]
        and d["finish"] not in ("stop", "eos")
    ):
        return "", "Length"
    if not text:
        return "", "Empty"
    fence = chr(96) * 3
    if fence not in text:
        return text, "bare"
    # First complete code block only. No editing, concatenation or test-guided selection.
    m = re.search(
        r"(?mis)^ *"
        + fence
        + r"[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*?)^ *"
        + fence
        + r"[ \t]*\r?$",
        text,
    )
    return (m.group(1), "fenced") if m else ("", "Fence")


def grade(suite="primary", mode="models"):
    probe()
    tasks = problems(suite)
    version = identity()
    if mode in ("ref", "broken"):
        work = [(mode, key, key, None) for key in tasks]
    else:
        work = [
            (e, t["task"], t.get("original", t["task"]), t)
            for t in records(HERE / "plan" / (suite + ".jsonl"))
            for e in engines
            if e == t.get("for_engine", e)
        ]
    start = time.monotonic()
    count = Counter()
    seen = 0
    missing = 0
    for e, key, tid, t in work:
        q = tasks[tid]
        fn = sid(key) + ".json"
        path = HERE / "grading" / suite / e / fn
        if mode == "ref":
            src = q.get("prompt", "") + q["canonical_solution"]
            h = digest(src.encode())
            fmt = "reference"
        elif mode == "broken":
            src = q["broken"]
            h = digest(src.encode())
            fmt = "broken"
        else:
            f = HERE / "results" / suite / e / fn
            if not f.exists():
                missing += 1
                continue
            row = read(f)
            h = digest(row["content"].encode())
            assert (
                row["output_hash"] == h
                and row["engine"] == e
                and row["input_hash"] == t["input_hash"]
            )
            src, fmt = extract(row)
        qhash = digest(json.dumps(q, sort_keys=True).encode())
        if path.exists() and read(path)["outcome"] != "infrastructure":
            r = read(path)
            assert (
                r["version"] == version
                and r["output_hash"] == h
                and r["question_hash"] == qhash
            ), (key, "grader/data changed; regrade")
        else:
            res = (
                worker(q, src)
                if src
                else dict(base=dict(ok=False, kind=fmt, stage="format"))
            )
            r = dict(
                task=key,
                original=tid,
                engine=e,
                output_hash=h,
                question_hash=qhash,
                format=fmt,
                version=version,
                results=res,
                outcome=outcome(res),
            )
            save(path, r)
        count[(e, r["outcome"])] += 1
        seen += 1
        if (
            r["outcome"] == "infrastructure"
            or r["outcome"].endswith("PolicyError")
            or (mode == "ref" and r["outcome"] != "pass")
            or (mode == "broken" and suite != "mutants" and r["outcome"] == "pass")
        ):
            print("Review", e, key, r["outcome"], str(r["results"])[:350], flush=True)
        if seen % 60 == 0:
            print(
                "Graded",
                seen,
                "/",
                len(work),
                "in",
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )
    print("Checked", seen, "unavailable", missing, dict(count), flush=True)
    if missing:
        raise RuntimeError(f"Missing {missing} model results")
    if any(o == "infrastructure" for _, o in count):
        raise RuntimeError("Grader process failed. Inspect the local grading records.")
    if mode == "ref":
        failures = [
            t
            for t in tasks
            if read(HERE / "grading" / suite / mode / (sid(t) + ".json"))["outcome"]
            != "pass"
        ]
        if failures and not (suite == "primary" and failures == ["HumanEval/32"]):
            raise RuntimeError(("Unexpected reference failures", failures))
    if mode == "broken" and suite != "mutants" and count[mode, "pass"]:
        raise RuntimeError("A broken control passed")
    return count
