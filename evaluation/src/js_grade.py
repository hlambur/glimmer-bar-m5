"""Exact in-memory changes. No writes to subject files. JS in isolated subprocesses only."""

import ctypes
import json
import re
import subprocess
import sys
import time
from collections import Counter

from grade import ENV, HERE, SRC, WORK, check, digest, read, records, save

CMD = [sys.executable, "-I", "-B", str(SRC / "js_worker.py")]
CLEAN = {**ENV, "JSC_useJIT": "0", "JSC_useConcurrentGC": "0"}


def version():
    return digest(
        b"".join(
            (SRC / f).read_bytes()
            for f in ("isolate.py", "js_grade.py", "js_worker.py")
        )
    )


def probe():
    check()
    p = subprocess.run(
        CMD + ["--probe"],
        cwd=WORK,
        env=CLEAN,
        timeout=5,
        capture_output=True,
        check=True,
    )
    a, b, c = map(json.loads, p.stdout.splitlines())
    assert len(a) == 5 and json.loads(b["answer"])[:4] == [
        3,
        "undefined",
        "undefined",
        "undefined",
    ]
    assert c["kind"] == "JavaScriptError"
    print("Isolated JS verified", version()[:16], flush=True)


def run(subject, entry, cases):
    inputs = json.dumps([row[0] for row in cases], ensure_ascii=True)
    statement = (
        '"use strict";\n(()=>{\n'
        + subject
        + "\nconst __inputs="
        + inputs
        + ";\nconst __before=JSON.stringify(__inputs);\nconst __answers=__inputs.map(args=>"
        + entry
        + "(...args));\nreturn JSON.stringify([__before===JSON.stringify(__inputs),__answers],"
        '(k,x)=>x===undefined || (typeof x==="number" && !Number.isFinite(x)) ? {invalid_js_value:true} : x);\n})()'
    )
    payload = json.dumps({"script": statement}).encode()
    mem = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    buf = (ctypes.c_uint64 * 32)()
    start = time.monotonic()
    with subprocess.Popen(
        CMD,
        cwd=WORK,
        env=CLEAN,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as p:
        while True:
            try:
                out, err = p.communicate(payload, timeout=0.06)
                break
            except subprocess.TimeoutExpired:
                payload = None
                rss = buf[1] if mem(p.pid, 4, 0, buf, ctypes.sizeof(buf)) >= 16 else 0
                if time.monotonic() - start > 4 or rss > 400 * 1024**2:
                    p.kill()
                    p.communicate()
                    return dict(ok=False, kind="Limit")
    if p.returncode or len(out) > 48000:
        raise RuntimeError((p.returncode, err[:330]))
    res = json.loads(out)
    if not res["ok"]:
        return res
    try:
        pure, answers = json.loads(res["answer"])
    except (ValueError, TypeError, RecursionError):
        return dict(ok=False, kind="BadReturn")
    if pure is not True:
        return dict(ok=False, kind="Mutation")
    if not isinstance(answers, list) or len(answers) != len(cases):
        return dict(ok=False, kind="BadReturn")
    for i, ((args, expected), observed) in enumerate(zip(cases, answers)):
        if json.dumps(expected, sort_keys=True) != json.dumps(observed, sort_keys=True):
            return dict(
                ok=False,
                kind="Mismatch",
                i=i,
                input=args,
                expected=expected,
                actual=observed,
            )
    return dict(ok=True, kind="pass", n=len(cases))


def pairs(seq):
    if len(dict(seq)) != len(seq):
        raise ValueError("Duplicate key")
    return dict(seq)


def apply(subject, d):
    if d["finish"] in ("limit", "length", "max_tokens"):
        return None, "Length"
    src = d["content"].strip()
    fence = chr(96) * 3
    match = re.fullmatch(
        fence + r"(?:json)?\s*(\{.*\})\s*" + fence, src, flags=re.I | re.S
    )
    if match:
        src = match.group(1)
    try:
        obj = json.loads(src, object_pairs_hook=pairs)
    except (ValueError, RecursionError):
        return None, "JSON"
    if (
        not isinstance(obj, dict)
        or set(obj) != set(["old", "new"])
        or any(type(s) is not str for s in obj.values())
    ):
        return None, "Schema"
    old = obj["old"]
    if not old or subject.count(old) != 1:
        return None, "ExactMatch"
    edited = subject.replace(old, obj["new"], 1)
    try:
        edited.encode()
    except UnicodeError:
        return None, "Unicode"
    if chr(0) in edited:
        return None, "NUL"
    return edited, None


def main(mode):
    probe()
    cases = records(HERE / "data/edits.jsonl")
    tasks = {t["task"]: t for t in records(HERE / "plan/edits.jsonl")}
    counts = Counter()
    assert len(cases) == len(tasks)
    for q in cases:
        task = q["task_id"]
        fn = task.replace("/", "-") + ".json"
        for e in ["ref", "broken"] if mode == "controls" else ["meta", "bar"]:
            source = q["broken"]
            error = None
            if e in ("meta", "bar"):
                d = read(HERE / "results/edits" / e / fn)
                assert (
                    d["engine"] == e
                    and d["task"] == task
                    and tasks[task]["input_hash"] == d["input_hash"]
                )
                assert d["output_hash"] == digest(d["content"].encode())
                h = d["output_hash"]
                source, error = apply(source, d)
            elif e == "ref":
                source = q["fixed"]
                h = digest(source.encode())
            else:
                h = digest(source.encode())
            if error:
                r = dict(ok=False, kind=error)
            else:
                r = run(source, q["entry_point"], q["cases"])
            if (
                e == "ref"
                and not r["ok"]
                or e == "broken"
                and (
                    r["ok"]
                    or r.get("i") == 0
                    or not run(source, q["entry_point"], q["cases"][:1])["ok"]
                )
            ):
                print("Control failed", task, e, r, flush=True)
                counts["invalid"] += 1
            record = dict(
                task=task,
                engine=e,
                outcome=r["kind"],
                version=version(),
                result=r,
                applied=not error,
                output_hash=h,
            )
            save(HERE / "grading/edits" / e / fn, record)
            counts[e, r["kind"]] += 1
    print(dict(counts))
    assert not counts["invalid"]


if __name__ == "__main__":
    main(sys.argv[1])
