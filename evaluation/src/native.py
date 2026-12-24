"""Native Python and JavaScript read and edit tasks.

All file names and results are fixtures. No proposed operation is dispatched.
Only literal replacement in a copy in memory, then a Python or JavaScript sandbox.
"""

import json

import js_grade
from grade import HERE, digest, read, records, save, sid
from prepare import sha, w


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def H(x):
    return sha(canon(x).encode())


def schema(name, description, props):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(
                type="object",
                properties={
                    k: dict(type="string", description=v) for k, v in props.items()
                },
                required=list(props),
            ),
        ),
    )


TOOLS = [
    schema(
        "read_file",
        "Read the full source text of one file.",
        dict(path="Relative path to the file."),
    ),
    schema(
        "edit_file",
        "Replace exactly one occurrence of old with new in a file.",
        dict(
            path="Relative path to the file.",
            old="Nonempty exact current substring that occurs once, including whitespace.",
            new="Replacement substring.",
        ),
    ),
]


def plan(suite):
    from grade import problems
    from prepare import freeze

    python = suite == "toolfix"
    base = "fix" if python else "edits"
    qs = problems(base)
    out = []
    for t in records(HERE / "plan" / (base + ".jsonl")):
        q = qs[t["task"]]
        filename = "src/" + q["entry_point"] + (".py" if python else ".js")
        issue = q["issue" if python else "ticket"]
        hint = " Use only the Python 3 standard library." if python else ""
        req = (
            f"Fix {filename} using the tools. Read it once with read_file, then make the complete change with one edit_file call. "
            "Use the exact file path. Preserve the function name and parameters. Do not mutate inputs or add dependencies. "
            "Do not invent a tool result. You may replace part of the source or the full function."
            + hint
            + "\n\nIssue\n"
            + issue
        )
        msg = [w.user(req)]
        call = dict(
            id="call_read",
            type="function",
            function=dict(name="read_file", arguments=json.dumps({"path": filename})),
        )
        history = msg + [
            dict(w.reply(""), tool_calls=[call]),
            dict(
                role="tool",
                name="read_file",
                tool_call_id=call["id"],
                content=q["broken"],
            ),
        ]
        spec = dict(
            read=msg,
            edit=history,
            tools=TOOLS,
            read_budget=384,
            edit_budget=2048,
            filename=filename,
        )
        out.append(
            dict(
                task=t["task"],
                batch=t["batch"],
                index=t["index"],
                spec=spec,
                input_hash=H(spec),
            )
        )
    freeze(suite, out)


def call_args(reply, step, spec):
    chunks = reply["tools"]
    if reply["finish"] != "tool_calls" or not chunks:
        return None, "NoCall"
    if any(c.get("index", 0) != 0 for c in chunks):
        return None, "Multiple"
    funcs = [c.get("function", {}) for c in chunks]
    name = "".join(f.get("name") or "" for f in funcs)
    if name != step + "_file":
        return None, "Tool"
    try:
        args = json.loads(
            "".join(f.get("arguments") or "" for f in funcs),
            object_pairs_hook=js_grade.pairs,
        )
    except (ValueError, TypeError, RecursionError):
        return None, "Arguments"
    if not isinstance(args, dict) or args.get("path") != spec["filename"]:
        return None, "Path"
    if set(args) != ({"path"} if step == "read" else {"path", "old", "new"}):
        return None, "Schema"
    if not all(type(v) is str for v in args.values()):
        return None, "Schema"
    return args, None


def interpret(d, t, subject):
    spec = t["spec"]
    _, err = call_args(d["calls"]["read"], "read", spec)
    if err:
        assert "edit" not in d["calls"]
        return None, "read/" + err
    a, err = call_args(d["calls"]["edit"], "edit", spec)
    if err:
        return None, "edit/" + err
    doc = dict(finish="stop", content=canon({k: a[k] for k in ("old", "new")}))
    return js_grade.apply(subject, doc)


def grade(suite):
    import grade as py

    python = suite == "toolfix"
    (py.probe if python else js_grade.probe)()
    questions = py.problems("fixrepair" if python else "edits")
    for t in records(HERE / "plan" / (suite + ".jsonl")):
        q = questions[t["task"]]
        for e in ("meta", "bar"):
            fn = sid(t["task"]) + ".json"
            d = read(HERE / "results" / suite / e / fn)
            assert d["input_hash"] == t["input_hash"] == H(t["spec"])
            assert (d["task"], d["engine"]) == (t["task"], e)
            source, err = interpret(d, t, q["broken"])
            g = dict(
                engine=e,
                task=t["task"],
                output_hash=H(d["calls"]),
                read_ok="edit" in d["calls"],
                applied=not err,
                version=py.identity() if python else js_grade.version(),
                question_hash=digest(json.dumps(q, sort_keys=True).encode()),
            )
            if err:
                g.update(outcome=err)
            elif python:
                result = py.worker(q, source)
                if py.outcome(result) == "infrastructure":
                    raise RuntimeError((t["task"], e, result))
                g.update(outcome=py.outcome(result), results=result)
            else:
                result = js_grade.run(source, q["entry_point"], q["cases"])
                g.update(outcome=result["kind"], result=result)
            save(HERE / "grading" / suite / e / fn, g)
