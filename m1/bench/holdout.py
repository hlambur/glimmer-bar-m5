"""Independent, deterministic coding checks. No generated code or tool call is run."""

import ast
import json
import re


def _unfence(text):
    text = text.strip()
    block = re.fullmatch(r"```(?:json|python|py)?\s*\n(.*?)\n\s*```", text, re.I | re.S)
    return block[1].strip() if block else text


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _same_json(text, expected):
    # Compare typed values, so e.g. true cannot pass in place of 1.
    obj = json.loads(text, object_pairs_hook=_object)
    return json.dumps(obj, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _check(result, kind, expected):
    """Score visible text or an assembled OpenAI tool call, without evaluating code."""
    try:
        if kind == "call":
            chunks = result["tools"]
            if not chunks or any(c.get("index", 0) != 0 for c in chunks):
                return False
            funcs = [c.get("function", {}) for c in chunks]
            name = "".join(f.get("name") or "" for f in funcs)
            args = "".join(f.get("arguments") or "" for f in funcs)
            return (
                result["finish"] == "tool_calls"
                and name == expected["name"]
                and _same_json(args, expected["arguments"])
            )
        if result["tools"]:
            return False
        text = _unfence(result["content"])
        if kind == "json":
            return _same_json(text, expected)
        if kind == "slice":
            # Parse exactly one return statement and match only the specified slice.
            tree = ast.parse(text)
            return any(ast.dump(tree) == ast.dump(ast.parse(variant)) for variant in expected)
        raise AssertionError(kind)
    except (SyntaxError, TypeError, AttributeError, ValueError, RecursionError):
        return False


def _cases(user, reply):
    # First eight direct prompts are independent. Next two share an identical
    # initial dialogue to expose accidental reuse of an earlier edited branch.
    for name, prompt, expected in [
        (
            "python_alias",
            "In Python, what value does out have?\n"
            "a = [[1], [2]]\nb = a.copy()\nb[0].append(3)\nb[1] = [9]\nout = [a, b]",
            [[[1, 3], [2]], [[1, 3], [9]]],
        ),
        (
            "js_defaults",
            "What is out in JavaScript?\nconst out = [0, null, false, '', 9].map(v => v ?? 7);",
            [0, 7, False, "", 9],
        ),
        (
            "sql_join",
            "SQL tables users(id) contains 1, 2, 3. Jobs(id, uid, ok) has rows "
            "(4,1,1), (5,1,1), (6,2,0). What rows, as arrays, are returned?\n"
            "SELECT u.id, COUNT(j.id) FROM users u LEFT JOIN jobs j "
            "ON u.id=j.uid AND j.ok=1 GROUP BY u.id ORDER BY u.id",
            [[1, 2], [2, 0], [3, 0]],
        ),
        (
            "dependencies",
            "Build edges mean prerequisite -> dependent. Edges are core -> api, "
            "core -> cli, api -> web, cli -> docs, web -> e2e. Only api changed. "
            "Give the list of modules requiring rebuild including api, in build order.",
            ["api", "web", "e2e"],
        ),
        (
            "queue",
            "An agent starts with FIFO queue [A,B,C]. A job is removed when run. "
            "A fails and is appended to the tail for retry. B succeeds and appends D. "
            "C succeeds. Give the remaining queue as an array of strings, next job first.",
            ["A", "D"],
        ),
        (
            "regression",
            "A Python function should return True for ages 18 through 65 inclusive, "
            "but returns 18 < age <= 65. From [17,18,19,64,65,66] list only the inputs "
            "where this implementation returns a wrong answer.",
            [18],
        ),
        (
            "file_selection",
            "Given this git diff --name-status, list current paths of changed Python "
            "sources under src/, ignoring deletions. Keep diff order.\n"
            "R100\tsrc/old.py\tsrc/new.py\nD\tsrc/gone.py\nM\ttests/test_new.py\n"
            "A\tsrc/README.md\nM\tsrc/net/io.py",
            ["src/new.py", "src/net/io.py"],
        ),
    ]:
        yield name, [user(prompt + "\nReturn only the JSON array.")], "json", expected, None

    yield (
        "slice_patch",
        [
            user(
                "Python bug fix: return rows[start:stop] excludes stop. Both indices are valid "
                "nonnegative integers. Return a single corrected Python return statement using "
                "a slice of rows, starting at start, with an upper bound of stop plus one. "
                "Do not specify a stride."
            )
        ],
        "slice",
        ["return rows[start:stop + 1]", "return rows[start:1 + stop]"],
        None,
    )

    initial = [
        user(
            'Our job defaults are {"queue":"night","retries":2,"dry":true}. '
            "Remember these and acknowledge."
        ),
        reply("Understood."),
    ]
    for label, queue, retries in [("a", "fast", 0), ("b", "slow", 5)]:
        yield (
            "branch_" + label,
            initial
            + [
                user(
                    f'Set queue to "{queue}" and retries to {retries}. Keep all other fields. '
                    "Return only the full JSON object."
                )
            ],
            "json",
            dict(queue=queue, retries=retries, dry=True),
            None,
        )

    def tool(name, description, fields):
        schema = dict(
            type="object",
            properties={k: {"type": v} for k, v in fields.items()},
            required=list(fields),
            additionalProperties=False,
        )
        return dict(
            type="function", function=dict(name=name, description=description, parameters=schema)
        )

    tools = [
        tool("list_runs", "Find past test runs by suite.", {"suite": "string"}),
        tool(
            "run_tests",
            "Run one test suite with a retry budget.",
            {"suite": "string", "retries": "integer", "verbose": "boolean"},
        ),
    ]
    args = dict(suite="routing", retries=2, verbose=False)
    expected = dict(name="run_tests", arguments=args)
    instruction = user(
        "Run the routing test suite once with a retry budget of 2, verbose disabled. "
        "Call just the appropriate tool. Once you have the result, reply only with "
        "the JSON array of failing test names in reported order."
    )
    yield "tool_choice", [instruction], "call", expected, tools

    # Use a fixture for the previous assistant turn to keep this case independent.
    call = dict(
        id="call_holdout7",
        type="function",
        function=dict(name="run_tests", arguments=json.dumps(args)),
    )
    report = {
        "tests": [
            {"name": "test_headers", "status": "fail"},
            {"name": "test_cache", "status": "pass"},
            {"name": "test_redirect", "status": "fail"},
        ]
    }
    history = [
        instruction,
        dict(reply(""), tool_calls=[call]),
        dict(role="tool", name="run_tests", tool_call_id=call["id"], content=json.dumps(report)),
    ]
    yield "tool_replay", history, "json", ["test_headers", "test_redirect"], tools


def run_holdout(port, engine, emit):
    """Run after tuning. Emit one result per case, propagating transport errors."""
    from workload import measure, reply, user

    for name, messages, kind, expected, tools in _cases(user, reply):
        options = dict(native=True, extra={"tools": tools}) if tools else {}
        result = measure(port, engine, messages, 256 if tools else 96, **options)
        result.update(
            case="hold_" + name,
            seed=0,
            expected=expected,
            check=kind,
            correct=_check(result, kind, expected),
        )
        emit(result)
