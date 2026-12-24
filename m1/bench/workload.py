"""Paired local benchmark. Only fixture data goes to a loopback server."""

import hashlib
import json
import random
import time
from functools import lru_cache
from http.client import HTTPConnection
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


@lru_cache
def tok():
    path = hf_hub_download(
        "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "tokenizer.json",
        revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
    )
    return Tokenizer.from_file(path).compile()


def encode(s):
    return tok().encode(s, add_special_tokens=False).ids


def render(messages):
    parts = ["<|begin_of_text|>"]
    for msg in messages:
        role = "assistant to=user" if msg["role"] == "assistant" else msg["role"]
        parts.append(f"<|start|>{role}<|message|>" + msg["content"].replace("<|", "< |") + "<|eot|>")
    return "".join(parts) + "<|start|>assistant to=user<|message|>"


def user(s):
    return dict(role="user", content=s)


def reply(s):
    return dict(role="assistant", content=s)


def check_sort(text):
    """Parse a single assignment for the sorting task. Never run the answer."""
    import ast

    try:
        statements = ast.parse(text.strip()).body
        if len(statements) != 1 or not isinstance(statements[0], ast.Assign):
            return False
        assignment = statements[0]
        if len(assignment.targets) != 1 or getattr(assignment.targets[0], "id", "") != "output":
            return False
        call = assignment.value
        if not isinstance(call, ast.Call) or getattr(call.func, "id", "") != "sorted":
            return False
        if len(call.args) != 1 or getattr(call.args[0], "id", "") != "rows":
            return False
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        if len(kwargs) != len(call.keywords) or set(kwargs) - {"key", "reverse"}:
            return False
        fn = kwargs["key"]
        if not isinstance(fn, ast.Lambda) or len(fn.args.args) != 1:
            return False
        if any(
            (
                fn.args.posonlyargs,
                fn.args.kwonlyargs,
                fn.args.vararg,
                fn.args.kwarg,
                fn.args.defaults,
            )
        ):
            return False
        name = fn.args.args[0].arg
        reverse = kwargs.get("reverse", ast.Constant(False))
        if not isinstance(reverse, ast.Constant) or type(reverse.value) is not bool:
            return False
        expression = ("" if reverse.value else "-") + name + "['count']"
        return ast.dump(fn.body) == ast.dump(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, KeyError, RecursionError):
        return False


def key(i):
    return hashlib.sha256(("fixture-" + str(i)).encode()).hexdigest()[:8].upper()


def record(i):
    return (
        f"# services/region_{i:05}/routing.py\n"
        f"def route_{i:05}(job, weights):\n"
        f"    shard = (job.id * {37 + i % 971} + {i % 257}) % {13 + i % 88}\n"
        f"    return weights[shard] if job.ready else {i % 46}\n"
        f"MANIFEST_{i:05} = '{key(i)}'\n\n"
    )


@lru_cache(maxsize=12)
def fixture(n, seed=0):
    # Put unique manifests near 10%, 50% and 90% of a long source snapshot.
    r = random.Random(140122 + seed)
    base = 10000 + seed * 210
    ids = [r.randrange(100, 999), r.randrange(1000, 1999), r.randrange(2000, 2999)]
    answers = [key(j) for j in ids]
    heading = f"Review snapshot {seed}. Each Python module includes a manifest. Read the snapshot, then answer the request at the end.\n"
    count = max(7, int((n - 120) / len(encode(record(base)))) - 2)
    rows = [record(base + i) for i in range(count)]
    for j, pos in zip(ids, [int(count * k) for k in (0.1, 0.5, 0.9)]):
        rows[pos] = record(j)
    query = (
        "\nEnd of snapshot. Extract the exact manifest strings for modules "
        + ", ".join(f"{j:05}" for j in ids)
        + " in that order. Output only the three values separated by spaces, no labels or quotes."
    )
    front = heading + "".join(rows)
    for _ in range(5):
        delta = n - len(encode(render([user(front + query)])))
        if abs(delta) < 3:
            break
        if delta < 0:
            front = tok().decode(encode(front)[:delta], skip_special_tokens=False)
        else:
            front += " #" + (" x" * (delta - 1))
    assert all(x in front for x in answers)
    return front + query, answers


def chat_request(messages, budget, native=False, extra=None):
    body = dict(
        messages=messages,
        model="glimmer-1.5",
        stream=True,
        stream_options={"include_usage": True},
    )
    if budget is not None:
        body.update(temperature=0, max_tokens=budget)
    if native and native != "plain":
        body.update(reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "low"})
    if extra:
        body.update(extra)
    return body


def measure(port, engine, messages, budget, native=False, extra=None, timeout=6500):
    raw = not native and not engine.startswith("bar")
    pre = time.perf_counter()
    ids = None if native else encode(render(messages))
    if raw:
        # Supply identical IDs to avoid differences between runtime chat templates.
        url = "/completion"
        body = dict(
            prompt=ids, n_predict=budget, temperature=0, seed=42, stream=True, cache_prompt=True
        )
        if extra:
            body.update(extra)
    else:
        url = "/v1/chat/completions"
        body = chat_request(messages, budget, native, extra)
    payload = json.dumps(body, ensure_ascii=False).encode()
    c = HTTPConnection("127.0.0.1", port, timeout=timeout)
    first = None
    visible = None
    parts = []
    reason = []
    tools = []
    usage = {}
    timings = {}
    finish = None
    end = False
    start = time.perf_counter()
    last_heartbeat = start
    heartbeats = 0
    longest_gap = 0
    try:
        c.request("POST", url, payload, {"Content-Type": "application/json"})
        resp = c.getresponse()
        if resp.status != 200:
            raise RuntimeError((resp.status, resp.read(1500)))
        for line in resp:
            if line.startswith(b": reading prompt"):
                now = time.perf_counter()
                longest_gap = max(longest_gap, now - last_heartbeat)
                last_heartbeat = now
                heartbeats += 1
                continue
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                end = True
                break
            e = json.loads(data)
            if "error" in e:
                raise RuntimeError(str(e["error"])[:400])
            if e.get("usage"):
                usage = e["usage"]
            if e.get("timings"):
                timings = e["timings"]
            if raw:
                piece = e.get("content", "")
                thought = ""
                calls = []
                if e.get("stop"):
                    finish = e.get("stop_type", "stop")
                    usage = dict(
                        completion_tokens=e["tokens_predicted"], prompt_tokens=e["tokens_evaluated"]
                    )
                    end = True
            elif e.get("choices"):
                choice = e["choices"][0]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                d = choice["delta"]
                piece = d.get("content") or ""
                thought = d.get("reasoning_content") or ""
                calls = d.get("tool_calls") or []
            else:
                continue
            if piece or thought or calls:
                if first is None:
                    first = time.perf_counter()
                if (piece or calls) and visible is None:
                    visible = time.perf_counter()
                parts.append(piece)
                reason.append(thought)
                tools.extend(calls)
        stop = time.perf_counter()
    finally:
        c.close()
    if not (end and first and usage):
        raise RuntimeError(("Incomplete response", usage, finish, parts[:5]))
    count = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n", 0))
    length = usage["prompt_tokens"]
    if ids and len(ids) != length:
        raise ValueError(("token count mismatch", len(ids), length, usage, timings))
    return dict(
        prompt=length,
        cached=cached,
        tokens=count,
        ttft=first - start,
        visible=visible - start if visible else None,
        elapsed=stop - start,
        tps=(count - 1) / max(1e-6, stop - first),
        prep=start - pre,
        ids=hashlib.sha256(str(ids).encode()).hexdigest()[:16] if ids else None,
        content="".join(parts),
        reason_chars=sum(map(len, reason)),
        tools=tools,
        finish=finish,
        timings=timings,
        heartbeats=heartbeats,
        longest_prefill_gap=max(longest_gap, first - last_heartbeat),
    )


CODE = "Write a complete Python 3 implementation of a bounded LRU cache using OrderedDict. Include __init__, get, put, delete and clear, type hints, docstrings and a short usage example. Return Python source only."
PROSE = "Explain why a slow network can cause a database connection pool to run out of connections. Give three concrete remedies and discuss their tradeoffs in about 250 words."
FOLLOW = "Write a Python function that extracts all manifest strings from this snapshot in source order using a regular expression. Include a docstring, type annotations, and two sample assertions. Output Python only."


def run(port, engine, suite, seed, emit, *, edit_prefix=None):
    def send(case, msgs, limit, **kw):
        res = measure(port, engine, msgs, limit, **kw)
        return dict(case=case, seed=seed, **res)

    def fresh(n, follow=True):
        prompt, answers = fixture(n, seed)
        msgs = [user(prompt)]
        res = send("fresh" + str(n), msgs, 64)
        res["answers"] = answers
        res["hits"] = sum(a in res["content"] for a in answers)
        res["correct"] = res["hits"] == 3 and [res["content"].index(a) for a in answers] == sorted(
            res["content"].index(a) for a in answers
        )
        res["exact"] = res["content"].strip() == " ".join(answers)
        emit(res)
        if follow:
            # Keep the eight short comparisons identical even when one
            # server misreads a value. The near-full conversation uses the
            # server's actual answer for its first turn after ingestion.
            history = " ".join(answers) if n == 2048 else res["content"]
            msgs += [reply(history), user(FOLLOW)]
            emit(send("follow" + str(n), msgs, 128))

    if suite == "warm":
        emit(send("warm", [user("Give three names for a small Python library.")], 32))
    elif suite in ("mixed", "quick"):
        fresh(2048 if suite == "mixed" else 1024)
        emit(send("code", [user(CODE)], 128))
        emit(send("prose", [user(PROSE)], 128 if suite == "mixed" else 80))
    elif suite == "gen":
        emit(send("code", [user(CODE)], 192))
        emit(send("prose", [user(PROSE)], 160))
    elif suite in ("paired32", "paired64", "paired128"):
        import same_context

        same_context.run(port, engine, int(suite[6:]) * 1024, seed, emit)
    elif suite == "refactor":
        import refactor

        refactor.run(port, engine, seed, emit)
    elif suite == "switch":
        import switches

        switches.run(port, engine, seed, emit)
    elif suite == "generation":
        import generation

        generation.run(port, engine, emit)
    elif suite == "edit":
        code = "".join(record(4041 + i + seed) for i in range(4)).strip()
        change = key(4042 + seed)
        expected = code.replace(change, "0123ABCD")
        prompt = (
            f"Replace only the manifest value {change} with 0123ABCD in this file. "
            "Keep every other line, space and comment unchanged. Return the entire edited file, "
            "with no commentary.\n\n```python\n" + code + "\n```"
        )
        msgs = [user(prompt)]
        res = send("copy_edit", msgs, 480)
        text = res["content"].strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.partition("\n")[2][:-3].strip()
        res["correct"] = text == expected
        emit(res)
        msgs += [
            reply(res["content"]),
            user("Return only the name of the MANIFEST variable you edited."),
        ]
        res = send("edit_follow", msgs, 42)
        res["correct"] = res["content"].strip().strip("`") == f"MANIFEST_{4042 + seed:05}"
        emit(res)
    elif suite == "fileedit":
        # A real file created within this benchmark. No generated code is run.
        # The time includes the cost of generating all the unchanged lines.
        original = (
            (Path(__file__).resolve().parent / "fixtures" / "compare.py.txt").read_text().rstrip("\n")
        )
        choices = [
            ("Duplicate", "Repeated"),
            ("No matched runs", "No paired samples"),
            ("Median seconds saved on fresh", "Seconds saved on fresh prompts"),
        ]
        old, new = choices[seed % len(choices)]
        assert original.count(old) == 1
        expect = original.replace(old, new)
        task = (
            f'Change the literal text "{old}" to "{new}" in compare.py. '
            "Make only that substitution. Return the full Python source with all other "
            "characters, blank lines and indentation unchanged in a single Python code block.\n\n"
            "~~~python\n" + original + "\n~~~"
        )
        messages = (edit_prefix or []) + [user(task)]
        name = "long_fileedit" if edit_prefix else "fileedit"
        res = send(name, messages, len(encode(expect)) + 96)
        content = res["content"].strip("\n")
        if content.startswith(("```", "~~~")) and content.endswith(content[:3]):
            content = content.partition("\n")[2][:-3].rstrip("\n")
        res["correct"] = content == expect
        res["expected_tokens"] = len(encode(expect))
        res["source_id"] = hashlib.sha256(original.encode()).hexdigest()
        res["change"] = [old, new]
        emit(res)
    elif suite == "replay":
        for n in (2047, 3326):
            prompt, answers = fixture(n, seed + n)
            msgs = [user(prompt)]
            res = send("exact_first" + str(n), msgs, 1)
            emit(res)
            res = send("exact_repeat" + str(n), msgs, 64)
            res["correct"] = all(a in res["content"] for a in answers)
            emit(res)
            res = send(
                "edited" + str(n),
                msgs
                + [
                    reply("I need one more instruction."),
                    user("Give only the second requested string."),
                ],
                48,
            )
            res["correct"] = answers[1] in res["content"]
            emit(res)
    elif suite.startswith("lateedit"):
        # Run right after fresh<N>. Edit a previously unqueried real record
        # near the end, then change a record much earlier. The model must
        # return the new values, even if it answered a prior request already.
        n = int(suite[8:] or "258048")
        from revisions import revisions

        for which, messages, expected, common, deadline in revisions(seed, n):
            res = send("lateedit_" + which + str(n), messages, 64, timeout=deadline)
            res["answers"] = expected
            res["base_prefix"] = common
            res["correct"] = res["content"].strip() == " ".join(expected)
            emit(res)
    elif suite.startswith("fresh"):
        fresh(int(suite[5:]))
    elif suite == "quality":
        for name, message, check in [
            (
                "math",
                "Return only the integer value of 37 * 19 - 14.",
                lambda t: t.strip() == "689",
            ),
            (
                "json",
                'Return exactly a JSON object with key "sorted" holding the ascending sort of [6, 0, -3, 6, 1]. No other text.',
                lambda t: json.loads(t) == {"sorted": [-3, 0, 1, 6, 6]},
            ),
            (
                "bug",
                "For Python, what does list(range(2, 10, 3)) evaluate to? Output only a JSON array.",
                lambda t: json.loads(t) == [2, 5, 8],
            ),
            (
                "codecheck",
                'Output only the single Python statement that assigns variable output to the result of sorting a list named rows by descending numeric key "count" using a lambda. No imports, comments, or Markdown.',
                check_sort,
            ),
        ]:
            res = send(name, [user(message)], 128)
            try:
                res["correct"] = check(res["content"])
            except ValueError:
                res["correct"] = False
            emit(res)
    elif suite == "plain":
        emit(send("plain_chat", [user(CODE)], 192, native="plain"))
    elif suite == "native":
        res = send(
            "native_chat",
            [user("Compute 14 + 28. Respond with only the two digits of the answer.")],
            256,
            native=True,
        )
        res["correct"] = res["content"].strip() == "42"
        emit(res)
        tool = dict(
            type="function",
            function=dict(
                name="read_file",
                description="Read one file by relative path.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            ),
        )
        res = send(
            "native_tool",
            [user("Call the read_file tool on src/cache.py now. Do not invent a result.")],
            256,
            native=True,
            extra={"tools": [tool]},
        )
        from holdout import _check

        res["correct"] = _check(res, "call", dict(name="read_file", arguments={"path": "src/cache.py"}))
        emit(res)
    elif suite == "agent":
        # Exercise native chat serialization, reasoning, the tool schema and
        # a continuation with a fixture. No model call is executed on the host.
        tool = dict(
            type="function",
            function=dict(
                name="read_file",
                description="Read one Python source file by relative path.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            ),
        )
        filename = "src/shards.py"
        base = 5200 + seed
        contents = "".join(record(i) for i in range(base, base + 17))
        request = user(
            f"Use read_file once with path {filename}. After receiving the file, return only a JSON array of the two manifest strings for modules {base + 3:05} and {base + 13:05}, in that order. Do not fabricate tool results."
        )
        a = send("agent_call", [request], 256, native=True, extra={"tools": [tool]})
        from holdout import _check

        a["correct"] = _check(a, "call", dict(name="read_file", arguments={"path": filename}))
        emit(a)
        call = dict(
            id="call_shards",
            type="function",
            function=dict(name="read_file", arguments=json.dumps({"path": filename})),
        )
        turns = [
            request,
            dict(reply(""), tool_calls=[call]),
            dict(role="tool", name="read_file", tool_call_id=call["id"], content=contents),
        ]
        b = send("agent_result", turns, 320, native=True, extra={"tools": [tool]})
        try:
            b["correct"] = json.loads(b["content"]) == [key(base + 3), key(base + 13)]
        except ValueError:
            b["correct"] = False
        emit(b)
        turns += [
            reply(b["content"]),
            user("Without calling any tools, output just the first of those two strings again."),
        ]
        c = send("agent_check", turns, 256, native=True, extra={"tools": [tool]})
        c["correct"] = c["content"].strip() == key(base + 3) and not c["tools"]
        emit(c)
    elif suite == "coding":
        from coding_tasks import run_coding

        run_coding(port, engine, emit)
    elif suite == "holdout":
        from holdout import run_holdout

        run_holdout(port, engine, emit)
    else:
        raise ValueError(suite)
