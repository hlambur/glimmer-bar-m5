"""Fixed coding-agent tasks for the direct-token path. Generated code is never run."""

import ast
import json
import re

POLICY = '''"""Retry policy shared by the importer and the replay worker."""

from dataclasses import dataclass

RETRYABLE = frozenset({408, 425, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    base_ms: int = 250
    cap_ms: int = 8000

    def delay_ms(self, failure: int) -> int:
        if failure < 1:
            raise ValueError("failure must be positive")
        # Failure numbers are one-based.
        return min(self.cap_ms, self.base_ms * 2**(failure - 1))

    def can_retry(self, status: int, attempts_used: int) -> bool:
        if attempts_used < 0:
            raise ValueError("attempts_used must not be negative")
        return status in RETRYABLE and attempts_used <= self.attempts'''

EDITED = (
    POLICY.replace("425, 500,", "425, 429,")
    .replace("attempts: int = 3", "attempts: int = 4")
    .replace("attempts_used <=", "attempts_used <")
)


TRIAGE = """Convert these CI events to the issue tracker's JSON import format.
Each job's highest numbered attempt is final, even if events arrived out of order.
Omit jobs whose final result was PASS. Sort remaining jobs alphabetically by job.
Return only a JSON array of objects. Each object must have exactly these fields:
job (string), owner (string), attempt (integer), error (final result string).

Owners by job:
render=ui, api=platform, docs=writing, loader=storage, search=catalog, billing=ledger, audit=ops

job,attempt,result
billing,1,TIMEOUT
render,2,PASS
loader,2,OOM
api,1,RESET
audit,1,PASS
search,1,INDEX
billing,2,QUOTA
loader,1,DISK
api,2,PASS
render,1,DIFF
docs,1,LINK"""

FAILURES = [
    dict(job="billing", owner="ledger", attempt=2, error="QUOTA"),
    dict(job="docs", owner="writing", attempt=1, error="LINK"),
    dict(job="loader", owner="storage", attempt=2, error="OOM"),
    dict(job="search", owner="catalog", attempt=1, error="INDEX"),
]

HTTP_CASES = (
    ("missing_user", "/users/404", 404, "unknown_user"),
    ("bad_page", "/reports?page=0", 422, "invalid_page"),
    ("private_report", "/reports/internal", 403, "forbidden"),
    ("retired_route", "/v1/archive", 410, "removed"),
    ("missing_team", "/teams/404", 404, "unknown_team"),
)


def _cases(user, reply):
    edit = user(
        "Update retry.py with exactly three changes. Replace 500 with 429 in RETRYABLE. "
        "Set the default attempts to 4. In can_retry replace <= with <. "
        "Preserve every other character including comments and blank lines. "
        "Return only the complete edited file, without fences.\n\n" + POLICY
    )
    yield "edit", [edit], 288, "text", EDITED

    # Replay the same reviewed answer for all servers even if the first turn failed
    # or one engine added a Markdown fence. The prompt IDs stay comparable.
    follow = user(
        "For the edited RetryPolicy() with defaults, evaluate can_retry on (429,3), "
        "(500,1), (503,4) and (503,0), in that order. Also evaluate delay_ms for "
        "failure numbers 4 and 7 in that order. Return only a JSON object with "
        'keys "retry" (four booleans) and "delays" (two integers).'
    )
    yield (
        "follow",
        [edit, reply(EDITED), follow],
        112,
        "json",
        {"retry": [True, False, False, True], "delays": [2000, 8000]},
    )

    yield "triage", [user(TRIAGE)], 208, "json", FAILURES

    prompt = (
        "Generate Python pytest tests from this table in row order. For each row define "
        "test_<slug>(client) with exactly three statements. Assign the result of "
        "client.get on the literal path to response. Assert response.status_code equals "
        "the integer status. Then assert response.json()['error'] equals the error string. "
        "Put actual values on the left of ==. No imports, decorators, type hints, loops "
        "or helpers. Output only the functions.\n\nslug,path,status,error\n"
        + "\n".join(",".join(map(str, row)) for row in HTTP_CASES)
    )
    expected = "\n\n".join(
        f"def test_{slug}(client):\n"
        f"    response = client.get({path!r})\n"
        f"    assert response.status_code == {status}\n"
        f"    assert response.json()['error'] == {error!r}"
        for slug, path, status, error in HTTP_CASES
    )
    yield "tests", [user(prompt)], 384, "ast", expected


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _check(text, kind, expected):
    text = text.replace("\r\n", "\n").strip("\n")
    block = re.fullmatch(r"```(?:json|python|py)?[ \t]*\n(.*?)\n```[ \t]*", text, re.I | re.S)
    if block:
        text = block[1]
    if kind == "text":
        return text == expected
    try:
        if kind == "json":
            actual = json.loads(text, object_pairs_hook=_unique)
            # Retain JSON types, so 1 cannot stand in for true. Ignore key order.
            return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        if kind == "ast":
            # Match every definition and assertion, allowing formatting differences.
            return ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))
    except (ValueError, SyntaxError, RecursionError):
        return False
    raise ValueError(kind)


def run_coding(port, engine, emit):
    """Four calls, capped at 992 generated tokens in total. Keep transport errors visible."""
    from workload import measure, reply, user

    for name, messages, budget, kind, expected in _cases(user, reply):
        result = measure(port, engine, messages, budget, native=False)
        passed = (
            not result["tools"]
            and result["finish"] not in ("length", "limit")
            and _check(result["content"], kind, expected)
        )
        result.update(
            case="coding_" + name,
            seed=0,
            expected=expected,
            check=kind,
            correct=passed,
            token_budget=budget,
        )
        emit(result)
