"""Isolated worker for one problem. Do not run without a trusted supervisor."""

import ast
import builtins
import contextlib
import copy
import importlib
import itertools
import json
import math
import os
import random
import reprlib
import signal
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolate
import numpy as np
import oracles as ep

SAFE_MODULES = set(
    """
__future__ abc array ast base64 binascii bisect calendar cmath codecs collections
collections.abc copy csv dataclasses datetime decimal difflib enum fractions functools
graphlib hashlib heapq html html.entities html.parser io ipaddress itertools json
keyword locale math numbers operator pathlib pprint queue random re reprlib
statistics string struct sys textwrap time types typing unicodedata urllib
urllib.parse uuid zoneinfo zlib contextlib stringprep fnmatch
""".split()
)
for mod in sorted(SAFE_MODULES):
    importlib.import_module(mod)
# Load any lazy dependencies before denying file reads.
os.nice(10)
np.allclose([0.5], [0.5], rtol=1e-7)
warnings.simplefilter("ignore")


class TimeLimitExceeded(BaseException):
    pass


class PolicyError(Exception):
    pass


class MissingEntry(Exception):
    pass


def timeout_handler(*_):
    raise TimeLimitExceeded()


@contextlib.contextmanager
def limit(seconds=2):
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def limited_import(name, *args, **kwargs):
    if name not in SAFE_MODULES:
        raise PolicyError("Unsupported import " + name[:80])
    return builtins.__import__(name, *args, **kwargs)


def blocked(*_a, **_kw):
    raise PolicyError("Unsupported operation")


class Sink:
    def flush(self):
        pass

    def write(self, s):
        return len(s)


def function(src, entry):
    env = dict(vars(builtins))
    # Additional restrictions for honesty. The OS profile is the actual boundary.
    env.update(
        __import__=limited_import,
        open=blocked,
        exec=blocked,
        breakpoint=blocked,
        input=blocked,
    )
    ns = {"__builtins__": env, "__name__": "solution"}
    tree = ast.parse(src, filename="<solution>")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {
            "_getframe",
            "__globals__",
            "__subclasses__",
            "__dict__",
            "_current_frames",
            "f_back",
            "f_locals",
            "f_globals",
            "__stdout__",
            "__stderr__",
            "modules",
        }:
            raise PolicyError("Introspection " + node.attr)
    exec(compile(tree, "<solution>", "exec", dont_inherit=True), ns)
    if not callable(ns.get(entry)):
        raise MissingEntry(entry)
    return ns[entry]


def short(x, n=260):
    rep = reprlib.Repr()
    rep.maxstring = n
    rep.maxother = n
    rep.maxlong = n
    rep.maxlist = rep.maxtuple = rep.maxdict = 16
    try:
        s = rep.repr(x)
        return s if len(s) <= n else s[: n - 3] + "..."
    except Exception:
        return "<unprintable>"


def failed(e, stage, i=None, inp=None, exp=None):
    r = dict(ok=False, stage=stage, kind=type(e).__name__, detail=short(e), i=i)
    if i is not None:
        r.update(input=short(inp), expected=short(exp))
    return r


def exact_shape(x, y):
    # For local project contracts, distinguish False from 0 and lists from tuples.
    if type(x) is not type(y):
        return False
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(exact_shape(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(exact_shape(x[k], y[k]) for k in x)
    return bool(x == y)


def matches(name, ds, inp, out, exp, atol):
    if ds not in {"Mbpp", "HumanEval"}:
        return exact_shape(out, exp)
    exact = out == exp
    if ds == "Mbpp":
        if name == "are_equivalent":
            return True
        if name == "sum_div" and out == 0:
            return True
        if name == "surface_Area" and not exact:
            return abs(out - ep._surface_Area(*inp)) <= atol or (
                atol
                and type(out) is type(exp)
                and bool(np.allclose(out, exp, rtol=1e-7, atol=atol))
            )
        if name == "digit_distance_nums":
            exact = exact or out == ep._digit_distance_nums(*inp)
        if name in ep.MBPP_OUTPUT_SET_EQ_TASKS:
            exact = set(out) == set(exp)
        if name in ep.MBPP_OUTPUT_NOT_NONE_TASKS:
            exact = (out if isinstance(out, bool) else out is not None) == exp
    if ds == "HumanEval" and name == "find_zero":
        return abs(ep._poly(*inp, out)) <= atol
    if exact:
        return True
    if not atol or type(out) is not type(exp):
        return False
    if isinstance(exp, (list, tuple)) and len(out) != len(exp):
        return False
    return bool(np.allclose(out, exp, rtol=1e-7, atol=atol))


def prepare(q, group):
    task = q["task_id"]
    ds = task.split("/")[0]
    name = q["entry_point"]
    inputs = q[group + "_input"]
    if ds == "Mbpp":
        inputs = ep.mbpp_deserialize_inputs(task, inputs)
    ref = q.get("prompt", "") + q["canonical_solution"]
    random.seed(41)
    with limit(3):
        f = function(ref, name)
    cases = []
    for test in inputs:
        # #255 produces a list with up to 1,663,740 77-tuples. Stream the
        # reference iterator instead of storing two such lists concurrently.
        if task == "Mbpp/255" and test[1] >= 50:
            cases.append((test, "combinations_with_replacement, in order", 12))
            continue
        args = copy.deepcopy(test)
        with limit(4):
            start = time.perf_counter()
            result = f(*args)
            if q.get("pure") and args != test:
                raise ValueError("Reference mutated its inputs")
            if ds == "Mbpp" and name in ep.MBPP_OUTPUT_NOT_NONE_TASKS:
                result = result is not None
            t = time.perf_counter() - start
            cases.append((test, copy.deepcopy(result), max(1.0, 4 * t)))
    return cases


def evaluate(q, cases, src):
    ds = q["task_id"].split("/")[0]
    name = q["entry_point"]
    atol = q.get("atol", 0)
    random.seed(41)
    try:
        with limit(2):
            fn = function(src, name)
    except BaseException as e:
        return failed(e, "load")
    for i, (test, exp, seconds) in enumerate(cases):
        inp = copy.deepcopy(test)
        try:
            with limit(seconds):
                out = fn(*inp)
                if q.get("pure") and not exact_shape(inp, test):
                    return dict(
                        ok=False,
                        stage="call",
                        kind="Mutation",
                        i=i,
                        input=short(test),
                        actual=short(inp),
                        expected="unchanged arguments",
                    )
                if not atol and ep.is_floats(exp):
                    atol = 1e-6
                if q["task_id"] == "Mbpp/255" and test[1] >= 50:
                    n = len(test[0])
                    length = math.comb(n + test[1] - 1, test[1]) if n else 0
                    match = (
                        isinstance(out, list)
                        and len(out) == length
                        and all(
                            a == b
                            for a, b in zip(
                                out,
                                itertools.combinations_with_replacement(*test),
                                strict=True,
                            )
                        )
                    )
                elif q.get("stable_root") and q["task_id"] == "HumanEval/32":
                    terms = [a * math.pow(out, j) for j, a in enumerate(test[0])]
                    scale = sum(map(abs, terms))
                    match = math.isfinite(scale) and abs(sum(terms)) <= max(
                        atol, 8 * math.ulp(scale)
                    )
                else:
                    match = matches(name, ds, test, out, exp, atol)
                if not match:
                    return dict(
                        ok=False,
                        stage="compare",
                        kind="Mismatch",
                        i=i,
                        input=short(test),
                        expected=short(exp),
                        actual=short(out),
                    )
                del out
        except BaseException as e:
            return failed(e, "call", i, test, exp)
    return dict(ok=True, n=len(cases))


def grade(payload):
    q = payload["problem"]
    answer = payload["source"]
    results = {}
    for g in ("base", "plus"):
        cases = prepare(q, g)
        r = evaluate(q, cases, answer)
        results[g] = r
        if not r["ok"]:
            break
    return results


def main():
    signal.signal(signal.SIGALRM, timeout_handler)
    isolate.lock()
    if "--probe" in sys.argv:
        print(json.dumps(isolate.probe()))
        return
    payload = json.loads(sys.stdin.buffer.read())
    with contextlib.redirect_stdout(Sink()), contextlib.redirect_stderr(Sink()):
        try:
            r = grade(payload)
        except BaseException as e:
            r = {"infrastructure": type(e).__name__, "detail": short(e)}
    sys.stdout.write(json.dumps(r, ensure_ascii=True, allow_nan=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
