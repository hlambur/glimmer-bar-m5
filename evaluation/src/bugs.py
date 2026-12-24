"""Pre-filtered, single-mutation fault localization tasks generated mechanically."""

import ast
import collections
import json
import random
import sys
import warnings

from grade import HERE, digest, identity, problems, read, records, sid
from maintain import dump
from prepare import make_task

warnings.simplefilter("ignore", SyntaxWarning)
SWAP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.And: ast.Or,
    ast.Or: ast.And,
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.Pow: ast.Mult,
    ast.FloorDiv: ast.Mod,
    ast.Mod: ast.FloorDiv,
    ast.Div: ast.FloorDiv,
    ast.BitAnd: ast.BitOr,
    ast.BitOr: ast.BitAnd,
}


def perturb(q):
    name = q["entry_point"]
    src = q["prompt"] + q["canonical_solution"]
    tree = ast.parse(src)
    before = ast.unparse(tree)
    target = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name),
        None,
    )
    if not target:
        return
    choices = []
    # No edits to signatures or examples. Suppress changes to loop control
    # expressions and literals in exponent position.
    forbidden = set()
    for n in ast.walk(target):
        if isinstance(n, ast.While):
            forbidden.update(ast.walk(n.test))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            forbidden.update(ast.walk(n.right))
    for statement in target.body:
        for node in ast.walk(statement):
            if node in forbidden:
                continue
            if isinstance(node, ast.Compare):
                for i, op in enumerate(node.ops):
                    if type(op) in SWAP:
                        choices.append((node, i, op))
            elif isinstance(node, (ast.BoolOp, ast.BinOp)) and type(node.op) in SWAP:
                choices.append((node, None, node.op))
            elif (
                isinstance(node, ast.Constant)
                and type(node.value) is int
                and node.value in (0, 1, 2)
            ):
                choices.append((node, "literal", node.value))
    if not choices:
        return
    rng = random.Random("one-mutation-654319/" + q["task_id"])
    n, i, op = rng.choice(choices)
    if i == "literal":
        n.value = 1 if op != 1 else 0
        label = f"{op} to {n.value}"
    else:
        new = SWAP[type(op)]()
        if i is None:
            n.op = new
        else:
            n.ops[i] = new
        label = type(op).__name__ + " to " + type(new).__name__
    after = ast.unparse(tree)
    if after == before:
        return
    ast.parse(after)
    # Validate the exact reformatted reference as well as the seeded bug.
    return dict(
        q,
        original_prompt=q["prompt"],
        prompt="",
        canonical_solution=before + "\n",
        broken=after + "\n",
        mutation=label,
    )


def prepare():
    raw = problems("primary")
    all_candidates = []
    for key, q in raw.items():
        reference = read(HERE / "grading/primary/ref" / (sid(key) + ".json"))
        assert reference["version"] == identity()
        if reference["outcome"] != "pass":
            continue
        candidate = perturb(q)
        if candidate:
            all_candidates.append(candidate)
    file = HERE / "data/mutants.jsonl"
    blob = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in all_candidates
    ).encode()
    if file.exists():
        assert file.read_bytes() == blob
    else:
        file.write_bytes(blob)
    print("Candidates", len(all_candidates), digest(blob))
    print(collections.Counter(q["mutation"] for q in all_candidates))


def freeze():
    pool = problems("mutants")
    keys = sorted(pool)
    random.Random(71740).shuffle(keys)
    out = []
    tasks = []
    rejected = collections.Counter()
    fence = chr(96) * 3
    for key in keys:
        q = pool[key]
        r, b = [
            read(HERE / "grading/mutants" / e / (sid(key) + ".json"))
            for e in ("ref", "broken")
        ]
        checksum = digest(json.dumps(q, sort_keys=True).encode())
        assert all(
            z["version"] == identity() and z["question_hash"] == checksum
            for z in (r, b)
        )
        if r["outcome"] != "pass":
            rejected["control/" + r["outcome"]] += 1
            continue
        if b["outcome"] != "base/Mismatch":
            rejected[b["outcome"]] += 1
            continue
        error = b["results"]["base"]
        if "..." in error["input"] or "..." in error["expected"]:
            rejected["abbreviated"] += 1
            continue
        doc = q["original_prompt"].strip() if key.startswith("Mbpp/") else ""
        prompt = (
            "Repair the Python 3 function "
            + q["entry_point"]
            + ". A small code change introduced a logic bug. "
            "Preserve the signature and return a complete corrected implementation in a single Python code block, "
            "including any imports or helpers. Use only the standard library. No tests, print statements or explanation.\n\n"
            + (doc + "\n\n" if doc else "")
            + "Current file\n"
            + fence
            + "python\n"
            + q["broken"]
            + fence
            + "\n\nOne failing check uses these positional arguments\n"
            + error["input"]
            + "\nExpected return value\n"
            + error["expected"]
            + "\nFix the general behavior, including other inputs."
        )
        t = make_task(key, prompt)
        t.update(index=len(tasks) % 24, batch=len(tasks) // 24)
        tasks.append(t)
        out.append(q)
    dump("debug", out, tasks)
    print("Excluded", sum(rejected.values()), dict(rejected))


def repeat():
    tasks = records(HERE / "plan/fix.jsonl")
    questions = records(HERE / "data/fix.jsonl")
    random.Random(417863).shuffle(tasks)
    for i, t in enumerate(tasks):
        t.update(batch=i // 10, index=i % 10)
    dump("repeatfix", questions, tasks)


if __name__ == "__main__":
    {"prepare": prepare, "freeze": freeze, "repeat": repeat}[sys.argv[1]]()
