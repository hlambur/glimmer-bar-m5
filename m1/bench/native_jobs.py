"""Reusable native Mac comparisons with the unmodified Muse Inference service.

The default suite omits reasoning options from each scored request. The plain
suite also omits sampling and length overrides. The matched suites set M1 to
Meta's xhigh default or request low reasoning on both servers. Reply budgets
include reasoning. Eight writing probes measure fixed budgets while the source
edits have room to complete naturally.
"""

import argparse
import hashlib
import json

from run import ROOT, server
import muse
import coding_tasks
import refactor
import same_context
import source_edits
import switches
import workload as w

MATCHED = {"default": "xhigh", "plain": "plain-xhigh", "repos": "repos-xhigh"}
EFFORTS = {f"plain-{effort}": effort for effort in ("low", "medium", "high")}
CONTROL = {alt: base for base, alt in MATCHED.items()}
CONTROL.update({pack: "plain" for pack in EFFORTS})
PACKS = (*MATCHED, *CONTROL, "edits", "switch", "project")
SIZE = 65536


def fileedit(base, seed):
    original = (ROOT / "bench" / "fixtures" / "compare.py.txt").read_text().rstrip("\n")
    old, new = [
        ("Duplicate", "Repeated"),
        ("No matched runs", "No paired samples"),
        ("Median seconds saved on fresh", "Seconds saved on fresh prompts"),
    ][seed % 3]
    assert original.count(old) == 1
    task = (
        f'Change the literal text "{old}" to "{new}" in compare.py. '
        "Make only that substitution. Return the full Python source with all other "
        "characters, blank lines and indentation unchanged in a single Python code block.\n\n"
        "~~~python\n" + original + "\n~~~"
    )
    return (
        "long_fileedit",
        base + [w.user(task)],
        2048,
        dict(expected=original.replace(old, new)),
    )


def prompts(pack, size):
    pack = CONTROL.get(pack, pack)
    if pack == "repos":
        from repo_session import prompts as repo_prompts

        yield from repo_prompts()
    elif pack == "plain":
        for name, msgs, _, check, expected in coding_tasks._cases(w.user, w.reply):
            yield "coding_" + name, msgs, None, dict(check=check, expected=expected)
    elif pack == "project":
        for name, msgs, _, tags in same_context.cases(size, 13):
            if name.startswith("long_write_") or name == "follow":
                limit = 192
            elif name.startswith("coding_"):
                limit = 1280
            elif name.startswith("edit_"):
                limit = 640
            else:
                limit = 512
            yield name, msgs, limit, tags
        text, keys = w.fixture(size, 13)
        yield fileedit([w.user(text), w.reply(" ".join(keys))], 13)
    elif pack == "switch":
        for key, msgs, keys in switches.cases(41, common_files=160):
            yield key, msgs, 512 if keys else 192, dict(answers=keys) if keys else {}
    elif pack in ("default", "xhigh", "edits"):
        for key, msgs, _, expected in refactor.cases():
            yield key, msgs, 1536, dict(expected=expected)
    else:
        raise ValueError(pack)


def cases(engine, pack, size=SIZE):
    extra = dict(model="glimmer_1_5" if engine == "muse" else "glimmer-1.5")
    control = CONTROL.get(pack, pack)
    if pack in CONTROL and engine == "m1":
        extra["reasoning_effort"] = EFFORTS.get(pack, "xhigh")
    if control in ("plain", "repos"):
        yield (
            "warm",
            [w.user("Return only the integer equal to 13 + 29.")],
            None,
            extra,
            {},
        )
    else:
        yield next(muse.cases(engine, size=0))[:4] + ({},)
    if control not in MATCHED:
        extra["reasoning_effort"] = "low"
    for name, msgs, cap, tags in prompts(pack, size):
        yield name, msgs, cap, extra, tags


def score(row):
    if row["case"] == "long_fileedit":
        content = row["content"].strip("\n")
        if content.startswith(("```", "~~~")) and content.endswith(content[:3]):
            content = content.partition("\n")[2][:-3].rstrip("\n")
        return dict(
            correct=source_edits.exact(row | dict(content=content), row["expected"])
        )
    if row["case"].startswith("refactor_"):
        return dict(correct=source_edits.exact(row, row["expected"]))
    result = same_context.score(row)
    if "answers" in row:
        result["correct"] &= row["finish"] in ("stop", "eos") and not row["tools"]
    return result


def messages_digest(msgs):
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()


def run(base, engine, pack, size=SIZE, options=None):
    path = ROOT / "results" / base
    path.parent.mkdir(exist_ok=True, parents=True)
    log = path.with_suffix(".log")
    if engine == "muse":
        if options:
            raise ValueError("No configuration changes are permitted on the baseline")
        ctx = muse.vanilla(log)
    else:
        ctx = server("default", options or {}, log)
    with (
        ctx as (port, settings, child, source),
        path.with_suffix(".jsonl").open("x") as out,
    ):
        print(base, port, child.pid, flush=True)
        for key, msgs, cap, extra, tags in cases(engine, pack, size):
            row = w.measure(port, engine, msgs, cap, native="plain", extra=extra)
            row.update(
                case=key,
                pack=pack,
                profile=engine,
                source=source,
                settings=settings,
                budget=cap,
                requested_effort=extra.get("reasoning_effort"),
                sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
                messages_sha256=messages_digest(msgs),
                **tags,
            )
            row.update(score(row))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(
                key,
                row["prompt"],
                row["cached"],
                row["tokens"],
                round(row["ttft"], 3),
                round(row["elapsed"], 3),
                round(row["tps"], 2),
                len(row["content"]),
                row.get("correct", ""),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("engine", choices=("muse", "m1"))
    p.add_argument("pack", choices=PACKS)
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--options", type=json.loads, default={})
    a = p.parse_args()
    run(a.base, a.engine, a.pack, a.size, a.options)
