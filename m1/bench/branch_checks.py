"""Match all long-context quality checks across the two serving stacks.

The primary comparison ends with the whole-file edit. These requests follow
it in the same process so neither engine has to load the project twice.
"""

import logging
import time

import workload as w
import capacity
import coding_tasks
from revisions import revisions


def questions(seed, first_answer):
    import installed
    import source_edits
    import effort

    assert seed == installed.SEED
    source, keys = w.fixture(258048, seed)
    base = [w.user(source), w.reply(first_answer)]
    for index, mode, text, ids, answers in installed.questions(source, " ".join(keys)):
        attrs = dict(mode=mode, group=index, modules=ids, answers=answers)
        yield f"lookup_{index:02}_{mode}", base + [w.user(text)], 64, attrs
    for name, turns, budget, kind, expected in coding_tasks._cases(w.user, w.reply):
        yield "installed_" + name, base + turns, budget, dict(expected=expected, check=kind)
    for name, mode, task, expected in source_edits.schedule(source):
        attrs = dict(module=name, mode=mode, expected=expected)
        yield f"edit_{name}_{mode}", base + [w.user(task)], 96, attrs
    failed = effort.original_report()
    history = base + [
        w.user(coding_tasks.TRIAGE),
        w.reply(failed["content"]),
        w.user(effort.CORRECTION),
    ]
    attrs = dict(
        question=effort.CORRECTION,
        history_answer_sha256=failed["sha256"],
        expected=coding_tasks.FAILURES,
    )
    yield "installed_correction", history, 208, attrs


def correct(row):
    if row["case"].startswith("lookup_"):
        return row["content"].strip() == " ".join(row["answers"])
    if row["case"].startswith("edit_"):
        from source_edits import exact

        return exact(row, row["expected"])
    if row["case"] == "installed_correction":
        return coding_tasks._check(row["content"], "json", row["expected"])
    return (
        not row["tools"]
        and row["finish"] not in ("length", "limit")
        and coding_tasks._check(row["content"], row["check"], row["expected"])
    )


def boundary(port, engine, seed, emit):
    # A paired full-window question on the original, unedited source. The
    # installed server separately enforces a one-token overflow after edits.
    messages = capacity.fixture(seed, False, 262016)
    row = w.measure(port, engine, messages, 128, timeout=360)
    row.update(
        case="unmodified262144", seed=seed, correct=row["prompt"] == 262016 and row["tokens"] == 128
    )
    emit(row)


def revise(port, seed, emit):
    for which, msgs, expected, common, timeout in revisions(seed):
        name = "lateedit_" + which + "258048"
        start = time.perf_counter()
        try:
            row = w.measure(port, "llama", msgs, 64, timeout=timeout)
        except TimeoutError:
            logging.warning(
                "No completed reply for %s after %.1f s. Stopping remaining revisions.",
                name,
                time.perf_counter() - start,
            )
            return
        row.update(
            case=name,
            seed=seed,
            answers=expected,
            base_prefix=common,
            correct=row["content"].strip() == " ".join(expected),
        )
        emit(row)


def run(port, seed, first_answer, emit):
    for name, messages, budget, attrs in questions(seed, first_answer):
        r = w.measure(port, "llama", messages, budget, timeout=240)
        r.update(case=name, seed=seed, token_budget=budget, **attrs)
        if "answers" in r:
            r["hits"] = sum(k in r["content"] for k in r["answers"])
        r["correct"] = correct(r)
        emit(r)
    boundary(port, "llama", seed, emit)
    revise(port, seed, emit)
