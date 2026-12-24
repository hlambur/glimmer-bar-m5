"""Alternate two revisions of the same files with conflicting manifest values.

Questions are fixed even if an engine answers an earlier question incorrectly.
The three short interruptions resemble background requests from coding clients.
"""

import re
import workload as w


def cases(seed, depth=33792, *, common_files=0):
    text, known = w.fixture(depth, seed)
    row = re.compile(r"MANIFEST_(\d{5}) = '([A-F0-9]{8})'")
    replacement = {old: w.key(400000 + int(name)) for name, old in row.findall(text)}
    header = ""
    if common_files:
        header = "Shared libraries used by both branches.\n" + "".join(
            w.record(60000 + n) for n in range(common_files)
        )
        header += "\nEnd of shared libraries. Read the branch-specific snapshot below.\n"
    first = header + "Branch A\n" + text
    second = header + "Branch B\n" + row.sub(lambda m: m[0].replace(m[2], replacement[m[2]]), text)
    other = [replacement[k] for k in known]
    targets = [(n, v) for n, v in row.findall(text) if v not in known]
    assert not set(known) & set(other)

    def ask(which, offset):
        source, keys = (first, known) if which == "a" else (second, other)
        pos = (7, 43, 85)[offset]
        name, value = targets[len(targets) * pos // 100]
        history = [
            w.user(source),
            w.reply(" ".join(keys)),
            w.user(
                f"What exact value is assigned to MANIFEST_{name} in this branch? Output only its eight characters, without quotes."
            ),
        ]
        return history, [value if which == "a" else replacement[value]]

    yield "a_open", [w.user(first)], known
    yield "title", [w.user("Give a four-word title for a discussion about service routing.")], []
    yield "status", [w.user("Summarize this in one word. I completed the request.")], []
    yield (
        "label",
        [
            w.user(
                "Choose one label for a change to Python unittests. Return just code, tests, or docs."
            )
        ],
        [],
    )
    yield "a_return", *ask("a", 0)
    yield "b_open", [w.user(second)], other
    for offset, label in [(1, "switch"), (2, "again")]:
        for which in ("a", "b"):
            yield f"{which}_{label}", *ask(which, offset)


def run(port, engine, seed, emit):
    for name, history, keys in cases(seed):
        row = w.measure(port, engine, history, 64 if keys else 16)
        row.update(case=name, seed=seed)
        if keys:
            row.update(
                answers=keys,
                hits=sum(k in row["content"] for k in keys),
                correct=row["content"].strip() == " ".join(keys),
            )
        emit(row)
