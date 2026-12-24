"""Independent questions about the same 258K source snapshot, sent over HTTP.

Each request branches from the original answer. The coding prompts were held
out of the policy screen. Separate probes ask for previously unqueried keys.
"""

import re
import generation
import workload as w


def cases(seed, first_answer):
    content, known = w.fixture(258048, seed)
    base = [w.user(content), w.reply(first_answer)]
    for label, prompt in generation.PROMPTS.items():
        task = prompt + " Give complete source code only. Include imports."
        yield "long_write_" + label, base + [w.user(task)], 192, []
    rows = re.findall(r"MANIFEST_(\d{5}) = '([A-F0-9]{8})'", content)
    choices = [(name, key) for name, key in rows if key not in known]
    for i, positions in enumerate([(1, 44, 99), (18, 55, 84), (73, 31, 64), (6, 93, 26)]):
        picked = [choices[len(choices) * pct // 100] for pct in positions]
        names = ", ".join(name for name, _ in picked)
        question = (
            f"Now return the exact manifest strings for modules {names} in that order. "
            "Output only the three values separated by spaces, no labels or quotes."
        )
        yield f"long_lookup_{i + 1}", base + [w.user(question)], 64, [key for _, key in picked]


def run(port, seed, first_answer, emit):
    for name, messages, limit, answers in cases(seed, first_answer):
        row = w.measure(port, "bar", messages, limit, timeout=240)
        row.update(case=name, seed=seed, token_budget=limit)
        if answers:
            row.update(
                answers=answers,
                correct=row["content"].strip() == " ".join(answers),
                hits=sum(key in row["content"] for key in answers),
            )
        emit(row)
        if row["cached"] < 250000:
            raise RuntimeError("Expected a warm branch of the original conversation")
    source, _ = w.fixture(258048, seed)
    base = [w.user(source), w.reply(first_answer)]
    w.run(port, "bar", "fileedit", seed, emit, edit_prefix=base)
