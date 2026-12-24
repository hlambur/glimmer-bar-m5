"""Exercise the temporary file restore after the installed capacity test.

This is a capacity and cache correctness check. The default Meta Mac server
cannot take the first request, so this does not calculate any speed ratio.
"""

import argparse
import hashlib
import json
from pathlib import Path
import signal

import installed
import workload as w
import capacity

LIMIT = 48


def cases():
    project = capacity.fixture(installed.SEED, True, 262016)
    padding, sep, _ = project[-1]["content"].partition("\n\nIgnore the padding")
    assert sep
    first = project[:-1] + [
        w.user(padding + "\n\nThe project tag is FROST-1864."),
        w.reply("Recorded."),
    ]
    second = [
        w.user(w.fixture(33792, 71)[0] + "\n\nThe project tag is AMBER-5309."),
        w.reply("Recorded."),
    ]
    questions = [
        "What is the project tag?",
        "Repeat the recorded project tag.",
        "Which project tag did you record?",
    ]
    for label, base, tag, turn, required in [
        ("a_mark", first, "FROST-1864", 0, 261000),
        ("b_mark", second, "AMBER-5309", 0, 0),
        ("a_read", first, "FROST-1864", 1, 261000),
        ("b_read", second, "AMBER-5309", 1, 32768),
        ("a_again", first, "FROST-1864", 2, 261000),
    ]:
        final = w.user(questions[turn] + " Return only the tag, without quotes or formatting.")
        yield label, base + [final], tag, required


def timeout(*args):
    raise TimeoutError("Restore took too long. Check the server log for a restarted read.")


def run(path):
    source = installed.service()
    completed = []
    signal.signal(signal.SIGALRM, timeout)
    with path.open("x") as handle:
        for name, history, tag, minimum in cases():
            signal.alarm(180 if minimum else 650)
            try:
                row = w.measure(8000, "bar", history, LIMIT)
            finally:
                signal.alarm(0)
            row.update(
                case=name,
                source=source,
                expected=tag,
                minimum=minimum,
                sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
                correct=row["finish"] in ("stop", "eos") and row["content"].strip() == tag,
            )
            print(json.dumps(row, allow_nan=False), file=handle, flush=True)
            print(name, row["prompt"], row["cached"], row["correct"], flush=True)
            if row["cached"] < minimum:
                raise ValueError(f"Earlier prefix was lost on {name}")
            completed.append(row["correct"])
    assert all(completed) and installed.service() == source


def verify(path, log):
    from run import fingerprint, ROOT

    actual = fingerprint(ROOT / "runtime")
    checks = []
    for row, (key, msgs, expected, minimum) in zip(
        map(json.loads, path.read_text().splitlines()), cases(), strict=True
    ):
        ids = w.encode(w.render(msgs))
        assert row["source"] == actual and key == row["case"]
        assert row["ids"] == hashlib.sha256(str(ids).encode()).hexdigest()[:16]
        assert row["sha256"] == hashlib.sha256(row["content"].encode()).hexdigest()
        assert row["prompt"] == len(ids) and minimum <= row["cached"] < len(ids)
        assert 0 < row["tokens"] <= LIMIT and row["prompt"] + LIMIT <= 262144
        assert row["expected"] == expected and row["correct"] == (
            row["finish"] in ("stop", "eos") and row["content"].strip() == expected
        )
        checks.append({k: row[k] for k in ("case", "prompt", "cached", "correct")})
    text = log.read_text()
    assert text.count("Set aside ") >= 4 and text.count("Restored the previous document") >= 3
    return dict(checks=checks, restores=text.count("Restored the previous document"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check-log", type=Path)
    a = p.parse_args()
    if a.check_log:
        print(json.dumps(verify(a.out, a.check_log), indent=2))
    else:
        run(a.out)
