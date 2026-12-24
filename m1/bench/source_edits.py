"""Compare editing by path and symbol with also appending the current function.

Run immediately after installed.py while its synthetic snapshot is still cached.
This is a strict text comparison. Never execute the returned functions.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

from installed import ROOT, SEED, service
import workload as w


def pairs(source):
    functions = re.findall(
        r"^# services/region_(\d{5})/routing\.py\n"
        r"(def route_\1\(job, weights\):\n    shard = [^\n]+\n"
        r"    return weights\[shard\] if job\.ready else \d+)\nMANIFEST_\1 = '[A-F0-9]{8}'",
        source,
        flags=re.MULTILINE,
    )
    if len(functions) < 12:
        raise ValueError("Expected at least twelve complete modules in this fixture")
    # The middle record in each twelfth. Alternate which prompt goes first.
    for i in range(12):
        name, function = functions[len(functions) * (2 * i + 1) // 24]
        expected = re.sub(r"else \d+$", "else None", function)
        question = (
            f"In services/region_{name}/routing.py, edit route_{name} to return None "
            "when job.ready is false. Replace just the fallback integer literal with None. "
            "Keep all other characters unchanged. Return only the three lines of the function, "
            "starting with def. No file header, manifest, comments or fences."
        )
        prompts = [("path", question), ("excerpt", question + "\n\nCurrent function:\n" + function)]
        if i % 2:
            prompts.reverse()
        for mode, prompt in prompts:
            yield name, mode, prompt, expected


def schedule(source):
    cases = list(pairs(source))
    # Keep the same file out of consecutive prompts. Otherwise the server
    # could reuse almost the entire question the second time around.
    yield from cases[::2]
    yield from cases[1::2]


def exact(row, expected):
    return (
        not row["tools"]
        and row["finish"] in ("stop", "eos")
        and row["content"].rstrip("\n") == expected
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="Responses from installed.py")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digest = service()
    prior = {r["case"]: r for r in map(json.loads, args.prior.read_text().splitlines())}
    first = prior["fresh258048"]
    source, keys = w.fixture(258048, SEED)
    assert first["source"] == digest and first["seed"] == SEED and first["answers"] == keys
    assert prior["installed_tests"]["cached"] >= 258048
    base = [w.user(source), w.reply(" ".join(keys))]
    settings = json.loads((ROOT / "profiles.json").read_text())["default"]
    with args.out.open("x") as out:
        for name, mode, task, expected in schedule(source):
            row = w.measure(8000, "bar", base + [w.user(task)], 96, timeout=180)
            row.update(
                case=f"edit_{name}_{mode}",
                mode=mode,
                module=name,
                seed=SEED,
                profile="installed",
                source=digest,
                settings=settings,
                sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
                expected=expected,
                correct=exact(row, expected),
            )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
            print(row["case"], row["cached"], row["tokens"], round(row["elapsed"], 3), row["correct"])
            assert row["cached"] >= 258048
    assert service() == digest


if __name__ == "__main__":
    main()
