"""Check recorded answers and recompute scores without executing any of the answers."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from scores import all_pairs, summarize, validate_recording  # noqa: E402
from recordings import read_archive  # noqa: E402


def inspect_case(folder, suite, task):
    rows, answers = read_archive(folder)
    found = False
    for r in rows:
        if (r["suite"], r["task"]) != (suite, task):
            continue
        found = True
        print(
            f"{r['engine']} · {r['step']} · {r['outcome']} · {float(r['seconds']):.3f} s"
        )
        body = answers[r["output_sha256"]]
        text = body if isinstance(body, str) else json.dumps(body, indent=2)
        # Display as inert text, even if a model emitted terminal controls.
        print(
            "".join(
                c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text
            )
        )
    if not found:
        raise SystemExit(
            "No matching record. Choose a suite and task from attempts.csv."
        )


def disagreements(folder, suite):
    pairs = all_pairs(read_archive(folder)[0])
    if suite not in pairs:
        raise SystemExit("Choose a paired view from " + ", ".join(sorted(pairs)))
    different = [
        r for r in pairs[suite] if r["meta"]["pass_all"] != r["bar"]["pass_all"]
    ]
    print(f"{len(different)} of {len(pairs[suite])} tasks changed pass/fail outcome.")
    print("Task\tStock\tTuned")
    for r in sorted(different, key=lambda x: x["task"]):
        print(r["task"], r["meta"]["g"]["outcome"], r["bar"]["g"]["outcome"], sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Calculate the 95%% paired intervals with NumPy.",
    )
    parser.add_argument(
        "--run",
        type=Path,
        help="Analyze a new run instead of checking the published totals.",
    )
    inspect = parser.add_mutually_exclusive_group()
    inspect.add_argument(
        "--case",
        nargs=2,
        metavar=("SUITE", "TASK"),
        help="Print the recorded answers as text.",
    )
    inspect.add_argument(
        "--disagreements",
        metavar="SUITE",
        help="Show all tasks where only one answer passed, for example primary or fix.",
    )
    parser.add_argument("--json", type=Path, help="Save detailed statistics.")
    opts = parser.parse_args()
    if opts.case or opts.disagreements:
        if opts.json or opts.bootstrap:
            parser.error("Use inspection options on their own or with --run.")
        if not opts.run:
            validate_recording(HERE / "results")
        if opts.case:
            inspect_case(opts.run or HERE / "results", *opts.case)
        else:
            disagreements(opts.run or HERE / "results", opts.disagreements)
        sys.exit(0)
    report = summarize(
        opts.run or HERE / "results", opts.bootstrap, published=opts.run is None
    )
    if opts.json:
        opts.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
