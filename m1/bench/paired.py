"""Alternate Meta's unmodified recipe and the M1 runtime, one warm server per trial."""

import argparse
from run import trial


def plan(pairs=8, first=21):
    for number in range(pairs):
        seed = first + number
        order = [("meta", "meta-auto"), ("m1", "default")]
        if number % 2:
            order.reverse()
        tests = ["mixed"]
        if number < 3:
            tests.append("fileedit")
        if number == 0:
            tests.extend(["write", "plain"])
        for label, profile in order:
            yield label, profile, tests, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--first", type=int, default=21)
    parser.add_argument("--prefix", default="")
    parser.add_argument(
        "--only",
        choices=["meta", "m1", "both"],
        default="both",
        help="Reuse a recorded other side with identical inputs",
    )
    args = parser.parse_args()
    for label, profile, tests, seed in plan(args.pairs, args.first):
        if args.only in ("both", label):
            trial(f"{args.prefix}{label}-mix-{seed}", profile, tests, seed, {})
