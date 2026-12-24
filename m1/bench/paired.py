"""Alternate order for the same short workloads. Each trial starts a fresh server."""

import argparse
from run import trial

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--first", type=int, default=21)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    for number in range(args.pairs):
        seed = args.first + number
        order = [("upstream", "upstream"), ("m1", "default")]
        if number % 2:
            order.reverse()
        tests = ["mixed"]
        if number < 3:
            tests.append("fileedit")
        if number == 0:
            tests.append("write")
        for label, profile in order:
            trial(f"{args.prefix}{label}-mix-{seed}", profile, tests, seed, {})
