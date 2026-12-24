"""Compare longer speculative copy spans on the exact same file edits."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import trial

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default="experiments/")
    args = ap.parse_args()
    # Latin square order, one fresh model and standard warm-up per test.
    sizes = [128, 256, 512]
    for offset in range(3):
        for cap in sizes[offset:] + sizes[:offset]:
            seed = 21 + offset
            name = f"{args.prefix}copy{cap}-{seed}"
            trial(name, "default", ["fileedit"], seed, {"BAR_COPY_MAX": cap})
