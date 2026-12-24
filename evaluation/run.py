"""Reproduce the two-server coding comparison. See evaluation/README.md."""

import argparse
import fcntl
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))


def options():
    p = argparse.ArgumentParser(prog="./eval-m5", description=__doc__)
    p.add_argument(
        "action",
        choices=("check", "prepare", "regrade", "smoke", "run"),
        help="Check isolation, make inputs, regrade recorded answers, try two live tickets, or run live.",
    )
    p.add_argument(
        "--suite",
        choices=("all", "primary", "python", "javascript", "debug", "context"),
        help="run defaults to primary. prepare and regrade default to all.",
    )
    p.add_argument(
        "--name",
        help="Separate working directory under evaluation/runs/. Reuse a name to resume.",
    )
    p.add_argument(
        "--datasets", type=Path, help="Folder of original EvalPlus .jsonl.gz files."
    )
    p.add_argument(
        "--gguf-dir", type=Path, help="Folder containing all three pinned .gguf files."
    )
    p.add_argument(
        "--port",
        type=int,
        default=18461,
        help="Loopback port. Only one server runs at once.",
    )
    p.add_argument(
        "--keep-awake",
        action="store_true",
        help="Prevent idle sleep during generation on AC.",
    )
    p.add_argument(
        "--max-hours",
        type=float,
        help="Stop generation after this many hours from launch.",
    )
    args = p.parse_args()
    if args.suite and args.action in ("smoke", "check"):
        p.error("This action has no --suite")
    if args.max_hours is not None and not 0 < args.max_hours < float("inf"):
        p.error("Expected positive finite hours")
    if not 1 <= args.port <= 65535:
        p.error("Invalid port")
    args.suite = args.suite or ("primary" if args.action == "run" else "all")
    args.name = args.name or (
        args.action
        if args.action in ("smoke", "check")
        else args.action + "-" + args.suite
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.name):
        p.error("Choose a simple run name")
    return args


def main():
    args = options()
    if not __debug__ or sys.version_info[:2] != (3, 13):
        raise SystemExit("Use ./eval-m5 with Python 3.13 and assertions enabled.")
    os.environ["M5_EVAL_NAME"] = args.name
    import paths

    paths.init()
    from grade import save, read
    from study import run

    # An interrupted run can be resumed. Never combine different suites or model runs with replays.
    with (paths.BASE / "study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This run is already active.")
        identity = dict(action=args.action, suite=args.suite)
        config = paths.BASE / "settings.json"
        if config.exists() and read(config) != identity:
            raise SystemExit(
                "The name is already used for a different experiment. Use another --name."
            )
        save(config, identity)
        print("Run directory", paths.BASE)
        run(args)


if __name__ == "__main__":
    main()
