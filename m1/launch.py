"""Serve Glimmer 1.5 locally on the M1 Max using the verified offline files."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535")
    return port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=port_number, default=8000)
    parser.add_argument("--context", type=str.lower, choices=("64k", "128k", "256k"), default="256k")
    parser.add_argument(
        "--no-edit-history",
        action="store_true",
        help="Keep the live conversation and editable tail only. Disable temporary storage for older edits.",
    )
    parser.add_argument(
        "--single-chat",
        action="store_true",
        help="Keep a single conversation. Disable the secondary temporary snapshot.",
    )
    parser.add_argument(
        "--show", action="store_true", help="Show active settings without running the model."
    )
    args = parser.parse_args()
    settings = json.loads((ROOT / "profiles.json").read_text())["default"]
    settings.update(
        PORT=args.port,
        GLIMMER_CONTEXT=int(args.context[:-1]) * 1024,
        HF_HUB_OFFLINE=1,
        HF_HUB_DISABLE_TELEMETRY=1,
        GLIMMER_VOLATILE=1,
    )
    if args.single_chat or args.no_edit_history:
        settings["BAR_PARK_AT"] = 0
    if args.no_edit_history:
        settings.update(BAR_ARCHIVE_AT=0, BAR_SEEK=0)
    settings = {k: str(v) for k, v in settings.items()}
    if args.show:
        print(json.dumps(settings, indent=2, sort_keys=True))
        return
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BAR_", "GLIMMER_")) and k not in ("PYTHONPATH", "PYTHONHOME")
    }
    env.update(settings)
    print(
        f"Glimmer 1.5 · M1 Max · {int(settings['GLIMMER_CONTEXT']):,} tokens · "
        f"http://127.0.0.1:{args.port}/v1",
        flush=True,
    )
    os.execve(sys.executable, [sys.executable, "-u", str(ROOT / "runtime" / "serve.py")], env)


if __name__ == "__main__":
    main()
