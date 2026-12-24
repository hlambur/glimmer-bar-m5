"""Launch the measured MLX server on loopback. See docs/64k.md and docs/256k.md."""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE / "runtime" / "serve.py"
CONTEXTS = {"64k": 65536, "256k": 262144}


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535")
    return port


def profile(name):
    return json.loads((HERE / "profiles.json").read_text())[name]


def clean_env():
    # An unrelated trial in the calling shell must never leak into a comparison.
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BAR_", "GLIMMER_")) and k not in ("PYTHONPATH", "PYTHONHOME")
    }


def settings(name, context, port):
    options = dict(profile(name), PORT=port_number(port), GLIMMER_CONTEXT=CONTEXTS[context])
    return {key: str(v) for key, v in options.items()}


def command(name, context, port):
    env = clean_env()
    env.update(settings(name, context, port))
    return [sys.executable, str(SERVER)], env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--context",
        type=str.lower,
        choices=CONTEXTS,
        default="64k",
        help="Combined prompt and completion limit. Default is 64k.",
    )
    parser.add_argument("--port", type=port_number, default=8000)
    parser.add_argument(
        "--reference-order",
        action="store_true",
        help="Use the original assistant arithmetic and eight-row verification.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print the selected settings without opening the server or loading weights.",
    )
    args = parser.parse_args()
    name = "reference-order" if args.reference_order else "default"
    if args.show:
        print(json.dumps(settings(name, args.context, args.port), indent=2, sort_keys=True))
        return
    cmd, env = command(name, args.context, args.port)
    print(
        f"glimmer-bar-m5 · {name} · {CONTEXTS[args.context]:,} tokens · "
        f"http://127.0.0.1:{args.port}/v1",
        flush=True,
    )
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
