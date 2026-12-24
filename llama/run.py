"""Start the stock or patched llama.cpp control from the 256K study."""

import argparse
import json
import os
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "Muse-Glimmer-1.5-30B"


def command(variant, models, port, draft7=False):
    if variant not in ("meta", "m5") or (variant != "meta" and draft7):
        raise ValueError("Use --draft7 only with meta.")
    if not 1 <= port <= 65535:
        raise ValueError("Expected a port in 1..65535.")
    cfg = json.loads((HERE / "profile.json").read_text()) if variant == "m5" else {}
    target = models / f"{MODEL}-INT4-Q4_K.gguf"
    assistant = models / f"dflash-{MODEL}-INT4-Q4_K.gguf"
    projector = models / f"mmproj-{MODEL}-INT4.gguf"
    binary = HERE / "work" / (variant + "-build") / "bin/llama-server"
    args = [
        str(binary),
        "-m",
        str(target),
        "--mmproj",
        str(projector),
        "--image-max-tokens",
        "4096",
        "--model-draft",
        str(assistant),
        "--spec-type",
        cfg.get("spec", "draft-dflash"),
        "--spec-draft-n-max",
        str(cfg.get("draft", 7 if draft7 else 15)),
        "-ngld",
        "999",
        "-ngl",
        "999",
        "-fa",
        "on",
        "-c",
        "262144",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        "glimmer-1.5",
        *cfg.get("flags", []),
    ]
    options = {k: str(v) for k, v in cfg.get("env", {}).items()}
    return args, options, (binary, target, assistant, projector)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("meta", "m5"))
    p.add_argument("--models", type=Path, default=HERE / "work/models")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--show",
        action="store_true",
        help="Print the command without loading weights or starting a server.",
    )
    p.add_argument(
        "--draft7",
        action="store_true",
        help="Stock binary only. Change the draft length from 15 to 7.",
    )
    opts = p.parse_args()
    try:
        args, options, files = command(opts.variant, opts.models, opts.port, opts.draft7)
    except ValueError as err:
        p.error(str(err))
    if opts.show:
        print(shlex.join(["env", *[f"{k}={v}" for k, v in sorted(options.items())], *args]))
        return
    for path in files:
        if not path.is_file():
            p.error(f"{path} is missing. See llama/README.md.")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_ARG_", "LLAMA_KV_ROWS_", "GGML_METAL_", "BAR_", "GLIMMER_"))
    }
    env.update(options)
    os.execve(args[0], args, env)


if __name__ == "__main__":
    main()
