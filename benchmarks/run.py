"""Reproduce Glimmer measurements using only loopback inference servers."""

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import workload

# Keep upstream serve.py and the pinned M5 engine in separate module trees.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5"))
import launch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MANIFEST = json.loads((HERE / "manifest.json").read_text())
CLIENT = HERE / "original" / "bench.py"
PRINTED = re.compile(
    r"^(warmup|python|js|prose|copy): (\d+) tokens, first text ([0-9.]+)s, "
    r"total ([0-9.]+)s, ([0-9.]+) tok/s after first text, (\w+)\n",
    re.M,
)
# One warm-up per independent launch. Long edits must follow retrieval and its reply.
SUITES = {
    "mixed": (21, ["mixed"]),
    "writing": (0, ["generation"]),
    "file": (72, ["fileedit"]),
    "tools": (61, ["agent"]),
    "quality": (37, ["quality", "native", "agent", "coding", "edit", "holdout", "replay"]),
    "near64": (13, ["fresh64512", "lateedit64512"]),
    "depth64": (13, ["fresh65536"]),
    "depth128": (13, ["fresh131072"]),
    "near256": (13, ["fresh258048"]),
    "edits256": (13, ["fresh258048", "lateedit258048"]),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse_original(report):
    """Keep model whitespace. Remove exactly one newline added by print()."""
    cursor = 0
    rows = []
    for match in PRINTED.finditer(report):
        name, tokens, first, wall, speed, finish = match.groups()
        if match.start() <= cursor + 1 or report[match.start() - 1] != "\n":
            raise ValueError("Incomplete upstream answer")
        answer = report[cursor : match.start() - 1]
        rows.append(
            dict(
                case=name,
                tokens=int(tokens),
                ttft=float(first),
                elapsed=float(wall),
                tps=float(speed),
                finish=finish,
                content=answer,
            )
        )
        cursor = match.end()
    if not rows or cursor != len(report):
        raise ValueError("Incomplete benchmark output")
    return rows


def original_client(port, long_copies):
    env = dict(os.environ, PORT=str(port))
    rows = []
    cases = ["standard", "long", "repeat"] if long_copies else ["standard"]
    for case in cases:
        cmd = [sys.executable, str(CLIENT)] + ([] if case == "standard" else ["--long"])
        raw = subprocess.check_output(cmd, cwd=CLIENT.parent, env=env)
        batch = parse_original(raw.decode())
        expected = ["warmup", "python", "js", "prose", "copy"] if case == "standard" else ["copy"]
        if [r["case"] for r in batch] != expected:
            raise ValueError(f"Unexpected upstream task order in {case}")
        if case != "standard":
            batch[0]["case"] = case
        rows.extend(batch)
    return rows


def measure(name, port, seed=None, api="bar"):
    if name in ("standard", "upstream"):
        return original_client(port, name == "upstream")
    default_seed, suites = SUITES[name]
    rows = []
    workload.run(port, api, "warm", 0, rows.append)
    for suite in suites:
        workload.run(port, api, suite, default_seed if seed is None else seed, rows.append)
    if name == "mixed":
        if (
            not rows[1]["exact"]
            or rows[1]["cached"]
            or not all(r["tokens"] == 128 for r in rows[2:])
        ):
            raise ValueError("Check the fresh retrieval, cache or completion lengths")
    return rows


def save(rows, file, **info):
    if file is None:
        return
    for row in rows:
        record = dict(row, **info)
        record["sha256"] = digest(row["content"].encode())
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file, flush=True)


def display(rows):
    for r in rows[1:]:
        outcome = "" if "correct" not in r else (" pass" if r["correct"] else " FAIL")
        print(
            f"{r['case']:25} {r['tokens']:4d} tokens  {r['ttft']:8.3f} s first  "
            f"{r['elapsed']:8.3f} s total  {r['tps']:7.2f} tok/s{outcome}"
        )
    selected = rows[1:5] if rows[0]["case"] == "warmup" else rows[1:]
    total = sum(r["elapsed"] for r in selected)
    print(f"Wall time excluding warm-up and extra --long copies  {total:.3f} s")
    scored = [r["correct"] for r in rows if "correct" in r]
    if scored:
        print(f"Checks passed  {sum(scored)}/{len(scored)}")
    return total


def materialize(directory, context):
    """Recover only the original server files from the pinned Git ancestor."""
    sha = MANIFEST["original_commit"]
    for name, expected in MANIFEST["original"].items():
        try:
            raw = subprocess.check_output(["git", "-C", str(ROOT), "show", sha + ":" + name])
        except subprocess.CalledProcessError:
            raise SystemExit(
                f"Missing baseline {sha}. Use a full clone including the upstream history."
            )
        if digest(raw) != expected:
            raise ValueError(f"Unexpected source file {name}")
        (directory / name).write_bytes(raw)
    if context == "256k":
        patch = HERE / "limit-only.patch"
        if digest(patch.read_bytes()) != MANIFEST["context_patch"]:
            raise ValueError("The context-only patch has changed")
        subprocess.run(["patch", "-f", "-p1", "-i", str(patch)], cwd=directory, check=True)
    return directory / "serve.py"


def baseline(directory, context, port):
    server = materialize(directory, context)
    env = dict(launch.clean_env(), PORT=str(port))
    if context == "256k":
        env["GLIMMER_CONTEXT"] = "262144"
    return [sys.executable, str(server)], env


def model_info(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        if resp.status == 200:
            return json.loads(resp.read())["data"][0]
    finally:
        conn.close()


@contextmanager
def serve(cmd, env, port, limit, log):
    # Refuse to time a pre-existing service by accident.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    with log.open("xb") as stream:
        process = subprocess.Popen(
            cmd, cwd=Path(cmd[1]).parent, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log}")
                try:
                    model = model_info(port)
                except OSError:
                    model = None
                if model:
                    if model.get("id") != "glimmer-1.5" or model.get("context_length") != limit:
                        raise RuntimeError(f"Unexpected model or capacity on port {port}")
                    break
                time.sleep(0.2)
            else:
                raise TimeoutError(f"Server unavailable. See {log}")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def compare(args):
    """One server at a time. Match the published eight-pair 64K schedule."""
    target = Path(args.out) if args.out else HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(exist_ok=False, parents=True)
    print("Results", target, flush=True)
    role = "reference-order" if args.reference_order else "default"
    times = {suite: {"original": [], role: []} for suite in ("upstream", "mixed")}
    with TemporaryDirectory() as directory, (target / "requests.jsonl").open("x") as file:
        commands = {
            "original": baseline(Path(directory), "64k", args.port),
            role: launch.command(role, "64k", args.port),
        }
        for n in range(args.pairs):
            for suite in times:
                order = ["original", role]
                if (n % 2 == 1) != (suite == "mixed"):
                    order.reverse()
                answers = {}
                for name in order:
                    label = f"{suite}-{n + 1:02d}-{name}"
                    print(f"\n{label}", flush=True)
                    cmd, env = commands[name]
                    with serve(cmd, env, args.port, 65536, target / (label + ".log")):
                        rows = measure(suite, args.port, 21 + n)
                    save(rows, file, label=label, profile=name, workload=suite, pair=n + 1)
                    times[suite][name].append(display(rows))
                    answers[name] = rows[1:5]
                left, right = answers["original"], answers[role]

                def keys(rows):
                    return [(r["case"], r.get("ids"), r.get("prompt")) for r in rows]

                if keys(left) != keys(right):
                    raise RuntimeError("Mismatched requests. Inspect the raw results.")
                print(
                    f"Identical responses  {sum(a['content'] == b['content'] for a, b in zip(left, right))}/4"
                )
    for suite, series in times.items():
        a, b = median(series["original"]), median(series[role])
        print(f"{suite}  original {a:.3f} s  {role} {b:.3f} s  ratio {a / b:.2f}x")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["compare", "baseline", "standard", "upstream", *SUITES])
    p.add_argument("--port", type=launch.port_number, default=8000)
    p.add_argument(
        "--seed", type=int, help="Snapshot seed. Defaults match the first recorded trial."
    )
    p.add_argument(
        "--api", choices=("bar", "llama"), default="bar", help="Client mode for a running server"
    )
    p.add_argument("--context", type=str.lower, choices=launch.CONTEXTS, help="baseline only")
    p.add_argument(
        "--pairs", type=int, help="compare only. Default 1. Use 8 for the published schedule."
    )
    p.add_argument("--reference-order", action="store_true", help="compare only")
    p.add_argument("--out", help="New JSONL file, or a new directory for compare")
    args = p.parse_args()
    if args.suite != "compare" and (args.pairs is not None or args.reference_order):
        p.error("--pairs and --reference-order require compare")
    if args.context and args.suite != "baseline":
        p.error("--context is only used to launch the baseline")
    if args.suite in ("compare", "baseline", "standard", "upstream") and (
        args.api != "bar" or args.seed is not None
    ):
        p.error("This suite uses glimmer-bar with fixed prompts")
    if args.suite == "compare":
        if args.pairs is None:
            args.pairs = 1
        if args.pairs < 1:
            p.error("--pairs must be positive")
        compare(args)
    elif args.suite == "baseline":
        if args.out:
            p.error("baseline starts a server. Use --out with the client instead.")
        with TemporaryDirectory() as directory:
            cmd, env = baseline(Path(directory), args.context or "64k", args.port)
            subprocess.run(cmd, cwd=directory, env=env, check=True)
    else:
        if args.out:
            dest = Path(args.out)
            if dest.exists():
                p.error(f"{dest} already exists. Choose a new output file.")
            dest.parent.mkdir(parents=True, exist_ok=True)
        rows = measure(args.suite, args.port, args.seed, args.api)
        if args.out:
            with dest.open("x") as file:
                save(rows, file, workload=args.suite, api=args.api)
        display(rows)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except ConnectionRefusedError:
        raise SystemExit("Start a matching server on this port first, or use ./bench-m5 compare.")
