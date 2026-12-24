"""Start the unmodified Meta control first, then compare this build serially."""

from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from native_jobs import MATCHED, CONTROL, EFFORTS

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = {"quick": 0, "native": 32768, "near-limit": 126976}
SUITES = (*DEPTHS, *MATCHED, "efforts", "edits", "project", "switch")
ALL = tuple(suite for suite in SUITES if suite not in {"plain", "quick"})


@dataclass(frozen=True)
class Job:
    pack: str
    engine: str
    depth: int | None

    def command(self, stem):
        if self.depth is None:
            return ["bench/native_jobs.py", stem, self.engine, self.pack]
        return ["bench/muse.py", stem, self.engine, "--size", str(self.depth)]


def plan(pack):
    if pack not in SUITES:
        raise ValueError(pack)
    if pack == "efforts":
        yield Job("plain", "muse", None)
        for option in ("plain", *EFFORTS, MATCHED["plain"]):
            yield Job(option, "m1", None)
        return
    yield Job(pack, "muse", DEPTHS.get(pack))
    yield Job(pack, "m1", DEPTHS.get(pack))
    if pack in MATCHED:
        yield Job(MATCHED[pack], "m1", None)


def output(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(
            "Use one trial name containing letters, digits, dots, dashes or underscores"
        )
    return ROOT / "results" / "repeats" / name


def write(path, cmd):
    with path.open("x") as out:
        subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=out, check=True)


def headline(label, result):
    def outcome(side):
        r = result[side]
        if r.get("scored"):
            return f"{r['passed']}/{r['scored']} correct"
        if side + "_correct" in result:
            return "correct" if result[side + "_correct"] else "incorrect"
        return f"{r['visible_answers']}/{len(r['cases'])} visible"

    inputs = "matched input tokens" if result["matched_inputs"] else "different reasoning settings"
    return (
        f"{label}  Meta {result['muse']['elapsed']:.2f}s {outcome('muse')}  "
        f"M1 {result['m1']['elapsed']:.2f}s {outcome('m1')}  "
        f"Meta time / M1 time = {result['elapsed_ratio']:.2f}  ({inputs})"
    )


def run(base, pack):
    for job in plan(pack):
        folder = base / job.pack
        folder.mkdir(exist_ok=True, parents=True)
        name = "vanilla" if job.engine == "muse" else "m1"
        stem = str((folder / name).relative_to(ROOT / "results"))
        if job.depth is None:
            audit = ["bench/verify_jobs.py", job.pack, "--base", str(base)]
            render = [*audit, "--render"]
        else:
            render = ["bench/native_prompts.py", "--size", str(job.depth)]
            audit = [
                "bench/verify_muse.py",
                "--folder",
                str(folder),
                "--size",
                str(job.depth),
            ]
        if job.engine == "muse" or job.pack in CONTROL:
            write(folder / "prompts.jsonl", render)
        subprocess.run(
            [
                sys.executable,
                "bench/measure_host.py",
                str(folder / f"{name}-host.jsonl"),
                *job.command(stem),
            ],
            cwd=ROOT,
            check=True,
        )
        if job.engine == "m1":
            report = folder / "report.json"
            write(report, audit)
            print(f"\nVerified {report}", flush=True)
            for label, result in json.loads(report.read_text())["groups"].items():
                print(headline(label, result), flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=(*SUITES, "all"),
        nargs="?",
        default="plain",
        help="With no arguments, use the plain coding tasks with no generation overrides, then match Meta's xhigh.",
    )
    p.add_argument(
        "--name", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    return p.parse_args(argv)


def main():
    args = arguments()
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 8000)) == 0:
            raise SystemExit(
                "Port 8000 is in use. Stop the Glimmer server before starting a comparison."
            )
    base = output(args.name)
    base.mkdir(parents=True, exist_ok=False)
    print("New results in", base, flush=True)
    for pack in ALL if args.suite == "all" else (args.suite,):
        run(base, pack)


if __name__ == "__main__":
    main()
