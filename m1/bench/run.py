"""Start an isolated loopback server per trial and stream measurements to JSONL."""

from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
import workload

SUITES = {
    "quality": ["quality", "native", "agent", "coding", "edit", "holdout", "replay"],
    "long": ["fresh258048", "lateedit258048"],
    "near": ["fresh258048"],
    "write": ["generation"],
    "depth64": ["fresh65536"],
    "depth128": ["fresh131072"],
}


def upstream(dest):
    source = ROOT / ".sources" / "upstream"
    for name in ["glimmer.py", "chat.py", "metal.py", "serve.py", "glp.py", "verify.metal"]:
        shutil.copyfile(source / name, dest / name)
    glimmer = dest / "glimmer.py"
    contents = glimmer.read_text()
    old = "WIDTH, WINDOW, CHUNK, CONTEXT = 8, 2048, 128, 65536"
    assert contents.count(old) == 1
    glimmer.write_text(contents.replace(old, old.replace("65536", "262144")))
    return dest / "serve.py"


def empty_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fingerprint(folder):
    """Content identity of the Python and Metal used by the benchmark child."""
    files = [f for f in folder.iterdir() if f.suffix in (".py", ".metal")]
    digest = hashlib.sha256()
    for path in sorted(files + [ROOT / "uv.lock"], key=lambda p: p.name):
        digest.update(path.name.encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@contextlib.contextmanager
def server(profile, options, log):
    port = empty_port()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BAR_", "GLIMMER_")) and k not in ("PYTHONPATH", "PYTHONHOME")
    }
    with tempfile.TemporaryDirectory() as temp, log.open("x") as output:
        if profile == "upstream":
            path = upstream(Path(temp))
            settings = {}
        else:
            path = ROOT / "runtime" / "serve.py"
            settings = json.loads((ROOT / "profiles.json").read_text())[profile]
        settings.update(options)
        env.update(
            {k: str(v) for k, v in settings.items()},
            PORT=str(port),
            GLIMMER_CONTEXT="262144",
            GLIMMER_VOLATILE="1",
            PYTHONUNBUFFERED="1",
        )
        child = subprocess.Popen(
            [sys.executable, str(path)], stdout=output, stderr=subprocess.STDOUT, env=env, cwd=temp
        )
        try:
            for _ in range(600):
                if child.poll() is not None:
                    raise RuntimeError(log.read_text()[-1400:])
                try:
                    with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
                        info = json.load(resp)["data"][0]
                        assert info["context_length"] == 262144 and info["id"] == "glimmer-1.5"
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Server failed to start")
            yield port, settings, child, fingerprint(path.parent)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def trial(name, profile, suites, seed, options):
    dest = ROOT / "results" / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    with (
        dest.with_suffix(".jsonl").open("x") as output,
        server(profile, options, dest.with_suffix(".log")) as (port, settings, proc, source),
    ):
        print(f"{name} {profile} {port} pid {proc.pid}", flush=True)

        first_answer = None

        def emit(r):
            nonlocal first_answer
            if r["case"] == "fresh258048":
                first_answer = r["content"]
            r.update(
                profile=profile,
                settings=settings,
                source=source,
                sha256=hashlib.sha256(r["content"].encode()).hexdigest(),
            )
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=output, flush=True)
            status = "pass" if r.get("correct") else "FAIL" if "correct" in r else ""
            print(
                f"{name} {r['case']} {r['prompt']} ({r['cached']} cached) + {r['tokens']}, first {r['ttft']:.3f}s, total {r['elapsed']:.3f}s, {r['tps']:.2f} tok/s {status}",
                flush=True,
            )

        workload.run(port, "bar", "warm", 0, emit)
        for label in suites:
            if label == "effort":
                import effort

                effort.run(port, seed, emit)
                continue
            if label == "interrupted":
                import retry

                retry.run(port, seed, emit)
                continue
            if label == "long-followups":
                if first_answer is None:
                    raise ValueError("Run near before long-followups")
                import followups

                followups.run(port, seed, first_answer, emit)
                continue
            if label in ("boundary", "boundary-unedited"):
                import capacity

                capacity.run(port, seed, emit, edited=label == "boundary")
                continue
            for what in SUITES.get(label, [label]):
                workload.run(port, "bar", what, seed, emit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("profile")
    parser.add_argument("suites", nargs="+")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--set", action="append", default=[], metavar="BAR_OPTION=VALUE")
    args = parser.parse_args()
    opts = dict(p.split("=", 1) for p in args.set)
    if any(not k.startswith("BAR_") for k in opts):
        parser.error("use --set BAR_OPTION=value")
    trial(args.name, args.profile, args.suites, args.seed, opts)
