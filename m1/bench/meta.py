"""Vanilla Apple Silicon recipe from Meta's Muse Glimmer 1.5 GETTING_STARTED.md."""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".sources/m5/llama/work"
SERVER = WORK / "meta-build/bin/llama-server"
REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
LLAMA = "4ad6576f7e67ee72ca812e6619a0333302aafc8f"
GUIDE = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
TARGET = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT = "dflash-" + TARGET
PROJECTOR = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
FILES = {
    TARGET: (15686273440, "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
    DRAFT: (1883980192, "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"),
    PROJECTOR: (1664293760, "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"),
}
PORT = 9931


def command(matched):
    opts = [
        "-m",
        TARGET,
        "--mmproj",
        PROJECTOR,
        "--image-max-tokens",
        "4096",
        "--model-draft",
        DRAFT,
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "15",
        "-ngld",
        "999",
        "-ngl",
        "999",
        "-fa",
        "on",
    ]
    return [str(SERVER), *opts] + (["-c", "262144"] if matched else [])


def validate(settings, *, matched=False, length=0):
    """Keep vanilla and the context-only check distinct, even at the same size."""
    expected = dict(
        command=["llama-server", *command(matched)[1:]],
        llama_cpp=LLAMA,
        model=REV,
        guide=GUIDE,
        slots=4,
    )
    if matched:
        expected["context"] = 262144
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Unexpected {key} in Meta comparison")
    if settings.get("context", 0) < length or settings["context"] <= 0:
        raise ValueError("Request exceeds the actual context window")


def clean(env):
    return {k: v for k, v in env.items() if not k.startswith(("LLAMA_", "GGML_", "BAR_", "GLIMMER_"))}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_build():
    """Compare the source used by CMake against the upstream tarball byte for byte."""
    archive = WORK / f"llama-{LLAMA}.tar.gz"
    expected = "c8723d5bc3aef0d3fe2a84ace33cd7a3202b28800f0ae93e420e71b7d06e06d6"
    if sha(archive) != expected:
        raise ValueError("Unexpected llama.cpp source archive")
    checked = 0
    with tarfile.open(archive, "r|gz") as tree:
        for entry in tree:
            if not entry.isfile():
                continue
            relative = Path(entry.name).relative_to("llama.cpp-" + LLAMA)
            actual = WORK / "meta-src" / relative
            with tree.extractfile(entry) as f:
                if sha(actual) != hashlib.file_digest(f, "sha256").hexdigest():
                    raise ValueError(f"Local change in the control build at {relative}")
            checked += 1
    if not checked or not SERVER.is_file():
        raise ValueError("Missing stock llama.cpp build")
    return dict(
        commit=LLAMA,
        archive_sha256=expected,
        source_files=checked,
        binary_sha256=sha(SERVER),
        libraries={p.name: sha(p) for p in sorted(SERVER.parent.glob("*.dylib")) if not p.is_symlink()},
    )


def models(*, online=False, verify=False):
    from huggingface_hub import hf_hub_download

    snapshot = None
    for name, (size, digest) in FILES.items():
        path = Path(hf_hub_download(REPO, name, revision=REV, local_files_only=not online))
        if snapshot is not None and path.parent != snapshot:
            raise ValueError("Expected a single pinned snapshot")
        snapshot = path.parent
        if path.stat().st_size != size or (verify and sha(path) != digest):
            raise ValueError(f"Unexpected model data in {path}")
        if verify:
            print("verified", name, size, digest, flush=True)
    return snapshot


def get(path):
    with urlopen(f"http://127.0.0.1:{PORT}/{path}", timeout=4) as resp:
        return json.load(resp)


@contextlib.contextmanager
def server(matched, log):
    if (WORK / "meta-src/.glimmer-revision").read_text().strip() != LLAMA:
        raise RuntimeError("Expected a stock build of " + LLAMA)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))
    snapshot = models()
    cmd = command(matched)
    digest = sha(SERVER)
    print(shlex.join(["llama-server", *cmd[1:]]), flush=True)
    with log.open("x") as out:
        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd, cwd=snapshot, env=clean(os.environ), stdout=out, stderr=subprocess.STDOUT
        )
        try:
            while time.perf_counter() - start < 240:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text(errors="replace")[-1500:])
                try:
                    if get("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.15)
            else:
                raise RuntimeError("llama-server failed to start")
            elapsed = time.perf_counter() - start
            props = get("props")
            defaults = props["default_generation_settings"]
            n_ctx = defaults["n_ctx"]
            if matched and n_ctx != 262144:
                raise RuntimeError(f"Unexpected active context {n_ctx}")
            settings = dict(
                command=["llama-server", *cmd[1:]],
                llama_cpp=LLAMA,
                model=REV,
                guide=GUIDE,
                context=n_ctx,
                slots=props.get("total_slots"),
                startup=elapsed,
            )
            print(
                f"Ready in {elapsed:.2f}s. Active slot context {n_ctx}, slots {settings['slots']}",
                flush=True,
            )
            validate(settings, matched=matched)
            yield PORT, settings, proc, digest
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--download", action="store_true", help="Download all three GGUF files before checking them"
    )
    p.add_argument(
        "--build-only",
        action="store_true",
        help="Check the source tree without opening the weight files",
    )
    a = p.parse_args()
    if not a.build_only:
        models(online=a.download, verify=True)
    print(json.dumps(check_build(), indent=2))
