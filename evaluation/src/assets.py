"""Pinned downloads. Regrading uses only the tokenizer and EvalPlus inputs."""

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

from paths import BASE, CACHE, EVAL, ROOT
from prepare import PUBLIC
from huggingface_hub import hf_hub_download

MODELS = json.loads((EVAL / "models.json").read_text())
DATASETS = {
    "HumanEvalPlus": ("humanevalplus_release", "v0.1.10"),
    "MbppPlus": ("mbppplus_release", "v0.2.0"),
}


def check_file(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} SHA-256 {digest} differs from {expected}")
    return path


def datasets(source=None):
    for name, (project, release) in DATASETS.items():
        filename = name + ".jsonl.gz"
        target = BASE / "data" / filename
        expected = PUBLIC[name][1]
        if not target.exists():
            cached = (source or CACHE) / filename
            if not cached.exists() and source is None:
                if os.environ.get("HF_HUB_OFFLINE") == "1":
                    raise FileNotFoundError(
                        f"Offline. Supply {filename} with --datasets."
                    )
                CACHE.mkdir(parents=True, exist_ok=True)
                url = f"https://github.com/evalplus/{project}/releases/download/{release}/{filename}"
                print("Fetching", url)
                tmp = cached.with_suffix(f".{os.getpid()}.part")
                with (
                    urllib.request.urlopen(url, timeout=90) as response,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(response, f)
                check_file(tmp, expected).replace(cached)
            shutil.copyfile(check_file(cached, expected), target)
        check_file(target, expected)


def model_asset(tag, name, local=None):
    source = MODELS[tag]
    path = (
        local / name
        if local
        else Path(
            hf_hub_download(source["repository"], name, revision=source["revision"])
        )
    )
    return check_file(path, source["files"][name])


def tokenizer():
    model_asset("INT4", "tokenizer.json")


def for_servers(gguf):
    exe = ROOT / "llama/work/meta-build/bin/llama-server"
    if not exe.is_file():
        raise FileNotFoundError(
            "Build the stock server first with ./llama/build.sh meta"
        )
    local = ROOT / "llama/work/models"
    if gguf is None and local.is_dir():
        gguf = local
    print(
        "Checking pinned files for the two text servers (about 35 GB including GGUF)."
    )
    for tag, source in MODELS.items():
        for name in source["files"]:
            path = model_asset(tag, name, gguf if tag == "GGUF" else None)
            if tag == "GGUF":
                folder = path.parent
    return folder
