"""Fetch exactly the pinned Glimmer text files into the shared HF cache and verify them."""

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
from huggingface_hub import hf_hub_download

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
TARGET_REV = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DRAFT_REV = "1966a87abdb368b106ae19d1382667ecf6d0b928"
# SHA-256 for the five LFS objects, Git blob ID for the template.
DIGESTS = {
    "chat_template.jinja": "57cf3bfd886ecc129d2a8e529c76fb7c83942915",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "model-00001-of-00004.safetensors": "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5",
    "model-00002-of-00004.safetensors": "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926",
    "model-00003-of-00004.safetensors": "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03",
    "model.safetensors": "65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e",
}


def fetch(name, offline, check):
    draft = name == "model.safetensors"
    path = Path(
        hf_hub_download(
            REPO + ("-assistant" if draft else ""),
            name,
            revision=DRAFT_REV if draft else TARGET_REV,
            local_files_only=offline,
        )
    )
    size = path.stat().st_size
    if check:
        with path.open("rb") as stream:
            if name == "chat_template.jinja":
                digest = hashlib.sha1(f"blob {size}\0".encode() + stream.read()).hexdigest()
            else:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != DIGESTS[name]:
            raise ValueError(f"File did not match the pinned revision: {path}")
    print("Verified" if check else "Found", name, f"{size:,} bytes", flush=True)
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--quick", action="store_true", help="Check file availability without reading entire files."
    )
    args = parser.parse_args()
    with ThreadPoolExecutor(2) as pool:
        total = sum(pool.map(lambda n: fetch(n, args.offline, args.quick is False), DIGESTS))
    print(f"{total:,} bytes in total")
