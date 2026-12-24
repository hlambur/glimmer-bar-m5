"""Native OpenAI tests for the unmodified Meta Muse Inference Mac quickstart.

Run this separately from the GGUF recipe. Both are Meta releases, but use
different engines and different model exports. No flags are added to serve.
"""

import argparse
import contextlib
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

from run import ROOT, server as mlx_server
import generation
import workload as w

BINARY = ROOT / ".sources/muse-env/bin/muse-inference"
RELEASE = "0.1.0rc7"
REVISION = "e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9"
PTE_SHA = "43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c"
PTE_SIZE = 16239454976
PORT = 8000
SNAPSHOT_TOKENS = 32768


def command(fixed):
    return [str(BINARY), "serve"] + (["--context", "262144"] if fixed else [])


def clean(env):
    return {
        k: v
        for k, v in env.items()
        if not k.startswith(("MUSE_", "ET_MLX_", "GLIMMER_", "BAR_", "LLAMA_", "GGML_", "MLX_"))
        and k not in ("PYTHONHOME", "PYTHONPATH", "HF_HUB_OFFLINE")
    }


def metadata(fixed, ctx):
    return dict(
        command=["muse-inference", *command(fixed)[1:]],
        version=RELEASE,
        revision=REVISION,
        variant="metal-int4-text",
        model="glimmer_1_5",
        context=ctx,
        model_sha256=PTE_SHA,
        model_bytes=PTE_SIZE,
    )


def validate(info, *, fixed=False):
    for key, expected in metadata(fixed, 262144 if fixed else 131072).items():
        if info.get(key) != expected:
            raise ValueError(f"Wrong {key} for the Muse Inference trial")


def worker_config(log):
    """Validate the actual process defaults printed by the stock Mac worker."""
    selected, sep, tail = log.partition("Config: ")
    if not sep or not selected.strip().startswith("Model: "):
        raise ValueError("No worker startup settings")
    path = Path(selected.strip().removeprefix("Model: "))
    if path.parts[-3:] != (REVISION, "metal-int4-text", "model.pte"):
        raise ValueError("Wrong selected model revision")
    actual, _ = json.JSONDecoder().raw_decode(tail.lstrip())
    expected = dict(
        model_id="glimmer_1_5",
        host="127.0.0.1",
        port=PORT,
        context=131072,
        default_max_tokens=16384,
        concurrency=4,
        prefix_cache_entries=8,
        prefix_checkpoint_prompt_end="every",
        reasoning_efforts=["low", "medium", "high", "xhigh"],
        dflash=True,
        dflash_n_draft=7,
        kv_storage=None,
        helion_attention=True,
        helion_kernels=True,
        device_optimized_linears=True,
        worker="muse_glimmer_batching_worker",
    )
    for name, value in expected.items():
        if name not in actual or type(actual[name]) is not type(value) or actual[name] != value:
            raise ValueError(f"Baseline worker default changed: {name}")
    return actual


def artifacts():
    """Check the wheel inventory and pin the model selected by the Mac CLI."""
    from huggingface_hub import hf_hub_download

    model = Path(
        hf_hub_download(
            "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch",
            "metal-int4-text/model.pte",
            revision=REVISION,
            local_files_only=True,
        )
    )
    if model.stat().st_size != PTE_SIZE or model.resolve().name != PTE_SHA:
        raise ValueError("Unexpected ExecuTorch export")
    # 'pull' verifies the full download against the Hub. Avoid rereading
    # 16 GB in the middle of a performance trial.
    environment = clean(os.environ)
    allow = subprocess.check_output([BINARY, "pull", "--list"], text=True, env=environment)
    selected = allow.partition("Available models")[0]
    if "metal-int4-text" not in selected or "vision" in selected:
        raise ValueError("Select the official text-only Glimmer 1.5 model via pull first")
    checks = """
from importlib.metadata import distribution
import hashlib,base64,json
d=distribution("muse-inference")
hashes={}
for entry in d.files:
 if entry.hash and str(entry).startswith("muse_inference/"):
    assert entry.hash.mode == "sha256"
    with entry.locate().open("rb") as f:
       digest=hashlib.file_digest(f,"sha256")
    assert base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=") == entry.hash.value
    hashes[str(entry)]=digest.hexdigest()
print(json.dumps(dict(version=d.version,files=len(hashes),wheel=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),worker=hashes['muse_inference/_native/muse_glimmer_batching_worker'],template=hashes['muse_inference/tokenizers/glimmer_1_5/chat_template.jinja'],tokenizer=hashes['muse_inference/tokenizers/glimmer_1_5/tokenizer.json'])))
"""
    report = json.loads(
        subprocess.check_output([BINARY.with_name("python"), "-c", checks], env=environment)
    )
    assert report["version"] == RELEASE and report["files"] > 10
    for name, tag in (("chat_template.jinja", "template"), ("tokenizer.json", "tokenizer")):
        path = Path(
            hf_hub_download(
                "meta-models/Muse-Glimmer-1.5-30B-INT4",
                name,
                revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
                local_files_only=True,
            )
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == report[tag]
    return report


@contextlib.contextmanager
def vanilla(log, fixed=False):
    record = artifacts()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError("Port 8000 is occupied. Leave the running process alone.")
    with log.open("x") as stream:
        start = time.monotonic()
        child = subprocess.Popen(
            command(fixed),
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=clean(os.environ),
            start_new_session=True,
        )
        try:
            while time.monotonic() - start < 240:
                if child.poll() is not None:
                    raise RuntimeError(log.read_text()[-1600:])
                try:
                    with urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as resp:
                        details = json.load(resp)["data"][0]
                    assert details["id"] == "glimmer_1_5"
                    settings = metadata(fixed, details["context_length"])
                    validate(settings, fixed=fixed)
                    settings.update(startup=time.monotonic() - start, artifacts=record)
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError(log.read_text()[-1600:])
            yield PORT, settings, child, record["wheel"]
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=20)


def cases(engine, *, size=SNAPSHOT_TOKENS, seed=29):
    model = "glimmer_1_5" if engine == "muse" else "glimmer-1.5"

    def extra(level):
        return dict(model=model, **({"reasoning_effort": level} if level else {}))

    yield "warm", [w.user("Return only the integer equal to 13 + 29.")], 128, extra("low"), []
    # All eight coding requests are distinct, preventing a free prompt-cache hit.
    for i, (name, prompt) in enumerate(generation.PROMPTS.items()):
        if i < 3:
            label, level = "default", None
        elif i < 6:
            label, level = "same_template", None if engine == "muse" else "xhigh"
        else:
            label, level = "low", "low"
        yield (
            label + "_" + name,
            [w.user(prompt + " Give complete source code only. Include imports.")],
            192,
            extra(level),
            [],
        )
    # Leave room for a natural stop. The code is synthetic. The answer is
    # checked as text without executing anything from the model.
    for name, symbol, arg, old, new, var, level in [
        ("default_edit", "retryable", "status", "500", "502", "attempts", None),
        (
            "same_template_edit",
            "within_quota",
            "count",
            "40",
            "48",
            "remaining",
            None if engine == "muse" else "xhigh",
        ),
    ]:
        op = ">=" if symbol == "retryable" else "<"
        original = (
            f"def {symbol}({arg}: int, {var}: int) -> bool:\n"
            f"    if {var} <= 0:\n"
            f"        return False\n"
            f"    return {arg} {op} {old}"
        )
        task = (
            f"In {symbol}, change the threshold from {old} to {new}. "
            "Return the complete Python function only. Preserve every other character, "
            "including indentation. No explanation or Markdown fences.\n\n" + original
        )
        yield name, [w.user(task)], 1536, extra(level), [original.replace(old, new)]
    if size:
        text, keys = w.fixture(size, seed)
        start = [w.user(text)]
        yield "snapshot", start, 384, extra("low"), keys
        yield "follow", start + [w.reply(" ".join(keys)), w.user(w.FOLLOW)], 192, extra("low"), []


def check_limit(port, model):
    prompt = w.fixture(258048, 13)[0]
    body = json.dumps(dict(model=model, messages=[w.user(prompt)], max_tokens=128, temperature=0))
    con = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        con.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = con.getresponse()
        detail = response.read(1500).decode(errors="replace")
        if response.status != 400 or "context" not in detail.lower():
            raise ValueError((response.status, detail[:150]))
        return dict(status=response.status, body=json.loads(detail))
    finally:
        con.close()


def run(name, engine, size):
    dest = ROOT / "results" / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    log = dest.with_suffix(".log")
    chosen = "muse" if engine.startswith("muse") else "m1"
    ctx = vanilla(log, engine == "muse-256k") if chosen == "muse" else mlx_server("default", {}, log)
    with ctx as (port, settings, child, source), dest.with_suffix(".jsonl").open("x") as f:
        print(name, port, child.pid, flush=True)
        if engine == "muse":
            limit = check_limit(port, settings["model"])
            with dest.with_name(dest.name + "-limit.json").open("x") as h:
                print(json.dumps(limit, indent=2), file=h)
            print("Near 256K with the default window", limit["status"], flush=True)
        for case, msgs, cap, extra, answers in cases(chosen, size=size):
            row = w.measure(port, chosen, msgs, cap, native="plain", extra=extra)
            row.update(
                case=case,
                profile=engine,
                settings=settings,
                source=source,
                budget=cap,
                requested_effort=extra.get("reasoning_effort"),
                sha256=hashlib.sha256(row["content"].encode()).hexdigest(),
                messages_sha256=hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest(),
            )
            if answers:
                row.update(answers=answers, correct=row["content"].strip() == " ".join(answers))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(
                case,
                row["prompt"],
                row["cached"],
                row["tokens"],
                round(row["ttft"], 3),
                round(row["elapsed"], 3),
                round(row["tps"], 2),
                "answer chars",
                len(row["content"]),
                row.get("correct", ""),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("engine", choices=("muse", "muse-256k", "m1"))
    parser.add_argument("--size", type=int, default=SNAPSHOT_TOKENS)
    a = parser.parse_args()
    run(a.name, a.engine, a.size)
