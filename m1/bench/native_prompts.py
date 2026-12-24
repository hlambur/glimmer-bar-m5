"""Independently render both native chat templates and compare encoded IDs.

Run once with the Muse Inference environment installed. The Meta path uses
the shipping template adapter in the original package, including its date.
The local path uses the server's chat preprocessing and tokenizer. The Meta
worker restores the numeric BOS stripped by the template before submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import muse
import workload
from run import ROOT


def token_digest(ids):
    return hashlib.sha256(str(ids).encode()).hexdigest()


def stock(cases):
    program = """
import json,sys
from pathlib import Path
import muse_inference
from muse_inference._glimmer_chat import SelectedTemplate
from muse_inference._vendor.llm_server.protocol import ChatMessage
from muse_inference._vendor.glimmer.serve import _ASSISTANT_HEADER
path=Path(muse_inference.__file__).parent/"tokenizers"/"glimmer_1_5"
tpl=SelectedTemplate(str(path),assistant_header=_ASSISTANT_HEADER,
                     strip_rendered_bos=True,append_generation_prompt_after_tool_response=True,
                     reasoning_efforts=("low","medium","high","xhigh"))
output=[]
for name,history,_,extra,_ in json.load(sys.stdin):
    opts={} if "reasoning_effort" not in extra else {"reasoning_effort":extra["reasoning_effort"]}
    messages=[ChatMessage(**m) for m in history]
    text=tpl.render(messages,template_kwargs=opts)
    tokens=[tpl._hf.bos_token_id]+tpl._hf.encode(text,add_special_tokens=False)
    output.append(tokens)
print(json.dumps(output))
"""
    cmd = [muse.BINARY.with_name("python"), "-c", program]
    data = subprocess.check_output(cmd, input=json.dumps(list(cases)), text=True)
    return json.loads(data)


def tuned(cases):
    from huggingface_hub import hf_hub_download
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    sys.path.insert(0, str(ROOT / "runtime"))
    import chat

    path = hf_hub_download(
        "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "chat_template.jinja",
        revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
        local_files_only=True,
    )
    text = (
        Path(path)
        .read_text()
        .replace("{%- generation %}", "")
        .replace("{%- endgeneration %}", "")
    )
    env = ImmutableSandboxedEnvironment()
    env.policies["json.dumps_kwargs"] = dict(separators=(",", ":"), ensure_ascii=False)
    template = env.from_string(text)
    for _, history, _, extra, _ in cases:
        req = chat.Chat(messages=history, **extra)
        yield workload.encode(chat.prompt(req, template)[0])


def records(size):
    a = list(muse.cases("muse", size=size))
    b = list(muse.cases("m1", size=size))
    yield from pairs(a, b)


def pairs(a, b):
    left = stock(a)
    for (name, *_), one, two in zip(a, left, tuned(b), strict=True):
        yield dict(
            case=name,
            muse_tokens=len(one),
            m1_tokens=len(two),
            muse_sha256=token_digest(one),
            m1_sha256=token_digest(two),
            same_input=one == two,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=muse.SNAPSHOT_TOKENS)
    args = parser.parse_args()
    for row in records(args.size):
        print(json.dumps(row))
