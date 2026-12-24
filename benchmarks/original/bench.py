"""Time the local streaming API using the model's token counts."""
import json
import os
import sys
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter

headers = {"Content-Type": "application/json"}
doc = (Path(__file__).parent / "docs/notes.md").read_text()
long = "--long" in sys.argv
end = "### Earlier speculative decoding comparison" if long else "| Prefix tokens"
passage = doc[doc.index("Each target KV head"):doc.index(end)].strip()
cases = [
    ("warmup", "What is the capital of France? Answer in one sentence."),
    ("python", "Write a Python function for binary search on a sorted list, with types and a docstring. Output code only."),
    ("js", "Implement an LRU cache with a capacity limit using a JavaScript Map. Output code only."),
    ("prose", "In 100 words explain why the sky looks blue. Use plain ASCII."),
    ("copy", "Repeat the passage below verbatim. Output only the original text.\n\n" + passage),
]
if long:
    cases = [("copy", "Repeat this entire passage word for word. Output only the original passage.\n\n" + passage)]
for name, prompt in cases:
    body = dict(messages=[dict(role="user", content=prompt)], stream=True, max_tokens=800 if long else 192,
                stream_options={"include_usage": True})
    conn = HTTPConnection("127.0.0.1", int(os.getenv("PORT", 8000)), timeout=180)
    tokens = None
    start = perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(resp.read())
    parts = []
    for line in resp:
        if not line.strip():
            continue
        if line == b"data: [DONE]\n":
            break
        event = json.loads(line[6:])
        if "usage" in event:
            tokens = event["usage"]["completion_tokens"]
            continue
        choice = event["choices"][0]
        if part := choice["delta"].get("content"):
            if not parts:
                first = perf_counter()
            parts.append(part)
    else:
        raise RuntimeError("Truncated stream")
    stop = perf_counter()
    conn.close()
    text = "".join(parts)
    if not text or not tokens:
        raise RuntimeError("Missing output or usage")
    if name == "copy" and not passage.startswith(text):
        raise RuntimeError("Copy differs from source")
    print(text)
    print(f"{name}: {tokens} tokens, first text {first-start:.2f}s, total {stop-start:.2f}s, "
          f"{(tokens-1)/(stop-first):.2f} tok/s after first text, {choice['finish_reason']}", flush=True)
