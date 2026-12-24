"""Fill the exact 256 Ki-token budget after the standard near-full snapshot."""

import json
from http.client import HTTPConnection
import workload as w


def fixture(seed, edited, prompt_tokens):
    content, answers = w.fixture(258048, seed)
    answers = answers.copy()
    if edited:
        content = content.replace(answers[-1], w.key(600002 + seed))
        answers[-1] = w.key(600002 + seed)
    messages = [w.user(content), w.reply(" ".join(answers))]
    request = (
        "\n\nIgnore the padding above. Write a complete Python 3 command line program "
        "that walks files, parses the manifest fields, and prints a deterministic JSON summary. "
        "Include error handling, type hints, docstrings and unit tests. Return code only."
    )
    padding = 0
    for _ in range(6):
        test = messages + [w.user("Padding for the final question." + (" x" * padding) + request)]
        diff = prompt_tokens - len(w.encode(w.render(test)))
        if diff == 0:
            return test
        padding += diff
        if padding < 0:
            break
    raise ValueError("Unable to construct an exact token count")


def run(port, seed, emit, edited=True):
    msgs = fixture(seed, edited, 262016)
    r = w.measure(port, "bar", msgs, 128)
    r.update(
        case="capacity262144",
        seed=seed,
        correct=r["prompt"] + r["tokens"] == 262144 and r["cached"] >= 250000,
    )
    emit(r)
    body = json.dumps(dict(model="glimmer-1.5", messages=msgs, max_tokens=129))
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = res.read().decode()
        print(f"One-token overflow returned HTTP {res.status}: {data[:160]}", flush=True)
        if res.status != 400 or "262144" not in data:
            raise ValueError("Explicit overflow was not rejected")
    finally:
        conn.close()
