"""Send a few synthetic chats to the local server. No tool is executed."""

import json
import time
from http.client import HTTPConnection

MODEL = "glimmer-1.5"


def request(path, body=None, expect=200):
    conn = HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read().decode()
        if resp.status != expect:
            raise RuntimeError(f"HTTP {resp.status} from {path}. {data[:400]}")
        if body and body.get("stream"):
            events = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
            assert events and events[-1] == "[DONE]"
            parts = [json.loads(item) for item in events[:-1]]
            assert all("error" not in item for item in parts)
            text = "".join(
                choice["delta"].get("content", "") for item in parts for choice in item["choices"]
            )
            return text, parts[-1]["usage"]
        return json.loads(data)
    finally:
        conn.close()


def ask(messages, **kw):
    data = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 128, **kw}
    out = request("/v1/chat/completions", data)
    if kw.get("stream"):
        return out
    return out["choices"][0]["message"], out["usage"]


def user(content):
    return {"role": "user", "content": content}


def run():
    info = request("/v1/models")["data"][0]
    assert info["id"] == MODEL and info["context_length"] == 262144
    start = time.perf_counter()
    messages = [user("Compute 14 + 28. Respond with only the two digits of the answer.")]
    answer, first = ask(messages)
    assert answer["content"].strip() == "42", answer
    elapsed = time.perf_counter() - start
    messages.extend([answer, user("Add 5 to that number. Return only the two digits.")])
    text, follow = ask(messages, stream=True, stream_options={"include_usage": True})
    assert text.strip() == "47", text
    cached = follow["prompt_tokens_details"]["cached_tokens"]
    assert cached >= first["prompt_tokens"] - 1, follow
    print(
        f"Plain and streaming chats returned 42 and 47. First request {elapsed:.2f} s. Reused {cached} prompt tokens.",
        flush=True,
    )
    schema = {
        "type": "object",
        "properties": {"result": {"type": "integer"}},
        "required": ["result"],
        "additionalProperties": False,
    }
    structured, _ = ask(
        [user('Send the result of adding 2 and 3 under the JSON key "result".')],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "sum", "strict": True, "schema": schema},
        },
    )
    assert json.loads(structured["content"]) == {"result": 5}, structured
    function = {
        "name": "read_file",
        "description": "Read the requested file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
    call, _ = ask(
        [user("Call read_file exactly once with path src/cache.py. Do not invent the contents.")],
        tools=[{"type": "function", "function": function}],
        tool_choice={"type": "function", "function": {"name": "read_file"}},
        max_tokens=256,
    )
    assert len(call.get("tool_calls", [])) == 1, call
    inv = call["tool_calls"][0]["function"]
    assert inv["name"] == "read_file" and json.loads(inv["arguments"]) == {"path": "src/cache.py"}, inv
    print(
        "JSON schema and tool selection passed. No files were read by the requested function.",
        flush=True,
    )
    error = request(
        "/v1/chat/completions",
        dict(model=MODEL, messages=messages, max_completion_tokens=262144),
        expect=400,
    )
    assert "262144" in error["detail"]
    health = request("/health")
    assert health["loaded"] and not health["busy"] and health["context_length"] == 262144
    print("Overflow rejected. Service loaded and ready.", flush=True)


if __name__ == "__main__":
    run()
