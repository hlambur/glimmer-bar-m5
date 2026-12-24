"""Drop an SSE client during a real 8K read. Require exact recovery on retry."""

from http.client import HTTPConnection
import json
import time
import workload as w


def run(port, seed, emit):
    source, expected = w.fixture(8704, seed)
    messages = [w.user(source)]
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    before = time.perf_counter()
    body = json.dumps(
        dict(model="glimmer-1.5", messages=messages, max_tokens=64, temperature=0, stream=True)
    )
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as resp:
            assert resp.status == 200
            for line in resp:
                if line.startswith(b": reading prompt"):
                    ping = time.perf_counter() - before
                    print(f"Closing connection after first keepalive at {ping:.2f} s", flush=True)
                    break
            else:
                raise ValueError("No keepalive before the response")
    finally:
        conn.close()
    row = w.measure(port, "bar", messages, 64, timeout=200)
    row.update(
        case="interrupted_retry",
        seed=seed,
        answers=expected,
        ping_seconds=ping,
        correct=row["content"].strip() == " ".join(expected)
        and 512 <= row["cached"] < row["prompt"] - 1,
    )
    emit(row)
