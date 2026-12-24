"""Generate only. No model output is run here. Use a separate isolated grader."""

import datetime as dt
import fcntl
import json
import signal
import socket
import subprocess
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from http.client import HTTPConnection

import assets
import native
from grade import read, records, save, sid
from paths import BASE, EVAL, ROOT, SRC
from prepare import sha, w
from recordings import TOOL_SUITES, load

from llama import run as stock
from m5 import launch as mlx

LIMIT = 262144
DEADLINE = float("inf")
KEEP_AWAKE = False
GGUF = None
LOG = BASE / "logs"
PORT = 18461
started = dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def write(f, d):
    with f.open("a", encoding="utf-8") as s:
        print(json.dumps(d, ensure_ascii=False, allow_nan=False), file=s, flush=True)


def atomic(f, r):
    assert not f.exists()
    t = f.with_suffix(".tmp")
    with t.open("w", encoding="utf-8") as out:
        print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=out)
    t.replace(f)


def interrupt(*_):
    raise KeyboardInterrupt


def command(engine):
    if engine == "bar":
        cmd, env = mlx.command("default", "256k", PORT)
    else:
        cmd, _, files = stock.command("meta", GGUF, PORT)
        assert all(f.is_file() for f in files)
        env = mlx.clean_env()
    env = {
        k: v
        for k, v in env.items()
        if not k.startswith(("LLAMA_ARG_", "LLAMA_KV_ROWS_", "GGML_METAL_"))
    }
    env.update(HF_HUB_OFFLINE="1", PORT=str(PORT), GLIMMER_CONTEXT=str(LIMIT))
    return cmd, env


def get(port, path):
    conn = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def healthy():
    try:
        state = subprocess.check_output(
            [BASE / "thermal"], text=True, timeout=4
        ).strip()
        power = subprocess.check_output(
            ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=4
        )
        return state, "drawing from 'AC Power'" in power
    except (OSError, subprocess.SubprocessError):
        return "unavailable", False


def ensure():
    if (BASE / "STOP").exists() or time.time() >= DEADLINE:
        raise SystemExit("Cutoff or requested stop")


def await_ready():
    warned = False
    while True:
        ensure()
        temp, ac = healthy()
        if temp == "unavailable":
            raise SystemExit("Thermal or power state unavailable")
        if temp == "critical":
            raise SystemExit("Thermal state critical")
        if ac and temp in {"nominal", "fair"} and (not warned or temp == "nominal"):
            return
        if not warned:
            print(now(), "Waiting for nominal temperature and AC", temp, ac, flush=True)
        warned = True
        time.sleep(10)


class Guard:
    """Only hold off idle sleep on AC while a server is running."""

    def __init__(self, proc, label):
        self.p = proc
        self.label = label
        self.pauses = 0
        self.safe = threading.Event()
        self.shutdown = threading.Event()
        self.safe.set()
        self.blocked = None
        self.task = threading.Thread(target=self.monitor, daemon=True)
        self.task.start()

    def monitor(self):
        assertion = None
        last = None
        last_time = 0
        cooling = None
        try:
            while self.p.poll() is None and not self.shutdown.is_set():
                temp, ac = healthy()
                ts = time.time()
                if temp == "critical" or ts >= DEADLINE or (BASE / "STOP").exists():
                    action = "stop"
                elif temp not in ("nominal", "fair") or not ac:
                    action = "pause"
                    cooling = None
                elif not self.safe.is_set():
                    if temp != "nominal":
                        cooling = None
                    elif cooling is None:
                        cooling = ts
                    action = "resume" if cooling and ts - cooling >= 60 else "pause"
                else:
                    action = "run"
                if (temp, ac, action) != last or ts - last_time > 45:
                    write(
                        LOG / "power.jsonl",
                        dict(
                            at=now(),
                            tick=ts,
                            thermal=temp,
                            ac=ac,
                            action=action,
                            run=self.label,
                        ),
                    )
                    last = (temp, ac, action)
                    last_time = ts
                if action == "stop":
                    self.blocked = "Thermal alert, stop file, or time limit"
                    self.p.kill()
                    break
                if action == "pause":
                    if self.safe.is_set():
                        self.pauses += 1
                        self.safe.clear()
                        self.p.send_signal(signal.SIGSTOP)
                        print(now(), "Paused", temp, ac, flush=True)
                    if assertion is not None and assertion.poll() is None:
                        assertion.terminate()
                    assertion = None
                else:
                    if not self.safe.is_set():
                        self.p.send_signal(signal.SIGCONT)
                        self.safe.set()
                        print(now(), "Resumed", flush=True)
                    if KEEP_AWAKE and (not assertion or assertion.poll() is not None):
                        assertion = subprocess.Popen(
                            [
                                "/usr/bin/caffeinate",
                                "-i",
                                "-t",
                                "60",
                                "-w",
                                str(self.p.pid),
                            ],
                            stdin=subprocess.DEVNULL,
                        )
                self.shutdown.wait(4)
        except (BaseException,) as e:
            self.blocked = repr(e)
            if self.p.poll() is None:
                self.p.kill()
        finally:
            if assertion is not None and assertion.poll() is None:
                assertion.terminate()
                try:
                    assertion.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    assertion.kill()
            if self.p.poll() is None and not self.safe.is_set():
                self.p.send_signal(signal.SIGCONT)
            self.safe.set()

    def ready(self):
        self.safe.wait()
        if self.blocked:
            raise RuntimeError(self.blocked)
        if self.p.poll() is not None:
            raise RuntimeError("Server stopped")
        ensure()

    def stop(self):
        self.shutdown.set()
        self.task.join(timeout=10)


@contextmanager
def serve(engine, label):
    assert engine in ("meta", "bar")
    await_ready()
    cmd, env = command(engine)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    with (LOG / f"{label}.log").open("a") as stream:
        start = time.monotonic()
        p = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        guard = Guard(p, label)
        try:
            while True:
                guard.ready()
                if time.monotonic() - start > 240:
                    raise TimeoutError(label)
                try:
                    if get(PORT, "/health").get("status") == "ok":
                        break
                except (OSError, KeyError, ValueError, RuntimeError):
                    pass
                time.sleep(0.3)
            if engine == "meta":
                cap = get(PORT, "/props")["default_generation_settings"]["n_ctx"]
            else:
                model = get(PORT, "/v1/models")["data"][0]
                assert model["id"] == "glimmer-1.5"
                cap = model["context_length"]
            assert cap == LIMIT, cap
            warm = w.measure(
                PORT,
                engine,
                [w.user("Give three names for a small Python library.")],
                32,
                timeout=600,
            )
            write(
                LOG / "starts.jsonl",
                dict(
                    at=now(),
                    label=label,
                    engine=engine,
                    context=cap,
                    pid=p.pid,
                    warm=warm,
                    seconds=time.monotonic() - start,
                ),
            )
            print(
                now(),
                label,
                "ready",
                cap,
                round(time.monotonic() - start, 1),
                flush=True,
            )
            yield guard
        finally:
            guard.stop()
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=16)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def measure(engine, t, guard, label):
    guard.ready()
    pauses = guard.pauses
    stamp = time.time()
    row = w.measure(PORT, engine, t["messages"], t["budget"], timeout=7000)
    row.update(
        task=t["task"],
        batch=t["batch"],
        index=t["index"],
        engine=engine,
        label=label,
        budget=t["budget"],
        input_hash=t["input_hash"],
        at=stamp,
        finished_at=time.time(),
        power_pause=guard.pauses != pauses,
        output_hash=sha(row["content"].encode()),
    )
    assert not row["tools"] and not row["reason_chars"]
    assert row["prompt"] == t["tokens"] and row["ids"] == t["input_hash"][:16], t[
        "task"
    ]
    assert row["tokens"] <= t["budget"] and row["ttft"] <= row["elapsed"]
    return row


def measure_native(engine, t, guard, label, suite):
    """A read validates the path. Only the synthetic source from the plan is returned."""
    spec = t["spec"]
    calls = {}
    partial = BASE / "reads" / suite / engine / (sid(t["task"]) + ".json")
    for step in ("read", "edit"):
        if step == "read" and partial.exists():
            r = read(partial)
            assert r["input_hash"] == t["input_hash"] and r["engine"] == engine
        else:
            guard.ready()
            pauses = guard.pauses
            at = time.time()
            r = w.measure(
                PORT,
                engine,
                spec[step],
                spec[step + "_budget"],
                native=True,
                extra={"tools": spec["tools"]},
                timeout=600,
            )
            assert (
                0 < r["tokens"] <= spec[step + "_budget"] and r["ttft"] <= r["elapsed"]
            )
            r.update(
                engine=engine,
                task=t["task"],
                at=at,
                finished_at=time.time(),
                step=step,
                input_hash=t["input_hash"],
                label=label,
                power_pause=guard.pauses != pauses,
            )
            if step == "read":
                save(partial, r)
        calls[step] = r
        _, error = native.call_args(r, step, spec)
        if error:
            break
    return dict(
        engine=engine,
        task=t["task"],
        label=label,
        batch=t["batch"],
        index=t["index"],
        input_hash=t["input_hash"],
        calls=calls,
        output_hash=native.H(calls),
    )


def generate(suite):
    tasks = records(BASE / "plan" / (suite + ".jsonl"))
    assert len({t["task"] for t in tasks}) == len(tasks)
    blocks = defaultdict(list)
    for t in tasks:
        blocks[t["batch"]].append(t)
    for batch, block in sorted(blocks.items()):
        for engine in ("meta", "bar") if batch % 2 == 0 else ("bar", "meta"):
            label = f"{suite}-{started}-{batch:02}-{engine}"
            folder = BASE / "results" / suite / engine
            folder.mkdir(parents=True, exist_ok=True)
            pending = []
            for t in block:
                if t.get("for_engine", engine) != engine:
                    continue
                path = folder / (sid(t["task"]) + ".json")
                if not path.exists():
                    pending.append((path, t))
                    continue
                prior = read(path)
                assert (prior["task"], prior["engine"], prior["input_hash"]) == (
                    t["task"],
                    engine,
                    t["input_hash"],
                )
                assert prior["output_hash"] == (
                    native.H(prior["calls"])
                    if "calls" in prior
                    else sha(prior["content"].encode())
                )
            if not pending:
                continue
            if suite == "context" and len(pending) != len(block):
                raise RuntimeError(
                    "A partially cached long-context block cannot be resumed faithfully. Use a fresh --name."
                )
            with serve(engine, label) as guard:
                for i, (path, t) in enumerate(pending, 1):
                    if suite in TOOL_SUITES:
                        row = measure_native(engine, t, guard, label, suite)
                    else:
                        row = measure(engine, t, guard, label)
                    atomic(path, row)
                    if i == 1 or i % 5 == 0 or i == len(pending):
                        elapsed = sum(
                            x["elapsed"]
                            for x in row.get("calls", {"direct": row}).values()
                        )
                        print(
                            now(),
                            label,
                            i,
                            len(pending),
                            row["task"],
                            round(elapsed, 2),
                            flush=True,
                        )


def session(args, start):
    """Use the repository launchers and stop on thermal pressure or loss of AC."""
    global DEADLINE, KEEP_AWAKE, PORT, GGUF
    PORT = args.port
    DEADLINE = start + args.max_hours * 3600 if args.max_hours else float("inf")
    KEEP_AWAKE = args.keep_awake
    lock = (EVAL / "runs/gpu.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another live evaluation is active.")
    ensure()
    subprocess.run(
        [
            "/usr/bin/clang",
            "-framework",
            "Foundation",
            str(SRC / "thermal.m"),
            "-o",
            str(BASE / "thermal"),
        ],
        check=True,
    )
    if healthy()[0] == "unavailable":
        raise RuntimeError("Cannot monitor thermal state")
    manifest = load(ROOT / "benchmarks/manifest.json")
    pin = load(EVAL / "results/manifest.json")
    files = {ROOT / "m5/runtime" / k: v for k, v in manifest["tuned"].items()}
    files.update({ROOT / k: v for k, v in pin["source_sha256"].items()})
    for path, h in files.items():
        if sha(path.read_bytes()) != h:
            raise RuntimeError(f"Changed source {path}. Use the study revision.")
    GGUF = assets.for_servers(args.gguf_dir)
    signal.signal(signal.SIGTERM, interrupt)

    def phase(suite):
        assert not lock.closed
        generate(suite)

    return phase
