"""Local-only chat, one GPU generation at a time."""
import asyncio
import gc
import json
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import get_args

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from jinja2.sandbox import ImmutableSandboxedEnvironment
from starlette.middleware.trustedhost import TrustedHostMiddleware
from tokenizers import Tokenizer

from chat import Chat, Effort, Reply, prompt
from glimmer import CONTEXT, REPO, TARGET_REV, generate, load, model_path

MODEL = "glimmer-1.5"
MODEL_INFO = dict(id=MODEL, name="Glimmer 1.5", object="model", owned_by="meta", created=0,
                  context_length=CONTEXT, supports_tool_calls=True,
                  reasoning_efforts=get_args(Effort), default_reasoning_effort="off")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
gpu = asyncio.Lock()
prefix = {"file": Path(__file__).with_name(".run") / "system.safetensors"}


@cache
def weights():
    logging.info("Loading Glimmer 1.5 and its assistant...")
    pair = load(), load(draft=True)
    gc.collect()
    return pair


@asynccontextmanager
async def resident_weights():
    # Prevent the same weights being swapped in on every speculative round.
    pair = weights()
    previous = mx.set_wired_limit(mx.get_array_buffer_size(*pair))
    try:
        yield pair
    except asyncio.CancelledError:
        logging.info("Request cancelled")
        raise
    finally:
        mx.set_wired_limit(previous)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/models")
@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [MODEL_INFO]}


@app.get(f"/models/{MODEL}")
@app.get(f"/v1/models/{MODEL}")
async def model_info():
    return MODEL_INFO


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def complete(chat: Chat, request: Request):
    try:
        rendered, recipient, tools = prompt(chat, template)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    shared = 0
    if tools:
        header = rendered.partition("<|eot|>")[0].split("\n\nReasoning strength:")[0]
        shared = len(tokenizer.encode(header, add_special_tokens=False).ids)
    reply = Reply(tokenizer, recipient, tools, chat.reasoning_effort)
    if len(ids) + chat.max_tokens > CONTEXT:
        raise HTTPException(400, f"Prompt and max_tokens exceed {CONTEXT} tokens")
    meta = dict(id="chatcmpl-" + secrets.token_hex(10), model=MODEL, created=int(time.time()))
    count = cached = 0

    async def deltas():
        nonlocal count, cached
        async with gpu, resident_weights() as (target, draft):
            start = time.perf_counter()
            logging.info("Reply budget of %d tokens, effort %s", chat.max_tokens, chat.reasoning_effort)
            for block in generate(target, draft, ids, chat.temperature, prefix=prefix,
                                  tools=bool(tools), thinking=chat.reasoning_effort != "off",
                                  limit=chat.max_tokens, shared=shared):
                if not block:
                    await asyncio.sleep(0.001)
                    if await request.is_disconnected():
                        logging.info("Stopped during prefill")
                        return
                    continue
                if count == 0:
                    cached = prefix["reused"]
                    first = time.perf_counter()
                    logging.info("Generating (prompt took %.2fs)", first - start)
                for token in block:
                    delta = reply.step(token)
                    if token not in (200001, 200008):
                        count += 1
                    if delta:
                        yield delta
                    if reply.finish or count == chat.max_tokens:
                        break
                if reply.finish or count == chat.max_tokens or await request.is_disconnected():
                    break
                await asyncio.sleep(0)
            elapsed = time.perf_counter() - first
            rate = f" at {(count-1)/elapsed:.1f} tok/s" if count > 1 else ""
            detail = f" ({reply.reasoning} reasoning)" if chat.reasoning_effort != "off" else ""
            logging.info("Generated %d %s%s%s", count, "token" if count == 1 else "tokens", detail, rate)

    def usage():
        return dict(prompt_tokens=len(ids), prompt_tokens_details={"cached_tokens": cached},
                    completion_tokens=count, completion_tokens_details={"reasoning_tokens": reply.reasoning},
                    total_tokens=len(ids)+count)

    def chunk(delta=None, reason=None):
        data = dict(**meta, object="chat.completion.chunk", choices=[])
        if delta is None:
            data["usage"] = usage()
        else:
            data["choices"].append(dict(index=0, delta=delta, finish_reason=reason))
        return "data: " + json.dumps(data) + "\n\n"

    async def stream():
        yield chunk({"role": "assistant"})
        async for delta in deltas():
            yield chunk(delta)
        yield chunk({}, reply.finish or "length")
        if chat.stream_options and chat.stream_options.get("include_usage"):
            yield chunk()
        yield "data: [DONE]\n\n"

    if chat.stream:
        return StreamingResponse(stream(), media_type="text/event-stream")
    message = dict(role="assistant", content="")
    async for delta in deltas():
        if "tool_calls" in delta:
            call = delta["tool_calls"][0]
            del call["index"]
            message.setdefault("tool_calls", []).append(call)
        else:
            for key, value in delta.items():
                message[key] = message.get(key, "") + value
    choice = dict(index=0, message=message, finish_reason=reply.finish or "length")
    return dict(**meta, object="chat.completion", choices=[choice], usage=usage())


if __name__ == "__main__":
    if "--app" in sys.argv:
        from app_setup import prepare
        prepare()
        prefix["file"] = Path.home() / "Library/Caches/Glimmer/system.safetensors"
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Glimmer will load on the first chat request.")
    port = int(os.getenv("PORT", 8000))
    mx.set_cache_limit(int(os.getenv("BAR_CACHE_MB", "256")) << 20)
    tokenizer = Tokenizer.from_file(model_path(REPO, "tokenizer.json", TARGET_REV)).compile()
    source = Path(model_path(REPO, "chat_template.jinja", TARGET_REV)).read_text()
    # Only Transformers needs these span markers for training.
    env = ImmutableSandboxedEnvironment()
    env.policies["json.dumps_kwargs"] = dict(separators=(",", ":"), ensure_ascii=False)
    template = env.from_string(
        source.replace("{%- generation %}", "").replace("{%- endgeneration %}", ""))
    uvicorn.run(app, host="127.0.0.1", port=port, proxy_headers=False)
