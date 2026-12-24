"""Local-only chat, one GPU generation at a time."""

import asyncio
import gc
import json
import logging
import os
import secrets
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

from chat import Chat, Effort, Reply, checked_json, patch_sources, prompt
from glimmer import (
    ARCHIVE_AT,
    ARCHIVE_KIND,
    CONTEXT,
    REPO,
    TARGET_REV,
    generate,
    load,
    model_path,
    overlap,
)
from conversations import ConversationCache
from edit_proposals import tokens as edit_tokens

MODEL = "glimmer-1.5"
KEEPALIVE_SECONDS = 15
MODEL_INFO = dict(
    id=MODEL,
    name="Glimmer 1.5",
    object="model",
    owned_by="meta",
    created=0,
    context_length=CONTEXT,
    max_output_tokens=CONTEXT - 1,
    supports_tool_calls=True,
    supported_response_formats=["text", "json_object", "json_schema"],
    reasoning_efforts=get_args(Effort),
    default_reasoning_effort="off",
)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
gpu = asyncio.Lock()
prefix = {
    "file": None
    if os.getenv("GLIMMER_VOLATILE")
    else Path(__file__).with_name(".run") / "system.safetensors"
}


# Keep one long project recoverable after switching conversations. Disk use
# is disabled together with edit history and in non-volatile reference mode.
conversations = ConversationCache(
    int(os.getenv("BAR_PARK_AT", "0"))
    if ARCHIVE_AT and ARCHIVE_KIND == "file" and prefix["file"] is None
    else 0,
    mx,
    overlap,
    resident_tokens=int(os.getenv("BAR_RESIDENT_TOKENS", "0")),
)


@cache
def weights():
    logging.info("Loading Glimmer 1.5 and its assistant...")
    start = time.perf_counter()
    pair = load(), load(draft=True)
    logging.info(
        "Loaded in %.2f s, %.2f GiB active", time.perf_counter() - start, mx.get_active_memory() / 2**30
    )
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
    return dict(
        status="ok",
        model=MODEL,
        context_length=CONTEXT,
        loaded=bool(weights.cache_info().currsize),
        busy=gpu.locked(),
    )


@app.get("/models")
@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [MODEL_INFO]}


@app.get(f"/models/{MODEL}")
@app.get(f"/v1/models/{MODEL}")
async def model_info():
    return MODEL_INFO


def budget(tokens, requested):
    """Reject an excessive explicit budget. Size an implicit reply to fit."""
    if tokens >= CONTEXT or (requested is not None and tokens + requested > CONTEXT):
        raise HTTPException(
            400, f"Prompt ({tokens} tokens) and requested reply exceed {CONTEXT} tokens"
        )
    return requested if requested is not None else min(16384, CONTEXT - tokens)


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def complete(chat: Chat, request: Request):
    try:
        rendered, recipient, tools = prompt(chat, template)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    limit = budget(len(ids), chat.max_tokens)
    shared = 0
    if tools:
        header = rendered.partition("<|eot|>")[0].rpartition("\n\nCurrent date:")[0]
        # Response schemas can contain request-specific values. Keep them off disk.
        header = header.partition("\n\nIn your final response to the user's latest message")[0]
        shared = len(tokenizer.encode(header, add_special_tokens=False).ids)
    reply = Reply(tokenizer, recipient, tools, chat.reasoning_effort)
    meta = dict(id="chatcmpl-" + secrets.token_hex(10), model=MODEL, created=int(time.time()))
    count = cached = 0
    schema = chat.output_schema

    async def deltas():
        nonlocal count, cached
        content = []
        async with gpu, resident_weights() as (target, draft):
            started = last_ping = time.perf_counter()
            logging.info("Reply budget of %d tokens, effort %s", limit, chat.reasoning_effort)
            selected = conversations.select(prefix, ids, limit)
            for block in generate(
                target,
                draft,
                ids,
                chat.temperature,
                prefix=selected,
                tools=bool(tools),
                thinking=chat.reasoning_effort != "off",
                limit=limit,
                shared=shared,
                patch_sources=lambda: patch_sources(chat, tokenizer),
                edit_tokens=lambda: edit_tokens(chat, tokenizer),
            ):
                if not block:
                    await asyncio.sleep(0.001)
                    if await request.is_disconnected():
                        logging.info("Stopped during prefill")
                        return
                    if chat.stream and time.perf_counter() - last_ping >= KEEPALIVE_SECONDS:
                        last_ping = time.perf_counter()
                        yield None
                    continue
                if count == 0:
                    cached = selected["reused"]
                    first = time.perf_counter()
                    elapsed = first - started
                    logging.info(
                        "Read %d new tokens in %.3f s (%.1f tok/s, %.2f GiB active, %.2f GiB peak)",
                        len(ids) - cached,
                        elapsed,
                        (len(ids) - cached) / max(elapsed, 1e-9),
                        mx.get_active_memory() / 2**30,
                        mx.get_peak_memory() / 2**30,
                    )
                for token in block:
                    delta = reply.step(token)
                    if token not in (200001, 200008):
                        count += 1
                    if delta and schema is not None and "content" in delta:
                        # Commentary before a tool call isn't part of the final JSON.
                        if reply.recipient == "user":
                            content.append(delta["content"])
                    elif delta:
                        yield delta
                    if reply.finish or count == limit:
                        break
                done = reply.finish or count == limit or await request.is_disconnected()
                now = time.perf_counter()
                if done:
                    rate = f" at {(count - 1) / (now - first):.1f} tok/s" if count > 1 else ""
                    detail = f" ({reply.reasoning} reasoning)" if chat.reasoning_effort != "off" else ""
                    logging.info(
                        "Generated %d %s%s%s", count, "token" if count == 1 else "tokens", detail, rate
                    )
                    break
                await asyncio.sleep(0)
        if schema is not None and not reply.calls:
            text = "".join(content)
            if reply.finish == "stop":
                try:
                    text = checked_json(text, schema)
                except ValueError as exc:
                    raise HTTPException(502, str(exc)) from exc
            if text:
                yield {"content": text}

    def usage():
        return dict(
            prompt_tokens=len(ids),
            prompt_tokens_details={"cached_tokens": cached},
            completion_tokens=count,
            completion_tokens_details={"reasoning_tokens": reply.reasoning},
            total_tokens=len(ids) + count,
        )

    def chunk(delta=None, reason=None):
        data = dict(**meta, object="chat.completion.chunk", choices=[])
        if delta is None:
            data["usage"] = usage()
        else:
            data["choices"].append(dict(index=0, delta=delta, finish_reason=reason))
        return "data: " + json.dumps(data) + "\n\n"

    async def stream():
        yield chunk({"role": "assistant"})
        try:
            async for delta in deltas():
                # SSE clients ignore comments. A full initial read can take
                # longer than a client's idle timeout between response bytes.
                yield ": reading prompt\n\n" if delta is None else chunk(delta)
        except HTTPException as exc:
            error = {"message": exc.detail, "type": "invalid_model_output"}
            yield "data: " + json.dumps({"error": error}) + "\n\n"
            yield "data: [DONE]\n\n"
            return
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
        source.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    )
    uvicorn.run(app, host="127.0.0.1", port=port, proxy_headers=False)
