# Keeping a long conversation useful

[Home](../README.md) · [64K edits](64k.md) · [256K edits](256k.md) · [Implementation](../m5/runtime/rolling_archive.py)

**An ordinary follow-up works on both servers.** In the 64K test, Guille’s original and this fork both reused 64,528 tokens. The difference appeared when we changed a line *inside* the document. What matters then is whether the server can reconstruct the state immediately before that line.

## How to use it

1. Keep the server running. Send the conversation again, in order, including the previous assistant answer. The OpenAI-style API receives the full message list on every turn.
2. Put stable instructions, tool definitions and file contents first. Append new questions or small diffs when that makes sense. A timestamp at the start of each request can spoil an otherwise reusable prefix.
3. Look at `usage.prompt_tokens_details.cached_tokens` in a non-streaming response or request the usage block when streaming. The server also logs how many tokens it reused.
4. Budget room for the output. The input and `max_tokens` together must fit in 65,536 or 262,144 tokens. The server rejects a request that exceeds its limit.

This is a single-user, local text server. Requests share a GPU lock and a small cache. Independent chats can evict one another. A restart clears the in-memory conversation history.

## Why an edit is harder

An attention layer keeps a key and a value for previous tokens. After an edit, later tokens may depend on the changed text even when the rest of the file looks identical. Reuse must stop **at or before the first difference**.

- [The original decoder](https://github.com/angeris/glimmer-bar/blob/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd/glimmer.py) can reuse a saved segment when it matches in full. Editing inside it can send the server back to the beginning.
- [The M5 decoder](../m5/runtime/glimmer.py) keeps an editable tail of up to 2,047 tokens and [grows global key/value storage](../m5/runtime/buffer_kv.py) in blocks. Shared prefixes point at existing storage until a write would overwrite a committed branch.
- From 4,096 prompt tokens, the [rolling archive](../m5/runtime/rolling_archive.py) keeps earlier rows for the sliding layers. It can restore a complete local window at a matching boundary and shorten the global history to that boundary. If any rows are missing, the server falls back to a safe earlier state.
- Restoring the target alone may require reading at least 2,047 fresh tokens to rebuild the assistant’s history. The editable tail handles many smaller rewinds. A cache hit can therefore fall short of the full common prefix.

Saving older rows does **not** enlarge the 2,048-token attention window of the local layers. It lets the decoder reconstruct what that window contained at an earlier point. [Tests for gaps, boundaries and branch reuse](../m5/tests/test_rolling_archive.py)

## What fits in memory?

Glimmer has 13 global and 39 local attention layers. Each layer stores two key and two value heads of 128 half-precision numbers. That works out to **1 KiB per token per layer**. These are estimates of target cache data alone, before model weights, the assistant, workspace, extra snapshots and macOS.

| Occupied tokens | Global rows | Local rows if archived | Total |
|---:|---:|---:|---:|
| 65,536 | 0.81 GiB | 2.44 GiB | 3.25 GiB |
| 131,072 | 1.63 GiB | 4.88 GiB | 6.50 GiB |
| 262,144 | 3.25 GiB | 9.75 GiB | 13.00 GiB |
| 524,288 | 6.50 GiB | 19.50 GiB | 26.00 GiB |
| 1,048,576 | 13.00 GiB | 39.00 GiB | 52.00 GiB |

Keeping just the latest 2,048 positions of the 39 local layers costs about **78 MiB**. The archive deliberately trades memory for faster edits. On a 24 GB Mac the original approach leaves more room for the model and other apps. Nothing about ordinary prefix reuse requires 64 GB. We tested this fork on the 64 GB M5 Pro only.

MLX grows the cache as a conversation fills. A large configured limit alone says little about speed or memory under load. The longest fresh input tested was 258,049 tokens. The [tuned GGUF build](../llama/README.md) uses a bounded recent history for its sliding layers and has different memory behavior.

## What stays on disk

- The launcher uses a local Python environment under `m5/.venv/`. Hugging Face stores downloads in its normal cache. Set `HF_HOME` to choose another location. Once the tokenizer, template and weights are cached, use `HF_HUB_OFFLINE=1 ./run-m5` to avoid Hub requests.
- When tools are supplied, the server can checkpoint the shared system header in `m5/runtime/.run/system.safetensors`. The checkpoint covers a block-aligned prefix of 1,024–8,192 tokens. Its key includes the model revisions, settings and token IDs. The file holds model state derived from that prefix and should be treated as private. Stop the server before removing the file to clear it.
- The benchmark runner can save generated text, simulated tool arguments and local logs. Its default output directory, `benchmarks/runs/`, is ignored by Git. Keep your own prompts and logs out of commits.
- The HTTP endpoint listens on `127.0.0.1` without authentication. Keep it on loopback. The M5 launcher runs the server only and leaves the upstream app’s settings alone.
