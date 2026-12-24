# Muse Glimmer 1.5 on the M1 Max

This is a local, single-user text server for a 32-core GPU and 32 GiB of unified memory. The default window holds **262,144 tokens across the prompt and reply**. The client sends the entire conversation on each turn.

The [benchmark report](BENCHMARKS.md) compares this build with Meta’s default `muse-inference serve` on the same Mac. See the [implementation notes](bench/IMPLEMENTATION.md) for the optimizations and [both checkpoints](CHECKPOINT.md) for the original and tuned versions.

## Connect

| Client setting | Value |
|---|---|
| API | OpenAI Chat Completions |
| Base URL | `http://127.0.0.1:8000/v1` |
| Model | `glimmer-1.5` |
| API key | Leave empty, or use `local` if the client requires a value |
| Context | 262,144 tokens |
| Timeout for a first read near capacity | Allow at least 90 minutes. Use 7,200 seconds if the client supports it. |

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) on an Apple silicon Mac. The first setup downloads about 16.1 GB of model files. Run the M1 commands from the `m1/` directory.

```sh
git clone --branch m1-max-256k https://github.com/hlambur/glimmer-bar-m5.git
cd glimmer-bar-m5/m1
./setup
./glimmer status
./glimmer start
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-1.5","messages":[{"role":"user","content":"Compute 14 + 28. Respond with just the answer."}],"temperature":0,"max_tokens":32}'
```

The first chat loads the model and its assistant. The server keeps them available until you stop it with `./glimmer stop` or log out. The background command starts a job in your current macOS session. It adds no login item. After a reboot, run `./glimmer start` again. Check `./glimmer status` for model state and current reading progress. The `/health` endpoint reports whether the model is loaded and busy. To see prompt progress, run the following in another terminal.

```sh
tail -f "$HOME/Library/Application Support/Glimmer M1 Max/.run/server.log"
```

For foreground use, stop the background service first and run `./run-m1`. Press Control-C to stop. Use `./run-m1 --show` to inspect the profile or `./run-m1 --port 8080` to select another loopback port. Running two copies of a 30B model at once can exhaust this Mac's memory.

## Keep coding turns fast

- Put stable project instructions, tool definitions and files first. Append questions or small diffs at the end. A changed timestamp near the front can force a long reread.
- For a precise edit, include the file path, function name and a small current excerpt in the last message. Check the diff for unrelated changes.
- Reuse the original messages, including assistant replies and tool results, in the same order. Look at `usage.prompt_tokens_details.cached_tokens` to check reuse. With streaming, request `"stream_options":{"include_usage":true}`.
- Enable streaming for long reads. The server sends SSE comment lines between prompt chunks about every 15–25 seconds. A retry after a dropped connection can reuse completed chunks if the server stays up. A client's hard request deadline still applies.
- Reserve room for generation. An explicit `max_tokens` or `max_completion_tokens` exceeding the remaining room returns HTTP 400. With no explicit budget, the server allows up to 16,384 tokens or the space remaining, whichever is smaller.
- The default is greedy decoding with `reasoning_effort` set to `off`. Other supported values are `low`, `medium`, `high` and `xhigh`. Reasoning counts toward the reply budget. The server supports tool calls and structured JSON responses. Tool execution belongs to the client.
- For multi-step filtering or debugging, start the chat with `"reasoning_effort":"low"` and leave room for reasoning. On the four [short coding checks](BENCHMARKS.md), this setting fixed a CI filtering error that occurred with reasoning off. Keep the effort level stable when working with a long project because it changes the prompt prefix.
- One request at a time uses the GPU. Short interruptions can use their own cache. Two projects with at least 32,768 tokens each can be kept available. Opening a third can evict the older one. Restarting clears the warm cache.
- If two large projects share at least 8,192 initial tokens but differ in more than two thirds of the shorter input, the server can start the second project from those shared files and preserve the first. It checks the full token prefix before reusing any rows. Keeping both projects available uses more temporary storage.

### Looking up an exact value in a large project

Include the path and a few lines just before the target. Here is one of the questions used after the server restored the full project. It supplies the location and leaves out the answer.

```text
Find these lines in the original snapshot.

# services/region_14482/routing.py
def route_14482(job, weights):
    shard = (job.id * 925 + 90) % 63
    return weights[shard] if job.ready else 38

Read the line immediately following them. Return only the exact value assigned to MANIFEST_14482. No quotes or labels.
```

On the same 36 held-out values, the model recovered 31 when asked for three symbols per question, 32 when asked for one, and all 36 with the extra location information. That is one synthetic project. Verify exact values in the source when they matter. See the [recorded results](results/final/recall.json).

## Local files and privacy

- The text weights, tokenizer, template and DFlash-2 assistant total 16,143,443,443 bytes in the shared Hugging Face cache. Serving runs offline. The vision-only shard is omitted. `./setup --offline` verifies the cached model files and the pinned dependency environment.
- Reproducing the benchmarks downloads additional models. Meta’s standard Mac export uses another 16.24 GB and the separate GGUF files use 19.23 GB. Together with the serving model, these files total about 51.62 GB. The M1 server loads only its own model and assistant.
- `./setup` creates a local Python environment for the editable source. `./glimmer start` copies the runtime to `~/Library/Application Support/Glimmer M1 Max` when it starts. This lets macOS run it without background access to Documents. Stop and start the service to pick up source changes. Both launch methods use the same model files.
- The API binds to loopback only and has no authentication. Any local process can call it. Routine logs record request counts and timings. Keep the local server log and the model's working data private.
- The server keeps global attention and recent edits in memory. For longer prompts, it saves older local attention rows to a private temporary file, up to 9.75 GiB per full project. A pair of projects with up to 131,072 combined reserved tokens can keep both global histories in memory. Larger pairs can put one of those histories into a second private temporary file of up to 5 GiB. Budget about 25 GiB of free scratch space for two near-full projects. These files are unlinked while open and reclaimed when closed. A failure to save a history can require a fresh read.
- Use `./run-m1 --single-chat` for one project. Use `./run-m1 --no-edit-history` to disable both temporary histories and keep the live conversation and recent editable tail. Both launchers disable persistent system-prefix checkpoints.
- The benchmarks use synthetic prompts, ten public files from the two pinned repositories and simulated tools. Their local transcripts are in `results/`. They do not run generated code.

## Reproduce

See the [benchmark guide](bench/README.md) for the paired comparison, quality checks and definitions of each measurement.

```sh
./setup --offline
.venv/bin/python -m unittest discover -s tests
./bench/sources
```

On a fresh Apple silicon installation with Git and uv, use `./setup` once with network access. `./bench/sources` checks out or verifies the two pinned references in `.sources/`. Only the benchmark comparisons need those checkouts.

For benchmark reproduction only, `./bench/setup-meta` prepares the official GGUF recipe and `./bench/setup-muse` prepares Meta’s native Mac installer. The [comparison instructions](bench/README.md) cover the stock and M1 runs, the exact command, and how to verify the recorded results locally.

Use `./bench/compare` for a new comparison with the standard Mac install. Stop the local service first so Meta can use port 8000. The command sends no generation options in the first comparison and then matches Meta’s reasoning setting on the M1 server. Use `./bench/compare efforts` to include every reasoning setting. Start the local service again with `./glimmer start` when done.

## Sources

The decoder builds on [angeris/glimmer-bar](https://github.com/angeris/glimmer-bar/tree/45b75d239e551c645f639f79b659990fb94f9df9) and [hlambur/glimmer-bar-m5](https://github.com/hlambur/glimmer-bar-m5/tree/e7f2dd2524da8061405a91adb356b5468fc345ec). The M1 path uses Metal SIMD groups, the upstream packed INT4 layout, a split attention kernel adapted from [MLX 0.33.0](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h) under its [MIT license](licenses/MLX.txt), and the fork's prompt-matching and benchmarking methods. [Meta's INT4 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) are unchanged.
