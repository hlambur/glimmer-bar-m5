# Muse Glimmer 1.5 on the M1 Max

This is a local, single-user text server for a 32-core GPU and 32 GiB of unified memory. The default window holds **262,144 tokens across the prompt and reply**. The client sends the entire conversation on each turn.

On the [local 256K test](BENCHMARKS.md), reading 258,049 tokens for the first time took 40m 33s to first text. The next Python request showed text after 1.07s and finished 128 tokens in 5.63s. Eight additional coding requests averaged 26.60 tokens/s after the first token. The tuned server and upstream each found 14 of 15 requested source values. Check exact identifiers against the source.

This is the first M1 checkpoint. For the comparison with Meta’s default server, see the [tuned build](https://github.com/hlambur/glimmer-bar-m5/tree/m1-max-256k/m1).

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
# From the repository root at this checkpoint
cd m1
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
- For a precise edit, include the file path, function name and a small current excerpt in the last message. Check the diff for unrelated changes. In the [edit comparison](BENCHMARKS.md#retest-on-the-installed-revision), the final build made all 24 edits correctly. Adding the three source lines cost 0.02 seconds in median total time.
- Reuse the original messages, including assistant replies and tool results, in the same order. Look at `usage.prompt_tokens_details.cached_tokens` to check reuse. With streaming, request `"stream_options":{"include_usage":true}`.
- Enable streaming for long reads. The server sends SSE comment lines between prompt chunks about every 15–25 seconds. A retry after a dropped connection can reuse completed chunks if the server stays up. A client's hard request deadline still applies.
- Reserve room for generation. An explicit `max_tokens` or `max_completion_tokens` exceeding the remaining room returns HTTP 400. With no explicit budget, the server allows up to 16,384 tokens or the space remaining, whichever is smaller.
- The default is greedy decoding with `reasoning_effort` set to `off`. Other supported values are `low`, `medium`, `high` and `xhigh`. Reasoning counts toward the reply budget. The server supports tool calls and structured JSON responses. Tool execution belongs to the client.
- For multi-step filtering or debugging, try `"reasoning_effort":"low"` with extra output room. In a [separate CI reporting test](results/m1-effort.jsonl), this fixed an error where Glimmer included passing jobs. The reply took 7.6 seconds, up from 3.3 seconds. Keep the effort level stable during a long chat when possible, since it affects the prompt template.
- One request at a time uses the GPU. A different large document can evict the previous document. Restarting clears the warm cache.

## Local files and privacy

- The text weights, tokenizer, template and DFlash-2 assistant total 16,143,443,443 bytes in the shared Hugging Face cache. Serving runs offline. The vision-only shard is omitted. `./setup --offline` verifies the cached model files and the pinned dependency environment.
- This project contains editable source and a local Python environment. `./glimmer start` copies the runtime to `~/Library/Application Support/Glimmer M1 Max` when it starts. This lets macOS run it without background access to Documents. Stop and start the service to pick up source changes. Both launch methods use the same model files.
- The API binds to loopback only and has no authentication. Any local process can call it. Routine logs record request counts and timings. Keep the local server log and the model's working data private.
- The live cache holds the global attention history, recent sliding windows and up to two earlier edit checkpoints in unified memory. For longer prompts, older local attention rows go into one private, unlinked temporary file. It can occupy up to 9.75 GiB at 256K. The OS reclaims the file when the handle closes. Use `./run-m1 --no-edit-history` to keep only the live cache and recent editable tail. Earlier edits may require a longer reread. The standard launcher disables persistent system-prefix checkpoints.
- The reproducible benchmarks use synthetic prompts and simulated tools. Their local transcripts are in `results/`. They do not run generated code.

## Reproduce

See the [benchmark guide](bench/README.md) for the paired comparison, quality checks and definitions of each measurement.

```sh
./setup --offline
.venv/bin/python -m unittest discover -s tests
./bench/sources
```

On a fresh Apple silicon installation with Git and uv, use `./setup` once with network access. `./bench/sources` checks out or verifies the two pinned references in `.sources/`. Only the benchmark comparisons need those checkouts.

For a fresh run, stop other Glimmer processes and choose a new result name. The commands below start and stop their own temporary loopback servers. The last reads nearly 256K tokens, tests two edits, fills the remaining window and checks the overflow response.

```sh
./glimmer stop
caffeinate -i .venv/bin/python bench/run.py local-short default mixed --seed 21
caffeinate -i .venv/bin/python bench/run.py local-checks default quality --seed 37
caffeinate -i .venv/bin/python bench/measure_host.py results/local-host.jsonl \
  bench/run.py local-long default near long-followups lateedit258048 boundary --seed 13
.venv/bin/python bench/analyze.py results/local-long.jsonl results/local-host.jsonl
```

## Sources

The decoder builds on [angeris/glimmer-bar](https://github.com/angeris/glimmer-bar/tree/45b75d239e551c645f639f79b659990fb94f9df9) and [hlambur/glimmer-bar-m5](https://github.com/hlambur/glimmer-bar-m5/tree/e7f2dd2524da8061405a91adb356b5468fc345ec). The M1 path uses Metal SIMD groups, the upstream packed INT4 layout, a split attention kernel adapted from [MLX 0.33.0](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h) under its [MIT license](licenses/MLX.txt), and the fork's prompt-matching and benchmarking methods. [Meta's INT4 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) are unchanged.
