# glimmer-bar-m5

**[M1 Max · 32 GB · 256K](m1/README.md)**  ·  [Benchmarks against Meta](m1/BENCHMARKS.md)  ·  [Restore either M1 build](m1/CHECKPOINT.md)

The M1 server and experiments are in `m1/`. The instructions below cover the M5 Pro.

**Muse Glimmer 1.5 on a MacBook Pro with an M5 Pro and 64 GB of unified memory.** [Guille (@angeris)](https://github.com/angeris/glimmer-bar) tuned glimmer-bar for his 24 GB M2 Air and suggested pointing a coding agent at the repo. I took him up on it. Codex and I tuned the text server for this Mac, then measured the original and the fork on the **same machine**.

- **[64K · Same code in 55% less time](docs/64k.md)** — Python and JavaScript took **5.045 → 2.275 s** together. All 16 answers matched byte for byte. A separate four-request coding workload went from **27.16 → 9.53 s**.
- **[256K · A 128-token reply in 2.85 s with 258K tokens in context](docs/256k.md)** — Reading the snapshot from scratch took **9m 58s** to first text. Reusing it on the next turn gave **53 tokens/s** after the first token.

The benchmark starts from [glimmer-bar v0.1 at `a3a2deb`](https://github.com/angeris/glimmer-bar/tree/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd). Guille has since shipped v0.2. Its [menu bar app and instructions](docs/upstream.md) are still here. The M5 server lives in [`m5/`](m5/) and runs separately. We did **not** benchmark v0.2 or the M2 Air.

## Run it

Tested on macOS 27.3 with a 20-core M5 Pro GPU. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. The first chat downloads about **16.1 GB** of pinned INT4 weights and loads the model and its assistant. Use a Mac with plenty of free memory, especially for long conversations.

```sh
git clone https://github.com/hlambur/glimmer-bar-m5.git
cd glimmer-bar-m5
./run-m5
```

Point a Chat Completions client at `http://127.0.0.1:8000/v1` with model `glimmer-1.5`. No API key is required. Try this in a second terminal.

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-1.5","messages":[{"role":"user","content":"Compute 14 + 28. Respond with only the two digits of the answer."}],"temperature":0,"max_tokens":64}'
```

The default is **64K**. Stop the server with Ctrl-C before switching. Use `./run-m5 --context 256k` for the larger window, `./run-m5 --reference-order` for closer output agreement, or `./run-m5 --show` to inspect the settings. [Memory, prefix caching and local data](docs/cache.md)

## 64K · What improved on the original

![Median response time and generation speed for the original and tuned servers on the same M5 Pro](docs/images/64k.png)

Each short test used eight alternating pairs. Most of the time saved on the mixed workload came from reading the fresh prompt. The biggest single win in [the tuning experiments](docs/optimizations.md) was changing how MLX multiplies the packed four-bit weights. The model files stayed unchanged.

Both MLX versions passed 28 of 31 initial checks. At 64K, `--reference-order` matched all 72 short responses we compared and still ran the mixed workload 2.46× as fast. [Numerical differences and a failed retrieval](docs/correctness.md)

## 256K · How it compares with Meta’s recipe

| Server on the same Mac | Short mix ↓ | First text on 258,049 tokens ↓ | Cached reply ↑ |
|---|---:|---:|---:|
| [Meta recipe](llama/README.md) · stock llama.cpp | 23.14 s | 24m 28s | 11.15 tok/s |
| [glimmer-bar v0.1](benchmarks/limit-only.patch) · limit raised only | 24.13 s | 34m 33s | 25.22 tok/s |
| **glimmer-bar-m5** · tuned MLX | **8.21 s** | **9m 58s** | **52.97 tok/s** |
| [Tuned llama.cpp](llama/README.md) · separate GGUF experiment | 12.07 s | 11m 52s | 47.89 tok/s |

The short mix is a median of eight runs per server. The long read and cached follow-up are **one sequence per server**. All four retrieved the same three values. The two GGUF builds produced identical code. Tuned MLX produced different text. The 64K study above was a separate experiment with two MLX servers.

## Did the speedup cost coding accuracy?

Tuned glimmer-bar and Meta’s stock llama.cpp recipe **each passed 431/542 (79.5%)** on the first try across HumanEval+ and MBPP+. Each solved five problems the other missed. Tuned took **9m 09s** of warm inference versus **26m 00s** for stock, or **2.84× as many passing solutions per inference hour**.

On 60 new Python bugs, tuned passed **53/60** on the first try and stock passed **56/60**. With one failing test as feedback, both reached **59/60**. In separate runs, both passed **100/100** single-file tool edits and **24/24** tasks with roughly 258K input tokens.

The two servers use different four-bit formats. The tie leaves room for a small accuracy difference (paired 95% interval of −1.11 to +1.11 percentage points on the public problems). [Results and reproduction scripts](evaluation/README.md) · [Full methodology](evaluation/METHODOLOGY.md) · [Numerical differences](docs/correctness.md)

## Reproduce or adapt it

```sh
python3 benchmarks/verify.py     # Check the published speed measurements offline.
python3 evaluation/verify.py     # Recompute coding scores offline, without a GPU.
./bench-m5 compare               # One paired run of each 64K suite. Stop other servers first.
./bench-m5 compare --pairs 8     # Repeat the full paired schedule.
```

- [Benchmark instructions and data](benchmarks/README.md) · [64K results](docs/64k.md) · [256K results](docs/256k.md)
- [18 changes ranked by measured impact](docs/optimizations.md) · [Metal kernels and implementation notes](docs/internals.md) · [Cache design](docs/cache.md)
- [Build both llama.cpp variants](llama/README.md) · [Offline results explorer](docs/explorer.html) — open the HTML file from a local clone.

Credit to [@angeris](https://github.com/angeris) for the original MLX decoder, Metal kernels, prompt copying, app and streaming benchmark, to [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) for Glimmer, and to the [MLX](https://github.com/ml-explore/mlx) and [llama.cpp](https://github.com/ggml-org/llama.cpp) contributors. No model weights are included.
