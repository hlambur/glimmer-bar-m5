# Run the two llama.cpp controls

[Home](../README.md) · [256K results](../docs/256k.md) · [Test clients](../benchmarks/README.md) · [Patch](m5.patch)

The `meta` launcher follows [Meta's Glimmer 1.5 GGUF example](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md) on unmodified [llama.cpp at `4ad6576`](https://github.com/ggml-org/llama.cpp/tree/4ad6576f7e67ee72ca812e6619a0333302aafc8f), with a 262,144-token window. The `m5` launcher runs a separate patched build on the **same** GGUF target, DFlash assistant and projector. Both bind to loopback and use the model alias `glimmer-1.5`. All measured prompts were text.

**You only need this directory for the GGUF experiment.** The main [MLX server](../README.md) has its own weights and requires no llama.cpp build.

## Build

Use a native Apple silicon shell with Apple’s command line developer tools, Metal support, CMake, Ninja, Git, Python 3.10+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run the following from the repository root. Build either or both.

```sh
./llama/build.sh meta
./llama/build.sh m5
```

The [build script](build.sh) downloads a pinned source archive, verifies its SHA-256 and prepares separate source and build directories in `llama/work/`. Add `--prepare-only` to inspect a tree before compilation. Both builds use Metal and Release mode. The M5 build adds native compilation, link-time optimization, the [source patch](m5.patch) and two GPU tests. A stamp guards against mixing different patch revisions. To start over without losing changes, move the affected `*-src` and `*-build` directories aside first.

## Download once

The [pinned GGUF revision](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) needs about 19.2 GB. If you already have the three files together, skip this and pass `--models /path/to/files` to the launcher.

```sh
uv run --project m5 --frozen --no-dev --python 3.13 hf download \
  meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa \
  --include '*.gguf' --local-dir llama/work/models
```

## Launch one server at a time

```sh
python3 llama/run.py meta --show    # Print the exact stock command
python3 llama/run.py meta           # Stock binary, 15 guesses
```

Try `./bench-m5 mixed --api llama --seed 21` from a second terminal. Stop that server with Ctrl-C before switching. Then repeat the same client request against one of the following.

```sh
python3 llama/run.py meta --draft7  # Stock binary, change only 15 to 7
python3 llama/run.py m5             # Patched binary and M5 settings
```

Use `--port 8080` on both client and server if port 8000 is busy. The [launcher](run.py) clears inherited tuning variables and loads [profile.json](profile.json) only for `m5`. Use `--show` on either variant to inspect commands without needing binaries or weights.

To reproduce the single-flag result, use seeds 91 through 94, alternating which setting runs first. Restart the server for each trial. This experiment kept the stock source and model files constant. [15 vs 7 guesses](../docs/optimizations.md) · [Observed counters](../benchmarks/data/experiments/flag-only.json)

## What the patch changes

- The Metal backend detects repeated Q4_K metadata in these weights and uses a specialized unpacker. Integer prompt, small-batch, verification and vocabulary projections have separate switches.
- Long-history attention divides the keys between GPU workgroups, then merges the partial softmax statistics. Prompt processing uses larger tiles.
- The server can check alternative DFlash continuations against one shared prefix. A bounded sliding-layer history helps resume after late edits. Prompt lookup proposes longer copies of unchanged code.
- The build includes independent projection and attention checks. These do not require model downloads.

```sh
bin=llama/work/m5-build/bin
GLIMMER_I8_GROUP=1 "$bin/test-glimmer-i8"
GLIMMER_I8_GROUP=1 GLIMMER_I8_HILO=1 "$bin/test-glimmer-i8"
"$bin/test-glimmer-i8" --invalidation
"$bin/test-glimmer-split"
"$bin/test-glimmer-split" --prompt
```

The fast settings can change token choices. Read the [8K retrieval counterexample](../docs/correctness.md) before relying on them for exact extraction. See [implementation details](../docs/internals.md) and [llama.cpp’s license](LICENSE.llama.cpp).
