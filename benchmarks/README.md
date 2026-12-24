# Reproduce the Glimmer benchmarks

[Home](../README.md) · [64K](../docs/64k.md) · [256K](../docs/256k.md) · [Optimization ranking](../docs/optimizations.md) · [Known failures](../docs/correctness.md)

Run commands from the repository root. **Checking the saved results needs only Python 3.10+**. Running inference needs Apple silicon, the model files and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use a full Git clone to compare with v0.1. The baseline comes from an ancestor of this fork, which can be absent from a shallow clone or source ZIP.

## Check the published numbers offline

For the separate [coding accuracy study](../evaluation/README.md), run `python3 evaluation/verify.py`. Its two-server comparison includes functional tests of the generated code.

```sh
python3 benchmarks/verify.py
```

The [verifier](verify.py) checks source and fixture hashes, request lengths, timing arithmetic, paired medians, answer agreement, quality counts and the 18 ranked steps. It uses [CSV and JSON records](data/), with no network or model calls. Output hashes let you check equality. Proving the model produced those answers requires running it again.

## Compare both 64K servers automatically

Stop other inference servers first. Use AC power, keep other GPU work to a minimum and allow space for the model cache. First use downloads the pinned tokenizer, template and model files. The comparison runs locally, one server at a time.

```sh
./bench-m5 compare                       # One pair per suite
./bench-m5 compare --pairs 8             # Published core schedule, 32 launches
./bench-m5 compare --pairs 1 --reference-order
```

The [runner](run.py) extracts the required v0.1 files from [`a3a2deb`](https://github.com/angeris/glimmer-bar/tree/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd) into a temporary directory and checks them against [manifest.json](manifest.json). It clears inherited tuning switches, verifies the server’s model ID and capacity, runs both clients and reports ratios of medians. Each pair starts fresh processes. Odd pairs run original first for Guille’s suite and M5 first for the mixed suite. Even pairs reverse both. Each suite includes an excluded warm-up. Guille’s long copies are extra and excluded from the four-request total.

`--out NEW_DIRECTORY` selects a new directory for logs and generated replies. The default is `benchmarks/runs/<timestamp>/`. Use `--port 8080` if the default port is busy. The optional reference-order command pairs that profile with the original. The published reference-order trials ran later against the saved controls.

## Run individual tests

Start **one** server from this table. For each independent published trial, start a new process and run a single client command. Use Ctrl-C to stop the process between trials. Keep one server alive for all turns within a suite.

| Server | Start command | Client option |
|---|---|---|
| Original v0.1, untouched at 64K | `./bench-m5 baseline` | default |
| M5 MLX at 64K | `./run-m5` | default |
| Original v0.1, [limit-only patch](limit-only.patch) | `./bench-m5 baseline --context 256k` | default |
| M5 MLX at 256K | `./run-m5 --context 256k` | default |
| [Stock llama.cpp](../llama/README.md) at 256K | `python3 llama/run.py meta` | `--api llama` |
| [M5 llama.cpp](../llama/README.md) at 256K | `python3 llama/run.py m5` | `--api llama` |

In another terminal, choose a client command. Add `--out benchmarks/runs/my-test.jsonl` for a new local file with full output. The clients contact loopback only for inference. The tokenizer may need to download on first use. Use `HF_HUB_OFFLINE=1` once the cache is populated.

| Client command | Work performed | Published seeds |
|---|---|---|
| `./bench-m5 standard` | Original [bench.py](original/bench.py), four requests after warm-up, MLX only | Fixed |
| `./bench-m5 upstream` | Same, plus fresh and repeated 800-token copies | Fixed |
| `./bench-m5 mixed --seed 21` | Fresh lookup, follow-up, new Python and prose | 21–28 |
| `./bench-m5 writing` | [Eight programming prompts](generation.py), 192 tokens each | Fixed |
| `./bench-m5 file --seed 72` | Return [a complete file](fixtures/compare.py.txt) with one substitution | 72–74 |
| `./bench-m5 tools --seed 61` | Three turns with simulated file contents | 61–64 |
| `./bench-m5 quality` | 31 scored checks including [coding](coding_tasks.py) and [held-out cases](holdout.py) | 37 |
| `./bench-m5 near64` | 64,513-token read, reply, then two edits | 13 |
| `./bench-m5 depth64` | 65,537-token read and reply, **requires 256K launcher** | 13 |
| `./bench-m5 depth128` | 131,073-token read and reply | 13 |
| `./bench-m5 near256` | 258,049-token read and reply | 13 |
| `./bench-m5 edits256` | Same near-full sequence, including two edits | 13 |

For example, against the stock server use `./bench-m5 mixed --api llama --seed 21`. For near-full runs choose **either** `near256` or `edits256` on a fresh server. The latter repeats the initial read itself. The published study used `edits256` on the two tuned servers. A single fresh 258K read took 10–35 minutes on our Mac. Monitor memory pressure and stop if the system begins to struggle.

### The 256K schedule

For seed 21 start with original + limit, stock llama.cpp, M5 llama.cpp, then M5 MLX. Reverse that order for seed 22. Rotate the starting list left one position for every subsequent pair of seeds and reverse each even seed. This gives the 32 launches in [mixed.csv](data/256k/mixed.csv). Depth, quality, tools, file edits and writing use independent launches. The [request table](data/256k/requests.csv) contains 78 launches in all. The [64K study](../docs/64k.md) used another 70.

### Measurement rules

- [workload.py](workload.py) generates deterministic synthetic Python snapshots with unique manifests near 10%, 50% and 90% of the text. Direct-answer prompts use the same token IDs. MLX receives messages and llama.cpp receives the rendered IDs on `/completion`. Native tool and reasoning tests use the servers’ own chat templates at low effort.
- Wall time runs from sending the request through stream completion. It excludes client-side fixture creation, tokenization before transmission, process startup and one model warm-up. The first text time ends at the first nonempty streamed response. With native reasoning, first model output can precede visible text.
- For each 128-token reply, generation rate is `127 / (elapsed − first output)`. Pool rates by adding token counts after first output and dividing by summed durations. Speculative decoding can stream several tokens together. All rates are client observations.
- Sum the four wall times within a run, then take the median across runs. Divide the two medians for the headline ratio. The ranking uses medians of within-seed differences instead. It measures incremental changes as they were applied. The original client prints times to 0.01 s.
- The mixed client rejects incorrect fresh retrievals, unexpected fresh cache hits or shortened 128-token completions. Code samples capped for timing can be incomplete. The separate correctness suite parses text and simulated tool calls without executing model-generated programs.
- No outliers were removed from the headline pairs. The auxiliary native-tool series replaces one stock seed-64 run that was interrupted by a power pause. Near-full rows have one observation per engine. Keep them separate from repeated medians.

## Inspect the evidence

| Path | Contents |
|---|---|
| [64k/](data/64k/) | Original client, mixed workload, additional checks and pairs. Labels `friend`, `tuned` and `ordered` denote the upstream suite, M5 default and reference order respectively. |
| [256k/](data/256k/) | Per-run totals and request records. `meta` = stock GGUF, `m5` = tuned GGUF, `bar-ref` = limit-only MLX, `bar` = tuned MLX. |
| [experiments/](data/experiments/) | [80 trials plus supplemental comparisons](data/experiments/trials.csv), [step settings](data/experiments/settings.json), [impact](data/experiments/impact.csv), accuracy, capacity, component and copy tests. |
| [manifest.json](manifest.json) | Git revisions, model pins, package versions and SHA-256 hashes. |

`prompt`, `cached` and `tokens` are counts. `ttft` and `elapsed` are seconds. `tps` counts output after first response. `ids` fingerprints the rendered input IDs when applicable. `sha256` hashes visible output including whitespace. The 64K `request_sha256` includes messages, budget, mode and extra arguments for the custom client. Blank scores indicate an unscored field. Published tables exclude warm-ups, private paths, full server logs and generated transcripts.

## Test the implementation

```sh
uv run --project m5 --frozen --no-dev --python 3.13 python -m unittest discover -s m5/tests
```

For an independent projection and attention comparison on an Apple GPU, run these from a full clone. The diagnostics use synthetic tensors and need no weights. Add `--out NEW_FILE.json` to save the details for one profile.

```sh
for profile in original tuned ordered; do
  uv run --project m5 --frozen --no-dev --python 3.13 python benchmarks/numerics.py "$profile"
done
```

[What passed and what failed](../docs/correctness.md) · [GGUF tests](../llama/README.md)

## Recorded environment

MacBook Pro, Apple M5 Pro, 18 CPU cores, 20 GPU cores, 64 GB unified memory, macOS 27.3 (26C62), Apple clang 21.0.0. Python 3.13.18, MLX and mlx-metal 0.33.0, NumPy 2.5.5, tokenizers 1.0.0. The launcher requests Python 3.13 and uses the measured [dependency lock](../m5/uv.lock). The installed patch version of Python may vary.

[Meta INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) · [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) · [GGUF files](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The text server skips the vision-only fourth target shard. The two GGUF launches include the projector.
