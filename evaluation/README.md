# Coding accuracy on the M5 Pro

[Home](../README.md) · [Methodology](METHODOLOGY.md) · [Per-request data](results/attempts.csv) · [Recorded answers](results/answers.json.gz)

We tested **Meta’s stock llama.cpp recipe** and **the default glimmer-bar-m5 profile** on the same 64 GB M5 Pro. Both passed 431 of 542 public Python problems on their first attempt. Stock took 26m 00s of warm inference and tuned took 9m 09s. That’s **2.84× as many passing solutions per inference hour**, including the time spent on failures.

The paired 95% bootstrap interval for tuned minus stock was **−1.11 to +1.11 percentage points** on a similar problem mix. A small regression is plausible. The most useful warning came from the new Python fixes. Two basic checks per ticket would have accepted all 60 tuned fixes. Broader tests caught seven bugs.

## What passed?

| Test | Stock | Tuned | Stock time | Tuned time |
|---|---:|---:|---:|---:|
| HumanEval+ | 149/164 | 148/164 | 9m 58s | 3m 29s |
| MBPP+ | 282/378 | 283/378 | 16m 02s | 5m 40s |
| **Public Python, first attempt** | **431/542** | **431/542** | **26m 00s** | **9m 09s** |
| Public Python with feedback on ordinary failures | 443/542 | 440/542 | 31m 39s | 10m 42s |
| New Python fixes, first attempt | 56/60 | 53/60 | 2m 55s | 1m 08s |
| Same fixes with feedback on any failure | 59/60 | 59/60 | 3m 06s | 1m 15s |
| Same fixes via native tools | 60/60 | 60/60 | 13m 17s | 4m 44s |
| Seeded bugs with one failing example | 307/336 | 308/336 | 14m 36s | 4m 55s |
| JavaScript, exact text replacement | 40/40 | 39/40 | 1m 46s | 36s |
| Same JavaScript via native tools | 40/40 | 40/40 | 6m 55s | 2m 37s |
| Selected source files | 24/24 | 24/24 | 1m 06s | 26s |
| Full source snapshots, about 258K input tokens | 24/24 | 24/24 | 84m 01s | 33m 25s |

Several rows reuse the same tasks. Keep them separate. In the two native-tool rows each server completed **100 single-file edits** using 200 read and edit calls. Combined inference time fell from 20m 12s to 7m 21s (2.75×). The fixture gives the path and issue. It doesn’t test autonomous work across a repository.

The primary benchmark uses short prompts with a 262,144-token limit. Only the last row fills most of that window. Across three synthetic projects the median time for a first complete answer fell from **26m 41s to 10m 45s**. On 21 follow-ups with shared context it fell from **9.53s to 2.61s**.

## Reproduce it

Run from the root of a checkout. Pick a level based on what you want to verify.

### 1. Check the published numbers offline

Python 3.10+ and the standard library are sufficient. This reads the CSV and compressed JSON as data. It never executes answers.

```sh
python3 evaluation/verify.py
python3 evaluation/verify.py --disagreements primary
python3 evaluation/verify.py --case primary HumanEval/115
```

The first command checks hashes and recomputes paired scores, timing and throughput. The next two list the ten disagreements and show the two saved answers for one of them. The [data guide](results/README.md) also covers the Python bugs that needed a second try. To recompute the intervals, use NumPy with the project lockfile.

```sh
uv run --project m5 --frozen --no-dev --python 3.13 python evaluation/verify.py --bootstrap
```

### 2. Grade the same answers again

Use Apple silicon macOS with [uv](https://docs.astral.sh/uv/getting-started/installation/). No model weights, llama.cpp build or inference server are required. First use fetches the locked environment, the pinned tokenizer and two small compressed EvalPlus releases. The runner rebuilds the prompts, tests the reference implementations and executes model answers in fresh restricted processes. See the [isolation and resource limits](METHODOLOGY.md#grading-and-isolation) before running untrusted code.

```sh
./eval-m5 check                    # Verify isolation and grader controls
./eval-m5 prepare                  # Optional. Rebuild and check static inputs
./eval-m5 regrade --suite primary  # First 542 pairs only
./eval-m5 regrade                  # Entire recorded study
```

A complete replay checks 2,740 request records, including individual tool calls. It recomputes correctness. Timings come from the saved measurements. If a control, prompt hash or grade differs, inspect the reported task and its logs. The [methods](METHODOLOGY.md) describe a known floating-point exception.

To test the scoring code itself, run the [unit tests](src/test_checks.py). These exercise pairing, feedback eligibility, tool calls, extraction and timing without executing model answers.

```sh
uv run --project m5 --frozen --no-dev --python 3.13 python -m unittest discover -s evaluation/src
```

### 3. Run fresh inference

Use a well-ventilated Mac on AC with sufficient memory. Stop other inference servers first. The original laptop had a 20-core M5 Pro GPU and 64 GB of unified memory. Allow roughly 35 GB for the two sets of pinned model files, plus space for the build, Python environment and local results. The [stock build instructions](../llama/README.md) list the required development tools. Only the Meta target is needed.

```sh
./llama/build.sh meta
./eval-m5 smoke                    # Two Python tickets, direct and through tools
./eval-m5 run                      # Primary suite, 542 pairs
./eval-m5 run --suite all --keep-awake
```

The live runner downloads any missing pinned files into the Hugging Face cache and verifies hashes. It also recognizes `llama/work/models/` or `--gguf-dir PATH` for a complete local GGUF set. It launches one server at a time on `127.0.0.1:18461`. Use `--port` to change the port. Budget several hours for the full comparison. The three near-full snapshots alone took just under two hours across both servers.

| `--suite` | Included in a live run or regrade |
|---|---|
| `primary` | All HumanEval+ and MBPP+ first attempts, plus reference and numerical controls |
| `python` | 60 new fixes, expanded cases, feedback, repeatability and native tool edits |
| `javascript` | 40 exact edits and the same issues via native tools |
| `debug` | Reference screening and the resulting single-bug debugging tasks |
| `context` | The 24 selected-file tasks and their three large source snapshots |
| `all` | All of the above, the public feedback round and fresh-process public replays |

### Runs, interruption and local files

- Each command uses an ignored directory under `evaluation/runs/`. Use `--name my-test` for an independent run. Reusing a name resumes the same mode and suite, preserving completed first answers. An interrupted block of long prompts needs a new name to preserve its cache history.
- Stop with Ctrl-C. To stop generation from a second terminal, create `STOP` in the printed run directory. Remove that file before resuming. `--max-hours 6` sets a generation cutoff relative to launch. `--keep-awake` prevents idle sleep while a server runs on AC. The guard pauses on battery or serious thermal pressure and stops on critical thermal pressure.
- Each completed run or regrade writes `summary.json`, plus `attempts.csv` and `answers.json.gz` in the [published format](results/README.md). For instance, after `./eval-m5 run`, use `python3 evaluation/verify.py --run evaluation/runs/run-primary` to check the scores independently. Add `--json PATH` to the verifier to save the statistics.
- For an offline rerun, cache dependencies and Hugging Face files first, then set `UV_OFFLINE=1 HF_HUB_OFFLINE=1`. `--datasets PATH` accepts a directory containing the two original `.jsonl.gz` release files. Generated prompts, grades, raw responses and server logs stay in the ignored run directory.
- Scores and timings can change with hardware, model runtime, numerical precision and task mix. The live runner computes the score it observes. Only the saved-data checks expect this Mac’s numbers.
