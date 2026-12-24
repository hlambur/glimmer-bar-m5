# Comparing Glimmer on one Mac

**Start every new comparison with [Meta’s Mac quickstart](https://dev.meta.ai/docs/muse-glimmer/deploy).** The baseline runs the official `muse-inference serve` command with no options. The M1 server uses the `default` profile. Both receive the same messages and reply budgets. The two Glimmer Bar repositories contribute code and test ideas. The saved M1 checkpoint is a secondary measurement.

## Run a paired test

Stop the local service so Meta can use port 8000. Run these commands from `m1/` on AC power. Setup uses a separate environment. Pulling the official Glimmer 1.5 text export selects it as the Muse CLI default. For a repeat on this machine with all files present, skip setup.

```sh
./glimmer stop
./bench/setup-muse
./bench/compare
./glimmer start
```

`./bench/compare` creates a fresh directory in `results/repeats`, starts one server at a time, and writes raw responses, logs, memory readings, token digests and a verified JSON report. The comparison stops on failure. It never reduces the control’s context or replaces it with a tuned copy. Stop the M1 service before running other suites.

| Command | What it measures |
|---|---|
| `./bench/compare` or `./bench/compare plain` | Four complete coding tasks with just messages, model and streaming usage. Replays on M1 with xhigh to match Meta. |
| `./bench/compare efforts` | The same untouched Meta control against all five M1 reasoning settings on the four coding tasks. Use the correctness counts alongside total time. |
| `./bench/compare default` | Eight natural-stop Python edits with default reasoning on both and a 1,536-token limit. Reuses the same Meta results for an M1 run matched to Meta’s xhigh template. |
| `./bench/compare repos` | Configuration lookup, a branch calculation and two function edits in real source from the two pinned GitHub repositories. Includes a separate xhigh pass on M1. Requires `./bench/sources`. |
| `./bench/compare edits` | The eight Python edits with low reasoning on both |
| `./bench/compare quick` | Eight short coding prompts, two complete function edits and the native context-limit check |
| `./bench/compare native` | Quick tests plus a 32K read and follow-up |
| `./bench/compare project` | 43 requests against one 64K source snapshot with matched low reasoning |
| `./bench/compare switch` | Two 33K source trees after 160 common library files, with three interruptions and four switches between the two branches |
| `./bench/compare near-limit` | Quick tests plus a read and follow-up just below the default 131,072-token ceiling |
| `./bench/compare all` | All of the above, running the plain and quick tasks as part of the longer suites |

In a report, elapsed ratios divide Meta time by M1 time. Values above one mean M1 completed sooner. Match a speed comparison to its correctness count. `session` counts every scored request exactly once, including any failures. The `both_passed` list and `elapsed_ratio_on_successes` give the subset that both completed correctly. For capped generation the native worker can consume its entire budget in hidden reasoning. The report distinguishes the first streamed token, the first visible text, the elapsed request and the number of visible answers. A blank answer gets no credit for a task. Each scored file edit must retain all other characters, with trailing newlines ignored. Code is checked as data and never executed.

`plain`, `repos` and `default` allow different reasoning prompts. Each matched xhigh replay uses the same Meta control and changes only the M1 request. `plain` and `repos` leave the reply budget and temperature to the server. The `efforts` run adds low, medium and high M1 replays to the plain test, with Meta unchanged. The long project and switching suites use low reasoning on both servers. The verifier renders the two token sequences independently using the official adapters and records the digests. Run both sides on the same local calendar day since the chat templates add the date.

## Verify the saved measurements

Run the commands from `m1/` after [setting up the server](../README.md#connect). The public logs use `$PROJECT` and `$HOME` in place of private absolute paths.

Run `./bench/sources` once so the two pinned public trees are available locally. The following command rechecks this checkout against the raw results without launching a model or interrupting the running service. The released results use `results/muse/` for the Mac control, `results/meta/` for the stock GGUF recipe and `results/final/` for the installed server. An edited runtime or profile fails the audit. See [the two M1 checkpoints](../CHECKPOINT.md) for the matching source files.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python bench/scorecard.py
```

Use `--only native` or `--only installed` to check one section. Use `--write` to regenerate the derived reports after verification. The audit checks the actual Mac worker configuration, launch command, artifact and runtime hashes, per-request messages, prompt ID counts and digest pairs, reply budgets, timings, recorded answers and scores. A generation-rate ratio requires equal prompt IDs and equal output token counts. The audit keeps cold reads, warm follow-ups, memory failures and capacity checks separate. The optional `--write` flag leaves all raw observations untouched.

The [per-request CSV](../results/muse/comparisons.csv) omits warm-ups and answer text. It shows the two efforts, cached and generated tokens, first streamed and visible response times, completion status and correctness, followed by the difference in seconds and ratio of elapsed times. Blank correctness means a prompt was used for timing only. Blank visible time means no user-facing answer arrived. Each xhigh replay shares the matching control with its default suite. The two longer context probes each have their own short-prompt warm tests. Avoid averaging all rows into one speedup.

## Secondary stock recipe

The [FP16 example from Meta’s model guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md) uses GGUF and a separate stock llama.cpp server. The `meta-auto` profile uses the exact command with the projector and 15 draft tokens. Context selection is automatic. `meta-256k` is a diagnostic adding only `-c 262144`. Exclude it from default comparisons. The unmodified recipe exhausted Metal memory on this 32 GiB Mac. Its [failure evidence](../results/meta/attempts/README.md) and the last common prompt-reading markers are kept separately from the native Mac results.

The fixtures use synthetic data and public code. The repository session reads ten specific Git blobs at the pinned commits. It sends a fixed, reviewed first answer in later requests so an incorrect answer cannot alter subsequent inputs. The benchmarks inspect or simulate tool calls and never execute model-generated code. Set aside the GPU for a single server and keep AC connected. The stock llama.cpp server uses its default loopback port 9931. The native Muse server uses port 8000. The M1 trial processes choose a free loopback port. The installed service uses port 8000. Each starts a clean process, warms it once, excludes warm-up from comparisons and shuts it down.

## Setup for GGUF

Use a native Apple silicon shell, Git, uv, the macOS developer tools and Metal. The setup script uses the M5 repository’s verified **stock** source archive from [llama.cpp at 4ad6576](https://github.com/ggml-org/llama.cpp/tree/4ad6576f7e67ee72ca812e6619a0333302aafc8f). It builds Release with Metal and checks the upstream source files, the three [GGUF digests](meta.py) and the separate MLX files. It never builds the M5-patched binary. The GGUF download is about 19.23 GB in addition to 16.14 GB for MLX. Both live in the shared Hugging Face cache.

```sh
./glimmer stop
./bench/setup-meta
# Use ./bench/setup-meta --offline to repeat once all sources and dependencies are cached.
```

## Meta's native Mac quickstart

The isolated environment pins the Muse Inference version selected by a clean installation on this machine. The standard pull selects the 16.24 GB `metal-int4-text` export and makes it the CLI default. The script checks its revision and size, verifies the installed package files and compares the tokenizer and template with the M1 server. Run these steps with the installed service stopped. The prompt audit uses CPU tokenization.

```sh
./bench/setup-muse
mkdir -p results/repeat/muse
.venv/bin/python bench/native_prompts.py >results/repeat/muse/prompts.jsonl
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/muse/vanilla-host.jsonl \
  bench/muse.py repeat/muse/vanilla muse
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/muse/m1-host.jsonl \
  bench/muse.py repeat/muse/m1 m1
.venv/bin/python bench/verify_muse.py --folder results/repeat/muse
```

All calls use the chat API, greedy sampling and matched reply budgets. The first three coding questions leave reasoning at each server's default. The next three request `xhigh` on M1 to match the Meta template. Two more, the source snapshot and its follow-up request `low` on both. Each of the eight generation prompts is distinct and capped at 192 tokens. Two separate function edits allow up to 1,536 tokens to check time to a complete answer at default and matched reasoning. The retrieval question uses a 32K synthetic source snapshot. A reply may run out of room during reasoning. The report counts visible replies separately. The Meta server also receives a near-256K request to check its actual default limit.

## Meta's GGUF recipe

The following secondary study is for machines with sufficient memory to start the default GGUF server. Even the warm-up can fail on this Mac. Use a fresh output directory. The full schedule tests eight pairs in alternating order. It uses fresh server processes for each seed. Long trials can take more than an hour per server. For identical direct text prompts, llama.cpp gets the rendered IDs via `/completion`. MLX gets messages via `/v1/chat/completions` and renders the same IDs. Sampling is greedy with identical token budgets. The plain and tool tests use the native chat endpoint on both servers. Native chat templates and reasoning defaults can differ.

```sh
mkdir -p results/repeat/meta results/repeat/final
.venv/bin/python bench/meta.py --build-only > results/repeat/meta/build.json
caffeinate -i .venv/bin/python bench/paired.py --pairs 8 --prefix repeat/final/
caffeinate -i .venv/bin/python bench/run.py repeat/final/meta-qa meta-auto quality --seed 37
caffeinate -i .venv/bin/python bench/run.py repeat/final/m1-qa default quality --seed 37
caffeinate -i .venv/bin/python bench/run.py repeat/final/meta-refactor meta-auto refactor --seed 43
caffeinate -i .venv/bin/python bench/run.py repeat/final/m1-refactor default refactor --seed 43
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/final/meta-switch-host.jsonl \
  bench/run.py repeat/final/meta-switch meta-auto switch --seed 41
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/final/m1-switch-host.jsonl \
  bench/run.py repeat/final/m1-switch default switch --seed 41
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/final/meta-paired64-host.jsonl \
  bench/run.py repeat/final/meta-paired64 meta-auto paired64 --seed 13
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/final/m1-paired64-host.jsonl \
  bench/run.py repeat/final/m1-paired64 default paired64 --seed 13
.venv/bin/python bench/same_context.py --results results/repeat
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/meta/vanilla-long-host.jsonl \
  bench/run.py repeat/meta/vanilla-long meta-auto near long-followups --seed 13 \
  >results/repeat/meta/vanilla-long-client.log 2>&1 || \
  .venv/bin/python bench/trajectory.py --results results/repeat --record-memory-error
./glimmer start
.venv/bin/python bench/smoke.py
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat/final/m1-256k-host.jsonl \
  bench/installed.py --full results/repeat/final/m1-256k.jsonl
cp "$HOME/Library/Application Support/Glimmer M1 Max/.run/server.log" results/repeat/final/m1-256k.log
.venv/bin/python bench/verify.py --results results/repeat
```

The last stock trial is allowed to fail only if the server log and client transcript both confirm the observed Metal memory error at the end of the source read. Inspect other failures before proceeding. The audit reconstructs the failed input from the fixed seed, checks the prompt boundary in the log and compares only observed read markers. There is no generation ratio at that length without complete replies from both engines. `paired64` keeps the same commands and uses a shorter source snapshot for 43 checks. It contains a first extraction, the follow-up, eight capped coding prompts, four new lookups, four coding checks, 24 exact edits and the independent whole-file edit. It also checks input fingerprints and uses a fixed first answer for follow-ups.

The audit checks the vanilla binary fingerprint, exact command, guide and model revision, real context, M1 profile, source fingerprints, paired input token hashes, output hashes, timing arithmetic, quality scores and capacity. It reports model errors and rejects an unequal input pair or truncated capped coding output. Use `--only short`, `--only qa`, `--only long`, `--only extended`, `--only switch`, `--only refactor`, `--only installed` or `--only edits` to check a subset. Use `--checkpoint` with the original results directory to score the frozen M1 version against the same vanilla control. The audit runs without loading the model.

- The mixed sequence comprises a fresh 2K retrieval prompt, a 128-token cached Python task, a new coding question and a prose question. `paired.py` alternates which server goes first. It also sends one set of eight 192-token writing requests and three whole-file edits to each server.
- `near` sends the fork's source snapshot with three keys near 10%, 50% and 90%, followed by a Python task. The output budget is 128 tokens on the follow-up. `long-followups` branches from the first answer with eight separate writing prompts, four three-key lookups and a whole-file edit. The extra 12 keys are absent from the earlier questions.
- `refactor` asks for eight whole functions or files with renames, insertions, deletions and literal changes. The score requires exact source including blank lines and indentation. Only trailing newlines are ignored.
- `switch` opens one project, sends three short interruptions, returns, opens an independent version and switches four more times. The two versions have conflicting values. Exact ordered matches check that answers reflect the active project.
- The extended cases branch from a fixed known answer so that the two implementations get the same inputs even if the first answer differed. They include two forms of a 36-value lookup, 24 edits, four coding checks, a correction and a full 262,016 + 128 token request on the unchanged project. The first conversational follow-up uses the actual reply. If it differs, check prompt fingerprints before comparing it.
- `effort` repeats a CI filtering task with reasoning off, low and medium. The off diagnostic allows 288 tokens and the other two allow 1,024 tokens including reasoning. The original scored check allowed 208 tokens. This diagnostic is separate from the 31 scored checks.
- `lateedit258048` changes a near-tail value and then changes one much earlier. Each answer must equal the exact expected string. The saved common prefix is an upper bound on legitimate cache reuse. The stock revision probes have first-response deadlines of 150 and 650 seconds. A timeout ends the revision sequence and has no measured speed ratio.
- `boundary` extends the edited prompt to exactly 262,016 input tokens. It requests 128 output tokens, then sends the identical input with a 129-token budget and requires HTTP 400. The explicit error check applies only to the local server.
- `interrupted` deliberately closes the HTTP connection on the first prefill heartbeat, then retries with the same text. A successful result needs both an exact answer and a partial cache hit.
- Time to first visible text includes the HTTP request, server tokenization and ingest. Throughput for generation divides all tokens after the first by elapsed time after the first token. Pooled rates use total tokens divided by total time. Coding speed tests use capped answers and cannot establish whether a program works. Use the separate quality and edit checks to assess behavior.

## Installed service

`smoke.py` checks ordinary chat, streaming usage, prefix reuse, JSON schema, a simulated tool call and overflow. For the final installed test, I combined the main long comparison and extra diagnostics into a single read through the macOS background service on port 8000. The order matches Meta’s test through the whole-file edit. The extra checks then reuse the same snapshot before the late edits and capacity test. These checks change the live cache. Run them only when you can interrupt other work on this server.

```sh
mkdir results/repeat-installed
./glimmer start
.venv/bin/python bench/smoke.py
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-installed/m1-256k-host.jsonl \
  bench/installed.py --full results/repeat-installed/m1-256k.jsonl
.venv/bin/python bench/prefix_report.py results/repeat-installed
cp "$HOME/Library/Application Support/Glimmer M1 Max/.run/server.log" results/repeat-installed/m1-256k.log
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-installed/restore-host.jsonl \
  bench/installed_resume.py results/repeat-installed/restore.jsonl
cp "$HOME/Library/Application Support/Glimmer M1 Max/.run/server.log" results/repeat-installed/restore.log
.venv/bin/python bench/installed_resume.py results/repeat-installed/restore.jsonl \
  --check-log results/repeat-installed/restore.log
caffeinate -i .venv/bin/python bench/lookup_guidance.py results/repeat-installed/recall.jsonl
.venv/bin/python bench/lookup_guidance.py results/repeat-installed/recall.jsonl --check
./glimmer stop
./glimmer start
```

`installed.py` compares numeric module labels with full variable names on 36 new values. The earlier missed group is kept separate. With `--full`, it also runs the next two diagnostics. Both write separate files alongside the main transcript. Running the script without `--full` repeats only the initial read, Python reply, identifier questions and four coding checks. Keep the process running after the capacity checks. `installed_resume.py` uses the same full context, opens a different 33K project, switches back and forth and checks project tags and prefix reuse. These are capacity and correctness checks. The Mac default cannot accept this size.

`source_edits.py` reuses the snapshot from `installed.py`. It chooses the middle function from each twelfth of the source. None of the selected modules were targeted in the earlier value questions. Each request names the file and function and asks for one change. Half also include the original three lines. Two passes keep paired requests apart and balance which variant goes first. A pass requires the complete edited function, with every other character preserved except trailing newlines. Each response is limited to 96 tokens.

`lookup_guidance.py` is an optional correctness check on the edited project after restoring it. It asks about the same 36 held-out values in three ways, using full symbols in triples, one symbol at a time and one symbol with the file path and preceding source lines. It checks that the edited project contains the same expected values. The question never includes its answer. Each question branches from the same input, in seeded random order. The script records no speed comparisons. The standard Mac service rejected the original project at this length.

`effort.py` checks a separate follow-up. In the original run the model included passing jobs in its CI report. The revised run made a different mistake, omitting one failed job. To repeat the timing with identical input, I fixed the diagnostic to replay the original recorded answer and its original correction before sending the follow-up. The script checks the input token fingerprint before sending. This diagnostic is excluded from both accuracy scores.

`prefix_report.py` recreates the complete sequence of inputs locally and checks each token count and input fingerprint. It scans the previous input and re-encoded visible reply for the first difference with the next prompt. The reference excludes the stop token and reserves the last input token for prediction. An earlier saved snapshot can provide extra reuse. Use `--detail` to show each comparison. No model is loaded for this audit.

## Operator diagnostics

The code in `experiments/` isolates arithmetic and scheduling. It uses synthetic tensors, reference implementations and timing loops to select candidates. Report application speed only from the comparisons with Meta above. `check_attention.py`, `check_bounded.py` and `check_kv.py` exercise full and partial tiles, split reductions and speculative tree masks. `qkv.py` varies Metal attention layouts. `tails.py` replays a short prefix in a longer buffer to profile actual layer calls. `packed.py` and `slabs.py` probe projection layouts. `tree_fit.py` fits proposal probabilities on four synthetic tasks and evaluates them on four other tasks. It estimates a policy score without measuring server latency.

## Historical tuning studies

`policy.py` builds a real, growing prompt in process. At each depth it gives each policy the same cached prefix and coding questions in seeded random order. A policy changes how guesses are proposed or how attention is computed. The target model still checks the proposals. The file-backed edit history is disabled in this study. Measurements in `results/depth.jsonl` predate the last scheduling adjustment to the attention kernel.

```sh
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-depth-host.jsonl \
  bench/policy.py --depths 16384,65024,130560,258048 --budget 96 --prompts 3 \
  --policies tree8,tree4,tree6,tree16,tree8d16,chain8,auto100,auto70,temp1.25,temp1.8,masked \
  > results/repeat-depth.jsonl 2> results/repeat-depth.log
.venv/bin/python bench/analyze.py results/repeat-depth.jsonl results/repeat-depth-host.jsonl
```

`prefill.py` is a timing-only test of chunk size. It repeats real 2K attention tensors to mimic the memory layout at different depths. Only the subsequent 1,024 tokens are measured. The full HTTP runs independently build all of their actual attention history.

The files under `experiments/` are development studies. Run `attention.py --shortlist` for the final attention comparison or `layout.py --shortlist` for the large projection comparison. In the attention study, `v` loads the keys and values together, `s` removes redundant SIMD barriers, and `f` skips an identity rescale. `proposals.py` records assistant scores for synthetic code in a new local NPZ file. It evaluates alternate tree policies offline. Those predictions are estimates. Use the HTTP runs for measured speed.

`measure_host.py` samples macOS memory pressure, wired memory, compressor usage, system-wide cumulative swap writes and power source every 20 seconds and at start and finish. MLX peaks come from the server or decoder process itself. These two measures have different scopes.
