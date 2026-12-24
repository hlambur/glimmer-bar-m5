# Measuring Glimmer on this Mac

All requests use synthetic data on loopback. Tool calls are inspected or answered with fixtures. Nothing here executes generated code. Tests of the upstream server use a temporary directory with the pinned v0.2 source. The only change to it is raising its total-token ceiling from 65,536 to 262,144. The menu app's user preferences would affect the upstream run if present.

Run from the project root, with AC power connected and the normal Glimmer service stopped. Each real trial starts a single temporary server on a free port, warms it once, times the remaining requests, then shuts it down. Give new trials unused result names. Long runs can occupy the GPU for an hour each.

## Complete requests

```sh
./glimmer stop
./bench/sources
./setup --offline
caffeinate -i .venv/bin/python bench/paired.py --pairs 8 --prefix repeat-
caffeinate -i .venv/bin/python bench/run.py repeat-m1-qa default quality --seed 37
caffeinate -i .venv/bin/python bench/run.py repeat-upstream-qa upstream quality --seed 37
caffeinate -i .venv/bin/python bench/run.py repeat-m1-retry default interrupted --seed 13
caffeinate -i .venv/bin/python bench/run.py repeat-m1-effort default effort --seed 37
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-m1-256k-host.jsonl \
  bench/run.py repeat-m1-256k default near long-followups lateedit258048 boundary --seed 13
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-upstream-256k-host.jsonl \
  bench/run.py repeat-upstream-256k upstream near long-followups --seed 13
.venv/bin/python bench/analyze.py results/repeat-m1-256k.jsonl results/repeat-m1-256k-host.jsonl
```

- The mixed sequence comprises a fresh 2K retrieval prompt, a 128-token cached Python task, a new coding question and a prose question. `paired.py` alternates which server goes first. It also sends one set of eight 192-token writing requests and three whole-file edits to each server.
- `near` sends the fork's source snapshot with three keys near 10%, 50% and 90%, followed by a Python task. The output budget is 128 tokens on the follow-up. `long-followups` branches from the first answer with eight separate writing prompts, four three-key lookups and a whole-file edit. The extra 12 keys are absent from the earlier questions.
- `effort` repeats a CI filtering task with reasoning off, low and medium. The off diagnostic allows 288 tokens and the other two allow 1,024 tokens including reasoning. The original scored check allowed 208 tokens. Both direct replies ended naturally at 170. This diagnostic is separate from the 31 scored checks.
- `lateedit258048` changes a near-tail value and then changes one much earlier. Each answer must equal the exact expected string. The saved common prefix is an upper bound on legitimate cache reuse.
- `boundary` extends the edited prompt to exactly 262,016 input tokens. It requests 128 output tokens, then sends the identical input with a 129-token budget and requires HTTP 400. The upstream server clamps requests to its limits, so this check applies only to the local server.
- `interrupted` deliberately closes the HTTP connection on the first prefill heartbeat, then retries with the same text. A successful result needs both an exact answer and a partial cache hit.
- Time to first visible text includes the HTTP request, server tokenization and ingest. Throughput for generation divides all tokens after the first by elapsed time after the first token. Pooled rates use total tokens divided by total time. Coding speed tests use capped answers and cannot establish whether a program works. Use the separate quality and edit checks to assess behavior.

Run `.venv/bin/python bench/verify.py` for a local audit of the recorded results. It checks the benchmarked source and dependency fingerprint, content hashes, profile and token counts. It reports failed model checks as data. Use `--only short`, `--only qa`, `--only long`, `--only installed` or `--only edits` to check a subset. The last two checks reproduce the previous decoder in a temporary directory from the [cache change](experiments/cache-change.patch), verify its fingerprint and compare the revised server to the earlier run.

## Installed service

`smoke.py` checks ordinary chat, streaming usage, prefix reuse, JSON schema, a simulated tool call and overflow. For the final installed test, I combined the main long comparison and extra diagnostics into a single read through the macOS background service on port 8000. The order matches upstream through the whole-file edit. The extra checks then reuse the same snapshot before the late edits and capacity test. These checks change the live cache. Run them only when you can interrupt other work on this server.

```sh
mkdir results/repeat-installed
./glimmer start
.venv/bin/python bench/smoke.py
caffeinate -i .venv/bin/python bench/measure_host.py results/repeat-installed/m1-256k-host.jsonl \
  bench/installed.py --full results/repeat-installed/m1-256k.jsonl
.venv/bin/python bench/prefix_report.py results/repeat-installed
./glimmer stop
./glimmer start
```

`installed.py` compares numeric module labels with full variable names on 36 new values. The earlier missed group is kept separate. With `--full`, it also runs the next two diagnostics. Both write separate files alongside the main transcript. Running the script without `--full` repeats only the initial read, Python reply, identifier questions and four coding checks.

`source_edits.py` reuses the snapshot from `installed.py`. It chooses the middle function from each twelfth of the source. None of the selected modules were targeted in the earlier value questions. Each request names the file and function and asks for one change. Half also include the original three lines. Two passes keep paired requests apart and balance which variant goes first. A pass requires the complete edited function, with every other character preserved except trailing newlines. Each response is limited to 96 tokens.

`effort.py` checks a separate follow-up. In the original run the model included passing jobs in its CI report. The revised run made a different mistake, omitting one failed job. To repeat the timing with identical input, I fixed the diagnostic to replay the original recorded answer and its original correction before sending the follow-up. The script checks the input token fingerprint before sending. This diagnostic is excluded from both accuracy scores.

`prefix_report.py` recreates the complete sequence of inputs locally and checks each token count and input fingerprint. It scans the previous input and re-encoded visible reply for the first difference with the next prompt. The reference excludes the stop token and reserves the last input token for prediction. An earlier saved snapshot can provide extra reuse. Use `--detail` to show each comparison. No model is loaded for this audit.

## Tuning studies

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
