# How we measured coding accuracy

[Results and commands](README.md) · [Published data](results/README.md) · [Study runner](src/study.py) · [Check the arithmetic](verify.py)

## Question and scope

When the default M5 server is faster, how often does it still produce working code? We compared the two complete Muse Glimmer 1.5 text servers below on the same 64 GB MacBook Pro with an M5 Pro, 20 GPU cores and macOS 27.3. The [source revision](https://github.com/hlambur/glimmer-bar-m5/tree/e7f2dd2524da8061405a91adb356b5468fc345ec) and [model file hashes](models.json) identify the tested versions.

| Label in data | Server | Launch configuration |
|---|---|---|
| `meta` | [Meta’s stock GGUF recipe](../llama/README.md) | [Unmodified llama.cpp](https://github.com/ggml-org/llama.cpp/tree/4ad6576f7e67ee72ca812e6619a0333302aafc8f), Q4_K target and assistant, DFlash with up to 15 drafts, projector loaded, flash attention enabled |
| `bar` | [Tuned glimmer-bar-m5](../m5/launch.py) | MLX INT4 target and assistant, [default M5 settings](../m5/profiles.json), text only |

Both servers reported a combined 262,144-token prompt and response limit. Both use four-bit weights. The formats and numerical operations differ. These results describe the end-to-end trade-off and cannot isolate the effect of one kernel, caching policy or quantization choice. The 64K comparison with glimmer-bar v0.1 and the patched llama.cpp experiment are separate studies.

The [entry point](../eval-m5) selects Python 3.13 and uses the [project lockfile](../m5/uv.lock) for the runner, tokenizer and MLX dependencies. The [stock build script](../llama/build.sh) specifies its source checksum, compiler options and Metal build. See [the launch code](src/paired.py) for the environment and loopback server commands. The offline score reader has no third-party dependencies unless you request bootstrap intervals.

Before the first scored request we chose the primary tasks, first-answer rule, timing measure and loss thresholds. The detailed grader protocol was finalized during generation before scoring. We report each additional diagnostic separately. The Python fixes, exact edits, tool runs and long-context tasks test different failure modes. They carry **zero weight** in the primary score. Several use the same underlying problems.

## Primary test

The data come from [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) and [MBPP+ v0.2.0](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0). This is a local evaluation using [EvalPlus](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) inputs and comparison rules. It uses a separate prompt, extraction procedure, execution environment and timing protocol from official leaderboard runs. The problems were held out of our tuning, but may have appeared in model training.

1. [Check the compressed releases](src/assets.py) against pinned SHA-256 hashes. Use every problem, 164 from HumanEval+ and 378 from MBPP+. Keep original descriptions, examples, entry points and parameter order. The [prompt builder](src/prepare.py) requests a complete Python function with imports and helpers in a single fenced block. No hidden tests or reference answers enter these prompts.
2. Shuffle within suites using seed `52380280` and deal into 20 blocks. Shuffle each block. Run the same items in the same order on each engine. Alternate which engine starts. The unit of comparison is a paired task, with equal weight per problem. A task with hundreds of checks still counts once.
3. Score the first complete answer with no hand edits or retries. A response that reaches the generation cap without a complete stop fails. Extract the contents of the first complete Python code block, or use bare source if there are no fences. Require a callable with the expected name. Run ordinary inputs, then expanded inputs with a fresh solution namespace. Stop at the first failure. A pass requires success on both sets.
4. Count every request, including a bad answer, toward time. Loading, warm-ups and grading are excluded. Preserve the raw first answer even if a later feedback round succeeds.

There are 2,744 ordinary inputs and 162,524 expanded inputs available. They are correlated checks inside 542 tasks. Ordinary tests accepted 493 stock and 494 tuned answers. Expanded tests rejected 62 and 63 of those, respectively.

| First attempt | Stock | Tuned | Only stock | Only tuned | Tuned − stock, percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|
| HumanEval+ | 149/164 | 148/164 | 3 | 2 | −0.61 [−3.05, +1.83] |
| MBPP+ | 282/378 | 283/378 | 2 | 3 | +0.26 [−0.79, +1.32] |
| Combined | 431/542 | 431/542 | 5 | 5 | 0.00 [−1.11, +1.11] |

Both passed 426 tasks and both failed 106. On 302 the returned text matched exactly. Ten changed pass/fail outcome. For example, on HumanEval/115 the tuned answer pooled water from separate wells before counting bucket trips. On MBPP/583 the stock answer omitted the last division in the formula for a Catalan number. Some cases depend on an ambiguous example. MBPP/769 expects symmetric difference even though the single subset example also permits one-way difference. All published checks retain their original weight.

The [ten disagreements](results/README.md#inspect-a-task) are listed by task. Inspect either solution directly with the offline reader.

```sh
python3 evaluation/verify.py --case primary HumanEval/115
python3 evaluation/verify.py --case primary Mbpp/583
```

## Generation and timing

[The launcher](src/paired.py) starts fresh server processes per block. The original study logged 156 starts and 2,740 measured requests. On each start check the advertised context length, send the same excluded 32-token-budget warm-up, then serve one measured request at a time on loopback. Follow-ups in a block keep the server warm. For the original run, all logged power states were AC with nominal or fair thermal pressure. The public runner checks AC and macOS thermal state about every four seconds. It waits for a minute of nominal state before resuming a paused server.

Direct tasks use the [same client](../benchmarks/workload.py) and input token sequence per comparison. Stock accepts token IDs on `/completion`. Tuned accepts messages on `/v1/chat/completions` using the equivalent renderer. The input digest is the SHA-256 of the Python string representation of the token ID list. Check the lengths reported by the servers. Temperature is zero, reasoning is off, and the response cap is 2,048 tokens. The stock client sets seed 42. For native tools, compare identical request specifications using each server’s own chat template and low reasoning effort. Feedback turns can differ because each server receives its own answer and failure.

The client starts its timer immediately before the HTTP request and stops after the response stream. It records first output separately. Client-side input preparation, server restarts, executing tests, tool simulation and human review are outside the timer. Servers may generate different lengths. Background CPU grading overlapped some of the original inference, so timings can vary. The reproduction runner scores between phases.

**Passing solutions per inference hour** equals 3,600 times the pass count divided by the sum of request seconds, including failures. The speedup is tuned throughput divided by stock throughput. On the primary set the measured times were 1,560.26 s stock and 549.05 s tuned. That corresponds to about 994 and 2,826 passes per hour. Restricting time to the 426 tasks both solved gives a 2.75× ratio. A token-per-second comparison alone would miss both length and correctness differences.

As a check on launch order, split the 20 blocks in two. When stock went first, stock passed 215/271 and tuned passed 216/271. Tuned delivered 3.05× as many passes per hour. When tuned went first, stock passed 216/271 and tuned passed 215/271, with a 2.67× throughput ratio. The two halves contain different problems, so this split cannot isolate a launch-order effect.

## Grading and isolation

Treat every answer as untrusted code. The offline verifier only reads data. The live and regrade commands intentionally execute candidates. Review [the sandbox](src/isolate.py), [Python supervisor](src/grade.py) and [JavaScript supervisor](src/js_grade.py) first. Use a disposable test machine or isolated account if appropriate. Skip execution if the OS protections are unavailable.

- A fresh child loads trusted dependencies, installs a deny-by-default macOS sandbox and confirms a file read fails **before** interpreting a candidate. Probes also check directory listing, writing, binding a network socket and forking. The process exits if sandbox setup fails. Children receive a limited environment. Proposals to read or edit files are parsed as data and applied to in-memory test copies only.
- [Python](src/worker.py) restricts imports and certain dynamic operations. There is a 2 s solution-load limit and a per-input time budget of the larger of 1 s or four times reference execution time. The normal process limits are 22 CPU seconds, 27 wall seconds and 850 MiB resident memory. The parent monitors resource use. Syntax errors, exceptions, wrong values, missing functions and per-input timeouts fail a submission. A worker or protocol failure halts grading for inspection.
- For MBPP/255 the largest expected combinations are compared in order against a streaming iterator. Allow 12 s per large case and 2,450 MiB resident memory. MBPP/599 allows 90 CPU and 108 wall seconds because of the reference loop. No inputs are dropped.
- The [EvalPlus helpers](src/oracles.py) restore non-JSON argument types, compare unordered results on selected tasks and implement special cases. Floating-point comparisons follow the [worker](src/worker.py), including the dataset tolerance, a fallback absolute tolerance of 1e−6 on floating values and relative tolerance of 1e−7 where applicable. The synthetic Python tasks also check return structure and unchanged arguments.
- The [JavaScript worker](src/js_worker.py) uses a new JavaScriptCore context without a host bridge. The parent caps it at 4 s wall time and 400 MiB. Compare serialized return values and check serialized inputs before and after the calls. Invalid or non-finite outputs fail.
- **Controls.** The strict check passed 541/542 public reference solutions. HumanEval/32 failed the fixed polynomial residual criterion because of cancellation. The canonical iteration also fails a separate case. We kept the strict result. An [independent bisection](src/validate_roots.py) passed all 888 inputs with the [scale-aware alternative](src/root_audit.py), which allows eight units in the last place of the sum of absolute terms when larger than the fixed tolerance. Both submitted answers still failed. Dropping the item yields 431/541 on both. Both timed out in generated code on HumanEval/39 and /163. Two stock answers reached the token cap on MBPP/260 and /440. Tuned also failed those problems. Each sensitivity check preserves the tie.

## Additional experiments

### Feedback and replay

- **Public problems.** [One repair](src/repair.py) for each ordinary-test failure, 49 stock and 48 tuned. Return the previous answer and first ordinary failure. Never reveal expanded inputs. Carry all ordinary successes forward, including those that failed an expanded check. Count original and repair time. Stock gained 12 and tuned gained 9. The final difference was −0.55 points [−1.85, +0.55].
- **Repeatability.** [Replay](src/replica.py) every first-attempt disagreement, plus ten agreements from each suite here. The rule takes the larger of ten or the number of disagreements per suite, limited by available agreements. Seed `202612241`. Use a new order over four fresh blocks. All 30 pairs reproduced their own earlier answers exactly. Repeat the 60 new Python requests in a new order with seed `417863`. Those also repeated byte for byte. Repeats add no independent tasks.

### Maintenance and single-file edits

- [60 Python tickets](src/maintain.py) cover collections, operations, text, business logic, time and graphs. Generate inputs with seed `81737944` and shuffle with `152843`. Every original passes two ordinary checks and fails at least one hidden check. All intended fixes pass. On 1,843 initial inputs, four fixes worked only on stock and one only on tuned. The difference was −5 points [−13.33, +1.67]. One tuned answer counted back-to-back bookings as overlapping. One stock answer extended an expired sensor reading by refreshing its timestamp.
- After seeing those first scores, we ran a [separate diagnostic](src/fix_feedback.py). Add 4,782 deduplicated hidden cases using seeds `108345`, `600804` and `901285`. Recheck the original answers on all 6,625 available inputs. The totals stayed 56/60 and 53/60. Give each original failure one diagnostic, which here may include an initially hidden example. Withhold the additional inputs. Stock repaired three of four and tuned repaired six of seven. Both still tried to fit a six-unit booking into a one-unit window.
- [40 JavaScript issues](src/edit_tasks.py), shuffled with `790812`, require JSON fields `old` and `new`. Reject duplicate keys, extra fields, empty matches and non-unique edits. All 80 applied. One tuned patch only changed whitespace in a ranking function. Both servers passed that issue through the native interface.
- [Native tool calls](src/native.py) use the same Python and JavaScript issues again. Require one valid `read_file` request for the exact path (384 tokens), then one `edit_file` request (2,048 tokens). A valid read gets a canonical read history and the original fixture. Count invalid calls and skipped edits as failures. No corrective feedback. Both servers passed 6,625 Python and 192 JavaScript checks. The tool run changes the wording, templates, reasoning and response format, so no single change explains its higher scores.

### Seeded bugs

This [exploratory follow-up](src/bugs.py) responds to the shortfall on fresh fixes. For each eligible passing public reference choose one supported comparison, operator or small integer in the target function by a deterministic per-task seed. Reformat with Python’s AST tools. All 423 clean controls passed. Keep the 336 mutations that return a wrong answer on an ordinary input and have a complete, printable failing example. No second mutation is attempted. Shuffle with `71740`. Show both servers the same broken code, first failing input and expected value. Grade against all original and expanded tests. Stock passed 307 and tuned 308, a +0.30 point change [−0.89, +1.49]. Both timed out on MBPP/739. These tasks overlap the primary benchmark and already contain most of a working implementation.

### Context near capacity

[Three synthetic projects](src/history_tasks.py) each have eight tasks. Twelve need one file and twelve need two. They use 550 test inputs. Place the relevant modules at positions ranging from about 8K to 248K among unrelated generated source. Provide the file names and ask for standalone functions. The compact control supplies just the required files (203–268 input tokens). The full variants use 258,055–258,119 tokens. Both servers passed 24/24 at each size.

The first request in each fresh process reused zero source tokens. The next seven reuse unchanged prefixes. Reported counts matched the token prefixes across all 21 follow-ups per server. Parcel reused 257,929 tokens, Beacon 257,966 and Quill 257,969. Cold and cached medians include the full answer. Median first output on cached turns was 2.04 s stock and 1.00 s tuned. The three shared snapshots limit generalization. This tests using named source files in a large input, leaving the challenge of locating an unknown bug in a real repository open.

## Statistical interpretation

The observed difference for a fixed list is exact. To estimate sensitivity to a similar mix, [resample paired outcomes](src/scores.py) within each public suite, preserving its task count. The code uses 200,000 multinomial draws over tuned-only, stock-only and tied outcomes per stratum, NumPy seed `919673`, and the 2.5 and 97.5 percentiles of the aggregate difference. The new Python set uses a single stratum. These intervals are approximate, especially with few disagreements. They assume independent tasks within strata. They do not account for training overlap or correlated examples. We give no zero-width confidence interval for the perfect ties.

An exact two-sided paired binomial test on the ten primary disagreements gives p = 1.00. That alone cannot establish equivalence. The preselected practical loss threshold was five percentage points, with two-point and one-point sensitivity checks. The primary lower limit clears five and two points. It still permits a one-point drop. Keep those assumptions separate from the observed first-attempt tie.

The public scripts use the same scoring logic and regenerate the checked-in plan hashes. They replace the original machine-specific orchestration with the repo launchers, configurable paths and an optional relative cutoff. The [data guide](results/README.md) describes what is retained and which checks require a new run.
