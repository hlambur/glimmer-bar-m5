# Reading the recorded results

[Study](../README.md) · [Methodology](../METHODOLOGY.md) · [Verifier](../verify.py)

The **2,740 measured requests** in [attempts.csv](attempts.csv) include 2,340 direct responses, 200 file reads and 200 edits. The [answer archive](answers.json.gz) contains 1,846 distinct payloads in compressed JSON because repeated answers share the same SHA-256 key. Treat model-generated code as untrusted. The plain Python verifier reads it without executing it.

| Suite ID | Tasks or requests | What one observation means |
|---|---:|---|
| `primary` | 542 pairs | One direct solution per engine |
| `repair` | 97 requests | One retry on that engine’s first ordinary failure |
| `replica` | 30 pairs | Ten disagreements and twenty controls, fresh starts |
| `fix` | 60 pairs | Direct repairs of new Python bugs |
| `fixrepair` | 11 requests | One retry on each failed Python repair |
| `repeatfix` | 60 pairs | Same direct Python issues, different order |
| `toolfix` | 60 pairs | One read and one edit per engine on each Python ticket |
| `edits` | 40 pairs | An exact JavaScript replacement as JSON |
| `agent` | 40 pairs | One read and one edit per engine on each JavaScript ticket |
| `debug` | 336 pairs | A seeded bug and failing example |
| `brief` | 24 pairs | Relevant source files only |
| `context` | 24 pairs | Same tasks, including unrelated source up to about 258K tokens |

## Request fields

- `suite`, `task`, `engine` and `step` are the row key. `meta` is stock and `bar` is tuned. Steps are `answer`, `read` or `edit`. Within a suite the zero-based `batch` identifies the server block and `order` the request sequence within it. `group` identifies a benchmark or source project.
- `outcome` is the observed grade. `base/` denotes an ordinary-test or extraction failure. `plus/` denotes a failure after the ordinary tests passed. A read marked `pass` means a valid file request. Score the resulting edit once per task and include both requests in its cost. `expanded` is the original Python fix rechecked on the enlarged input set.
- `prompt`, `cached` and `tokens` are the input, reported reused input and generated token counts. `ttft` and `seconds` are seconds to first output and complete streamed reply. `finish` is the server’s stop reason. `source_positions` gives token offsets for named files in the synthetic source text, before chat template overhead.
- `input_sha256` covers direct token IDs or the shared native two-step specification including schemas, history and budgets. `output_sha256` points to an exact returned text or the parser-relevant fields of a tool call. The [exporter](../src/recordings.py) joins streamed function name and argument fragments. It leaves out transient call IDs, machine paths, server logs and extra prose around tool calls. Tool payloads are hashed as canonical JSON with sorted keys, ASCII escaping and compact separators.
- [manifest.json](manifest.json) pins the archived data, external checksums, launch sources and original test and prompt plans. Each `checks` array contains task count, stock passes, tuned passes, stock-only passes, tuned-only passes, stock seconds and tuned seconds. `intervals` gives paired limits in percentage points. These are cross-checks for this recording. A live run can produce different answers.

## Inspect a task

Use these commands from the repository root. Change the suite ID to inspect the same issue in another mode.

```sh
python3 evaluation/verify.py --case fix Fix/peak_bookings
python3 evaluation/verify.py --case toolfix Fix/peak_bookings
python3 evaluation/verify.py --case edits Edit/rankFor
python3 evaluation/verify.py --disagreements fix
python3 evaluation/verify.py --disagreements debug
```

The table lists every public first-attempt disagreement. The notes describe the failing answer. They leave the original test scores intact.

| Passed only on | Task | What changed the outcome |
|---|---|---|
| Stock | `HumanEval/93` | The vowel transformation skipped the case swap. |
| Stock | `HumanEval/101` | A trailing comma produced an extra empty word. |
| Stock | `HumanEval/115` | Pooling across wells undercounted bucket trips. |
| Stock | `Mbpp/71` | The sort ended when a large gap produced no swaps. |
| Stock | `Mbpp/769` | The example permits one-way difference. The checker expects symmetric difference. |
| Tuned | `HumanEval/113` | The returned string omitted a letter after substitution. |
| Tuned | `HumanEval/116` | The negative-number example and the hidden ordering rule disagree. |
| Tuned | `Mbpp/72` | Stock rejected Boolean values. The tests accept Python’s numeric behavior here. |
| Tuned | `Mbpp/237` | Stock normalized pairs, while the test also covers longer tuples. |
| Tuned | `Mbpp/583` | The formula omitted the final division by n + 1. |

## Which new Python fixes needed another try?

These are all eight tickets where either first response failed. The other 52 passed on both servers. Compare the five disagreements with `--disagreements fix`. To see the final scores including retries, use `--disagreements fix_after`. The public equivalent is `after`. Zero disagreements can still include shared failures.

| Ticket | Who failed first | First failing behavior |
|---|---|---|
| `Fix/checkpoint` | Tuned | An older arrival still required an output. Expected `[3, 3]`, got `[3]`. |
| `Fix/frame_lines` | Tuned | A final carriage return remained in the text. |
| `Fix/peak_bookings` | Tuned | Adjacent intervals `[1, 2)` and `[2, 3)` counted as overlapping. |
| `Fix/retry_schedule` | Tuned | Zero initial delay produced no retries. Seven were due at time 10. |
| `Fix/forward_fill` | Stock | Carrying a value forward also extended its expiry. |
| `Fix/cancel_pairs` | Both | Stock nested an index inside a list. Tuned reused indices. |
| `Fix/compact_log` | Both | The surviving records came back in the wrong order. |
| `Fix/next_slot` | Both | Both placed a six-unit booking into the one-unit window from 2 to 3. |

Only `Fix/next_slot` still failed after one retry. Both solved it in the separate tool run. Compare the answers using `--case fix Fix/next_slot`, `--case fixrepair Fix/next_slot` and `--case toolfix Fix/next_slot`.

The [run instructions](../README.md) show how to regenerate task statements, expected values and local first-failure records. For example, after the full regrade, look in `evaluation/runs/regrade-all/plan/fix.jsonl` for prompts and `evaluation/runs/regrade-all/grading/fix/bar/Fix-peak_bookings.json` for the failing case. Hashes check consistency. Timing and provenance still require trusting the recorded observations or running the two servers independently.
