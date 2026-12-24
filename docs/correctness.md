# What changed in the answers?

[Home](../README.md) · [64K results](64k.md) · [256K results](256k.md) · [Reproduce the checks](../benchmarks/README.md)

**The model files are unchanged. The arithmetic and the answers can change.** Use `./run-m5 --reference-order` if you want behavior closer to glimmer-bar v0.1. Use the default profile to prioritize elapsed time. Neither setting guarantees equivalent output on a new task.

## Coding accuracy

In a separate [paired coding study](../evaluation/README.md), we executed generated code against tests. The default M5 profile and Meta’s stock llama.cpp recipe each passed 431 of 542 public Python problems on the first attempt. They disagreed on ten. The [methodology](../evaluation/METHODOLOGY.md) covers the new bug fixes, native tool calls, control cases and long-context trials.

## Original 31 checks

We checked visible text, structured results and tool arguments without executing generated code or proposed tools. The set includes 12 held-out questions. Some other tasks informed development.

| 256K server | Held out | All checks | Failures |
|---|---:|---:|---|
| Meta recipe | 11/12 | 29/31 | CI triage and JavaScript JSON |
| M5 GGUF | 11/12 | 29/31 | Same two |
| Original MLX + limit | 10/12 | 28/31 | CI triage, JavaScript defaults and Python nested lists |
| M5 MLX | 10/12 | 28/31 | Same three |

All four included a job that had passed on retry in the failure report. GGUF used single quotes for an empty string in a JSON answer. MLX replaced `false` and an empty string with defaults and returned strings instead of nested lists in a Python shallow-copy task.

In the separate 64K tests, the original, default and reference-order servers all passed the same 28/31 checks. Original and default agreed on 29/31 visible responses and function payloads. For the eight open-ended programming samples they matched on **0/8**. Those samples had a 192-token budget and were intended for speed measurement. A small task set cannot establish equal model quality. [Scoring rules](../benchmarks/coding_tasks.py) · [Held-out set](../benchmarks/holdout.py) · [64K data](../benchmarks/data/64k/additional.csv) · [256K data](../benchmarks/data/256k/requests.csv)

### An 8K failure worth keeping

A separate 8,192-token prompt listed three modules and asked for the manifest requested **last**. Stock llama.cpp answered `6EDDEF6B` correctly. Both MLX servers and M5 GGUF picked the **first** value, `1F2CEB2A`. When the follow-up named module `02609` explicitly, all four succeeded. This diagnostic is outside the 31 checks. [Observed answers](../benchmarks/data/experiments/retrieval.json)

We repeated the question on fresh llama.cpp processes with the same input IDs. Dropping the stock draft length to seven preserved its correct answer. The tuned server repeated its error. Either disabling the integer prompt path or computing a second residual digit during prefill recovered the correct value. First output took about 12.4 s on the failing profile, 20.2 s without that path and 26.0 s with the extra digit. These are individual observations. The test identifies a real trade-off without estimating how often it occurs.

## When matching the original matters

| 64K workload | Original | M5 default | M5 reference order |
|---|---:|---:|---:|
| Standard four requests | 11.945 s | 4.705 s | 6.55 s |
| Matches over eight runs | 32/32 | 24/32 | 32/32 |
| Mixed four requests | 27.16 s | 9.53 s | 11.04 s |
| Matches over eight runs | 32/32 | 8/32 | 32/32 |
| Eight programming samples | 51.7 tok/s | 81.8 tok/s | 56.4 tok/s |
| Matching samples | 8/8 | 0/8 | 8/8 |

The reference-order trials ran after the main pairs. **72/72** counts responses, including repeated prompts. At 256K the optional setting took 10.43 s on the short mix vs 24.13 s for the MLX control, matching 32/32 mixed replies and 8/8 programming samples. It also reproduced the original's 8K error. The 256K comparison covers short prompts only. [Later mixed trials](../benchmarks/data/experiments/confirm-order-unrolled.json)

### Why the order of additions matters

Integer products accumulate exactly within range. Multiplying the partial sums by scales and adding the results in floating point makes the order matter. A small difference can change the most likely token. After that, two decoders get different text on the next step.

To isolate this, we fed both targets the same predetermined text after each prediction. The table compares the top choice against the original at the **same width**, over 640 positions from five continuations. Each row repeats the same text. The ordered experiment changes just `BAR_I8_SHORT=r2` to `r1` so a single SIMD group sums each result in order.

| Rows per call | Fast kernel | Ordered kernel | Ordered full score arrays matching |
|---|---:|---:|---:|
| 8 | 606/640 | 640/640 | 5/5 |
| 16 | 614/640 | 636/640 | 4/5 |
| 128 | 640/640 | 640/640 | 5/5 |

At width eight the hashes covered 129,310,720 FP32 scores. The original alone agreed with itself on just 608/640 top choices when switching from eight to sixteen rows. A fixed batch can therefore miss differences encountered in normal generation. [Matched shapes and full profile](../benchmarks/data/experiments/batch-order.json)

Changing the reduction order and restoring eight rows still matched just 4/8 code samples [in a live trial](../benchmarks/data/experiments/ordered.json). The assistant can change which branches are proposed and how the winning text is grouped into rounds. We restored the original lookup rules, mask and assistant output calculation, then [varied the assistant projection](../benchmarks/data/experiments/draft-order.json).

| Target width 8, ordered | Generation | Matching code samples |
|---|---:|---:|
| Integer assistant | 64.80 tok/s | 5/8 |
| Native MLX assistant | 64.10 tok/s | 8/8 |
| Original assistant | 62.87 tok/s | 8/8 |
| Original assistant, unrolled target | 64.85 tok/s | 8/8 |

The last configuration became `--reference-order`. It keeps the target’s M5 matrix instructions, unrolls eight loads without changing addition order and keeps a separate layout for the assistant’s shared vocabulary projection. The full profile matched all five score-array hashes at each of 8, 16 and 128 rows. Those five histories extend to 3,072 input tokens. Long-history attention and cache recovery use additional code paths.

## Next-token agreement on longer histories

Each comparison below uses the corresponding original as the reference. KL measures the difference between probability distributions. A positive change in loss means less probability assigned to the fixed continuation on average. Rows reuse text and should be read separately.

| Fixed text experiment | Same top token | Mean KL, nats | Loss change, nats/token |
|---|---:|---:|---:|
| MLX, 128-token blocks | 640/640 | 0.000000 | 0.00000 |
| MLX, usual small blocks | 608/640 | 0.013254 | −0.00386 |
| MLX, 10K and 16K histories | 240/256 | 0.016934 | −0.01654 |
| GGUF, 128-token blocks | 633/640 | 0.001761 | +0.00243 |
| GGUF, eight-token blocks | 637/640 | 0.000932 | +0.00004 |
| GGUF, extra history on all five cases | 638/640 | 0.000138 | −0.00175 |
| GGUF, 10K and 16K histories | 256/256 | 0.000084 | −0.00093 |

[Full numerical measurements](../benchmarks/data/experiments/numerics.json)

## The original self-test failed on both servers

The [v0.1 self-test](https://github.com/angeris/glimmer-bar/blob/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd/check.py) remains unchanged. Its first failure differs between implementations.

- **Original** — A strict equality check against MLX found 11 mismatches among 32,768 FP16 attention values. The largest absolute difference was 0.0002441. With the same eight-row inputs the original and tuned attention helpers matched each other byte for byte at all six sizes.
- **M5 default** — The upstream test assumes FP16 inputs for the assistant projection. The default uses rounded INT8 inputs on these matrices. The diagnostic reproduced the first 115/128 discrepancies against the FP16 assumption.

The [independent diagnostic](../benchmarks/numerics.py) checks both projection assumptions and compares all 32 attention heads to float64 at six lengths through 65,536 positions. All eight target and eight assistant cases passed the projection tolerances for their configured arithmetic. Worst relative L2 errors per head were [0.527% original](../benchmarks/data/64k/precision-original.json), [0.256% default](../benchmarks/data/64k/precision-tuned.json) and [0.267% reference order](../benchmarks/data/64k/precision-ordered.json). All three are below the 1.2% diagnostic threshold. Passing this tolerance leaves the upstream strict-equality result unchanged.
