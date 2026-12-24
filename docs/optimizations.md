# What made it faster?

[Home](../README.md) · [Kernel notes](internals.md) · [Per-step results](../benchmarks/data/experiments/impact.csv) · [Settings](../benchmarks/data/experiments/settings.json) · [Raw timings](../benchmarks/data/experiments/trials.csv)

**Start with the matrix multiplication on MLX. Start with the draft length on stock llama.cpp.** Those were the largest repeatable gains on the M5 Pro. One required changing how the decoder presents weights to MLX. The other takes one command-line flag.

We rebuilt each configuration one change or group of changes at a time. Both ladders used the **short four-request workload with a 256K limit**. The 64K experiment measured the finished servers separately. We did not repeat every intermediate step at 64K.

Each row reports the median of four **paired** time savings against the previous step. The percentage uses that previous step as its denominator. The tables sort by seconds saved within each engine. Follow the step column to reconstruct the actual order. There were 80 trials including both starting configurations. Effects depend on the order, so avoid adding up percentages or seconds.

## glimmer-bar · Cut the cost of reading the prompt

| Rank | Change | Step | Time saved | Reduction | Faster trials |
|---:|---|---:|---:|---:|---:|
| 1 | Use MLX’s built-in packed matrix multiplication | 2 | 11.16 s | 46.4% | 4/4 |
| 2 | Use M5 integer matrix operations for prompts and verification | 4 | 3.06 s | 23.8% | 4/4 |
| 3 | Check 16 candidate positions instead of 8 at short context | 5 | 0.70 s | 7.1% | 4/4 |
| 4 | Enable the final prompt-copy and cache policies | 7 | 0.44 s | 5.0% | 4/4 |
| 5 | Compile layer operations, skip unused scores and accelerate the assistant | 6 | 0.25 s | 2.8% | 4/4 |
| 6 | Read 512 tokens per batch, enlarge scratch space and use windowed attention | 3 | 0.16 s | 1.3% | 3/4 |
| 7 | Switch to the local source with the original core settings | 1 | −0.01 s | −0.1% | 1/4 |

**Step 2 saved 9.52 s on the fresh lookup alone.** The original Metal path was tuned for Guille’s M2 Air. The intermediate [MLX path](../m5/runtime/metal.py) made two 128-weight groups from each 256-weight group with the same scale and offset. MLX could then dispatch an optimized multiplication over the same four-bit codes.

**Step 4 took over the most expensive shapes.** [Small batches](../m5/runtime/projection_metal.py) verify candidate tokens. [Large batches](../m5/runtime/projection_joint.py) read the prompt. Different GPU layouts suited these two jobs. Compared with the preceding step, reading speed rose 69% and pooled generation rose 18%. The packed MLX comparison measures an intermediate change. The final decoder selects a path according to the operation.

**Step 5 checks alternatives.** Increasing the short-context tree to 16 rows gave the target more chances to accept a useful path. With a long history, eight rows won. The [depth tests](internals.md) explain the switch at 98,304 tokens.

**The small wins need context.** Step 3 ranged from a 1.0% slowdown to a 4.0% improvement. Most of step 7's 0.44 s came from the repeated prose question. The wording diverged after 98 characters, which may have changed how easy the response was to predict. Guille’s decoder already proposed text from the prompt. On three whole-file edits, switching just the final lookup options saved a median **−0.02 s**. The dramatic benefit on [late edits to a long input](cache.md) comes from a different mechanism, restoring cached attention state.

## llama.cpp · Make each speculative round cheaper

| Rank | Change | Step | Time saved | Reduction | Faster trials |
|---:|---|---:|---:|---:|---:|
| 1 | Ask DFlash2 for 7 guesses instead of 15 | 2 | 4.84 s | 20.7% | 4/4 |
| 2 | Use integer matrix operations on long prompt batches | 6 | 2.09 s | 13.2% | 4/4 |
| 3 | Use a faster unpacker for a verified pattern in the GGUF | 4 | 1.85 s | 10.2% | 4/4 |
| 4 | Accelerate verification of small groups of guesses | 7 | 0.76 s | 5.6% | 4/4 |
| 5 | Try an alternative continuation within the same row budget | 5 | 0.62 s | 3.8% | 4/4 |
| 6 | Match matrix tile sizes to this GPU and model | 3 | 0.48 s | 2.6% | 4/4 |
| 7 | Extend integer math to output projections | 9 | 0.48 s | 3.8% | 4/4 |
| 8 | Accelerate short instructions and suffixes | 8 | 0.29 s | 2.2% | 4/4 |
| 9 | Use the M5 build, one slot and the tuned cache policy | 1 | 0.08 s | 0.3% | 3/4 |
| 10 | Expand the choice of speculative paths | 10 | 0.06 s | 0.5% | 4/4 |
| 11 | Propose matching spans from the prompt for edits | 11 | −0.13 s | −1.1% | 0/4 |

**A quick experiment for stock users.** On the unmodified binary, changing only `--spec-draft-n-max 15` to `--spec-draft-n-max 7` saved time on all four additional pairs. All 16 visible answers matched exactly. This separate [single-flag control](../benchmarks/data/experiments/flag-only.json) used seeds 91–94. [Commands](../llama/README.md)

| Maximum guesses | Median mixed time | Combined generation | Proposed | Accepted |
|---|---:|---:|---:|---:|
| 15 | 23.25 s | 23.3 tok/s | 5,434 | 1,128 |
| 7 | 18.53 s | 33.1 tok/s | 2,950 | 1,083 |

A wrong guess ends the useful part of a chain. Proposing 2,484 fewer tokens cost just 45 accepted guesses across the twelve fixed-length responses. The target checked much less work for almost the same progress.

**The hardware-specific gain.** All 118,786,304 Q4_K blocks examined across this target and assistant repeated the subgroup metadata within a block. The [patch](../llama/m5.patch) checks eligibility and unpacks the uniform case with less work. The same property need not hold for other weights.

**Why retain a step that lost four times?** Step 11 cost 0.13 s on the mixed test. On whole-file edits, enabling prompt copying in the tuned GGUF build cut median elapsed time from 11.06 to 3.34 s. All three pairs returned identical text and the median paired saving was 7.71 s. [Copy experiment](../benchmarks/data/experiments/copy-loop.json)

## What these rankings miss

A short test barely exercises long-history attention or rewind. At 258,048 keys the tuned GGUF attention operation for eight queries took 2.035 ms vs 11.889 ms in isolation. That 5.84× ratio applies only to that operation. The complete cached reply includes the assistant, all other model layers and streaming. [Component data](../benchmarks/data/experiments/components.json) · [Complete requests](256k.md) · [Accuracy trade-offs](correctness.md)

To explore ranges and answer agreement for each step, open [`explorer.html`](explorer.html) from a local clone.
