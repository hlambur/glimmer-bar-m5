# Inside the M5 kernels

[Home](../README.md) · [Ranked experiments](optimizations.md) · [Cache design](cache.md) · [Accuracy](correctness.md)

The best use of the GPU changes twice during a conversation. First it reads hundreds of prompt rows at a time. Then it checks a handful of proposed tokens against an increasingly long history. Those two phases reward different matrix layouts. Later, the history can get expensive enough to change how many proposals are worth checking.

## 1. Pack once and dispatch by shape

Guille’s [v0.1 Metal code](https://github.com/angeris/glimmer-bar/blob/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd/metal.py) already works with four-bit weights and quantizes the target activations by row. We kept the files unchanged. The [M5 packer](../m5/runtime/metal.py) supports both native MLX multiplication and custom integer kernels. The native layout repeats affine metadata to fit MLX group sizes. The integer layout rearranges the original codes in memory when the model loads.

Let a decoded weight be `a × q + b`, where `q` is the four-bit code and `b` already includes any scaling of the offset. Represent the activation by an integer `x` with scale `s`. Within a group the dot product becomes

```text
s × (a × sum(x × q) + b × sum(x))
```

The GPU can accumulate the inner products as 32-bit integers, then apply scales and offsets in floating point. This saves expanding the entire matrix to half precision. Two dispatches do most of the work.

| Phase | Shape | Code |
|---|---|---|
| Prefill, reading new input | Up to 512 rows per batch, sharing weight tiles across many rows | [Large projections](../m5/runtime/projection_joint.py) |
| Verification, testing a speculative tree | Usually 8 or 16 rows, with less work available per weight load | [Short projections](../m5/runtime/projection_metal.py) |

The fast profile also compiles layer operations, skips unused vocabulary scores and uses integer arithmetic for selected assistant operations. [All settings](../m5/profiles.json) are explicit. The [reference-order profile](correctness.md) preserves the original assistant arithmetic and changes how the target sums the products.

### The separate GGUF version

The [llama.cpp patch](../llama/m5.patch) reads Q4_K’s 144-byte blocks directly. A block represents 256 weights. Eight subgroups can have distinct scale and minimum codes. In [the tested files](../benchmarks/data/experiments/components.json), all 108,802,304 target blocks and 9,984,000 assistant blocks repeated these codes within the block. The Metal backend checks eligibility and invalidates its decision if the buffer changes. Other layouts take the general path.

The GGUF path can assign a scale to each group of 256 activations. An outlier then affects only its group. It can also encode a second digit from the rounding residual, approximating the activation by `s × (x + r / 128)`. Both products can use the same weights in registers. This costs more arithmetic but can pay off in narrow verification, where loading weights is already expensive.

In an early eight-row comparison, the top token matched stock on 633/640 positions with [one digit](../benchmarks/data/experiments/t5-v3.json) and 639/640 with [two](../benchmarks/data/experiments/t5-v1.json). Mean KL divergence fell from 0.001926 to 0.0000335 nats. The final speed profile still makes a different trade-off for large prompt batches. [One consequence](correctness.md)

## 2. Optimize accepted tokens per second

A small assistant guesses future tokens. The target checks possible continuations together, accepts the matching path and supplies the next token. A 16-row tree might contain a five-token main guess and several alternatives. A 15-token chain also takes 16 rows including its starting token. The amount of useful work can differ sharply.

An early single-pass llama.cpp screen took 32.63 s with no drafting, 21.23 s with five guesses, 20.96 s with seven and 26.07 s with nine. Seven plus the starting token fits in eight rows. Crossing a GPU tile boundary can make the next row expensive. [Four stock pairs](optimizations.md) confirmed the benefit of seven over fifteen on this workload.

For MLX we recorded candidate tokens on 12 development replies, measured GPU cost by row count and replayed 4,560 policies over the recorded candidates. We repeated the search after changing the matrix kernels. These screens covered 1,728 and 1,920 positions per draft width respectively. Replaying fixed text is cheap, but a change in arithmetic can change the text itself. We retested the finalists on live server requests.

### Fewer accepted tokens can still be faster

On the [258K follow-up](256k.md) both GGUF builds received the same input IDs and produced exactly the same 522 characters.

| Observation | Meta recipe | M5 GGUF |
|---|---:|---:|
| Tokens proposed | 298 | 167 |
| Assistant tokens accepted | 107 | 103 |
| Acceptance rate | 35.9% | 61.7% |
| Mean accepted length including the starting token | 6.35 | 5.29 |
| Server generation time | 11.389 s | 2.647 s |
| Client generation rate after first output | 11.15 tok/s | 47.89 tok/s |

The tuned build needed more rounds and accepted fewer tokens per round. Each round became much cheaper. The server time and the client’s rate use different timing boundaries. This comparison includes changes to projections, attention and cache handling as well as draft policy.

### How branches share the prompt

In the GGUF server a small dynamic program uses the assistant's scores to allocate eight rows across at most four paths. Higher temperature flattens the proposal scores. The target still uses greedy sampling for the speed trials.

Tagging every cached position separately for each branch gets expensive as the conversation grows. The patch gives temporary sequences a read-only view of the committed prefix. A mask isolates new sibling rows. The view is released before committing a winner or retrying. The extra sequences are scratch space for one client.

An early comparison against physically copied tags produced identical text but different probability fingerprints in four of six requests. Duplicate prefix tags affected row-list padding. Disabling row lists removed the difference. Matching the padding while retaining row lists restored identical top-three probabilities at all 399 checked positions, including a 17K history, a changed file and an unrelated request. This development check isolated just the prefix handling.

## 3. Parallelize across the history

Most prompt rows can reuse a tile of keys and values. The GGUF prompt path uses tiled attention with running softmax statistics, dense rows for global history and shorter lists for local layers. For MLX, a custom large-batch experiment took 92.7 ms against MLX’s 86.1 ms at 512 queries and 258,048 total keys. We kept MLX’s built-in causal path there.

For a short verification batch there are too few queries to keep the GPU busy in the same way. Instead, divide the keys among workgroups. Each group retains a maximum score `m`, a denominator `d` and a vector numerator `v`, computed relative to its local maximum. Let `M` be the largest local maximum.

```text
output = sum(v × exp(m − M)) / sum(d × exp(m − M))
```

The exponential correction gives all groups the same normalization. Averaging their individual outputs would change the attention calculation. All visible keys still contribute, though rounding can differ.

The [MLX branch kernel](../m5/runtime/branch_metal.py) also uses the fact that each candidate sees the same committed global history. Only the proposed rows need an explicit visibility table. For 16 rows that takes just 256 entries regardless of history length. Local layers keep their sliding-window rule. The [archive](cache.md) addresses a separate issue, resuming inference inside a previously read prompt.

### Why the tree shrinks at 98,304 tokens

We grew one real MLX cache and tried seven policies in randomized order at four depths. Here are five of them. Each entry pools generation in tokens/s after first output over two 128-token coding replies. The first column of rates uses original attention inside the otherwise tuned decoder.

| Prior tokens | Original attention, 16 rows | New, 16 rows | New, 8 rows | Chain, 8 rows | New, 16 rows copying history |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 64.3 | **68.7** | 64.5 | 54.1 | 59.7 |
| 65,536 | 47.6 | **62.3** | 60.5 | 56.1 | 52.8 |
| 131,072 | 35.1 | 51.6 | **59.2** | 55.8 | 42.0 |
| 258,048 | 19.4 | 46.4 | **48.9** | 45.2 | 30.5 |

The crossover lay between 65,536 and 131,072. We chose the midpoint. Other Macs or prompts may favor another threshold. The [seven-policy results](../benchmarks/data/experiments/blab-summary.json) come from an in-process experiment, separate from the HTTP measurements.

## 4. Measure individual operations and the whole request

| Operation | Input | Earlier | Candidate | Ratio |
|---|---|---:|---:|---:|
| GGUF global attention, 128 partitions | 8 queries, 258,048 keys | 11.889 ms | 2.035 ms | 5.84× |
| GGUF global prompt attention | 512 queries, 258,048 keys | 205.743 ms | 96.132 ms | 2.14× |
| MLX branch attention | 16 queries, 258,049 prior keys | 13.101 ms | 3.276 ms | 4.00× |
| MLX feed-forward projections | 512 rows, gate/up plus down | 14.644 ms | 8.937 ms | 1.64× |

GGUF compares paths within the same test binary. The MLX baselines materialize the attention scores or use packed native multiplication respectively. A kernel that wins one shape can lose another. At 258K, 192 partitions beat 128 by 0.027 ms in the isolated GGUF test. At 32K, 128 took 0.679 ms against 0.878 ms. The GGUF profile uses 128 as a compromise. [Component measurements](../benchmarks/data/experiments/components.json)

For a patch that returns a whole file, [prompt lookup](../m5/runtime/reuse.py) can propose long unchanged spans. The target still verifies those guesses. Keep this distinct from the cache that avoids *reading* unchanged input. See [the separate copy experiment](optimizations.md) and [why numerical agreement needs its own checks](correctness.md).
