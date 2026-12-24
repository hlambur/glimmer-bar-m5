[Benchmark excerpt from glimmer-bar 0.1](https://github.com/angeris/glimmer-bar/blob/a3a2deb25f20ee5fbee0c46a3b61dabf98f0e0dd/docs/notes.md). The client reads this section as its input.

Each target KV head serves 16 query heads. When an eight-row block needs a tree or sliding-window mask, the decoder groups those queries into one matrix per KV head. The drafter, ordinary causal attention and larger prompt batches still use MLX's built-in attention.

With synthetic inputs and all 52 layers' actual cache lengths, median attention time per branching round fell from 45.6 to 17.7 ms at 4,096 cached tokens and from 60.9 to 24.2 ms at 8,064. The 39 local layers keep 2,047 past tokens each. The other 13 use the entire history.

For the full-model comparison, each prompt started with a prefix from this project's README and source files. The Python binary search and sky explanation requests from `bench.py` added 51 and 43 tokens respectively. Both decoders shared weights and the precomputed prefix, then generated independently for up to 128 tokens. They alternated which ran first each round and reversed the order on a second pass.

Rates pool both passes. They exclude prompt processing and the first token, and include the first draft round. Compare within each cell because the prefix also affects the answer and how many drafts the model accepts.

| Prefix tokens | Python tok/s before → after | Prose tok/s before → after |
| ---: | ---: | ---: |
| 1,024 | 25.43 → 25.24 (−0.8%) | 10.84 → 11.25 (+3.8%) |
| 2,048 | 17.55 → 18.60 (+6.0%) | 8.08 → 8.62 (+6.7%) |
| 4,096 | 22.09 → 22.97 (+4.0%) | 9.02 → 9.81 (+8.7%) |
| 7,936 | 21.09 → 21.90 (+3.8%) | 8.36 → 9.21 (+10.1%) |

All 806 output tokens and 195 round boundaries matched in each pass. At prefixes of 2,048 tokens and up, the new decoder won 297 of 304 paired rounds. Python gained 4.7% and prose gained 8.6% overall at those lengths. Excluding the first draft round, when the drafter processes its initial history, the gains were 5.7% and 9.1%.

<details>
<summary>Earlier optimization benchmarks and methodology</summary>

### Decoder simplification

On this 24 GB M2 the simplified decoder averaged **28.06 tok/s on code** and **11.59 tok/s on prose**. The previous version averaged 27.93 and 11.58 tok/s in the same run. All 691 generated tokens and 184 verification rounds matched. These differences are within normal timing variation.

The two decoders shared weights and alternated which ran first each round. This measured warm decoding after the first token on two complete code answers, the full sky explanation, and 64 tokens each on five other prose prompts.

### Feed-forward and draft selection on this 24 GB M2

MLX compiles the feed-forward block. A single Metal dispatch computes each target token's scale, rounds its activations, and sums the rounded values in groups of 256. The drafter uses the original FP16 activations. To find its 16 best candidates, it ranks groups of 64 scores by their maximum. The best 16 groups contain all the candidates needed for the final selection. Sorting the retained groups by index preserves vocabulary order for ties.

In isolated tests, the time for 52 feed-forward calls fell from 145.6 to 136.0 ms. This estimate doubles the median time for 26 calls using four real layers and synthetic inputs. The optimized block won 30 of 31 pairs. Draft selection on seven rows of 202,048 scores fell from 3.33 to 0.43 ms, winning 40 of 41 pairs. Changes to the projection shader itself showed no consistent improvement in repeat runs.

For the full model I ran the old and new tree decoders with the same weights, alternating which went first on each round. Both ran the two code prompts and the sky prompt to completion, plus 64 tokens each on the other five prose prompts listed below. All 691 visible token IDs and all round boundaries matched. Timings exclude warm-up and the first token of each response. A cold start can include extra shader compilation.

| Workload | Before tok/s | After tok/s | Gain |
| --- | ---: | ---: | ---: |
| Python binary search | 25.96 | 27.40 | 5.5% |
| JavaScript LRU cache | 27.36 | 28.17 | 2.9% |
| Both code prompts | 26.63 | 27.77 | 4.3% |
| Six prose prompts | 11.15 | 11.62 | 4.3% |

The optimized decoder was faster in 172 of 184 paired rounds. Mean round time fell from 247.4 to 237.3 ms. Compare columns within each experiment, since sustained load and the prompts affect absolute rates.

### Earlier speculative decoding comparison
