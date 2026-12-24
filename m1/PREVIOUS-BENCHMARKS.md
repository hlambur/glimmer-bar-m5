# Historical Glimmer Bar comparison

> Archived with the [original M1 checkpoint](https://github.com/hlambur/glimmer-bar-m5/tree/dcf0bc9c5de68b208b233584423e55603e46f3b1/m1). These figures use Glimmer Bar as the comparison engine. See [the current benchmark](BENCHMARKS.md) for Meta’s vanilla implementation. Reproduction commands in this file refer to the tagged checkout.

**The largest gain was on coding follow-ups.** With a 258K source snapshot already in context, the tuned server generated 26.60 tokens/s across eight coding prompts, 1.91× the upstream rate. Reading the snapshot for the first time still took about 41 minutes. Keeping the same instructions, files and message order at the start of each turn matters more than any of the smaller tuning changes.

Measured on this Mac on December 24, 2026 UTC. It has an Apple M1 Max, 10 CPU cores, 32 GPU cores and 32 GiB of unified memory. Both servers used the same local Meta 30B INT4 text model, DFlash-2 assistant, Python 3.13.12 and MLX 0.33.0. The [upstream control](https://github.com/angeris/glimmer-bar/tree/45b75d239e551c645f639f79b659990fb94f9df9) had only its 65,536-token ceiling raised. The [M5 fork](https://github.com/hlambur/glimmer-bar-m5/tree/e7f2dd2524da8061405a91adb356b5468fc345ec) supplied the starting point for the cache, speculative decoder and benchmarks. All numbers below were measured on the M1 Max.

## HTTP results near capacity

| Workload | Upstream v0.2 with raised limit | Tuned M1 Max |
|---|---:|---:|
| Uncached 258,049-token read to first visible text | 43m 45s | **40m 33s** |
| Cached Python follow-up to first visible text | 1.07 s | 1.07 s |
| Total time for that 128-token reply | 9.57 s | **5.63 s** |
| Python generation after first token | 14.95 tokens/s | **27.82 tokens/s** |
| Pooled generation on eight 192-token coding prompts | 13.90 tokens/s | **26.60 tokens/s** |
| Median time for those eight replies | 13.95 s | **8.00 s** |
| Whole-file edit, 869 tokens | 28.56 s | 28.09 s |
| Original values found, in order | 3/3 | 3/3 |
| Additional values found | 11/12 | 11/12 |

Each server got one full read after a short weight warm-up. The tuned run used the installed macOS background service. The client received 140 keepalive comments, with a longest gap of 19.93 seconds before generation. The Python follow-up reused 258,064 tokens and added 47. The two servers received identical token IDs on all 15 shared long requests. They produced identical text on eight of those, including all retrieval replies and the edited file. The file edit was within half a second on the two servers. The measurements establish speed on these tasks. The generated programs were capped for timing and were never executed.

[Upstream HTTP data](results/upstream-256k.jsonl) · [M1 HTTP data](results/m1-256k.jsonl) · [M1 server log](results/m1-256k.log)

### Coding rates by prompt

Each server generated 192 tokens per row. The rate excludes the first token. The tuned server was faster on every one of these eight prompts, including the two for which both responses matched byte for byte.

| Task | Upstream tokens/s | Tuned tokens/s | Same response |
|---|---:|---:|---|
| TypeScript retry helper | 11.45 | 24.05 | No |
| SQL migration | 18.32 | 31.90 | Yes |
| Go worker pool | 12.96 | 21.72 | No |
| Python pagination tests | 9.95 | 27.80 | No |
| Rust queue | 25.61 | 38.58 | No |
| Swift actor | 17.44 | 30.01 | Yes |
| Shell report | 9.51 | 20.12 | No |
| Python API client | 18.34 | 27.17 | No |

### Edits, context limit and recovery

| Test on the tuned server | Tokens reused | New prompt tokens | Total time | Result |
|---|---:|---:|---:|---|
| Change near the end of the source | 256,869 | 1,160 | 15.87 s | Exact new value |
| Change around 90% of the way through | 231,877 | 26,174 | 5m 30s | Exact three values |
| Fill 262,016 input tokens and generate 128 | 258,067 | 3,949 | 58.50 s | 262,144 total |

Both edits reused the full unchanged prefix. An [independent replay](results/prefix-reuse.jsonl) reconstructed all 74 long prompts and checked them against the recorded token IDs. For every one of the 73 follow-ups, the reported cache hit equaled the full prefix shared with the preceding input and its visible reply. Replacing the final 128-token budget with 129 returned HTTP 400. A separate [connection test](results/m1-retry.log) disconnected during an 8,705-token read. The next attempt resumed with 3,072 cached tokens and gave the exact answer.

The highest logged MLX allocation in the tuned HTTP run was **20.51 GiB**. macOS reported normal memory pressure throughout all 157 tuned and 142 upstream samples, with no additional swap writes in either run. Maximum sampled system-wide wired memory was 22.65 GiB tuned and 24.39 GiB upstream. The file-backed history is additional temporary disk space. The [file checks](results/m1-256k-scratch.jsonl) found an unlinked file with exactly 39,936 bytes per archived token. [Tuned host data](results/m1-256k-host.jsonl) · [Upstream host data](results/upstream-256k-host.jsonl)

## Accuracy and usage

Both servers passed **30 of 31** independent checks covering chat, code edits, structured responses, tools and cache reuse. The tuned model included passing jobs in a CI failures report. Upstream used single quotes for an empty string in an answer requiring valid JSON. The tuned model passed that JSON check. On a separate retry with the same CI task, low reasoning fixed the filter in 7.63 s and medium reasoning did so in 10.11 s. The direct reply took 3.31 s and repeated the error. I left reasoning off by default for speed.

[Tuned checks](results/m1-qa.jsonl) · [Upstream checks](results/upstream-qa.jsonl) · [Reasoning diagnostic](results/m1-effort.jsonl)

Both servers returned the value belonging to module `15878` when the long-context question asked for `13978`. There was no difference in their answers on any of the five initial retrieval questions. A full context window does not guarantee exact recall.

I then asked the installed server for 36 new values in groups of three. Each question used the same source and started from the same first answer. With numeric module IDs the server found 32 of 36 values, with nine of 12 complete replies in the requested order. With full variable names it found 33 of 36 values, with ten of 12 complete replies. The two formats missed different values. For exact work I recommend checking the source directly.

With the 258K snapshot still in context, the revised server also passed three of four coding checks. The failure was again the CI reporting task. This time it omitted the failed search job, so the report was incomplete. The model can produce different answers as a consequence of changing which token blocks are recomputed.

## How the cache issue surfaced

Before the last cache revision I repeated the 258,049-token read from scratch through the background service on port 8000. It returned the same three correct values. First text arrived after **40m 42s**. The streaming client received 142 keepalive comments, with a longest gap of 19.78 seconds before generation. The Python follow-up reused 258,064 tokens, reached first text in 1.06 seconds and finished its 128 tokens in 5.62 seconds.

I repeated the missed three-module question with the same input tokens and got the same wrong middle value. Naming the full symbols, including `MANIFEST_13978`, produced all three correct values. Asking for `MANIFEST_13978` alone gave the wrong value again. These repeats were kept separate from the additional sample.

For 36 new values, I asked the same 12 three-part questions two ways. Numeric module IDs and full variable names both found **33 of 36** values, with 10 of 12 answers exactly right and in order. Both missed the same three values. In this sample, changing the question alone was an unreliable way to verify a constant.

The service passed three of four additional coding checks with the large snapshot in context. It edited the retry policy, computed the expected values for that policy, and generated tests with the expected Python syntax tree. It repeated the CI filtering mistake, leaving three passing jobs in the result.

All 129 memory samples in this repeat had normal pressure and the system swap-write counter stayed flat. Maximum sampled wired memory was 23.05 GiB. One power sample was off AC.

Next, I asked for one-line changes to 12 functions spread across the source. For each function I compared naming just the path and symbol with adding the original three lines. The two versions of each question were separated by 11 other requests. The model correctly edited 11 of 12 from the name and 12 of 12 with the excerpt. When it missed `route_15583`, it made the requested change but also replaced three unrelated numbers in the routing formula. Median times were 3.24 and 3.26 seconds.

After these 24 requests I returned to the earlier CI report and asked the model to remove every row marked PASS. Glimmer returned the correct array, but the request failed a cache check. Only 400 input tokens had changed. The server read 2,047. The total response time was 30.78 seconds.

Each similar question had narrowed the editable portion of the previous turn. I changed the server to retain the earlier checkpoint when the conversation branches. It keeps at most two previous rewind points in the shared buffer. If a question grows, the checkpoint advances only as far as necessary. When the server reuses a shorter prefix, it checks that the assistant still has complete context for its sliding window.

[Earlier responses](results/before-cache/installed-256k.jsonl) · [Memory readings](results/before-cache/installed-256k-host.jsonl) · [Paired edits](results/before-cache/source-edits.jsonl) · [Earlier correction](results/before-cache/installed-correction.jsonl) · [Cache revision](bench/experiments/cache-change.patch)

### Retest on the installed revision

All 24 edits were exact on the revised server. The 12 requests using just the file and function names took a median of 3.05 seconds. The same 12 edits with the original lines included took 3.07 seconds. Adding the excerpt raised the median time to first text from 1.16 to 2.02 seconds. It also gave the decoder more text it could copy and verify.

The revised CI report had a different error, so I replayed the **original** report and request for correction to compare the same work. Both runs made the request after the same 24 function edits. Their input tokens and generated 98-token replies matched. The original and revised reports each count as a failure in their respective accuracy checks.

| Return to the earlier question | Before the cache change | Installed revision |
|---|---:|---:|
| Input tokens | 258,468 | 258,468 |
| Reused tokens | 256,421 | 258,068 |
| Tokens read again or added | 2,047 | 400 |
| First visible text | 27.40 s | 5.95 s |
| Complete reply | 30.78 s | **9.19 s** |

[Revised edit results](results/source-edits.jsonl) · [Replayed correction](results/installed-correction.jsonl)

## Shorter coding tasks

I alternated server order across eight paired runs, with a fresh process per run. Each mix had a 2K retrieval prompt, cached Python follow-up, separate coding request and prose response. The tuned server was faster in all eight pairs. All 32 paired prompt token sequences matched. Eight of 32 answers matched byte for byte. Changing the arithmetic order or proposal shape can change the generated text. macOS reported normal memory pressure at all 34 observations with no increase in swap writes.

| Measure | Upstream | Tuned |
|---|---:|---:|
| Median mixed workload | 25.43 s | 23.80 s |
| Eight writing prompts, pooled | 41.74 tokens/s | 44.56 tokens/s |
| Median whole-file edit, three runs | 12.23 s | 12.45 s |
| Exact whole-file edits | 3/3 | 3/3 |
| Short source retrieval | 8/8 | 8/8 |

[Paired trial log](results/paired.log) · [Paired memory readings](results/paired-host.jsonl)

I also rotated three maximum copy lengths across the same three file edits. All nine were exact. The 128-token cap took 37.14 seconds in total, versus 37.44 for 256 and 38.87 for 512. Their median edit times were within 0.05 seconds, so I kept the existing 128-token limit. [Copy trials](results/experiments/copy.log)

## How the settings were chosen

The [depth study](results/depth.jsonl) used one growing, real attention history, three coding prompts per depth and eleven settings in shuffled order. It produced 132 capped answers. These are in-process generation rates after the first token, in tokens/s. The first column uses a full-width attention mask. The second changes only the attention calculation. The third also varies the number of proposals checked.

| Prior tokens | Full mask, 8 guesses | M1 attention, 8 guesses | M1 attention, adaptive |
|---:|---:|---:|---:|
| 16,384 | 35.80 | 37.70 | 36.92 |
| 65,024 | 29.02 | 32.88 | 33.47 |
| 130,560 | 18.98 | 26.38 | 27.32 |
| 258,048 | 12.69 | 21.51 | 22.41 |

At 258K the two leading adaptive settings were close at 22.43 and 22.41 tokens/s. I chose the one that also led at 130K. Below 65,536 tokens the server keeps eight rows. At longer histories it estimates how many tokens will be accepted for four, six or eight rows and divides that by the estimated cost per round. The cost model uses a 100 ms fixed term plus 39 ns per previous token per row. The assistant proposes guesses. The target checks them, including speculative copies of earlier code.

The four reading stages together took 2,511 seconds. They reused each previous stage and excluded the time spent generating answers. The peak across the study was 22.20 GiB in MLX. All 156 host samples had normal memory pressure, with no increase in the system swap-write counter. One power sample during the read was off AC. This study predates the last Metal scheduling adjustment. Use the HTTP results above to judge the installed version.

For long attention I adapted the MLX Steel kernel to this GPU. It shares past keys and values across grouped query heads, applies the branch mask only to new tokens and combines partial results in FP32. The final layout loads keys and values together and skips redundant rescaling. At 258,049 keys and eight rows, the isolated [confirmation run](results/experiments/attention-shortlist.jsonl) went from 5.775 to 5.564 ms per layer. The Mac uses the upstream packed INT4 layout. Eight-row target projections process more output channels together and split large input dimensions across GPU workgroups. Different reduction orders can change generated text.

### Prompt batches

I used [36 timing measurements](results/prefill-batch.jsonl) to choose how many tokens to read per step. This experiment used repeated key and value tensors to simulate previous context, then measured 1,024 additional tokens with the real model. The table gives median input tokens/s over three runs. The separate HTTP test read the entire source snapshot.

| Simulated prior tokens | 128 | 256 | 512 | 1,024 |
|---:|---:|---:|---:|---:|
| 16,384 | 147.65 | 153.47 | 155.83 | 156.31 |
| 130,560 | 97.83 | 103.81 | 105.02 | 104.44 |
| 258,048 | 71.11 | 76.18 | 77.08 | 76.15 |

I kept 512 tokens per step. It led at both longer depths and gave the server frequent opportunities to handle a disconnect.

### Edit history and memory

The 13 global layers require 3.25 GiB of FP16 attention history at 262,144 tokens. Keeping every earlier row for the other 39 layers in memory would cost another 9.75 GiB. The server keeps their live sliding windows on the GPU and places the older rows in a temporary unlinked file. On a changed message it checks the exact token prefix and restores one complete window when available. Missing or incomplete history causes a reread.

An early development build converted each restored strided array separately. That briefly duplicated the backing allocation, and macOS wrote to swap during development. The fix copies only the needed head data before converting it. The [allocation check](results/experiments/archive-memory.txt) shows 78 MiB for 2,048 restored rows across the 39 layers. The comparison uses changes in the system's cumulative swap-write counter. Existing occupied swap space may remain after a test.

[Benchmark commands and definitions](bench/README.md) · [Audited results](results/summary.json) · [Hardware and pinned versions](results/machine.json) · [Unit tests](results/unit-tests.log) · [Model file verification](results/weights-verified.log)
