# Glimmer 1.5 on this M1 Max

**The baseline is [Meta’s standard Mac install](https://dev.meta.ai/docs/muse-glimmer/deploy).** I ran `muse-inference pull glimmer_1_5` followed by `muse-inference serve` without flags. The same stock installation supplies every primary comparison. The M1 build is a local, text-only server for one active coding session.

**On a 65,679-token coding project, the tuned server completed 43 requests in 11m 18s. Standard Meta took 20m 32s.** That is 1.82× faster with identical prompts and low reasoning on both. Each server passed all 34 scored checks. The [two-repository session](#working-in-the-two-repositories) was 2.08× faster at the servers’ respective defaults and 1.47× faster with both at Meta’s xhigh setting.

**At 256K the key difference is capacity.** The standard Mac server rejected the long prompt. The installed server began answering after 38m 24s on the first read and after 0.71 s on the next turn. It generated that follow-up at 30.18 tokens/s. The [capacity checks](#what-happens-at-256k) separate prompt reading, generation, cache reuse and answer quality.

For routine precise edits, use the M1 default. For tasks involving several conditions, try `"reasoning_effort":"low"` at the start of the chat. This was the fastest setting to pass all four [short coding checks](#complete-coding-tasks). Verify exact values in the source, especially when the project nearly fills the window.

[Connect to the server](README.md) · [Run a new comparison](bench/README.md) · [Recover either build](CHECKPOINT.md)

## Reading and revisiting long projects

For each synthetic project the first request asks for three values in source order. Both servers retrieved all three at each size. The next request adds a Python task to the same history. The client asked for low reasoning on both servers. The input token IDs matched at each step. The Mac service could reuse 149 template tokens from its warm-up on each initial read.

| Input tokens | Meta first answer | M1 first answer | Meta time ÷ M1 time | Follow-up, Meta / M1 | First visible follow-up, Meta / M1 |
|---:|---:|---:|---:|---:|---:|
| [32,911](results/muse/report.json) | 4m 39s | 3m 32s | 1.32× | 7.12 / 5.46 s | 4.60 / 3.26 s |
| [65,679](results/muse/project/report.json) | 9m 59s | 7m 25s | 1.35× | 7.95 / 5.59 s | 5.16 / 3.88 s |
| [127,119](results/muse/near-limit/report.json) | 22m 39s | 15m 46s | 1.44× | 9.78 / 5.79 s | 6.83 / 3.77 s |

Both servers reused the entire first prompt in every follow-up. The follow-ups each used their full allowance of 192 tokens including reasoning. They measure a fixed amount of generation. The complete edits below have separate correctness checks.

At 127,119 tokens the follow-up generated 23.09 tokens/s on Meta and 38.62 tokens/s on M1. Timing starts after the first streamed token. Hidden reasoning still counts. The full request times in the table include the wait for that first token.

### A full 43-request coding session

The [65,679-token project](results/muse/project/report.json) took **20m 32s on Meta and 11m 18s on M1**. This saved 9m 14s in total. After the first read, the other 42 requests took 632.72 seconds on Meta and 233.45 seconds on M1. Both used low reasoning and identical input token IDs. The M1 server finished each of the 43 requests sooner. On the 34 scored requests alone, the time ratio was 1.77× and every visible answer matched exactly.

| Task | Meta | M1 | Meta time ÷ M1 time | Correct, Meta / M1 |
|---|---:|---:|---:|---:|
| Read and initial lookup | 599.38 s | 444.50 s | 1.35× | 1/1 · 1/1 |
| First capped follow-up | 7.95 s | 5.59 s | 1.42× | Timing only |
| Eight capped coding prompts | 136.56 s | 56.31 s | 2.43× | Timing only |
| Four more lookups | 55.24 s | 15.64 s | 3.53× | 4/4 · 4/4 |
| Four coding checks | 78.86 s | 27.04 s | 2.92× | 4/4 · 4/4 |
| Twelve edits by path and function | 157.31 s | 70.53 s | 2.23× | 12/12 · 12/12 |
| Twelve edits with the current lines | 134.51 s | 40.81 s | 3.30× | 12/12 · 12/12 |
| One full-file edit | 62.30 s | 17.54 s | 3.55× | 1/1 · 1/1 |
| **All requests** | 1232.11 s | 677.95 s | 1.82× | 34/34 · 34/34 |

The 24 function edits took 291.82 seconds on Meta and 111.34 seconds on M1. To speed up a small change, include the exact lines you want to edit. For the same twelve functions, adding the excerpt to the question cut the total M1 time from 70.53 to 40.81 seconds. Both approaches gave twelve exact edits.

Of the eight additional writing prompts, Meta showed visible text on seven and M1 on six. Reasoning consumed the whole budget on the remaining calls. Meta took 36.87 seconds for the first four and 99.69 for the last four. M1 took 27.89 and 28.42 seconds respectively.

**Memory matters on this Mac.** During this session macOS recorded 40.35 GiB in cumulative swap-outs with [Meta](results/muse/project/vanilla-host.jsonl) and none with [M1](results/muse/project/m1-host.jsonl). The highest sampled amount of swap in use was 5.25 GiB and 1.60 GiB respectively. These are system-wide readings. Memory pressure may account for part of the difference in this session.

### Switching between two projects

The [switching test](results/muse/switch/report.json) uses two 44K-token branches sharing 160 library files. The branches have conflicting values. After three small interruptions the client returns to the first branch, opens the second and alternates between them. Both use low reasoning.

| Task | Meta | M1 | Meta time ÷ M1 time | Correct, Meta / M1 |
|---|---:|---:|---:|---:|
| Open A | 381.89 s | 287.45 s | 1.33× | 1/1 · 1/1 |
| Three interruptions | 9.94 s | 5.97 s | 1.66× | Timing only |
| Return to A | 3.88 s | 2.30 s | 1.69× | 1/1 · 1/1 |
| Open B | 384.06 s | 225.68 s | 1.70× | 1/1 · 1/1 |
| Four later switches | 13.33 s | 10.52 s | 1.27× | 4/4 · 4/4 |
| **All requests** | 793.11 s | 531.91 s | 1.49× | 7/7 · 7/7 |

Opening B reused 149 tokens on Meta and 10,367 on M1. The later switches test whether each branch stays available and keeps its own values.

## Working in the two repositories

The [four questions](bench/repo_session.py) cover ten files from [angeris/glimmer-bar](https://github.com/angeris/glimmer-bar/tree/45b75d239e551c645f639f79b659990fb94f9df9) and [hlambur/glimmer-bar-m5](https://github.com/hlambur/glimmer-bar-m5/tree/e7f2dd2524da8061405a91adb356b5468fc345ec). They ask for three configuration values, a branch calculation and two precise function edits. All configurations returned the same four correct answers. The client used the servers’ default generation settings in the first two rows. The last row adds only `"reasoning_effort":"xhigh"` to M1.

| Server | First read and answer | Three follow-ups | All four | Meta time ÷ server time |
|---|---:|---:|---:|---:|
| [Meta default, xhigh](results/muse/repos/vanilla.jsonl) | 152.72 s | 79.37 s | 232.09 s | 1.00× |
| [M1 default, off](results/muse/repos/report.json) | 106.42 s | 4.98 s | 111.40 s | 2.08× |
| [M1 matched, xhigh](results/muse/repos-xhigh/report.json) | 118.63 s | 39.45 s | 158.08 s | 1.47× |

The first question took 17,345 input tokens with xhigh and 17,203 with reasoning off. In the matched runs, the servers reused exactly 17,345, 17,363 and 17,364 tokens on the following questions. M1 finished the three follow-ups in about half the time. With reasoning off, those follow-ups were faster still. All three branches include a fixed, reviewed answer to the first question.

### Complete coding tasks

For each default run, the client sent only the model, messages, streaming and usage options. The tasks were a three-part file change, reasoning about the resulting program, filtering CI failures and writing pytest tests. After the first run I tried each reasoning setting on M1 using the same four Meta responses as the control. Each task is counted once per setting.

| Server and reasoning | Total time | Median first visible text | Generated tokens | Correct | Meta time ÷ M1 time |
|---|---:|---:|---:|---:|---:|
| [Meta default, xhigh](results/muse/plain/vanilla.jsonl) | 85.86 s | 19.35 s | 3,506 | 4 of 4 | 1.00× |
| [M1 default, off](results/muse/plain/report.json) | 11.95 s | 1.16 s | 569 | 3 of 4 | 7.18× |
| [M1 low](results/muse/plain-low/report.json) | 25.56 s | 4.87 s | 1,358 | 4 of 4 | 3.36× |
| [M1 medium](results/muse/plain-medium/report.json) | 40.13 s | 8.73 s | 2,417 | 4 of 4 | 2.14× |
| [M1 high](results/muse/plain-high/report.json) | 54.49 s | 10.61 s | 3,297 | 4 of 4 | 1.58× |
| [M1 xhigh](results/muse/plain-xhigh/report.json) | 62.61 s | 14.06 s | 3,677 | 4 of 4 | 1.37× |

The M1 default included passing jobs in the failure list. Its 11.95 s total includes that mistake. The xhigh replay used identical input token IDs and returned the same four visible answers as Meta. Low reasoning gave the fastest four correct answers on M1. This is a small sample. For similar multi-step coding tasks, start the chat with a client request of `"reasoning_effort":"low"`.

### Exact edits

For eight independent Python edits, the servers had to reproduce the complete file or function with only the requested change. The client set temperature to zero and allowed 1,536 tokens. All answers ended naturally. Both servers produced identical visible text on every pair. The first two rows use the same eight Meta responses.

| Reasoning on Meta / M1 | Meta total | M1 total | Meta time ÷ M1 time | First visible text, median, Meta / M1 | M1 finished sooner |
|---|---:|---:|---:|---:|---:|
| [Defaults, xhigh / off](results/muse/default/report.json) | 129.21 s | 14.40 s | 8.97× | 14.50 / 1.00 s | 8 of 8 |
| [xhigh / xhigh](results/muse/xhigh/report.json) | 129.21 s | 77.72 s | 1.66× | 14.50 / 9.11 s | 8 of 8 |
| [low / low](results/muse/edits/report.json) | 47.83 s | 38.19 s | 1.25× | 4.47 / 4.33 s | 7 of 8 |

The default comparison includes a large difference in hidden reasoning. Meta generated 5,438 tokens and the M1 default generated 806. Matching xhigh brought the M1 count to 4,871. At low reasoning the M1 build actually generated more tokens, 2,062 versus 1,824. These timings measure how long the edits took. The answer lengths vary even when the visible text is identical.

### Repeatability

I repeated the short comparisons with fresh processes, a new stock Meta run for each suite and the unchanged M1 profile. I kept all outcomes, including the CI filtering failure with reasoning off. The two runs used the same input token IDs within each setting. The results here stay separate from the main tables.

| Task and M1 reasoning | Repeat Meta / M1 | Correct on repeat, Meta / M1 | Original time ratio | Repeat time ratio |
|---|---:|---:|---:|---:|
| [Coding, off](results/repeats/confirm-efforts/plain/report.json) | 85.58 / 11.96 s | 4/4 · 3/4 | 7.18× | 7.16× |
| [Coding, low](results/repeats/confirm-efforts/plain-low/report.json) | 85.58 / 25.81 s | 4/4 · 4/4 | 3.36× | 3.32× |
| [Coding, medium](results/repeats/confirm-efforts/plain-medium/report.json) | 85.58 / 40.56 s | 4/4 · 4/4 | 2.14× | 2.11× |
| [Coding, high](results/repeats/confirm-efforts/plain-high/report.json) | 85.58 / 54.29 s | 4/4 · 4/4 | 1.58× | 1.58× |
| [Coding, xhigh](results/repeats/confirm-efforts/plain-xhigh/report.json) | 85.58 / 62.52 s | 4/4 · 4/4 | 1.37× | 1.37× |
| [Exact edits, off](results/repeats/confirm-default/default/report.json) | 129.38 / 14.42 s | 8/8 · 8/8 | 8.97× | 8.97× |
| [Exact edits, xhigh](results/repeats/confirm-default/xhigh/report.json) | 129.38 / 77.26 s | 8/8 · 8/8 | 1.66× | 1.67× |
| [Exact edits, low](results/repeats/confirm-edits/edits/report.json) | 47.88 / 38.23 s | 8/8 · 8/8 | 1.25× | 1.25× |

## What happens at 256K

[Meta’s Mac server](results/muse/vanilla-limit.json) returned HTTP 400. Its default limit is 131,072 total tokens. Its own template counted 258,191 tokens for this source. The M1 server uses a 262,144-token window and counted 258,049 tokens with reasoning off. **There is no end-to-end 256K speed ratio against Meta.**

I also tried [Meta’s separate GGUF instructions](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md). The official files and unmodified [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/4ad6576f7e67ee72ca812e6619a0333302aafc8f) used automatic context selection, which set a 270,336-token limit per slot with four slots sharing a cache. The client supplied the same 258,049 input token IDs as the M1 run. [The last GGUF progress record](results/meta/vanilla-long-failure.json) reached 258,045 tokens in 3,519.07 seconds. Metal ran out of memory and the request failed before an answer. [The additional stock attempts](results/meta/attempts/README.md) failed during warm-up. The separate manual context diagnostic is excluded.

### What the installed server delivered

At the last [shared progress marker](results/final/trajectory.csv) of 256,000 tokens the GGUF server had spent 57m 59s reading the prompt. The earlier M1 checkpoint had spent 40m 07s and the tuned server 37m 59s. These are internal prompt-reading times. GGUF generated no answer.

**The standard Mac baseline exceeded its input limit for every row below.** These [installed service](results/final/m1-256k.jsonl) and [checkpoint](results/m1-256k.jsonl) results show how the M1 build changed. Input IDs matched for the first lookup, its immediate follow-up, the eight fixed-budget coding prompts, the whole-file change and the 24 targeted edits. Times exclude model loading. Each version ran once.

| Request | Saved M1 checkpoint | Tuned M1 |
|---|---:|---:|
| First visible answer at 258,049 tokens | 40m 33s | 38m 24s |
| First visible text on the cached follow-up | 1.07 s | 0.71 s |
| 128-token follow-up, total | 5.63 s | 4.92 s |
| Follow-up generation | 27.82 tokens/s | 30.18 tokens/s |
| Eight 192-token coding replies, pooled | 26.60 tokens/s | 28.63 tokens/s |
| Median time per capped coding reply | 8.00 s | 7.49 s |
| Entire file returned after one edit | 28.09 s | 25.38 s |
| File matched exactly | yes | yes |
| Median time for a targeted function edit | 3.06 s | 2.48 s |
| Function edits matched exactly | 24 of 24 | 24 of 24 |
| Values found, including the first question | 14 of 15 | 13 of 15 |

The follow-up reused 258,064 tokens. Across [all consecutive inputs](results/final/prefix-reuse.jsonl) with a shared beginning, 74 of 74 reused at least that entire shared prefix. Changing the source near the end left 256,869 tokens reusable. An edit earlier in the file left 231,877 tokens reusable. Both revised values were correct.

The full window passed twice. Before and after edits, a 262,016-token prompt produced all 128 requested tokens. This is a capacity check on the generated length. Requesting 129 returned HTTP 400. After opening another 33K project, the server [identified the active project](results/final/restore.json) correctly on all five questions across three restores. The main request sequence reached 20.79 GiB of peak MLX allocation, with no new system swap-outs during that interval.

### Quality and recovery checks

- All [24 source edits](results/final/source-edits.jsonl) matched exactly. Twelve requests named the file and function, and twelve also included the current lines.
- The twelve independent lookup questions found 31 of 36 values by module number and 31 of 36 by full identifier. Exact three-value answers were 9/12 and 8/12 respectively.
- The server passed three of four long-context coding checks and 30 of 31 separate [functional checks](results/final/m1-qa.jsonl). CI filtering was the only failure in both groups.
- A [deliberately disconnected request](results/final/m1-retry.jsonl) reused 3,072 of 8,705 input tokens after retry and answered correctly. The [service checks](results/final/installed-smoke.log) covered streaming, JSON schema, tool selection and rejection of oversized requests.

With reasoning off, the M1 server omitted the failed search job in the full-context CI task. It made the same mistake in the saved checkpoint. The [separate correction](results/final/installed-correction.jsonl) replayed a fixed earlier answer and passed. It is excluded from the four-question score. For exact lookups, the original checkpoint recovered 32 of 36 by module number and 33 by full symbol, versus 31 and 31 in the tuned run. A full cache hit means the server reused the correct input. It cannot guarantee factual recall.

The full project and a second 33K project used about 14.7 GiB of temporary space at one point. These [samples](results/final/m1-256k-scratch.jsonl) cover unlinked files held open by this server. They are selected observations and can miss the peak. The [restoration run](results/final/restore-host.jsonl) stayed at normal memory pressure and recorded no new swap-outs.

### A more reliable way to ask for exact values

I used [84 additional questions](results/final/recall.jsonl) after restoring the edited project. Each question used the same initial conversation. I verified that the original 36 values were unchanged in the edited source, excluded each answer from its question and shuffled the question order. None of the previous attempts or their corrections appeared in later requests.

| Question style | Values correct in order | Fully correct answers |
|---|---:|---:|
| Three symbols together | 31/36 | 8/12 |
| One symbol at a time | 32/36 | 32/36 |
| One symbol with the file path and preceding function | 36/36 | 36/36 |

For a lookup on similar source, paste the lines just before the assignment and name the symbol. See [one exact example](README.md#looking-up-an-exact-value-in-a-large-project) and [the scored results](results/final/recall.json). This is an exploratory check on the same values after one source change. It does not establish perfect recall for other files.

## What the comparison measures

I ran both servers locally on [this M1 Max](results/machine.json) on December 24, 2026. It has a 32-core GPU and 32 GiB of unified memory. The client sent one request at a time, on AC power, with each server warmed once. Times cover the HTTP request through the end of the stream, excluding server startup, model loading, warm-up and client-side fixture construction. The Mac comparisons use separate processes on loopback. The tuned process runs the same server and profile as the installed service on a free port. The final 256K run uses the actual macOS service on port 8000. These are observations on one Mac. The main tables use one recorded session per configuration, with Meta measured first. The repeatability section keeps its fresh measurements separate. Individual prompts can vary with numerical rounding, generated text and sustained load.

| Configuration | Standard Meta for Mac | Tuned for this Mac |
|---|---|---|
| User command | `muse-inference serve` | `./glimmer start` |
| Runtime | Muse Inference 0.1.0rc7 with its native Metal worker | MLX 0.33.0 with local Metal kernels |
| Model | Official [ExecuTorch INT4 text](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text) | Official [INT4 text weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) |
| Default combined window | 131,072 tokens | 262,144 tokens |
| Default reasoning | xhigh | off |
| Concurrent requests | Four slots in the default worker | One active request |
| Verification | Seven draft tokens configured | Up to seven draft tokens, plus verified copy spans |

The baseline follows [Meta’s Mac quickstart](https://dev.meta.ai/docs/muse-glimmer/deploy) and [Muse Inference instructions](https://dev.meta.ai/docs/muse-glimmer/muse-inference). I installed the unmodified package in a separate environment, pulled `glimmer_1_5` and kept the selected text model and all server settings at their defaults. The worker configuration is in the [startup log](results/muse/vanilla.log). The comparison measures the complete serving choices. The underlying model exports differ. The package’s tokenizer and template files have the same digests as the M1 copies.

The main analysis contains 129 comparisons from 101 measured Meta requests and 129 tuned requests, excluding warm-ups and the context rejection. Several reasoning settings reuse a single set of Meta responses. For 93 comparisons the rendered input tokens matched exactly. In the other 36 comparisons the client messages matched and the reasoning instructions differed.

**How to read the tables.** The elapsed ratio is total Meta time divided by total M1 time. A value above 1 means the M1 build finished sooner. A value below 1 favors Meta. Tables include unsuccessful answers. The detailed reports separately count cases both answered correctly. First visible text excludes hidden reasoning. Generated tokens per second include reasoning and use all tokens after the first divided by total time after the first streamed token. Capped answers are useful for measuring throughput alone. The scripts check exact source, parsed JSON or syntax trees for the scored tasks. They never execute model output.

The fully default requests specify the model, messages, streaming and usage reporting. Server defaults determine all generation settings. Matched xhigh tests reuse the same stock responses and request xhigh on the M1 server. The long-context controlled tests use low reasoning, temperature zero and identical reply caps on both. Independent renderers check token counts against each server’s usage and compare input token IDs. For the separate GGUF experiment the raw completions endpoint receives the tuned chat template’s exact token IDs. No success or generation ratio is imputed for a failed request.

[Run or verify the tests](bench/README.md) · [Implementation and numerical checks](bench/IMPLEMENTATION.md) · [Before this round](CHECKPOINT.md) · [Per-request CSV](results/muse/comparisons.csv) · [Audited results](results/final/scorecard.json)
