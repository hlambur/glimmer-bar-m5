# Attempts to reproduce the stock GGUF run

The original [near-limit run](../vanilla-long.log) completed a 19-token warm-up and reached the end of almost the entire 258,049-token prompt before Metal returned an out-of-memory error. Each further attempt below used Meta’s unmodified FP16 GGUF command and automatic context selection. The device picked 270,336 tokens and four slots. None of these additional processes completed the warm-up, so the 64K prompts never reached them. Empty response files record zero completed calls.

| Log | Stock setup |
|---|---|
| [1](paired64-warm1.log) and [2](paired64-warm2.log) | Same upstream source and binary as the long run |
| [3](paired64-warm3.log) | Same binary, 12 seconds idle before the first call |
| [4](paired64-warm4.log) | Direct HTTP client |
| [5](paired64-warm5.log) | Same binary, 200 seconds idle before the first call |
| [Release](upstream-b13683.log) | [Upstream Apple Silicon build b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683) and direct HTTP client |

The downloaded upstream archive had SHA-256 `6883f442716abeedd0aedb4cf896a27d2ac20d01a5c0b2acd3bfa02104e240c7`. Each server log includes `kIOGPUCommandBufferCallbackErrorOutOfMemory`. The matching `-client.log` files record the failed requests. A [separate diagnostic](../fixed-short.log) added only `-c 262144` and completed the warm-up and short requests. That change disqualifies it as a default control.

For completed comparisons on this Mac, use [Meta’s native quickstart](../../muse/vanilla.jsonl) with the unchanged `muse-inference serve` command.
