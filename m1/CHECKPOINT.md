# Restore either M1 Max build

The [`m1-max-256k` branch](https://github.com/hlambur/glimmer-bar-m5/tree/m1-max-256k/m1) contains two M1 snapshots. Both use a 262,144-token window, the same INT4 text model and assistant, and FP16 attention. All M1 code lives under `m1/`.

| Build | What it preserves |
|---|---|
| [First M1 checkpoint · `dcf0bc9c`](https://github.com/hlambur/glimmer-bar-m5/tree/dcf0bc9c5de68b208b233584423e55603e46f3b1/m1) | The working server before the round of comparisons with Meta, including its [original measurements](PREVIOUS-BENCHMARKS.md) against Glimmer Bar. |
| [Tuned M1 build](README.md) | The revised attention and speculative decoding paths, edit handling, project switching, [tests](tests/) and [results against Meta’s stock Mac server](BENCHMARKS.md). |

The default control is Meta’s unmodified `muse-inference serve`. At 256K that control refused the input. The [capacity tests](BENCHMARKS.md#what-happens-at-256k) report the M1 behavior separately.

## Get both versions

Use a fresh directory. The worktree puts the first checkpoint alongside the tuned checkout and leaves the active server alone.

```sh
git clone --branch m1-max-256k https://github.com/hlambur/glimmer-bar-m5.git
cd glimmer-bar-m5
git worktree add --detach ../glimmer-m1-first dcf0bc9c5de68b208b233584423e55603e46f3b1
git diff dcf0bc9c5de68b208b233584423e55603e46f3b1 HEAD -- m1/runtime m1/profiles.json m1/launch.py m1/glimmer
```

From the repository root, inspect the tuned build and the first checkpoint in turn.

```sh
(cd m1 && ./setup && ./run-m1 --show)
(cd ../glimmer-m1-first/m1 && ./setup && ./run-m1 --show)
```

With the model and dependencies already cached, use `./setup --offline`. Both versions share the same macOS service and port. Stop the current server with `./glimmer stop` before starting another copy with `./glimmer start`. Restarting clears the live conversation cache.

## Check the evidence

[Verify the recorded measurements](bench/README.md#verify-the-saved-measurements) without running inference. The [scorecard](results/final/scorecard.json) includes the serving source fingerprint. The [saved profile](checkpoints/profile.json) belongs to the first checkpoint.

These commits preserve the source, executable permissions, lockfile, tests and recorded experiments. The public logs replace local paths with `$HOME` and `$PROJECT`. Model weights, local environments, recovery bundles and live conversations stay outside Git.
