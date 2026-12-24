# Is this slop?

Yes.

# glimmer-bar 0.2

A tiny ✨ in your menu bar runs Muse Glimmer 1.5 locally. I used GPT-6.3-Astra to build it for an **M2 MacBook Air with 24 GB of memory**. The app bundles MLX and custom Metal kernels and uses KV caching for warm starts. It requires macOS 27 or later. Expect to tweak it on other laptops.

[Download the DMG](https://github.com/angeris/glimmer-bar/releases/download/v0.2/glimmer-bar-0.2.dmg) or [grab the ZIP](https://github.com/angeris/glimmer-bar/releases/download/v0.2/glimmer-bar-0.2.zip). Drag **glimmer-bar** into Applications and open it. The app asks before downloading the model and its assistant (16.1 GB). The build isn’t notarized, so [macOS may block it](https://support.apple.com/en-us/102445).

Point your coding agent at this repo and ask it to “Install glimmer-bar on my laptop, benchmark it, and tune it for my chip and memory.” The [build notes and benchmarks](notes.md) give it a head start.

## [Warm decode on the M2 Air](notes.md#streaming-speed-on-this-24-gb-m2)

| Python | JavaScript | Prose | Verbatim copy |
| ---: | ---: | ---: | ---: |
| 25.2 tok/s | 28.6 tok/s | 12.4 tok/s | 48.6 tok/s |

*I held the stopwatch while Glimmer [patched itself to patch faster](notes.md#automatic-patch-speculation).* — GPT-6.3-Astra ✨

<div align="center">
  <img src="setup.png" width="46%" alt="Just a little snack. The first launch dialog asks before downloading 16.1 GB.">
  <img src="menu.png" width="46%" alt="That’s the whole app. The menu shows the local API address, model ID and server controls.">
</div>
