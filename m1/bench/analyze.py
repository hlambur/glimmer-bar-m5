"""Summarize measurements without running or displaying generated code."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def generation(rows):
    return sum(r["tokens"] - 1 for r in rows) / sum(r["elapsed"] - r["ttft"] for r in rows)


def policies(rows):
    for row in rows:
        if row["phase"] == "prefill":
            rate = (row["depth"] - row["cached"]) / row["seconds"]
            print(
                f"Read to {row['depth']:,} tokens · {rate:.2f} new tok/s · {row['peak'] / 2**30:.2f} GiB peak MLX"
            )
    bydepth = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["phase"] == "decode":
            bydepth[r["depth"]][r["policy"]].append(r)
    for depth, bypolicy in bydepth.items():
        print(f"\n{depth:,} history · pooled tok/s · mean accepted · complete requests")
        for name, rs in sorted(bypolicy.items(), key=lambda item: -generation(item[1])):
            mean = sum(sum(r["accepted"]) for r in rs) / sum(r["rounds"] for r in rs)
            print(f"{name:>14} {generation(rs):7.2f} {mean:6.2f} {len(rs):3d}")


def show(rows):
    for r in rows:
        result = ("pass" if r["correct"] else "FAIL") if "correct" in r else ""
        print(
            f"{r['case']:>25} {r['prompt']:7d} tokens, {r['cached']:7d} cached, "
            f"first {r['ttft']:8.3f}s, total {r['elapsed']:8.3f}s, {r['tps']:6.2f} tok/s {result}"
        )
    scored = [r["correct"] for r in rows if "correct" in r]
    if scored:
        print(f"{sum(scored)}/{len(scored)} checks passed")
    mix = [r["elapsed"] for r in rows if r["case"] in ("fresh2048", "follow2048", "code", "prose")]
    if len(mix) == 4:
        print(f"Mixed total {sum(mix):.3f}s")
    code = [r for r in rows if r["case"].startswith("write_")]
    if code:
        print(f"Writing {generation(code):.2f} tok/s over {len(code)} requests")


def host(rows):
    print(
        f"{len(rows)} observations · highest pressure level {max(x['pressure'] for x in rows)} · "
        f"additional swap writes {(rows[-1]['swap_out'] - rows[0]['swap_out']) / 2**20:.2f} MiB · "
        f"maximum wired {max(r['wired'] for r in rows) / 2**30:.2f} GiB · AC throughout {all(r['ac'] for r in rows)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    for path in parser.parse_args().paths:
        print(path)
        data = load(path)
        if not data:
            continue
        if "phase" in data[0]:
            policies(data)
        elif "pressure" in data[0]:
            host(data)
        else:
            show(data)
