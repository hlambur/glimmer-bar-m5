"""Evaluate the three speculative cursor settings on verified Mac API jobs.

Keep the same tasks, client-side reasoning level and official reference. Real
request times include the client and server. Trace mode here counts proposed
and accepted tokens. The final M1 results run separately without tracing.
"""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import ROOT
import native_jobs
import verify_jobs as verify
from analyze import load


def trace(path):
    text = path.read_text()
    pairs = re.findall(r"round pos=(\d+) rows=(\d+) accepted=(\d+) tree=(\d+) copy=(\d+)", text)
    copies = [(int(n), int(k)) for pos, n, k, tree, copy in pairs if int(copy)]
    return dict(
        rounds_including_warmup=len(pairs),
        copy_rounds=len(copies),
        copied=sum(k for _, k in copies),
        proposed_copy_rows=sum(n for n, _ in copies),
    )


def trial(folder, pack, mode, root):
    reference = root / "muse" / pack
    left = verify.checked(reference, "muse", pack, native_jobs.SIZE)
    prompts = load(reference / "prompts.jsonl")
    options = {"BAR_COPY_REALIGN": mode, "BAR_TRACE": 1}
    native_jobs.run(str((folder / "m1").relative_to(ROOT / "results")), "m1", pack, options=options)
    right = verify.checked(folder, "m1", pack, native_jobs.SIZE, options=options)
    data = trace(folder / "m1.log")
    for name, obs in zip(left, prompts, strict=True):
        verify.match(left[name], right[name], obs, pack)
    for group in left, right:
        group.pop("warm")
    a, b = (verify.metrics(list(x.values())) for x in (left, right))
    assert a["scored"] == b["scored"] == 8
    data.update(
        muse=a,
        m1=b,
        elapsed_ratio=a["elapsed"] / b["elapsed"],
        pack=pack,
        realign=mode,
        equal_text=sum(left[k]["content"] == right[k]["content"] for k in left),
        source=right[next(iter(right))]["source"],
    )
    with (folder / "report.json").open("x") as f:
        print(json.dumps(data, indent=2), file=f)
    print(
        "Completed",
        pack,
        mode,
        "exact",
        a["passed"],
        b["passed"],
        "seconds",
        round(a["elapsed"], 3),
        round(b["elapsed"], 3),
        "ratio",
        round(data["elapsed_ratio"], 3),
        flush=True,
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--pack", choices=("default", "edits"), required=True)
    p.add_argument("--order", default="0,2,1")
    p.add_argument("--root", type=Path, default=ROOT / "results")
    args = p.parse_args()
    for mode in map(int, args.order.split(",")):
        assert mode in (0, 1, 2)
        trial(args.root / "trials" / args.name / f"{args.pack}-{mode}", args.pack, mode, args.root)
