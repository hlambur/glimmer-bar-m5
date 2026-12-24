"""Post-hoc repair diagnostic on the new Python tickets. Hold back fresh random cases."""

import json
import runpy
from collections import Counter

from grade import (
    HERE,
    SRC,
    digest,
    extract,
    identity,
    outcome,
    probe,
    problems,
    read,
    records,
    save,
    sid,
    worker,
)
from prepare import sha, w
from repair import feedback


def more():
    fixtures = problems("fix")
    seeds = [108345, 600804, 901285]
    for seed in seeds:
        added = runpy.run_path(
            str(SRC / "maintain.py"), init_globals={"CASE_SEED": seed}
        )["tickets"]
        for q in added:
            if q["task_id"] not in fixtures:
                continue  # the two-ticket smoke test
            old = fixtures[q["task_id"]]
            for key in (
                "canonical_solution",
                "entry_point",
                "issue",
                "broken",
                "signature",
                "base_input",
            ):
                assert old[key] == q[key], (key, q["task_id"])
            seen = {
                json.dumps(x, sort_keys=True)
                for x in old["plus_input"] + old["base_input"]
            }
            for case in q["plus_input"]:
                encoded = json.dumps(case, sort_keys=True)
                if encoded in seen:
                    continue
                seen.add(encoded)
                old["plus_input"].append(case)
    return list(fixtures.values())


def prepare():
    out = []
    for e in ("meta", "bar"):
        index = 0
        for t in records(HERE / "plan/fix.jsonl"):
            f = sid(t["task"]) + ".json"
            g = read(HERE / "grading/fix" / e / f)
            if g["outcome"] == "pass":
                continue
            v = list(g["results"].values())[-1]
            row = read(HERE / "results/fix" / e / f)
            msg = feedback(v).replace("an ordinary test", "a unit test")
            msgs = t["messages"] + [w.reply(row["content"]), w.user(msg)]
            ids = w.encode(w.render(msgs))
            out.append(
                dict(
                    task="patch-" + e + "-" + sid(t["task"]),
                    messages=msgs,
                    tokens=len(ids),
                    input_hash=sha(str(ids).encode()),
                    budget=2048,
                    index=index // 2,
                    batch=index % 2,
                    original=t["task"],
                    for_engine=e,
                )
            )
            index += 1
    tests = more()
    sums = []
    for folder, content in [("data", tests), ("plan", out)]:
        file = HERE / folder / "fixrepair.jsonl"
        blob = "".join(
            json.dumps(x, ensure_ascii=False) + "\n" for x in content
        ).encode()
        if file.exists():
            assert file.read_bytes() == blob
        else:
            file.write_bytes(blob)
        sums.append(digest(blob) + "  " + str(file.relative_to(HERE)))
    (HERE / "plan/fixrepair.sha256").write_text("\n".join(sums) + "\n")
    print(
        "Requests",
        len(out),
        "total test inputs",
        sum(len(q["base_input"] + q["plus_input"]) for q in tests),
    )


def first():
    probe()
    q = problems("fixrepair")
    count = Counter()
    for t in records(HERE / "plan/fix.jsonl"):
        f = sid(t["task"]) + ".json"
        data = q[t["task"]]
        for e in ("meta", "bar"):
            orig = read(HERE / "results/fix" / e / f)
            src, fmt = extract(orig)
            result = (
                worker(data, src)
                if src
                else dict(base=dict(ok=False, kind=fmt, stage="format"))
            )
            label = outcome(result)
            if label == "infrastructure":
                raise RuntimeError((e, t["task"], result))
            g = dict(
                task=t["task"],
                engine=e,
                version=identity(),
                output_hash=orig["output_hash"],
                format=fmt,
                results=result,
                outcome=label,
                question_hash=digest(json.dumps(data, sort_keys=True).encode()),
            )
            save(HERE / "grading/expandedfix" / e / f, g)
            count[e, label] += 1
    print("Expanded checks", dict(count))
