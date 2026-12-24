"""Precommitted one-step feedback. Only the first ordinary failure is exposed."""

import json

from grade import identity, read, records, sid
from prepare import BASE, sha, w


def feedback(first):
    pieces = [
        "Your solution failed an ordinary test. Fix the implementation so it meets the original specification for all inputs."
    ]
    if first["stage"] == "format":
        pieces.append(
            "The response was cut off, empty or could not be read as a single Python code block. Keep the replacement concise."
        )
    else:
        pieces.append("Failure type " + first["kind"] + ".")
        for key, label in [
            ("input", "Positional arguments"),
            ("expected", "Expected result"),
            ("actual", "Returned value"),
            ("detail", "Error"),
        ]:
            if key in first:
                pieces.append(
                    label + " (possibly abbreviated) = " + str(first[key])[:270]
                )
    pieces.append(
        "Return the complete corrected Python solution in one Python code block. Include necessary imports. Use the same function name and argument order. No tests or explanation."
    )
    return "\n".join(pieces)


def prepare():
    out = []
    v = identity()
    for e in ("meta", "bar"):
        cases = []
        for t in records(BASE / "plan/primary.jsonl"):
            orig = t["task"]
            fn = sid(orig) + ".json"
            r = read(BASE / "grading/primary" / e / fn)
            assert r["outcome"] != "infrastructure" and r["version"] == v
            b = r["results"]["base"]
            if b["ok"]:
                continue
            row = read(BASE / "results/primary" / e / fn)
            assert (
                r["output_hash"] == row["output_hash"] == sha(row["content"].encode())
            )
            msgs = t["messages"] + [w.reply(row["content"]), w.user(feedback(b))]
            ids = w.encode(w.render(msgs))
            cases.append(
                dict(
                    task=f"repair-{e}-{sid(orig)}",
                    original=orig,
                    messages=msgs,
                    tokens=len(ids),
                    input_hash=sha(str(ids).encode()),
                    budget=2048,
                    for_engine=e,
                )
            )
        for i, t in enumerate(cases):
            t.update(batch=i % 6, index=i // 6)
        print(e, len(cases))
        out.extend(cases)
    out.sort(key=lambda r: (r["batch"], r["index"], r["for_engine"]))
    f = BASE / "plan/repair.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    if f.exists():
        assert f.read_text() == body
    else:
        f.write_text(body)
    print("repair", sha(f.read_bytes()))


if __name__ == "__main__":
    prepare()
