"""Fresh-process diagnostic. Never substitute a second answer for any first response."""

import json
import random

from grade import HERE, digest, identity, problems, read, records, sid


def main():
    chosen = []
    pool = records(HERE / "plan/primary.jsonl")
    raw = problems("primary")
    rng = random.Random(202612241)
    for label in ("HumanEval/", "Mbpp/"):
        agree = []
        changed = []
        for t in pool:
            if not t["task"].startswith(label):
                continue
            g = [
                read(HERE / "grading/primary" / e / (sid(t["task"]) + ".json"))
                for e in ("meta", "bar")
            ]
            assert all(
                x["version"] == identity() and x["outcome"] != "infrastructure"
                for x in g
            )
            if (g[0]["outcome"] == "pass") != (g[1]["outcome"] == "pass"):
                changed.append(dict(t, subset="disagree"))
            else:
                agree.append(dict(t, subset="control"))
        chosen += changed + rng.sample(agree, min(len(agree), max(10, len(changed))))
    rng.shuffle(chosen)
    for j, t in enumerate(chosen):
        t.update(index=j // 4, batch=j % 4)
    chosen.sort(key=lambda t: (t["batch"], t["index"]))
    hashes = []
    for folder, items in [("data", [raw[t["task"]] for t in chosen]), ("plan", chosen)]:
        file = HERE / folder / "replica.jsonl"
        blob = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items).encode()
        if file.exists():
            assert file.read_bytes() == blob
        else:
            file.write_bytes(blob)
        hashes.append(digest(blob) + "  " + str(file.relative_to(HERE)))
    (HERE / "plan/replica.sha256").write_text("\n".join(hashes) + "\n")
    print(
        len(chosen),
        "confirmatory pairs",
        sum(t["subset"] == "disagree" for t in chosen),
        "initial disagreements",
    )


if __name__ == "__main__":
    main()
