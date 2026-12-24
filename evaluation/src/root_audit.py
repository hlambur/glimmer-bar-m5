"""Strict EvalPlus remains primary. Check a scale-aware version of one residual."""

import sys

from grade import HERE, extract, identity, outcome, probe, problems, read, save, worker


def run(engines):
    probe()
    q = dict(problems("primary")["HumanEval/32"], stable_root=True)
    for e in engines:
        src = (
            q["prompt"] + q["canonical_solution"]
            if e == "ref"
            else extract(read(HERE / "results/primary" / e / "HumanEval-32.json"))[0]
        )
        result = worker(q, src)
        print(e, outcome(result), str(result)[:220])
        save(
            HERE / "grading/roundoff" / e / "HumanEval-32.json",
            dict(engine=e, version=identity(), results=result, outcome=outcome(result)),
        )
        if outcome(result) == "infrastructure":
            raise RuntimeError(f"Numerical check failed to run for {e}.")


if __name__ == "__main__":
    run(sys.argv[1:] or ("ref", "meta", "bar"))
