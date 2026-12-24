"""The schedule and the distinction between a new generation and a recorded response."""

import time
from paths import BASE, EVAL
import assets
import bugs
import edit_tasks
import fix_feedback
import grade
import history_tasks
import js_grade
import maintain
import native
import prepare
import repair
import replica
import root_audit
import validate_roots
from recordings import Replay, TOOL_SUITES, export, load, row_key, sha


def pin(folder, filename, digests):
    if sha((folder / filename).read_bytes()) != digests[filename]:
        raise ValueError(f"Checksum mismatch in {filename}")


def run(args):
    start = time.time()
    smoke = args.action == "smoke"
    public = args.suite in ("all", "primary", "debug") and not smoke
    fixes = smoke or args.suite in ("all", "python")
    edits = not smoke and args.suite in ("all", "javascript")
    context = not smoke and args.suite in ("all", "context")
    replay = args.action == "regrade"
    manifest = load(EVAL / "results/manifest.json")
    if args.action == "check":
        grade.selftest()
        js_grade.probe()
        return

    if public:
        assets.datasets(args.datasets)
    assets.tokenizer()
    if public:
        prepare.main()
    if fixes:
        maintain.assemble(smoke)
        native.plan("toolfix")
    if edits:
        edit_tasks.main()
        native.plan("agent")
    if context:
        history_tasks.assemble()

    # Only static prompts should match across independent generations. Feedback, replay
    # selection and the control-screened bug set may depend on the particular run.
    for suite in ("primary", "fix", "edits", "agent", "toolfix", "brief", "context"):
        for sub, field in (("plan", "plan_sha256"), ("data", "test_sha256")):
            file = BASE / sub / (suite + ".jsonl")
            if file.exists() and not smoke:
                pin(file.parent, file.name, manifest[field])
    if args.action == "prepare":
        print("Static plans verified. The remaining plans are derived during grading.")
        return

    grade.selftest()
    if edits:
        js_grade.probe()
    if replay:
        for name in manifest["results_sha256"]:
            pin(EVAL / "results", name, manifest["results_sha256"])
        archive = Replay(EVAL / "results")
    else:
        from paired import session

        live = session(args, start)
    phases = []

    def phase(name):
        print("\nScoring", name, flush=True)
        if replay:
            for sub, field in (("plan", "plan_sha256"), ("data", "test_sha256")):
                f = BASE / sub / (name + ".jsonl")
                if f.exists():
                    pin(f.parent, f.name, manifest[field])
            archive.materialize(BASE, name)
        else:
            live(name)
        if name in TOOL_SUITES:
            native.grade(name)
        elif name == "edits":
            js_grade.main("models")
        else:
            grade.grade(name)
        phases.append(name)

    def controls(suite):
        grade.grade(suite, "ref")
        grade.grade(suite, "broken")

    if public:
        grade.grade("primary", "ref")
        validate_roots.run()
        if args.suite != "debug":
            phase("primary")
            root_audit.run(("ref", "meta", "bar"))
    if fixes:
        controls("fix")
        phase("fix")
    if edits:
        js_grade.main("controls")
        phase("edits")
        phase("agent")
    if context:
        controls("context")
        phase("brief")
    if fixes:
        fix_feedback.prepare()
        grade.grade("fixrepair", "ref")
        fix_feedback.first()
        if not smoke:
            phase("fixrepair")
    if args.suite == "all" and not smoke:
        repair.prepare()
        phase("repair")
        replica.main()
        phase("replica")
    if fixes and not smoke:
        bugs.repeat()
        phase("repeatfix")
    if args.suite in ("all", "debug") and not smoke:
        bugs.prepare()
        controls("mutants")
        bugs.freeze()
        phase("debug")
    if context:
        phase("context")
    if fixes:
        phase("toolfix")
    measured = export(BASE, phases, BASE)
    if replay:
        original = {k: r for k, r in archive.rows.items() if k[0] in phases}
        observed = {row_key(r): {k: str(v) for k, v in r.items()} for r in measured}
        differences = [
            k
            for k in original.keys() | observed.keys()
            if original.get(k) != observed.get(k)
        ]
        if differences:
            grade.save(BASE / "changed.json", sorted(differences))
            raise SystemExit(
                f"{len(differences)} changed records. Inspect changed.json and the local grades."
            )
        print(f"Matched every recorded field for {len(observed)} requests.")
    from scores import summarize

    report = summarize(BASE, bootstrap=True, published=False)
    grade.save(BASE / "summary.json", report)
