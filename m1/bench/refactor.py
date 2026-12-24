"""Independent source edits, including changes in the middle of a file.

All responses are scored as plain text. Model output is never executed.
"""

from textwrap import dedent

from source_edits import exact
import workload as w


def edits():
    yield (
        "name",
        "Rename the local variable `batch` to `chunk` everywhere.",
        "batch",
        "chunk",
        """
        def pages(items, limit):
            if limit < 1:
                raise ValueError("positive limit required")
            batch = []
            for item in items:
                if item is None:
                    continue
                batch.append(item)
                if len(batch) == limit:
                    yield tuple(batch)
                    batch.clear()
            if batch:
                yield tuple(batch)


        def page_counts(items, limit=100):
            return [len(page) for page in pages(items, limit)]
    """,
    )
    yield (
        "guard",
        "Change the comparison with zero to reject negative values only. Replace `<=` with `<`.",
        "<=",
        "<",
        """
        from dataclasses import dataclass


        @dataclass(frozen=True)
        class RetryPolicy:
            delay: int
            limit: int = 3

            def delay_for(self, attempt: int) -> int:
                if attempt <= 0:
                    raise ValueError("invalid attempt")
                if attempt > self.limit:
                    raise TimeoutError("retry limit exceeded")
                return min(90, self.delay * 2 ** attempt)


        DEFAULT_POLICY = RetryPolicy(delay=5)
    """,
    )
    yield (
        "multi",
        "Rename `key` to `group_id` in both functions, including their parameters.",
        "key",
        "group_id",
        """
        def ensure(groups, key):
            if key not in groups:
                groups[key] = {"n": 0, "members": set()}
            return groups[key]


        def include(groups, key, member):
            data = ensure(groups, key)
            if member in data["members"]:
                return False
            data["members"].add(member)
            data["n"] += 1
            assert groups[key]["n"] == len(data["members"])
            return True
    """,
    )
    yield (
        "delete",
        "Delete just the line containing `logger.debug`.",
        '        logger.debug("queued %s", path)\n',
        "",
        """
        from pathlib import Path


        def collect(root, logger, extension=".txt"):
            pending = []
            seen = set()
            for path in sorted(Path(root).rglob("*")):
                if not path.is_file() or path.suffix != extension:
                    continue
                logger.debug("queued %s", path)
                resolved = path.resolve()
                if resolved not in seen:
                    pending.append(path)
                    seen.add(resolved)
            logger.info("collected %s entries", len(pending))
            return pending
    """,
    )
    yield (
        "insert",
        "Insert exactly `        total += amount` on the line before `        seen.add(code)`.",
        "        seen.add(code)",
        "        total += amount\n        seen.add(code)",
        """
        def invoice_total(lines, tax=0):
            total = 0
            seen = set()
            for line in lines:
                code = line["code"]
                amount = line["amount"]
                if code in seen:
                    raise ValueError("duplicate code")
                if amount < 0:
                    raise ValueError("negative amount")
                seen.add(code)
            return round(total * (1 + tax), 2)


        def summary(lines):
            return {"items": len(lines), "total": invoice_total(lines)}
    """,
    )
    yield (
        "return",
        "Change the missing item result from `return None` to `return (False, None)`.",
        "return None",
        "return (False, None)",
        """
        class Index:
            def __init__(self):
                self._rows = {}

            def put(self, name, value):
                self._rows[name.strip().lower()] = value

            def lookup(self, name):
                label = name.strip().lower()
                if label not in self._rows:
                    return None
                return (True, self._rows[label])

            def remove(self, name):
                return self._rows.pop(name.strip().lower(), None)

            def clear(self):
                self._rows.clear()
    """,
    )
    yield (
        "identifier",
        "Rename every reference to the variable `dest` to `target`.",
        "dest",
        "target",
        """
        from pathlib import Path


        def copy_text(source, folder):
            source = Path(source)
            dest = Path(folder) / source.name
            if dest.exists():
                raise FileExistsError(dest)
            text = source.read_text(encoding="utf-8")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            return dest


        def transfer(files, folder):
            return [copy_text(path, folder) for path in files]
    """,
    )
    yield (
        "literal",
        'Change the suffix string literal from ".data" to ".jsonl".',
        '".data"',
        '".jsonl"',
        """
        from pathlib import Path
        import json


        def records(path):
            path = Path(path)
            if path.suffix != ".data":
                raise ValueError("unexpected file extension")
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                yield json.loads(line)


        def by_id(path):
            records_by_id = {}
            for record in records(path):
                records_by_id[record["id"]] = record
            return records_by_id
    """,
    )


def cases():
    for name, instruction, old, new, code in edits():
        source = dedent(code).strip("\n")
        assert old in source
        expected = source.replace(old, new)
        prompt = (
            instruction + " Keep every other line, space and blank line unchanged. "
            "Return the complete Python file only, with no prose and no Markdown fences.\n\n"
            "~~~python\n" + source + "\n~~~"
        )
        yield "refactor_" + name, [w.user(prompt)], len(w.encode(expected)) + 64, expected


def run(port, engine, seed, emit):
    for name, history, limit, expected in cases():
        row = w.measure(port, engine, history, limit)
        row.update(
            case=name, seed=seed, token_budget=limit, expected=expected, correct=exact(row, expected)
        )
        emit(row)
