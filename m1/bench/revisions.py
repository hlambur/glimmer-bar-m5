"""Late edits shared by both HTTP test runners."""

import re
from workload import encode, render, user, key, fixture


def revisions(seed, n=258048):
    """Two revisions and client inactivity limits in seconds."""
    content, answers = fixture(n, seed)
    original = encode(render([user(content)]))
    candidates = list(re.finditer(r"MANIFEST_(\d{5}) = '([A-F0-9]{8})'", content))
    if len(candidates) < 16:
        raise ValueError("Need at least 16 complete source records")
    chosen = candidates[-12]
    name, old = chosen.groups()
    value = key(600001 + seed)
    late = content.replace(old, value).split("End of snapshot.")[0] + (
        f"End of snapshot. Give only the manifest value for module {name}. No quotes or labels."
    )
    earlier = key(600002 + seed)
    cases = [
        ("tail", late, [value]),
        ("earlier", content.replace(answers[2], earlier), answers[:2] + [earlier]),
    ]
    for which, text, expected in cases:
        ids = encode(render([user(text)]))
        common = next(
            (i for i, (x, y) in enumerate(zip(original, ids)) if x != y),
            min(len(original), len(ids)),
        )
        yield which, [user(text)], expected, common, (150 if which == "tail" else 650)
