"""Bounded, RAM-only checkpoints for editing an older part of one long prompt.

Each checkpoint stores the sliding layers and the matching assistant input.
All checkpoints share one set of global-attention arrays. A new branch starts
with a shorter read-only view, then the History writer detaches on first edit.
"""

from typing import NamedTuple


class Point(NamedTuple):
    end: int
    local: dict
    hidden: list
    draft: dict


class Book:
    def __init__(self, prompt, stride, slots, inherited=()):
        if not 512 <= stride <= 65536 or not 1 <= slots <= 32:
            raise ValueError("Invalid checkpoint spacing or capacity")
        self.prompt = prompt
        self.globals = {}
        # Space checkpoints across the actual input. For a growing chat,
        # thin densely spaced earlier points before discarding recent ones.
        self.step = stride * max(1, (len(prompt) + stride * (slots + 1) - 1) // (stride * (slots + 1)))
        self.slots = slots
        self.points = list(inherited)
        self.next = self.step

    def capture(self, end, cache, hidden, draft):
        if end < self.next or end >= len(self.prompt):
            return False
        self.next = (end // self.step + 1) * self.step
        local = {i: kv for i, kv in cache.items() if i % 4 != 3}
        self.points.append(Point(end, local, hidden, draft.copy()))
        if len(self.points) > self.slots:
            gaps = [0] + [p.end for p in self.points]
            drop = min(range(len(self.points) - 1), key=lambda i: gaps[i + 2] - gaps[i])
            self.points.pop(drop)
        return True

    def finish(self, cache):
        self.globals = {i: kv for i, kv in cache.items() if i % 4 == 3}

    def retained(self, prompt, best, overlap):
        # Continuations often have a better snapshot than our latest point.
        # Keep earlier checkpoints only for their exact matching prefix.
        if not self.points or best < self.points[0].end:
            return []
        shared = min(best, overlap(prompt, self.prompt, self.points[0].end))
        return [point for point in self.points if point.end <= shared]

    def candidate(self, prompt, best, overlap):
        if not self.points or self.points[-1].end <= best:
            return None
        end = overlap(prompt, self.prompt, self.points[0].end)
        for i in range(len(self.points) - 1, -1, -1):
            pt = self.points[i]
            if pt.end <= best:
                break
            if pt.end <= end:
                kv = pt.local.copy()
                for layer, pair in self.globals.items():
                    kv[layer] = (
                        pair.shorter(pt.end)
                        if hasattr(pair, "shorter")
                        else tuple(t[:, :, : pt.end] for t in pair)
                    )
                return (pt.end, kv, pt.hidden, pt.draft.copy()), self.points[: i + 1]
        return None
