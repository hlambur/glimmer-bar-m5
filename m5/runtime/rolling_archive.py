"""Rebuild the sliding context at an arbitrary edit using one copy of each KV row.

A 256 Ki-token history has 39 local layers. Their two FP16 key and value
heads occupy 39 KiB/token, or at most 9.75 GiB of payload. Keep the global
layers by reference. Re-reading the changed suffix also reproduces all the
assistant features when that suffix is at least one attention window long.
"""
from typing import NamedTuple


class Slice(NamedTuple):
    start: int
    end: int
    kv: dict


class Archive:
    def __init__(self, prompt, window, mx):
        self.prompt = prompt
        self.window = window
        self.mx = mx
        self.parts = []
        self.globals = {}

    def carry(self, old, end):
        """Keep whole shared pieces. Rebuild at most one partial piece."""
        for piece in old.parts:
            if piece.end <= end:
                self.parts.append(piece)
            else:
                if piece.start < end:
                    rows = end - piece.start
                    saved = {i: tuple(self.mx.contiguous(t[:, :, :rows]) for t in kv)
                             for i, kv in piece.kv.items()}
                    self.mx.eval(saved)
                    self.parts.append(Slice(piece.start, end, saved))
                break

    def capture(self, end, cache, force=False):
        # Called before trim. Append full-window fragments, or a short final
        # fragment. The archives have no mutable references to sliding arrays.
        start = self.parts[-1].end if self.parts else 0
        if end <= start or (not force and end - start < self.window):
            return
        # A previous long reply may have stepped over a gap. Preserve the
        # disjoint ranges and check coverage strictly during reconstruction.
        start = max(start, end-cache[0][0].shape[2])
        if start >= end:
            return
        if self.parts and self.parts[-1].end == start and end-self.parts[-1].start <= min(
                self.window, cache[0][0].shape[2]):
            # Coalesce small chat continuations to keep the index bounded.
            start = self.parts.pop().start
        rows = end-start
        kv = {i: tuple(self.mx.contiguous(t[:, :, -rows:]) for t in pair)
              for i, pair in cache.items() if i % 4 != 3}
        self.mx.eval(kv)
        self.parts.append(Slice(start, end, kv))

    def finish(self, cache):
        self.globals = {i: kv for i, kv in cache.items() if i % 4 == 3}

    def recover(self, end):
        """Return only a complete window of exact target rows or fail closed."""
        if end <= 0 or end > len(self.prompt):
            return None
        lo = max(0, end-(self.window-1))
        segments = []
        cursor = end
        for part in reversed(self.parts):
            if part.start >= cursor:
                continue
            if part.end < cursor:
                return None
            first = max(lo, part.start)
            segments.append((part.kv, first-part.start, cursor-part.start))
            cursor = first
            if cursor == lo:
                break
        if cursor != lo or not segments:
            return None
        cache = {i: pair.shorter(end) if hasattr(pair, "shorter")
                 else tuple(t[:, :, :end] for t in pair) for i, pair in self.globals.items()}
        segments.reverse()
        for i in segments[0][0]:
            pair = []
            for j in range(2):
                pieces = [kv[i][j][:, :, a:b] for kv, a, b in segments]
                pair.append(self.mx.concatenate(pieces, axis=2) if len(pieces)>1 else pieces[0])
            cache[i] = tuple(pair)
        return cache

    def resume(self, old, best, overlap):
        pos = best[0]
        if not old:
            return best
        shared = overlap(self.prompt, old.prompt, 0)
        # Keep a complete assistant window from the fresh work. Never borrow
        # draft KV or hidden states from a different prefix.
        point = min(shared, len(self.prompt) - (self.window-1))
        if point > pos and point >= 64:
            recovered = old.recover(point)
            if recovered is not None:
                best = (point, recovered, [], {})
                pos = point
        self.carry(old, min(pos, shared))
        if pos:
            self.capture(pos, best[1], force=True)
        return best
