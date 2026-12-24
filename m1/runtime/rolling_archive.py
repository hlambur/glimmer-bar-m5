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
                    saved = {
                        i: tuple(self.mx.contiguous(t[:, :, :rows]) for t in kv)
                        for i, kv in piece.kv.items()
                    }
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
        start = max(start, end - cache[0][0].shape[2])
        if start >= end:
            return
        if (
            self.parts
            and self.parts[-1].end == start
            and end - self.parts[-1].start <= min(self.window, cache[0][0].shape[2])
        ):
            # Coalesce small chat continuations to keep the index bounded.
            start = self.parts.pop().start
        rows = end - start
        kv = {
            i: tuple(self.mx.contiguous(t[:, :, -rows:]) for t in pair)
            for i, pair in cache.items()
            if i % 4 != 3
        }
        self.mx.eval(kv)
        self.parts.append(Slice(start, end, kv))

    def finish(self, cache):
        self.globals = {i: kv for i, kv in cache.items() if i % 4 == 3}

    def append_verified(self, tokens, cache):
        """Index accepted code before the sliding layers discard older rows.

        During generation the decoder has already trimmed the local K/V.
        Flushing at half a window leaves room for a full speculative block.
        """
        if not self.parts:
            return
        self.prompt = tokens
        if len(tokens) - self.parts[-1].end >= self.window // 2:
            self.capture(len(tokens), cache, force=True)
            if self.parts:
                self.finish(cache)

    def recover(self, end):
        """Return only a complete window of exact target rows or fail closed."""
        if end <= 0 or end > len(self.prompt):
            return None
        lo = max(0, end - (self.window - 1))
        segments = []
        cursor = end
        for part in reversed(self.parts):
            if part.start >= cursor:
                continue
            if part.end < cursor:
                return None
            first = max(lo, part.start)
            segments.append((part.kv, first - part.start, cursor - part.start))
            cursor = first
            if cursor == lo:
                break
        if cursor != lo or not segments:
            return None
        cache = {
            i: pair.shorter(end) if hasattr(pair, "shorter") else tuple(t[:, :, :end] for t in pair)
            for i, pair in self.globals.items()
        }
        segments.reverse()
        for i in segments[0][0]:
            pair = []
            for j in range(2):
                pieces = [kv[i][j][:, :, a:b] for kv, a, b in segments]
                pair.append(self.mx.concatenate(pieces, axis=2) if len(pieces) > 1 else pieces[0])
            cache[i] = tuple(pair)
        return cache

    def resume(self, old, best, overlap):
        pos = best[0]
        if not old:
            return best
        shared = overlap(self.prompt, old.prompt, 0)
        # Keep a complete assistant window from the fresh work. Never borrow
        # draft KV or hidden states from a different prefix.
        point = min(shared, len(self.prompt) - (self.window - 1))
        if point > pos and point >= 64:
            recovered = old.recover(point)
            if recovered is not None:
                best = (point, recovered, [], {})
                pos = point
        self.carry(old, min(pos, shared))
        if pos:
            self.capture(pos, best[1], force=True)
        return best


class FileArchive(Archive):
    """Lossless, token-major sliding K/V backed by one unlinked scratch file.

    Global arrays and the editable tail stay in MLX. Reads use one contiguous
    interval, independent of the number of earlier requests. Each archive has
    one owner under the server lock. Moving the handle invalidates the old one.
    """

    def __init__(self, prompt, window, mx):
        super().__init__(prompt, window, mx)
        self.file = None
        self.layout = None
        self.failed = False

    def __del__(self):
        # A continuation transfers ownership in carry(). An unrelated new
        # document releases the prior storage as soon as its archive retires.
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass

    def _open(self):
        import fcntl
        import tempfile

        self.file = tempfile.TemporaryFile(mode="w+b", buffering=0)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(self.file, fcntl.F_NOCACHE, 1)

    def _disable(self, error):
        import logging

        logging.warning("Skipping temporary edit history (%s)", error)
        if self.file is not None:
            self.file.close()
        self.failed = True
        self.parts = []
        self.globals = {}

    def carry(self, old, end):
        if not end or not old.parts or old.failed:
            return
        self.file, old.file = old.file, None
        self.layout = old.layout
        self.parts = [
            Slice(part.start, min(part.end, end), {}) for part in old.parts if part.start < end
        ]
        old.parts.clear()
        old.globals.clear()
        try:
            self.file.truncate(end * self.layout[-1])
        except (OSError, ValueError) as error:
            self._disable(error)

    def capture(self, end, cache, force=False):
        if self.failed:
            return
        start = self.parts[-1].end if self.parts else 0
        if end <= start or (not force and end - start < self.window):
            return
        start = max(start, end - cache[0][0].shape[2])
        rows = end - start
        if rows <= 0:
            return
        import numpy as np
        import os

        layers = tuple(sorted(i for i in cache if i % 4 != 3))
        recent = [t[0, :, -rows:, :].swapaxes(0, 1) for i in layers for t in cache[i]]
        packed = np.ascontiguousarray(self.mx.stack(recent, axis=1))
        layout = (layers, packed.shape[1:], packed.dtype, packed.nbytes // rows)
        if self.layout and self.layout != layout:
            self._disable("K/V shape changed")
            return
        self.layout = layout
        try:
            if self.file is None:
                self._open()
            out = memoryview(packed).cast("B")
            offset = start * layout[-1]
            while out:
                size = os.pwrite(self.file.fileno(), out, offset)
                if not size:
                    raise OSError("incomplete history write")
                offset += size
                out = out[size:]
        except (OSError, ValueError) as error:
            self._disable(error)
            return
        if self.parts and self.parts[-1].end == start:
            start = self.parts.pop().start
        self.parts.append(Slice(start, end, {}))

    def recover(self, end):
        if self.failed or end <= 0 or end > len(self.prompt):
            return
        lo = max(0, end - self.window + 1)
        if not any(p.start <= lo and p.end >= end for p in self.parts):
            return
        import os
        import numpy as np

        layers, shape, dtype, stride = self.layout
        length = (end - lo) * stride
        try:
            data = os.pread(self.file.fileno(), length, lo * stride)
            if len(data) != length:
                raise OSError("incomplete history read")
        except (OSError, ValueError) as error:
            self._disable(error)
            return
        cache = {
            i: pair.shorter(end) if hasattr(pair, "shorter") else tuple(t[:, :, :end] for t in pair)
            for i, pair in self.globals.items()
        }
        raw = np.frombuffer(data, dtype=dtype).reshape((end - lo, *shape))
        for j, i in enumerate(layers):
            # MLX preserves NumPy strides when importing a view. Copy only
            # this head pair, otherwise each layer pins the full packed span.
            cache[i] = tuple(
                self.mx.array(np.ascontiguousarray(raw[:, 2 * j + k].swapaxes(0, 1)[None]))
                for k in range(2)
            )
        return cache
