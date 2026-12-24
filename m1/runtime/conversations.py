"""Keep a long coding thread through interruptions, under the server's GPU lock.

A short independent request gets a small separate cache. For larger switches,
park one working set in private scratch storage. The existing sliding-window
file moves with it. Only raw tensors go to disk. Shape, offsets, prompt IDs
and ownership all stay in process memory.
"""

from collections import deque
import fcntl
import logging
import os
import tempfile
from typing import NamedTuple


class Span(NamedTuple):
    offset: int
    size: int
    shape: tuple
    dtype: object


def _map_tensors(points, globals_, convert):
    """Preserve sharing, especially the same global history at different ends."""
    tensors, stores = {}, {}

    def tensor(t):
        key = id(t)
        if key not in tensors:
            tensors[key] = convert(t)
        return tensors[key]

    def layer(pair):
        if not hasattr(pair, "storage"):
            return tuple(tensor(t) for t in pair)
        key = id(pair.storage)
        if key not in stores:
            src = pair.storage
            stores[key] = dict(high=src["high"], arrays=[tensor(t) for t in src["arrays"]])
        return pair._replace(storage=stores[key])

    def layers(cache):
        return {i: layer(kv) for i, kv in cache.items()}

    def states(blocks):
        return [tensor(t) for t in blocks]

    def point(entry):
        if entry is None:
            return None
        ids, cache, hidden, draft = entry[:4]
        result = ids, layers(cache), states(hidden), layers(draft)
        if len(entry) == 5:
            start, local, old = entry[4]
            return *result, (start, layers(local), states(old))
        return result

    return [point(entry) for entry in points], layers(globals_)


def _reserved(archive):
    """A revision with a shorter prompt can still own a much longer allocation."""
    rows = len(archive.prompt)
    for pair in archive.globals.values():
        array = pair.storage["arrays"][0] if hasattr(pair, "storage") else pair[0]
        rows = max(rows, array.shape[2])
    return rows


class Resident:
    """Retain the work in place while the two documents fit comfortably."""

    def __init__(self, active):
        self.active = active.copy()
        self.archive = self.active["archive"]
        self.reserved = _reserved(self.archive)

    def restore(self, mx):
        return self.active

    def close(self):
        self.active.clear()


class Snapshot:
    """Move only the newest prompt, rewind point and continuation as a unit."""

    def __init__(self, active, *, max_bytes=5 << 30):
        import numpy as np

        self.file = tempfile.TemporaryFile(mode="w+b", buffering=0)
        self.size = 0
        self.archive = active["archive"]
        self.reserved = _reserved(self.archive)
        fd = self.file.fileno()

        def store(t):
            view = np.ascontiguousarray(t)
            if view.nbytes + self.size > max_bytes:
                raise OSError("secondary context exceeds the storage limit")
            rec = Span(self.size, view.nbytes, view.shape, view.dtype)
            data = memoryview(view).cast("B")
            while data:
                n = os.pwrite(fd, data, self.size)
                if not n:
                    raise OSError("incomplete context write")
                self.size += n
                data = data[n:]
            return rec

        try:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self.points, self.globals = _map_tensors(active["entries"][0], self.archive.globals, store)
        except BaseException:
            self.file.close()
            raise
        # Do this last. No mutable reference to the active GPU buffers may survive.
        self.archive.globals = {}

    def restore(self, mx):
        import numpy as np

        def read(rec):
            data = os.pread(self.file.fileno(), rec.size, rec.offset)
            if len(data) != rec.size:
                raise OSError("incomplete context read")
            return mx.array(np.frombuffer(data, dtype=rec.dtype).reshape(rec.shape))

        with self.file:
            points, globals_ = _map_tensors(self.points, self.globals, read)
        self.archive.globals = globals_
        return dict(archive=self.archive, entries=deque([points], maxlen=2))

    def close(self):
        self.file.close()


class ConversationCache:
    """Route by exact token overlap, never by a client-supplied conversation ID."""

    def __init__(self, threshold, mx, overlap, *, resident_tokens=0):
        self.threshold = threshold
        self.resident_tokens = resident_tokens
        self.minimum = min(8192, max(1, threshold // 4))
        self.mx = mx
        self.overlap = overlap
        self.side = None
        self.parked = None

    def close(self):
        self.side = None
        if self.parked is not None:
            self.parked.close()
            self.parked = None

    def _shared(self, archive, prompt):
        if not archive or len(prompt) <= self.minimum or len(archive.prompt) < self.minimum:
            return 0
        if archive.prompt[: self.minimum] != prompt[: self.minimum]:
            return 0
        return self.overlap(prompt, archive.prompt, self.minimum)

    def _related(self, archive, prompt, common):
        # A large tool specification or common library can itself exceed
        # the minimum prefix. Preserve both long documents when over two
        # thirds of even the smaller document has changed.
        if not common:
            return False
        shorter = min(len(archive.prompt), len(prompt))
        return shorter < self.threshold or 3 * common >= shorter

    def _fork(self, archive, common):
        """Transfer a common source prefix without sharing mutable storage."""
        if not common or not getattr(archive, "recover", None) or not archive.parts:
            return None
        end = min(common, archive.parts[-1].end)
        if end < self.minimum:
            return None
        try:
            cache = archive.recover(end)
            if not cache:
                return None
            for i, pair in cache.items():
                if i % 4 == 3:
                    # Return plain prefix arrays. extend() must allocate a
                    # new writable History at the destination on first use.
                    source = pair.view() if hasattr(pair, "view") else pair
                    cache[i] = tuple(self.mx.contiguous(t) for t in source)
            self.mx.eval(cache)
            return archive.prompt[:end], cache
        except (OSError, ValueError, MemoryError) as error:
            logging.warning("Unable to split the common document prefix (%s)", error)
            return None

    def _park(self, active, incoming):
        archive = active.get("archive")
        if (
            not archive
            or archive.failed
            or not archive.parts
            or not active.get("entries")
            or len(archive.prompt) < self.threshold
        ):
            return None
        if self.resident_tokens and _reserved(archive) + incoming <= self.resident_tokens:
            logging.info("Retained %d tokens in memory for another thread", len(archive.prompt))
            return Resident(active)
        try:
            snap = Snapshot(active)
            logging.info(
                "Set aside %d tokens (%.2f GiB temporary)", len(archive.prompt), snap.size / 2**30
            )
            return snap
        except (OSError, ValueError, MemoryError) as error:
            logging.warning("Unable to keep the previous document (%s)", error)
            return None

    def select(self, active, tokens, budget):
        if not self.threshold:
            return active
        archive = active.get("archive")
        large = archive is not None and len(archive.prompt) >= self.threshold
        if not large and self.parked is None:
            return active
        incoming = len(tokens) + budget
        current = self._shared(archive, tokens)
        other = self._shared(self.parked.archive, tokens) if self.parked else 0
        if other > current and self._related(self.parked.archive, tokens, other):
            old = self.parked
            self.parked = self._park(active, max(incoming, old.reserved))
            self.side = None
            # Release the previous array references before allocating the next set.
            active.clear()
            try:
                active.update(old.restore(self.mx))
                logging.info("Restored the previous document (%d tokens)", len(old.archive.prompt))
            except (OSError, ValueError, MemoryError) as error:
                logging.warning("Unable to restore document. Reading again (%s)", error)
            return active
        if not large or self._related(archive, tokens, current):
            self.side = None
            if (
                isinstance(self.parked, Resident)
                and self.parked.reserved + incoming > self.resident_tokens
            ):
                self.parked = self._park(self.parked.active, incoming)
            return active
        if len(tokens) + budget <= self.threshold:
            if self.side is None:
                self.side = {}
            return self.side
        if self.parked:
            self.parked.close()
        fork = self._fork(archive, current)
        self.parked = self._park(active, incoming)
        active.clear()
        if self.side:
            active.update(self.side)
            self.side = None
        if fork:
            active["fork"] = fork
        return active
