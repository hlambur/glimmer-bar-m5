"""Block-grown FP16 storage for global attention with shared prefix snapshots."""
from typing import NamedTuple
import mlx.core as mx

class History(NamedTuple):
    storage: dict
    end: int

    def view(self):
        return tuple(t[:, :, :self.end, :] for t in self.storage["arrays"])

    def shorter(self, end):
        if not 0 <= end <= self.end:
            raise ValueError("Bad prefix length")
        return History(self.storage, end)

def extend(prev, incoming, step):
    # A snapshot is a view of a committed prefix. Appending at the high-water
    # mark is safe for all existing snapshots. Earlier edits detach first.
    if isinstance(prev, History):
        start = prev.end
        store = prev.storage
    else:
        start = prev[0].shape[2] if prev else 0
        store = None
    end = start + incoming[0].shape[2]
    if store is None or store["high"] != start or store["arrays"][0].shape[2] < end:
        capacity = ((end + step-1)//step)*step
        arrays = []
        pair = prev.view() if store else prev
        for i, item in enumerate(incoming):
            full = mx.concatenate([pair[i], item], axis=2) if pair else item
            arrays.append(mx.pad(full, [(0,0), (0,0), (0,capacity-end), (0,0)]))
        store = dict(arrays=arrays, high=end)
    else:
        update(store, start, incoming)
    return History(store, end)

def update(store, start, new):
    index = mx.array([start])
    store["arrays"] = [mx.slice_update(t, v, index, axes=[2])
                       for t, v in zip(store["arrays"], new)]
    store["high"] = start + new[0].shape[2]

def commit(cache, rejected, rows, width):
    # Only called when accepting a speculative block. Never overwrite committed
    # rows in any previous snapshot. Reorder only the new, verified branch.
    gathered = []
    for i, cur in cache.items():
        if not isinstance(cur, History):
            continue
        if cur.storage["high"] != cur.end:
            raise ValueError("Cannot commit a read-only prefix")
        end = cur.end - rejected
        if rows is not None:
            selected = [t[:, :, cur.end + rows, :] for t in cur.storage["arrays"]]
            gathered.append((cur.storage, cur.end-width, selected))
        cur.storage["high"] = end
        cache[i] = cur.shorter(end)
    if gathered:
        mx.eval([values for _, _, values in gathered])
        for store, start, selected in gathered:
            update(store, start, selected)
