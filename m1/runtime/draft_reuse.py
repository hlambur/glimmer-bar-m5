"""Reuse projected assistant keys/values when questions branch from one prompt.

DFlash projects the target's 33,280-channel features into its five KV layers.
These rows depend on the committed text and their positions. The draft's
speculative input rows have already been trimmed before remember() is called.
"""


class DraftHistory:
    def __init__(self, window, minimum, overlap):
        self.span = window - 1
        self.minimum = minimum
        self.overlap = overlap
        self.entries = []

    def resume(self, prompt, features, cache):
        if len(features) <= self.minimum:
            return features, cache
        end = len(prompt)
        start = max(0, end - self.span)
        # Anything earlier than start is outside the first draft row's
        # window. The last prompt row is always recomputed.
        best = end - len(features) + self.minimum - 1
        source = None
        for tokens, kv in self.entries:
            if len(tokens) <= best:
                continue
            first = len(tokens) - kv[0][0].shape[2]
            if first > start:
                continue
            shared = self.overlap(prompt, tokens, 0)
            if shared > best:
                best = shared
                source = (kv, first)
        if source is None:
            return features, cache
        saved, first = source
        prefix = {
            i: tuple(t[:, :, start - first : best - first] for t in pair) for i, pair in saved.items()
        }
        return features[best - end :], prefix

    def remember(self, prompt, kv):
        if len(prompt) < self.minimum or not kv:
            return
        # A short original prompt is especially useful for forks of different
        # lengths. Keep that anchor plus the latest prompt. The small leading
        # comparison is just an eviction heuristic. resume checks all IDs.
        keep = [
            (tokens, layers)
            for tokens, layers in self.entries
            if len(prompt) - self.span < len(tokens) < len(prompt)
            and tokens[:64] == prompt[: min(64, len(tokens))]
        ]
        self.entries = [(prompt, kv.copy())]
        if keep:
            self.entries.append(min(keep, key=lambda entry: len(entry[0])))
