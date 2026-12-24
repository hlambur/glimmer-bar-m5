"""Find exact token subsequences for speculative copies. Nothing is emitted here."""

from array import array


class CopySource:
    def __init__(self, prompt, minimum, local_min=0):
        if not 2 <= minimum <= 32 or (local_min and not 2 <= local_min <= 32):
            raise ValueError("Copy matches must be 2 to 32 tokens")
        self.source = prompt
        self.packed = array("I", prompt).tobytes()
        self.minimum = minimum
        self.local_min = local_min
        self.output = []

    def accept(self, block):
        self.output.extend(block)

    @staticmethod
    def _match(source, packed, query, n, end, cap):
        if len(query) < n or end < n + 1:
            return 0, []
        # Search full token IDs in native byte order. A byte-level hit inside
        # an integer is not a token match. Compare aligned candidates only.
        needle = array("I", query[-n:]).tobytes()
        stop = (end - 1) * 4
        best, best_pos = 0, 0
        for _ in range(8):
            offset = packed.rfind(needle, 0, stop)
            if offset < 0:
                break
            stop = offset + len(needle) - 1
            if offset % 4:
                continue
            pos = offset // 4 + n
            same = n
            while same < len(query) and same < pos and query[-1 - same] == source[pos - 1 - same]:
                same += 1
            if same > best:
                best, best_pos = same, pos
            if same == len(query):
                break
        if not best:
            return 0, []
        return best, source[best_pos : min(end, best_pos + cap)]

    def continuation(self, cap, predicted=()):
        # Do not match the query against itself. The prompt and accepted
        # generated tokens are separate sources. Never trust speculative text.
        query = (self.output[-32:] + list(predicted))[-32:]
        prompt = self._match(self.source, self.packed, query, self.minimum, len(self.source), cap)
        if not self.local_min:
            return prompt[1]
        local = self.output[-8192:]
        # Exclude the current suffix. This also prevents overlapping repetition
        # from growing a proposal past the actual available text.
        end = len(local) - max(1, min(self.local_min, len(query)) - len(predicted))
        found = self._match(local, array("I", local).tobytes(), query, self.local_min, end, cap)
        return found[1] if found[0] > prompt[0] else prompt[1]
