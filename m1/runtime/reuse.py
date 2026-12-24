"""Find exact token subsequences for speculative copies. Nothing is emitted here."""

from array import array


class CopySource:
    def __init__(self, prompt, minimum, local_min=0, *, realign=0):
        if not 2 <= minimum <= 32 or (local_min and not 2 <= local_min <= 32):
            raise ValueError("Copy matches must be 2 to 32 tokens")
        self.source = prompt
        self.packed = array("I", prompt).tobytes()
        self.minimum = minimum
        self.local_min = local_min
        self.output = []
        self.cursor = None
        self.realign = realign
        self.edit = None
        self.change = None

    def _nearby(self, predicted):
        # Rejoin only on an unambiguous 3+ token suffix in the next 48
        # source tokens. This also handles insertions and deletions.
        start, since = self.edit
        tail = (self.output[since:] + predicted)[-16:]
        stop = min(len(self.source) - 1, start + 48)
        for length in range(len(tail), 2, -1):
            suffix = tail[-length:]
            matches = [
                j for j in range(start, stop - length + 1) if self.source[j : j + length] == suffix
            ]
            if len(matches) > 1:
                break
            if matches:
                return matches[0], length
        return None

    def accept(self, block):
        # Observe committed tokens in order. A single block may include
        # both an edit and the match that resumes copying.
        if not self.realign:
            if self.cursor is not None:
                end = self.cursor + len(block)
                self.cursor = end if self.source[self.cursor : end] == block else None
            self.output.extend(block)
            return
        for token in block:
            self._observe(token)

    def _observe(self, token):
        at = self.cursor
        if at is not None and at < len(self.source):
            if self.source[at] == token:
                self.cursor += 1
                if self.change and self.change[0] == token:
                    # The target kept the original. Retire the substitution.
                    self.change = None
            else:
                if (
                    at >= self.minimum
                    and self.output[-self.minimum :] == self.source[at - self.minimum : at]
                ):
                    self.edit = at, len(self.output)
                self.cursor = None
        self.output.append(token)
        if not self.edit:
            return
        start, since = self.edit
        if len(self.output) - since > 32:
            self.edit = None
            return
        match = self._nearby([])
        if match:
            after, length = match
            # Retain at most one verified single-token rename in this reply.
            # Only the next proposal can use it. The target checks it again.
            if self.realign > 1 and after == start + 1 and len(self.output) - length == since + 1:
                self.change = self.source[start], self.output[since]
            self.cursor = after + length
            self.edit = None

    def _span(self, pos, cap):
        candidate = self.source[pos : pos + cap]
        if self.change:
            old, new = self.change
            candidate = [new if item == old else item for item in candidate]
        return candidate

    @staticmethod
    def _position(source, packed, query, minimum, end):
        if len(query) < minimum or end <= minimum:
            return 0, 0
        # A hit matters only if it beats the longest suffix already seen.
        # Lengthen the needle and exclude the part of the file already searched.
        # On ties this keeps the latest occurrence. Search whole token IDs.
        suffix = array("I", query).tobytes()
        stop = (end - 1) * 4
        length = minimum
        best, at = 0, 0
        while length <= len(query) and stop >= length * 4:
            needle = suffix[-length * 4 :]
            offset = packed.rfind(needle, 0, stop)
            if offset < 0:
                break
            # If the byte match straddled two token IDs, try the nearest
            # previous aligned ending. No unaligned candidate is accepted.
            stop = offset + len(needle) - (offset % 4 or 4)
            if offset % 4:
                continue
            at = offset // 4 + length
            best = length
            while best < min(len(query), at) and query[-best - 1] == source[at - best - 1]:
                best += 1
            length = best + 1
        return best, at

    def continuation(self, cap, predicted=()):
        if cap <= 0:
            return []
        predicted = list(predicted)
        query = (self.output[-32:] + predicted)[-32:]
        if self.cursor is not None:
            pos = self.cursor + len(predicted)
            if pos < len(self.source) and self.source[self.cursor : pos] == predicted:
                return self._span(pos, cap)
        if self.edit and predicted:
            match = self._nearby(predicted)
            if match:
                after, length = match
                return self._span(after + length, cap)
        score, pos = self._position(self.source, self.packed, query, self.minimum, len(self.source))
        self.cursor = None
        if self.local_min:
            local = self.output[-8192:]
            # Exclude the query itself and overlapping repetitions.
            end = len(local) - max(1, min(self.local_min, len(query)) - len(predicted))
            count, index = self._position(
                local, array("I", local).tobytes(), query, self.local_min, end
            )
            if count > score:
                return local[index : min(end, index + cap)]
        if not score:
            return []
        if pos >= len(predicted) and self.source[pos - len(predicted) : pos] == predicted:
            self.cursor = pos - len(predicted)
            self.edit = None
        return self._span(pos, cap)
