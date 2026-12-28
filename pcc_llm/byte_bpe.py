"""Byte alphabet and ranked, leftmost BPE merges shared by tokenizers."""

import heapq


def _alphabet() -> dict[str, int]:
    chars = {}
    extra = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255:
            chars[chr(byte)] = byte
        else:
            chars[chr(extra)] = byte
            extra += 1
    return chars


def _whitespace(c: str) -> bool:
    # Unicode White_Space, without Python's additional C0 separators.
    return c.isspace() and not "\x1c" <= c <= "\x1f"


class ByteBPE:
    byte_ids: list[int]
    rules: dict[tuple[int, int], tuple[int, int]]

    def _merge(self, data: bytes) -> list[int]:
        # Adjacent IDs form a ranked pair. The leftmost surviving byte
        # position breaks ties. Only two edges can change after each merge.
        ids = [self.byte_ids[b] for b in data]
        n = len(ids)
        if n < 2:
            return ids
        prev = list(range(-1, n - 1))
        following = list(range(1, n + 1))
        queue = []
        for i in range(n - 1):
            rule = self.rules.get((ids[i], ids[i+1]))
            if rule is not None:
                queue.append((rule[0], i))
        heapq.heapify(queue)
        while queue:
            rank, i = heapq.heappop(queue)
            j = following[i]
            if j == n or ids[i] < 0:
                continue
            rule = self.rules.get((ids[i], ids[j]))
            if rule is None or rule[0] != rank:
                continue
            ids[i], ids[j] = rule[1], -1
            following[i] = following[j]
            if following[i] < n:
                prev[following[i]] = i
            for start in (prev[i], i):
                if start >= 0 and following[start] < n:
                    pair = (ids[start], ids[following[start]])
                    edge = self.rules.get(pair)
                    if edge is not None:
                        heapq.heappush(queue, (edge[0], start))
        return [i for i in ids if i >= 0]
