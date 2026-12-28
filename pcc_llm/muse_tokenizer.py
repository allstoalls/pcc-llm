"""Muse Glimmer 1.5 byte-level BPE from GGUF, with the Llama 4 split pattern."""

import re
import unicodedata

from .byte_bpe import ByteBPE, _alphabet, _whitespace

_CONTRACTION = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)
_CONTROL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
_UPPER = {"Lu", "Lt", "Lm", "Lo"}
_LOWER = {"Ll", "Lm", "Lo"}


def split_pieces(text):
    """Scan the ordered Unicode alternatives without a third-party regex engine."""
    n = len(text)
    categories = [unicodedata.category(c) for c in text]
    i = 0
    while i < n:
        j = i
        if (text[i] not in "\r\n" and categories[i][0] not in "LN" and i+1 < n
                and categories[i+1][0] in "LM"):
            j += 1
        if categories[j][0] in "LM":
            # The two letter sets overlap for marks and uncased scripts.
            # The first alternative must end in a lower-set character.
            last_lower = j
            while j < n and (categories[j] in _UPPER or categories[j][0] == "M"):
                if categories[j] in _LOWER or categories[j][0] == "M":
                    last_lower = j+1
                j += 1
            if j < n and categories[j] == "Ll":
                while j < n and (categories[j] in _LOWER or categories[j][0] == "M"):
                    j += 1
            elif last_lower > i and categories[last_lower-1][0] in "LM":
                j = last_lower
            suffix = _CONTRACTION.match(text, j)
            if suffix:
                j = suffix.end()
        elif categories[i][0] == "N":
            j = i+1
            while j < min(n, i+3) and categories[j][0] == "N":
                j += 1
        else:
            j = i + int(text[i] == " ")
            start = j
            while j < n and not _whitespace(text[j]) and categories[j][0] not in "LN":
                j += 1
            if j > start:
                while j < n and text[j] in "\r\n/":
                    j += 1
            else:
                j = i
                newline = i
                while j < n and _whitespace(text[j]):
                    j += 1
                    if text[j-1] in "\r\n":
                        newline = j
                if newline > i:
                    j = newline
                elif j < n and j > i+1:
                    j -= 1
        yield text[i:j]
        i = j


class MuseTokenizer(ByteBPE):
    """Special markers are recognized before splitting. Chat escapes caller text."""

    def __init__(self, meta):
        def field(key):
            return meta.get("tokenizer.ggml." + key)

        if field("model") != "gpt2" or field("pre") != "llama4":
            raise ValueError("expected Muse llama4 byte BPE")
        tokens, kinds, merges = field("tokens"), field("token_type"), field("merges")
        if (not all(isinstance(v, list) for v in (tokens, kinds, merges))
                or not tokens or len(kinds) != len(tokens)):
            raise ValueError("invalid Muse vocabulary")
        self.vocab_size = len(tokens)
        self.controls = {}
        self.pieces = []
        self._whole = {}
        self.byte_ids = [-1] * 256
        alphabet = _alphabet()
        ids = {}
        for i, (text, kind) in enumerate(zip(tokens, kinds)):
            if not isinstance(text, str) or not text or text in ids or text in self.controls:
                raise ValueError("invalid or duplicate Muse token")
            if kind == 3 and _CONTROL.fullmatch(text):
                self.controls[text] = i
                self.pieces.append(text.encode())
                continue
            if kind != 1:
                raise ValueError(f"unsupported Muse token type {kind}")
            try:
                data = bytes(alphabet[c] for c in text)
            except KeyError as exc:
                raise ValueError("invalid byte symbol") from exc
            ids[text] = i
            self.pieces.append(data)
            self._whole[data] = i
            if len(data) == 1:
                self.byte_ids[data[0]] = i
        if -1 in self.byte_ids:
            raise ValueError("incomplete byte vocabulary")
        self.special = set(self.controls.values())
        self.rules = {}
        for rank, rule in enumerate(merges):
            if not isinstance(rule, str) or rule.count(" ") != 1:
                raise ValueError("invalid Muse BPE pair")
            a, b = rule.split(" ")
            try:
                pair, target = (ids[a], ids[b]), ids[a+b]
            except KeyError as exc:
                raise ValueError("unknown Muse BPE symbol") from exc
            if pair in self.rules:
                raise ValueError("duplicate Muse BPE pair")
            self.rules[pair] = rank, target
        for key, marker in (("bos", "begin_of_text"), ("eos", "end_of_text"), ("eot", "eot")):
            index = field(key + "_token_id")
            if type(index) is not int or index != self.controls.get(f"<|{marker}|>"):
                raise ValueError(f"inconsistent Muse {key}")
            setattr(self, key, index)
        for marker in ("<|start|>", "<|message|>", "<|eom|>"):
            if marker not in self.controls:
                raise ValueError("missing Muse chat control")
        self._cache = {}

    def _plain(self, text, result):
        for part in split_pieces(text):
            data = part.encode()
            # Muse's ignore_merges option takes a vocabulary hit immediately.
            if data in self._whole:
                result.append(self._whole[data])
                continue
            ids = self._cache.get(data)
            if ids is None:
                ids = self._merge(data)
                if len(data) <= 128 and len(self._cache) < 8192:
                    self._cache[data] = ids
            result.extend(ids)

    def encode(self, text, bos=True, *, literal_controls=False):
        result = [self.bos] if bos else []
        start = 0
        if not literal_controls:
            for match in _CONTROL.finditer(text):
                token = self.controls.get(match.group())
                if token is not None:
                    self._plain(text[start:match.start()], result)
                    result.append(token)
                    start = match.end()
        self._plain(text[start:], result)
        return result

    def decode_bytes(self, ids, skip_special_tokens=False):
        pieces = []
        for token in ids:
            if type(token) is not int or not 0 <= token < self.vocab_size:
                raise ValueError("invalid Muse token")
            if not skip_special_tokens or token not in self.special:
                pieces.append(self.pieces[token])
        return b"".join(pieces)

    def decode_text(self, ids, skip_special_tokens=False):
        return self.decode_bytes(ids, skip_special_tokens).decode("utf8", errors="replace")
