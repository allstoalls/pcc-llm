"""DeepSeek-Coder 1.3B Instruct byte-level BPE, using only the standard library.

The split stages are ordered. Recombining their pieces or applying a generic
GPT regex changes token IDs. Literal added tokens are recognized before the
splitter, including the thirteen single-byte additions in this checkpoint.
"""

from __future__ import annotations

import hashlib
import heapq
import os
import unicodedata

from pcc_llm.safetensors import json_object

REVISION = "e063262dac8366fc1f28a4da0ff3c50ea66259ca"
FILES = {
    "tokenizer.json": "ef48ebdc8546c2d8092349d321f1d162de804a1c8900df2b615c7dc8b02ce141",
    "tokenizer_config.json": "775f116ff1130a5b5bfc3cfdb594f9fcb5a5dc61d5a11ba92b2a7c078d66b7b7",
}
TEMPLATE_SHA256 = "993c0af704bad76aeba4263a5318f7873a06420a8eb7d40b72a49c39599c0a66"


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


def _split(text: str, stage: str) -> list[str]:
    """One isolated split. Each resulting span is independent at the next stage."""
    out = []
    i = start = 0
    while i < len(text):
        c = text[i]
        if stage == "line":
            match = c in "\r\n"
        elif stage == "range":
            match = "\u0800" <= c <= "\u9fa5" or "\uac00" <= c <= "\ud7ff"
        else:
            match = unicodedata.category(c)[0] == stage
        if not match:
            i += 1
            continue
        begin = i
        if stage in ("L", "P") and i > start and _whitespace(text[i - 1]):
            begin -= 1
        if begin > start:
            out.append(text[start:begin])
        i += 1
        if stage == "range":
            while i < len(text) and ("\u0800" <= text[i] <= "\u9fa5" or "\uac00" <= text[i] <= "\ud7ff"):
                i += 1
        elif stage in ("L", "P"):
            while i < len(text) and unicodedata.category(text[i])[0] == stage:
                i += 1
        out.append(text[begin:i])
        start = i
    if start < len(text):
        out.append(text[start:])
    return out


def split_pieces(text: str) -> list[str]:
    pieces = [text]
    for stage in ("line", "L", "P", "range", "N"):
        result = []
        for piece in pieces:
            result.extend(_split(piece, stage))
        pieces = result
    return pieces


class CoderTokenizer:
    """A validated vocabulary, byte decoder and bounded cache of BPE pieces."""

    def __init__(self, model: dict, added: list, config: dict, digest: str, default_system: str) -> None:
        self.digest = digest
        if model.get("type") != "BPE" or model.get("byte_fallback") or model.get("dropout") is not None:
            raise ValueError("expected deterministic byte-level BPE")
        ids = dict(model["vocab"])
        if sorted(ids.values()) != list(range(len(ids))):
            raise ValueError("expected contiguous BPE IDs")
        self.base_size = len(ids)
        self.added: dict[str, int] = {}
        self.markers: dict[str, list[str]] = {}
        for token in added:
            text = token["content"]
            if not text or text in ids or token["id"] != len(ids):
                raise ValueError("invalid added token or ID")
            if token["lstrip"] or token["rstrip"] or token["single_word"]:
                raise ValueError("unsupported added-token boundary")
            self.added[text] = len(ids)
            ids[text] = len(ids)
            self.markers.setdefault(text[0], []).append(text)
        for choices in self.markers.values():
            choices.sort(key=len, reverse=True)
        self.vocab_size = len(ids)
        alphabet = _alphabet()
        self.byte_ids = [-1] * 256
        self.pieces = [b""] * self.vocab_size
        for symbol, index in ids.items():
            # The byte-level decoder falls back to the entire literal if
            # even one character is outside its byte alphabet.
            if all(c in alphabet for c in symbol):
                raw = bytes(alphabet[c] for c in symbol)
                if len(raw) == 1:
                    self.byte_ids[raw[0]] = index
            elif index >= self.base_size:
                raw = symbol.encode("utf-8")
            else:
                raise ValueError("BPE symbol outside the byte alphabet")
            self.pieces[index] = raw
        if -1 in self.byte_ids:
            raise ValueError("incomplete byte alphabet")
        self.rules: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, merge in enumerate(model["merges"]):
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            if left not in ids or right not in ids or left + right not in ids:
                raise ValueError("merge refers to a missing token")
            pair = (ids[left], ids[right])
            if pair in self.rules:
                raise ValueError("duplicate BPE merge")
            self.rules[pair] = (rank, ids[left + right])
        self.bos_text = config["bos_token"]["content"]
        self.eos_text = config["eos_token"]["content"]
        self.bos_id = self.added[self.bos_text]
        self.eos_id = self.added[self.eos_text]
        self.pad_id = self.added[config["pad_token"]["content"]]
        self.special_ids = (self.bos_id, self.eos_id, self.pad_id)
        self._cache: dict[str, list[int]] = {}
        self._history: list[tuple[str, list[int]]] = []
        self.last_reused = 0
        self.default_system = default_system

    def grammar_tokens(self) -> tuple[list[bytes], list[bytes], int, int]:
        # IDs 0, 1 and 2 are regular punctuation. No control or padding
        # marker can act as a JSON string fragment.
        table = list(self.pieces)
        for marker, token in self.added.items():
            if len(marker) > 1:
                table[token] = b""
        return table, table, self.bos_id, 0

    def chat_segments(self, messages: list[dict], add_generation_prompt: bool = True) -> list[str]:
        """The text between unambiguous template-owned BOS and EOT markers."""
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise ValueError("chat needs a nonempty list of message objects")
        segments = []
        current = []
        if not any(m.get("role") == "system" for m in messages):
            current.append(self.default_system)
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("chat content must be a string")
            if role == "system":
                current.append(content)
            elif role == "user":
                current.extend(["### Instruction:\n", content, "\n"])
            elif role == "assistant":
                current.extend(["### Response:\n", content, "\n"])
                segments.append("".join(current))
                current = ["\n"]
            else:
                raise ValueError("DeepSeek-Coder accepts system, user and assistant messages")
        if add_generation_prompt:
            current.append("### Response:\n")
        segments.append("".join(current))
        return segments

    def render_chat(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        return self.bos_text + self.eos_text.join(self.chat_segments(messages, add_generation_prompt))

    def encode_chat(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        """Reference template semantics, including any literals in supplied content."""
        return self.encode(self.render_chat(messages, add_generation_prompt), bos=False)

    def prepare_chat(self, segments: list[str]) -> tuple[list[int], list[tuple[str, list[int]]]]:
        """Encode the server prompt with quoted controls treated as text.

        Only completed EOT-delimited spans can be reused. A new message
        could still change the BPE merges at the end of the previous tail.
        """
        ids = [self.bos_id]
        completed = []
        self.last_reused = 0
        matching = True
        for i, segment in enumerate(segments):
            if matching and i < len(segments) - 1 and i < len(self._history) and self._history[i][0] == segment:
                tokens = self._history[i][1]
                self.last_reused += len(tokens) + 1
            else:
                matching = False
                tokens = self.encode(segment, bos=False, literal_controls=True)
            ids.extend(tokens)
            if i < len(segments) - 1:
                ids.append(self.eos_id)
                completed.append((segment, tokens))
        return ids, completed

    def remember_chat(self, completed: list[tuple[str, list[int]]]) -> None:
        """Commit a prompt only after the engine accepts its prefill."""
        self._history = completed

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

    def _plain(self, text: str, result: list[int]) -> None:
        for piece in split_pieces(text):
            tokens = self._cache.get(piece)
            if tokens is None:
                tokens = self._merge(piece.encode("utf-8"))
                if len(piece) <= 128 and len(self._cache) < 8192:
                    self._cache[piece] = tokens
            result.extend(tokens)

    def encode(self, text: str, bos: bool = True, eos: bool = False, *, literal_controls: bool = False) -> list[int]:
        """Match LlamaTokenizerFast on raw text. Chat content can quote control markers."""
        result = [self.bos_id] if bos else []
        start = i = 0
        while i < len(text):
            choices = self.markers.get(text[i])
            matched = ""
            if choices is not None:
                for marker in choices:
                    if literal_controls and len(marker) > 1:
                        continue
                    if text.startswith(marker, i):
                        matched = marker
                        break
            if matched:
                self._plain(text[start:i], result)
                result.append(self.added[matched])
                i += len(matched)
                start = i
            else:
                i += 1
        self._plain(text[start:], result)
        if eos:
            result.append(self.eos_id)
        return result

    def decode(self, previous: int, token: int) -> bytes:
        """One raw piece. Unlike llama2.c, BOS never strips a leading space."""
        if type(token) is not int or not 0 <= token < self.vocab_size:
            raise ValueError("token outside the DeepSeek vocabulary")
        return self.pieces[token]

    def decode_text(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for token in ids:
            data = self.decode(-1, token)
            if not skip_special_tokens or token not in self.special_ids:
                pieces.append(data)
        return b"".join(pieces).decode("utf-8", "replace")


def _default_system(template: str) -> str:
    # Only interpret the known layout. The default instruction belongs to
    # the user's local tokenizer files and is never embedded in this package.
    if hashlib.sha256(template.encode("utf-8")).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("unsupported DeepSeek-Coder chat template")
    begin = template.index("{{'") + 3
    end = template.index("\\n'}}", begin)
    return template[begin:end] + "\n"


def _read(directory: str, name: str) -> dict:
    with open(os.path.join(directory, name), "rb") as source:
        data = source.read(2 * 1024 * 1024)
        if source.read(1) or hashlib.sha256(data).hexdigest() != FILES[name]:
            raise ValueError(f"{name} does not match DeepSeek-Coder revision {REVISION}")
    return json_object(data)


def load_tokenizer(directory: str) -> CoderTokenizer:
    """Open the pinned pair. Never download files or evaluate a Jinja program."""
    spec = _read(directory, "tokenizer.json")
    config = _read(directory, "tokenizer_config.json")
    digest = hashlib.sha256((FILES["tokenizer.json"] + FILES["tokenizer_config.json"]).encode("ascii")).hexdigest()
    return CoderTokenizer(spec["model"], spec["added_tokens"], config, digest,
                          _default_system(config["chat_template"]))
