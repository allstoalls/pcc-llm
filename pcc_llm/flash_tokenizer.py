"""JoyAI byte BPE and the non-thinking, single-turn 1214 chat template."""

import re
import string

from .byte_bpe import ByteBPE, _alphabet


# Match the text path in ds4. CJK at the start of a piece has its own
# rule. Non-ASCII characters within a word stay with accented Latin text.
_PUNCT = "[" + re.escape(string.punctuation) + "]"
_LETTER = r"[A-Za-z\x80-\U0010ffff]"
_SPACE = r"[ \t\n\r\v\f]"
_PIECES = re.compile(
    r"[0-9]{1,3}|[\u4e00-\u9fa5\u3040-\u30ff]+|"
    + _PUNCT + r"[a-zA-Z]+|" + _LETTER + r"+|"
    + r"(?!" + _PUNCT + r")[^\r\n]" + _LETTER + r"+| ?"
    + _PUNCT + r"+[\r\n]*|" + _SPACE + r"*[\r\n]|"
    + _SPACE + r"+(?=" + _SPACE + r"(?:" + _LETTER + "|" + _PUNCT + r"))|"
    + _SPACE + r"+|."
)


class FlashTokenizer(ByteBPE):
    def __init__(self, meta):
        def field(key):
            return meta.get("tokenizer.ggml." + key)

        if field("pre") != "joyai-llm" or field("model") != "gpt2":
            raise ValueError("expected a JoyAI byte vocabulary")
        tokens, kinds, merges = field("tokens"), field("token_type"), field("merges")
        if not all(isinstance(v, list) for v in (tokens, kinds, merges)) or len(tokens) != len(kinds):
            raise ValueError("invalid JoyAI vocabulary")
        alphabet = _alphabet()
        ids = {}
        self.controls = {}
        self.pieces = []
        self.byte_ids = [-1]*256
        for i, (text, kind) in enumerate(zip(tokens, kinds)):
            if not text or text in ids or text in self.controls:
                raise ValueError("duplicate or empty JoyAI token")
            # This GGUF also tags role markers and </think> as ordinary.
            if kind == 3 or any(c not in alphabet for c in text) or text in ("<think>", "</think>"):
                self.controls[text] = i
                self.pieces.append(text.encode())
                continue
            if kind != 1:
                raise ValueError("unsupported JoyAI token type")
            ids[text] = i
            data = bytes(alphabet[c] for c in text)
            self.pieces.append(data)
            if len(data) == 1:
                self.byte_ids[data[0]] = i
        if -1 in self.byte_ids:
            raise ValueError("incomplete JoyAI byte vocabulary")
        self.rules = {}
        for rank, merge in enumerate(merges):
            left, right = merge.split(" ")
            self.rules[ids[left], ids[right]] = rank, ids[left+right]
        self.bos = field("bos_token_id")
        self.eos = field("eos_token_id")
        if (self.bos != self.controls.get("<｜begin▁of▁sentence｜>") or self.bos != 0
                or self.eos != self.controls.get("<｜end▁of▁sentence｜>") or self.eos != 1
                or any(k not in self.controls for k in ("<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"))):
            raise ValueError("invalid Flash chat markers")

    def encode(self, text):
        return [i for part in _PIECES.finditer(text) for i in self._merge(part[0].encode())]

    def chat(self, text):
        marker = self.controls
        return [self.bos, marker["<｜System｜>"], *self.encode("You are a helpful assistant"),
                marker["<｜User｜>"], *self.encode(text), marker["<｜Assistant｜>"], marker["</think>"]]

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")
