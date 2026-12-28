"""llama2.c's tokenizer, as ``run.c`` reads, encodes and decodes it (M5, E6).

The reference is ``run.c`` of karpathy/llama2.c at commit
350e04fe35433e6d2941dce5a1f53308f87058eb: ``build_tokenizer``, ``encode`` and
``decode``.

A ``tokenizer.bin`` holds ``max_token_length`` (a little-endian int32), then
for each token its score (binary32), its length in bytes (int32) and its
bytes. The file does not record how many tokens it has: as in ``run.c``, the
checkpoint's ``vocab_size`` says how many are read, and bytes after the last
of them are not read.

``Tokenizer.encode(text, bos, eos)`` is ``run.c``'s ``encode``:

- BOS (1) first when ``bos``;
- when ``text`` is not empty, the token of a single space (the dummy prefix);
- for each character of ``text``, the token whose bytes are the character's
  UTF-8 bytes, or else one token per byte, the byte's value plus 3 (the byte
  fallback; tokens 0, 1 and 2 are ``<unk>``, BOS and EOS);
- then, while the bytes of some pair of adjacent tokens, joined, are a token,
  the pair whose joined token has the highest score becomes that token; of
  pairs with equal scores, the first;
- EOS (2) last when ``eos``.

``run.c`` reads the text as a C string, so a NUL character ends it there; a
text containing NUL is refused instead.

``Tokenizer.decode(prev, token)`` is ``run.c``'s ``decode``: the token's bytes,
without their leading space when ``prev`` is BOS, and the byte a token spelled
``<0xHH>`` stands for. ``run.c`` recognizes that spelling with
``sscanf(piece, "<0x%02hhX>")``, which also accepts other spellings; a
vocabulary whose pieces starting with ``<0x`` are all of the form ``<0xHH>``,
as ``tokenizer.bin``'s 256 byte tokens are, decodes the same here.

Scores compare as the binary32 values the file holds. A piece that occurs
twice makes ``run.c``'s lookup ambiguous and is refused.
"""

from __future__ import annotations

import struct

UNK = 0
BOS = 1
EOS = 2
BYTE_OFFSET = 3
# run.c's starting best score, -1e10 rounded to binary32.
_NO_SCORE = -9999998976.0
_HEX_DIGITS = b"0123456789abcdef"


def _hex_value(digit: int) -> int:
    """The value of one hexadecimal digit's byte, or -1."""
    if 65 <= digit <= 70:
        digit = digit + 32
    return _HEX_DIGITS.find(bytes([digit]))


class Tokenizer:
    """The pieces and scores of a ``tokenizer.bin``, with ``run.c``'s lookup."""

    def __init__(self, pieces: list[bytes], scores: list[float], max_token_length: int) -> None:
        if len(pieces) != len(scores):
            raise ValueError("llama2.c tokenizer: one score per piece")
        self.pieces = pieces
        self.scores = scores
        self.max_token_length = max_token_length
        self._ids: dict[bytes, int] = {}
        for index in range(len(pieces)):
            piece = pieces[index]
            if piece in self._ids:
                raise ValueError(
                    f"llama2.c tokenizer: piece {piece!r} is token {self._ids[piece]} "
                    f"and token {index}"
                )
            self._ids[piece] = index

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def grammar_tokens(self) -> tuple[list[bytes], list[bytes], int, int]:
        plain = [self.decode(UNK, i) for i in range(self.vocab_size)]
        after_bos = [self.decode(BOS, i) for i in range(self.vocab_size)]
        return plain, after_bos, BOS, EOS + 1

    def _byte_token(self, byte: int) -> int:
        token = byte + BYTE_OFFSET
        if token >= len(self.pieces):
            raise ValueError(
                f"llama2.c tokenizer: byte {byte} has no token in a vocabulary of "
                f"{len(self.pieces)}"
            )
        return token

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        """``run.c``'s ``encode(t, text, bos, eos)``."""
        if "\0" in text:
            raise ValueError("llama2.c tokenizer: the text contains NUL")
        tokens: list[int] = []
        if bos:
            tokens.append(BOS)
        if text:
            space = self._ids.get(b" ", -1)
            if space < 0:
                raise ValueError("llama2.c tokenizer: no token for the dummy prefix ' '")
            tokens.append(space)
        for character in text:
            data = character.encode("utf-8")
            token = self._ids.get(data, -1)
            if token >= 0:
                tokens.append(token)
            else:
                for byte in data:
                    tokens.append(self._byte_token(byte))
        pieces = self.pieces
        scores = self.scores
        ids = self._ids
        while True:
            best_score = _NO_SCORE
            best_token = -1
            best_index = -1
            for index in range(len(tokens) - 1):
                merged = ids.get(pieces[tokens[index]] + pieces[tokens[index + 1]], -1)
                if merged >= 0 and scores[merged] > best_score:
                    best_score = scores[merged]
                    best_token = merged
                    best_index = index
            if best_index < 0:
                break
            tokens[best_index] = best_token
            del tokens[best_index + 1]
        if eos:
            tokens.append(EOS)
        return tokens

    def decode(self, prev: int, token: int) -> bytes:
        """``run.c``'s ``decode(t, prev, token)``: the bytes ``token`` stands for
        after ``prev``."""
        if not 0 <= token < len(self.pieces):
            raise ValueError(
                f"llama2.c tokenizer: token {token} is outside the vocabulary of "
                f"{len(self.pieces)}"
            )
        piece = self.pieces[token]
        if prev == BOS and piece[:1] == b" ":
            piece = piece[1:]
        if len(piece) == 6 and piece[:3] == b"<0x" and piece[5] == 62:
            high = _hex_value(piece[3])
            low = _hex_value(piece[4])
            if high >= 0 and low >= 0:
                return bytes([high * 16 + low])
        return piece


def encode_text(tokenizer: Tokenizer, text: str, bos: bool, eos: bool) -> list[int]:
    """``tokenizer.encode(text, bos, eos)``, for a caller whose compile does not
    see the ``Tokenizer`` class."""
    return tokenizer.encode(text, bos, eos)


def decode_token(tokenizer: Tokenizer, prev: int, token: int) -> bytes:
    """``tokenizer.decode(prev, token)``, likewise."""
    return tokenizer.decode(prev, token)


def read_tokenizer(data, vocab_size: int) -> Tokenizer:
    """The first ``vocab_size`` tokens of a ``tokenizer.bin``'s bytes."""
    if vocab_size < 1:
        raise ValueError(f"llama2.c tokenizer: vocab_size must be positive, not {vocab_size}")
    view = bytes(data)
    if len(view) < 4:
        raise ValueError("llama2.c tokenizer: the file is shorter than its header")
    max_token_length = struct.unpack_from("<i", view, 0)[0]
    at = 4
    pieces: list[bytes] = []
    scores: list[float] = []
    for index in range(vocab_size):
        if at + 8 > len(view):
            raise ValueError(
                f"llama2.c tokenizer: the file ends at token {index} of {vocab_size}"
            )
        score, length = struct.unpack_from("<fi", view, at)
        at = at + 8
        if length < 0 or at + length > len(view):
            raise ValueError(
                f"llama2.c tokenizer: token {index} has {length} bytes past the file's end"
            )
        pieces.append(view[at:at + length])
        scores.append(score)
        at = at + length
    return Tokenizer(pieces, scores, max_token_length)


def load_tokenizer(path: str, vocab_size: int) -> Tokenizer:
    """``read_tokenizer`` of the file at ``path``; ``open()``'s exceptions."""
    with open(path, "rb") as stream:
        data = stream.read()
    return read_tokenizer(data, vocab_size)
