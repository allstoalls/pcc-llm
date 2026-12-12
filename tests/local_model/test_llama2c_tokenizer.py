"""E6: llama2.c's tokenizer (``pcc_llm/llama2c_tokenizer.py``).

Contract: ``build_tokenizer``, ``encode`` and ``decode`` of llama2.c's
``run.c`` at commit 350e04fe35433e6d2941dce5a1f53308f87058eb, and
PCC's docs/design/pcc-local-model-architecture.md, section 5, M5 plan, E6. Each rule
of ``encode`` and ``decode`` is checked on a small vocabulary built here,
with inputs where the rule changes the result. On the real ``tokenizer.bin``
(fetched by scripts/llama2c_models.py; selected with -m models) the
token ids are those ``test.c`` of the same commit expects, which its author
took from Meta's sentencepiece tokenizer for the example prompts of Meta's
Llama 2 repository (llama2.c and its test data are MIT-licensed).
"""

from __future__ import annotations

import struct

import pytest

from pcc_llm import llama2c_tokenizer
from pcc_llm.llama2c_tokenizer import BOS, EOS, Tokenizer, read_tokenizer

SPECIAL = [b"<unk>", b"\n<s>\n", b"\n</s>\n"]
BYTES = [b"<0x%02X>" % byte for byte in range(256)]


def _vocabulary(extra: list[tuple[bytes, float]]) -> list[tuple[bytes, float]]:
    return [(piece, 0.0) for piece in SPECIAL + BYTES] + extra


def _file(entries: list[tuple[bytes, float]], max_token_length: int = 8, tail: bytes = b"") -> bytes:
    out = bytearray(struct.pack("<i", max_token_length))
    for piece, score in entries:
        out += struct.pack("<fi", score, len(piece)) + piece
    return bytes(out) + tail


def _tokenizer(extra: list[tuple[bytes, float]]) -> Tokenizer:
    entries = _vocabulary(extra)
    return read_tokenizer(_file(entries), len(entries))


def _id(tokenizer: Tokenizer, piece: bytes) -> int:
    return tokenizer.pieces.index(piece)


def test_read_takes_the_checkpoints_vocab_size_and_ignores_the_rest():
    entries = _vocabulary([(b" ", -1.0), (b"a", -2.5)])
    data = _file(entries, max_token_length=11, tail=b"\x01\x02\x03")
    tokenizer = read_tokenizer(data, len(entries))
    assert tokenizer.max_token_length == 11
    assert tokenizer.vocab_size == 261
    assert tokenizer.pieces[260] == b"a" and tokenizer.scores[260] == -2.5
    # Fewer tokens than the file holds: the rest is not read.
    assert read_tokenizer(data, 3).pieces == SPECIAL
    with pytest.raises(ValueError, match="ends at token 261 of 262"):
        read_tokenizer(data[:-3], 262)
    with pytest.raises(ValueError, match="past the file's end"):
        read_tokenizer(data[:-4], len(entries))
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        read_tokenizer(data, 0)


def test_a_piece_occurring_twice_is_refused():
    with pytest.raises(ValueError, match=r"piece b'a' is token 259 and token 260"):
        _tokenizer([(b"a", 0.0), (b"a", 1.0)])


def test_bos_eos_and_the_dummy_prefix_of_a_nonempty_text():
    t = _tokenizer([(b" ", 0.0), (b"a", 0.0)])
    space, a = _id(t, b" "), _id(t, b"a")
    assert t.encode("") == [BOS]
    assert t.encode("", bos=False) == []
    assert t.encode("", bos=True, eos=True) == [BOS, EOS]
    assert t.encode("a") == [BOS, space, a]
    assert t.encode("a", bos=False, eos=True) == [space, a, EOS]


def test_a_character_outside_the_vocabulary_falls_back_to_its_utf8_bytes():
    t = _tokenizer([(b" ", 0.0), ("é".encode(), 0.0)])
    space = _id(t, b" ")
    # "é" is a token; "ü" (C3 BC) and "😀" (F0 9F 98 80) are not.
    assert t.encode("é", bos=False) == [space, _id(t, "é".encode())]
    assert t.encode("ü😀", bos=False) == [space, 0xC3 + 3, 0xBC + 3, 0xF0 + 3, 0x9F + 3, 0x98 + 3, 0x80 + 3]


def test_merges_take_the_highest_scoring_pair_first():
    # Left to right would make "ab" then stop; the higher-scoring "bc" first
    # leaves "a" + "bc", which joins to "abc".
    t = _tokenizer([(b" ", 0.0), (b"a", 0.0), (b"b", 0.0), (b"c", 0.0),
                    (b"ab", 1.0), (b"bc", 2.0), (b"abc", 0.5)])
    assert t.encode("abc", bos=False) == [_id(t, b" "), _id(t, b"abc")]
    # Without "abc" the merge of "bc" is the last one.
    u = _tokenizer([(b" ", 0.0), (b"a", 0.0), (b"b", 0.0), (b"c", 0.0),
                    (b"ab", 1.0), (b"bc", 2.0)])
    assert u.encode("abc", bos=False) == [_id(u, b" "), _id(u, b"a"), _id(u, b"bc")]


def test_of_equal_scores_the_first_pair_merges():
    t = _tokenizer([(b" ", -9.0), (b"a", 0.0), (b"aa", 1.0)])
    aa, a = _id(t, b"aa"), _id(t, b"a")
    assert t.encode("aaa", bos=False) == [_id(t, b" "), aa, a]


def test_the_dummy_prefix_and_bos_take_part_in_merges():
    t = _tokenizer([(b" ", 0.0), (b"h", 0.0), (b" h", 3.0), (b"\n<s>\n ", 1.0)])
    # " h" outscores BOS + " ", so the prefix joins the first character.
    assert t.encode("h") == [BOS, _id(t, b" h")]
    u = _tokenizer([(b" ", 0.0), (b"h", 0.0), (b" h", 0.5), (b"\n<s>\n ", 1.0)])
    assert u.encode("h") == [_id(u, b"\n<s>\n "), _id(u, b"h")]


def test_a_score_below_run_cs_starting_score_never_merges():
    # run.c starts from -1e10 in binary32: a score at or below it never wins.
    t = _tokenizer([(b" ", 0.0), (b"a", 0.0), (b"aa", -1e10), (b"a ", -1e11)])
    a = _id(t, b"a")
    assert t.encode("aa", bos=False) == [_id(t, b" "), a, a]


def test_a_text_containing_nul_is_refused():
    t = _tokenizer([(b" ", 0.0)])
    with pytest.raises(ValueError, match="contains NUL"):
        t.encode("a\0b")


def test_a_text_needs_the_dummy_prefix_and_byte_tokens():
    with pytest.raises(ValueError, match="no token for the dummy prefix"):
        _tokenizer([]).encode("a")
    short = read_tokenizer(_file([(b" ", 0.0)] + [(b"x%d" % i, 0.0) for i in range(9)]), 10)
    with pytest.raises(ValueError, match="byte 97 has no token in a vocabulary of 10"):
        short.encode("a")


def test_decode_strips_a_leading_space_after_bos_and_reads_byte_pieces():
    t = _tokenizer([(b" Once", 0.0), (b"<0xZZ>", 0.0), (b"<0x4>", 0.0)])
    once = _id(t, b" Once")
    assert t.decode(BOS, once) == b"Once"
    assert t.decode(EOS, once) == b" Once"
    assert t.decode(0, 3 + 0x0A) == b"\n"
    assert t.decode(0, 3 + 0xFF) == b"\xff"
    # Only the <0xHH> spelling is a byte piece here.
    assert t.decode(0, _id(t, b"<0xZZ>")) == b"<0xZZ>"
    with pytest.raises(ValueError, match="outside the vocabulary"):
        t.decode(0, t.vocab_size)


# test.c of llama2.c at the pinned commit: prompts 0 to 3 and their ids.
REFERENCE = [
    ("", [1]),
    ("I believe the meaning of life is", [1, 306, 4658, 278, 6593, 310, 2834, 338]),
    ("Simply put, the theory of relativity states that ",
     [1, 3439, 17632, 1925, 29892, 278, 6368, 310, 14215, 537, 5922, 393, 29871]),
    ("A brief message congratulating the team on the launch:\n\n        Hi everyone,\n\n        I just ",
     [1, 319, 11473, 2643, 378, 629, 271, 18099, 278, 3815, 373, 278, 6826, 29901, 13, 13, 4706,
      6324, 14332, 29892, 13, 13, 4706, 306, 925, 29871]),
]


@pytest.mark.models
def test_the_real_tokenizer_gives_sentencepieces_ids(model_files):
    tokenizer = llama2c_tokenizer.load_tokenizer(str(model_files["tokenizer.bin"]), 32000)
    for text, expected in REFERENCE:
        assert tokenizer.encode(text, True, False) == expected, text
    # The only pieces spelled "<0x" are the byte tokens, as <0xHH>, so
    # decode's narrower recognition equals run.c's sscanf on this file.
    spelled = [index for index, piece in enumerate(tokenizer.pieces) if piece.startswith(b"<0x")]
    assert spelled == list(range(3, 259))
    assert all(tokenizer.pieces[3 + byte] == b"<0x%02X>" % byte for byte in range(256))
    for text, expected in REFERENCE[1:]:
        decoded = b"".join(
            tokenizer.decode(prev, token) for prev, token in zip(expected, expected[1:])
        )
        assert decoded == text.encode(), text
