"""Byte BPE, role boundaries, cache commits and the official tokenizer pair."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from pcc_llm import chat, coder_tokenizer as coder, grammar
from scripts import coder_tokenizer_files


def test_byte_alphabet_is_bijective():
    alphabet = coder._alphabet()
    assert len(alphabet) == 256 and set(alphabet.values()) == set(range(256))
    assert [alphabet[ch] for ch in "ĠĊĉ!"] == [32, 10, 9, 33]


@pytest.mark.parametrize(("text", "expected"), [
    ("", []), ("foo   bar", ["foo", "  ", " bar"]),
    ("abc中文foo한글", ["abc", "中文", "foo", "한글"]),
    ("a\r\nb", ["a", "\r", "\n", "b"]), ("123", ["1", "2", "3"]),
    ("_!?+", ["_!?", "+"]), ("x\u2009y", ["x", "\u2009", "y"]),
    (" \t  ..", [" \t ", " .."]), ("x²¼3", ["x", "²", "¼", "3"]),
    ("\x1cxyz", ["\x1c", "xyz"]), (" 你好", [" ", "你好"]),
])
def test_ordered_splits(text, expected):
    assert coder.split_pieces(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "aaaaa", "  abc\r\n", "🦙中文", "a\0b", " e\u0301", "a"*20000])
def test_roundtrip_and_cache_do_not_alias(byte_coder, text):
    ids = byte_coder.encode(text, eos=True)
    assert ids[0] == byte_coder.bos_id and ids[-1] == byte_coder.eos_id
    assert byte_coder.decode_text(ids, True) == text
    ids.clear()
    assert byte_coder.decode_text(byte_coder.encode(text, False)) == text


def test_rank_precedes_position_and_ties_are_leftmost(byte_coder):
    assert byte_coder.encode("abc", False) == [258]
    assert byte_coder.encode("aaaaa", False) == [260, 64]
    assert byte_coder.decode(byte_coder.bos_id, byte_coder.byte_ids[32]) == b" "
    for value in (-1, True, byte_coder.vocab_size):
        with pytest.raises(ValueError):
            byte_coder.decode(0, value)


def test_template_and_quoted_controls(byte_coder):
    turns = [dict(role="user", content="quote <|EOT|> and <bos>"), dict(role="assistant", content="ok")]
    assert byte_coder.render_chat(turns) == (
        "<bos>default\n### Instruction:\nquote <|EOT|> and <bos>\n"
        "### Response:\nok\n<|EOT|>\n### Response:\n"
    )
    exact = byte_coder.encode_chat(turns)
    assert exact.count(byte_coder.eos_id) == 2
    ids, _ = byte_coder.prepare_chat(byte_coder.chat_segments(turns))
    assert ids.count(byte_coder.bos_id) == ids.count(byte_coder.eos_id) == 1
    assert byte_coder.decode_text(ids) == byte_coder.render_chat(turns)


def test_turn_reuse_stops_at_whole_eot_and_forgets_old_suffix(byte_coder):
    history = [dict(role="user", content="x"), dict(role="assistant", content="y")]
    def prepare(messages):
        segments = byte_coder.chat_segments(messages)
        ids, cache = byte_coder.prepare_chat(segments)
        assert ids == byte_coder.encode_chat(messages)
        return ids, cache
    ids, cache = prepare(history)
    byte_coder.remember_chat(cache)
    ids.clear()
    _, unused = prepare(history + [dict(role="user", content="z")])
    assert byte_coder.last_reused == len(cache[0][1]) + 1
    prepare([dict(role="user", content="changed"), history[1]])
    assert byte_coder.last_reused == 0
    prepare(history)
    assert byte_coder.last_reused > 0
    byte_coder.remember_chat([])
    prepare(history)
    assert byte_coder.last_reused == 0


@pytest.mark.parametrize("messages", [[], [None], [{"role": "user"}], [dict(role="tool", content="x")]])
def test_rejects_invalid_dialog(byte_coder, messages):
    with pytest.raises(ValueError):
        byte_coder.render_chat(messages)


@pytest.mark.parametrize(("fields", "field"), [
    (dict(tools=[dict(type="function", function=dict(name="f"))]), "tools"),
    (dict(tool_choice="auto"), "tool_choice"),
    (dict(messages=[dict(role="tool", content="hi", tool_call_id="id")]), "messages[0].role"),
    (dict(messages=[dict(role="assistant", content=None, tool_calls=[{}])]), "messages[0].tool_calls"),
    (dict(messages=[dict(role="user", name="n", content="hi")]), "messages[0].name"),
])
def test_template_refuses_fields_it_cannot_express(byte_coder, fields, field):
    request = dict(model="coder", stream=True, messages=[dict(role="user", content="hi")])
    request.update(fields)
    with pytest.raises(chat.ChatError) as caught:
        chat.parse_chat(json.dumps(request).encode(), "coder", byte_coder)
    assert (caught.value.status, caught.value.code, caught.value.param) == (400, "unsupported", field)


def test_grammar_uses_model_ids_and_never_emits_markers(byte_coder):
    table = grammar.token_grammar(grammar.compile_schema({"type": "string"}), byte_coder)
    state = grammar.constraint_start(table, byte_coder.bos_id)
    assert 1 in grammar.constraint_allowed(state)
    grammar.constraint_advance(state, 1)
    valid = grammar.constraint_allowed(state)
    assert all(i in valid for i in (0, 1, 2))
    for marker in byte_coder.special_ids:
        assert marker not in valid
        with pytest.raises(ValueError):
            grammar.constraint_advance(state, marker)
    grammar.constraint_advance(state, 0)
    grammar.constraint_advance(state, 1)
    assert grammar.constraint_complete(state) and state.text == b'"!"'


def test_unknown_template_and_changed_files_refused(tmp_path):
    with pytest.raises(ValueError, match="template"):
        coder._default_system("{{ unrecognized }}")
    with pytest.raises(FileNotFoundError):
        coder.load_tokenizer(str(tmp_path))
    target = tmp_path / "tokenizer.json"
    target.write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer.json"):
        coder.load_tokenizer(str(tmp_path))
    with pytest.raises(ValueError, match="overwrite"):
        coder_tokenizer_files.stage(tmp_path)
    assert target.read_bytes() == b"{}"


@pytest.mark.coder_files
def test_pinned_pair_and_prompt():
    directory = Path(os.environ["PCC_CODER_TOKENIZER"])
    tok = coder.load_tokenizer(str(directory))
    assert (tok.vocab_size, tok.bos_id, tok.eos_id, tok.pad_id) == (32022, 32013, 32021, 32014)
    assert tok.encode("a   b!\r\n") == [32013, 64, 243, 270, 0, 188, 185]
    assert tok.encode("ü") == [32013, 32009] and tok.decode(0, 32009) == b"\xfc"
    turns = [dict(role="system", content="Write code."), dict(role="user", content="你好")]
    assert tok.encode_chat(turns) == [
        32013, 9083, 2974, 13, 13518, 3649, 3475, 25, 185, 1367, 1248, 185, 13518, 21289, 25, 185,
    ]
    hashes = [hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in coder.FILES]
    assert tok.digest == hashlib.sha256("".join(hashes).encode()).hexdigest()
