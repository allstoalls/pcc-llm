"""Constrained decoding: ``pcc_llm/grammar.py`` and the oracle's masked argmax.

The automaton of a schema accepts the texts listed here and refuses the
others. Every accepted text is checked independently: ``json.loads`` reads
it and ``_conforms`` checks the value against the schema. Some refused texts
are valid JSON that this module does not generate: other whitespace, another
property order. Every proper prefix of an accepted text is live and
incomplete. Schemas outside the subset are refused. At the token level, a
token is allowed when its bytes keep the automaton live, after BOS without
their leading space; tokens 0, 1 and 2 and empty pieces never are. Random
walks over the allowed tokens of a small vocabulary built here, and of the
real ``tokenizer.bin`` with -m models, end in texts that ``json.loads``
reads and that conform to the schema.
"""

from __future__ import annotations

import json
import random
import struct

import pytest

from pcc_llm import grammar, llama2c_oracle
from pcc_llm.llama2c_tokenizer import BOS, EOS, UNK, load_tokenizer, read_tokenizer

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 5},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "tags": {"type": "array", "items": {"enum": ["a", "bc"]}},
        "ok": {"type": "boolean", "description": "ignored"},
    },
    "required": ["name", "age", "tags", "ok"],
    "additionalProperties": False,
}
NUMBER = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
NESTED = {"type": "array", "items": {"type": "array", "items": {"type": "boolean"}}}
TEXT = {"type": "string"}
EMPTY = {"type": "object", "properties": {}, "required": []}
INNER = {
    "type": "object",
    "properties": {"p": {"type": "object", "properties": {"q": {"enum": ["x"]}}, "required": ["q"]}},
    "required": ["p"],
}


def _conforms(value, schema) -> bool:
    """An independent check of a value ``json.loads`` made."""
    if "enum" in schema:
        return value in schema["enum"]
    kind = schema["type"]
    if kind == "object":
        names = list(schema["properties"])
        return (
            isinstance(value, dict) and list(value) == names
            and all(_conforms(value[name], schema["properties"][name]) for name in names)
        )
    if kind == "array":
        return isinstance(value, list) and all(_conforms(item, schema["items"]) for item in value)
    if kind == "string":
        return isinstance(value, str) and len(value) <= schema.get("maxLength", len(value))
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    if kind == "boolean":
        return isinstance(value, bool)
    raise AssertionError(kind)


ACCEPTED = [
    (PERSON, b'{"name":"Lily","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{ "name" : "Lily" , "age" : 120 , "tags" : [ "a" , "bc" ] , "ok" : false }'),
    (PERSON, b' {"name":"","age":0,"tags":["bc"],"ok":true}'),
    (PERSON, b'{"name":"\\u00e9\\n\\"\\\\/","age":7,"tags":["a","a"],"ok":true}'),
    (PERSON, '{"name":"héllo","age":7,"tags":[],"ok":true}'.encode()),
    (PERSON, '{"name":"€\U0001f600퟿","age":12,"tags":[],"ok":true}'.encode()),
    (PERSON, b'{"name":"\x7f","age":99,"tags":[],"ok":true}'),
    (NUMBER, b'{"n":0}'),
    (NUMBER, b'{"n":-0}'),
    (NUMBER, b'{"n":-12}'),
    (NUMBER, b'{"n":1234567890123 }'),
    (NESTED, b'[[true],[],[false, true]]'),
    (NESTED, b'[]'),
    (TEXT, b'"x y"'),
    (TEXT, b' ""'),
    (EMPTY, b'{}'),
    (EMPTY, b'{ }'),
    (INNER, b'{"p":{"q":"x"}}'),
    ({"enum": ["yes", "no"]}, b'"no"'),
    ({"type": "boolean"}, b"true"),
]

REFUSED = [
    (PERSON, b'{"name":"Lily","age":3,"tags":[],"ok":true} '),  # after the root
    (PERSON, b'{"age":3,"name":"Lily","tags":[],"ok":true}'),  # another order
    (PERSON, b'{"name":"Lily!!","age":3,"tags":[],"ok":true}'),  # six characters
    (PERSON, b'{"name":"Lily","age":121,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"Lily","age":03,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"Lily","age":-1,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"Lily","age":3,"tags":["a",],"ok":true}'),
    (PERSON, b'{"name":"Lily","age":3,"tags":["c"],"ok":true}'),
    (PERSON, b'{"name":"Lily","age":3,"tags":[],"ok":True}'),
    (PERSON, b'{"name":"Lily","age":3,"tags":[]}'),
    (PERSON, b'{"name":"Lily","age":3,"tags":[],"ok":true,"x":1}'),
    (PERSON, b'{  "name":"Lily","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{\n"name":"Lily","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"a\x01","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"\\x","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"\\u12g4","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"\xc0\x80","age":3,"tags":[],"ok":true}'),  # overlong
    (PERSON, b'{"name":"\xe0\x80\x80","age":3,"tags":[],"ok":true}'),  # overlong
    (PERSON, b'{"name":"\xed\xa0\x80","age":3,"tags":[],"ok":true}'),  # surrogate
    (PERSON, b'{"name":"\xf4\x90\x80\x80","age":3,"tags":[],"ok":true}'),  # above U+10FFFF
    (PERSON, b'{"name":"\xf0\x80\x80\x80","age":3,"tags":[],"ok":true}'),  # overlong
    (PERSON, b'{"name":"\x80","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"\xe2\x82","age":3,"tags":[],"ok":true}'),
    (PERSON, b'{"name":"\xf5\x80\x80\x80","age":3,"tags":[],"ok":true}'),
    (NUMBER, b'{"n":01}'),
    (NUMBER, b'{"n":-}'),
    (NUMBER, b'{"n":1.5}'),
    (NUMBER, b'{"n":+1}'),
    (NUMBER, b'{"n":1e3}'),
    (NUMBER, b'{"n":}'),
    (NESTED, b'[[true],]'),
    (NESTED, b'[true]'),
    (TEXT, b'"x'),
    (TEXT, b'  "x"'),
    (EMPTY, b'{,}'),
    ({"enum": ["yes", "no"]}, b'"maybe"'),
    ({"type": "boolean"}, b"tru"),
]


@pytest.mark.parametrize(("schema", "text"), ACCEPTED)
def test_accepted_texts_are_values_of_the_schema(schema, text):
    automaton = grammar.compile_schema(schema)
    assert grammar.grammar_accepts(automaton, text)
    assert _conforms(json.loads(text), schema)
    for end in range(len(text)):
        state = grammar.grammar_step(automaton, automaton.start, text[:end])
        assert state >= 0, text[:end]
        assert not automaton.accepting[state], text[:end]


@pytest.mark.parametrize(("schema", "text"), REFUSED)
def test_refused_texts(schema, text):
    assert not grammar.grammar_accepts(grammar.compile_schema(schema), text)


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"type": "integer"}, "integer root"),
        ({"type": "number"}, "'number' is not supported"),
        ({"type": ["string", "null"]}, "one string"),
        ([], "is an object"),
        ({"type": "string", "pattern": "x"}, "'pattern' is not supported"),
        ({"type": "string", "maxLength": -1}, "not negative"),
        ({"type": "string", "maxLength": True}, "is an integer"),
        ({"type": "string", "maxLength": "3"}, "is an integer"),
        ({"type": "object", "properties": {"a": TEXT}, "required": []}, "'a' is optional"),
        ({"type": "object", "properties": {}, "required": ["a"]}, "'a' has no schema"),
        ({"type": "object", "properties": [], "required": []}, "properties is an object"),
        ({"type": "object", "properties": {}, "required": [], "additionalProperties": True},
         "additionalProperties false"),
        (dict(NUMBER, required=["n", "n"]), "required repeats"),
        (dict(NUMBER, required=[{}]), "required holds property names"),
        ({"type": "array"}, "needs items"),
        ({"type": "array", "items": {"type": "integer"}, "maxItems": 3}, "'maxItems'"),
        ({"type": "array", "items": {"type": "number"}}, "'number'"),
        (dict(NUMBER, properties={"n": {"type": "integer", "minimum": 0}}), "both minimum"),
        (dict(NUMBER, properties={"n": {"type": "integer", "minimum": 0, "maximum": 4096}}),
         "1 to 4096"),
        (dict(NUMBER, properties={"n": {"type": "integer", "minimum": 2, "maximum": 1}}),
         "1 to 4096"),
        (dict(NUMBER, properties={"n": {"type": "integer", "minimum": False, "maximum": 1}}),
         "is an integer"),
        ({"enum": []}, "nonempty"),
        ({"enum": ["a", 1]}, "holds strings"),
        ({"enum": ["a", "a"]}, "repeats"),
        ({"type": "integer", "enum": ["a"]}, "holds strings"),
        ({"type": "string", "format": "date"}, "'format' is not supported"),
    ],
)
def test_schemas_outside_the_subset_are_refused(schema, message):
    with pytest.raises(ValueError, match=message):
        grammar.compile_schema(schema)


def test_state_limit_applies_to_the_whole_grammar():
    size = len(grammar.compile_schema(PERSON).accepting)
    assert len(grammar.compile_schema(PERSON, size).table) == 256 * size
    with pytest.raises(ValueError, match="states"):
        grammar.compile_schema(PERSON, size - 1)
    with pytest.raises(ValueError, match="states"):
        grammar.compile_schema({"type": "string", "maxLength": 10**9}, 10)


def test_integer_range_of_4096_values_is_accepted():
    schema = dict(NUMBER, properties={"n": {"type": "integer", "minimum": -48, "maximum": 4047}})
    automaton = grammar.compile_schema(schema)
    assert grammar.grammar_accepts(automaton, b'{"n":-48}')
    assert grammar.grammar_accepts(automaton, b'{"n":4047}')
    assert not grammar.grammar_accepts(automaton, b'{"n":4048}')


@pytest.mark.parametrize(
    ("text", "spelled"),
    [
        ("", b'""'),
        ('a"b\\c', b'"a\\"b\\\\c"'),
        ("\n\x1f", b'"\\u000a\\u001f"'),
        ("é/\U0001f600", '"é/\U0001f600"'.encode()),
    ],
)
def test_json_string(text, spelled):
    assert grammar.json_string(text) == spelled
    assert json.loads(spelled) == text


def test_json_string_refuses_a_surrogate():
    with pytest.raises(ValueError, match="surrogate"):
        grammar.json_string("\ud800")


SPECIAL = [b"<unk>", b"\n<s>\n", b"\n</s>\n"]
BYTES = [b"<0x%02X>" % byte for byte in range(256)]
PIECES = [
    b" {", b'{"', b'"name', b'":', b' "', b"true", b"Lily", b"}", b'",', b" ",
    b'"}', b"tr", b"xyz", b"", b'"a"', b'"bc"]', b"],", b'":[', b"12", b"0,",
    b'{"name":"', b'Lily"', b'", "', b" true}", b"\xc3\xa9", b"\\u00", b"e9",
]


def _small_tokenizer():
    entries = [(piece, 0.0) for piece in SPECIAL + BYTES + PIECES]
    out = bytearray(struct.pack("<i", 16))
    for piece, score in entries:
        out += struct.pack("<fi", score, len(piece)) + piece
    return read_tokenizer(bytes(out), len(entries))


def test_allowed_tokens_keep_the_automaton_live():
    tokenizer = _small_tokenizer()
    tokens = grammar.token_grammar(grammar.compile_schema(PERSON), tokenizer)
    automaton = tokens.grammar
    states = {automaton.start}
    for _, text in [pair for pair in ACCEPTED if pair[0] is PERSON]:
        for end in range(len(text)):
            states.add(grammar.grammar_step(automaton, automaton.start, text[:end]))
    empty = tokenizer.pieces.index(b"")
    for state in states:
        for prev in (5, BOS):
            allowed = grammar.allowed_tokens(tokens, state, prev)
            assert allowed == sorted(allowed)
            assert not {UNK, BOS, EOS, empty} & set(allowed)
            for token in range(EOS + 1, tokenizer.vocab_size):
                data = tokenizer.decode(prev, token)
                live = bool(data) and grammar.grammar_step(automaton, state, data) >= 0
                assert (token in allowed) == live, (state, prev, token)


def test_a_piece_loses_its_leading_space_after_bos():
    tokenizer = _small_tokenizer()
    tokens = grammar.token_grammar(grammar.compile_schema(PERSON), tokenizer)
    after_space = grammar.grammar_step(tokens.grammar, tokens.grammar.start, b"{ ")
    quote = tokenizer.pieces.index(b' "')
    assert quote not in grammar.allowed_tokens(tokens, after_space, 5)
    assert quote in grammar.allowed_tokens(tokens, after_space, BOS)


def test_constraint_follows_one_value():
    tokenizer = _small_tokenizer()
    tokens = grammar.token_grammar(grammar.compile_schema({"enum": ["a", "bc"]}), tokenizer)
    constraint = grammar.constraint_start(tokens, BOS)
    quoted = tokenizer.pieces.index(b'"a"')
    space = tokenizer.pieces.index(b" ")
    assert quoted in grammar.constraint_allowed(constraint)
    # A space after BOS has no bytes left; it is not allowed.
    assert space not in grammar.constraint_allowed(constraint)
    with pytest.raises(ValueError, match="not allowed"):
        grammar.constraint_advance(constraint, space)
    with pytest.raises(ValueError, match="not allowed"):
        grammar.constraint_advance(constraint, BOS)
    grammar.constraint_advance(constraint, quoted)
    assert grammar.constraint_complete(constraint)
    assert grammar.constraint_allowed(constraint) == []
    assert constraint.tokens == [quoted] and constraint.text == b'"a"'
    with pytest.raises(ValueError, match="not allowed"):
        grammar.constraint_advance(constraint, quoted)


def _walks(tokenizer, schema, count: int, steps: int, seed: int) -> int:
    """Follow ``count`` random walks over the allowed tokens. Every walk that
    completes must give a value of ``schema``; returns how many completed."""
    tokens = grammar.token_grammar(grammar.compile_schema(schema), tokenizer)
    chooser = random.Random(seed)
    completed = 0
    for walk in range(count):
        constraint = grammar.constraint_start(tokens, BOS if walk % 4 == 0 else 5)
        for _ in range(steps):
            if grammar.constraint_complete(constraint):
                break
            allowed = grammar.constraint_allowed(constraint)
            assert allowed, constraint.text
            grammar.constraint_advance(constraint, chooser.choice(allowed))
        if grammar.constraint_complete(constraint):
            completed += 1
            assert _conforms(json.loads(constraint.text), schema), constraint.text
    return completed


@pytest.mark.parametrize("schema", [PERSON, NESTED, INNER, EMPTY])
def test_random_walks_end_in_values_of_the_schema(schema):
    assert _walks(_small_tokenizer(), schema, 60, 400, 7) >= 30


@pytest.mark.models
def test_random_walks_over_the_real_vocabulary(model_files):
    tokenizer = load_tokenizer(str(model_files["tokenizer.bin"]), 32000)
    assert _walks(tokenizer, PERSON, 12, 400, 11) >= 6


@pytest.mark.parametrize(
    ("logits", "allowed", "chosen"),
    [
        ([0.0, 3.0, 1.0, 3.0], [3, 2, 1], 1),
        ([0.0, 3.0, 1.0, 3.0], [3, 2], 3),
        ([5.0, -1.0, -2.0], [2, 1], 1),
        ([1.0], [0], 0),
    ],
)
def test_masked_argmax_takes_the_first_largest_allowed(logits, allowed, chosen):
    assert llama2c_oracle.argmax_allowed(logits, allowed) == chosen


def test_masked_argmax_refuses_an_empty_set():
    with pytest.raises(ValueError, match="no token"):
        llama2c_oracle.argmax_allowed([1.0], [])
