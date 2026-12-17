"""Identities and traces on the host: digests, the trace text and its checks."""

import hashlib
import random

import pytest

from pcc_llm import trace

MODEL = "a" * 64
TOKENIZER = "0123456789abcdef" * 4
SCHEMA = {
    "type": "object",
    "properties": {"b": {"type": "boolean"}, "a": {"type": "string", "maxLength": 3}},
    "required": ["b", "a"],
}


def _trace(**changes) -> trace.Trace:
    fields = {
        "model": MODEL, "tokenizer": TOKENIZER, "engine": "pcc-llm-engine-1",
        "prompt": [1, 9038, 2501], "max_tokens": 20, "schema": SCHEMA, "tokens": [29871, 426],
    }
    fields.update(changes)
    return trace.Trace(
        trace.Identity(fields["model"], fields["tokenizer"], fields["engine"]), "greedy",
        fields["prompt"], fields["max_tokens"], fields["schema"], fields["tokens"],
    )


# Written out by hand: the keys in order, no spaces, the schema's own order.
TEXT = (
    '{"trace":1,"model":"' + MODEL + '","tokenizer":"' + TOKENIZER + '",'
    '"engine":"pcc-llm-engine-1","sampling":"greedy","prompt":[1,9038,2501],'
    '"max_tokens":20,"schema":{"type":"object","properties":{"b":{"type":"boolean"},'
    '"a":{"type":"string","maxLength":3}},"required":["b","a"]},"tokens":[29871,426]}'
)


@pytest.mark.parametrize("size, chunk", [(0, 7), (1, 7), (100, 7), (14, 7), (3 << 20, trace.CHUNK_BYTES)])
def test_file_sha256_equals_hashlib(tmp_path, size, chunk):
    data = random.Random(size).randbytes(size)
    path = tmp_path / "file.bin"
    path.write_bytes(data)
    assert trace.file_sha256(str(path), chunk) == hashlib.sha256(data).hexdigest()
    if chunk == trace.CHUNK_BYTES:
        assert trace.file_sha256(str(path)) == hashlib.sha256(data).hexdigest()


def test_trace_text_and_id():
    t = _trace()
    assert trace.trace_text(t) == TEXT
    assert trace.trace_id(t) == hashlib.sha256(TEXT.encode("ascii")).hexdigest()


def test_trace_text_without_tokenizer_or_schema():
    t = _trace(tokenizer=None, schema=None, tokens=[])
    text = trace.trace_text(t)
    assert '"tokenizer":null' in text and '"schema":null' in text and text.endswith('"tokens":[]}')
    back = trace.trace_parse(text)
    assert back.identity.tokenizer is None and back.schema is None and back.tokens == []


def test_trace_parse_reads_back_every_field():
    back = trace.trace_parse(TEXT)
    assert (back.identity.model, back.identity.tokenizer, back.identity.engine) == (
        MODEL, TOKENIZER, "pcc-llm-engine-1",
    )
    assert back.sampling == "greedy"
    assert back.prompt == [1, 9038, 2501] and back.max_tokens == 20
    assert back.schema == SCHEMA and list(back.schema["properties"]) == ["b", "a"]
    assert back.tokens == [29871, 426]
    assert trace.trace_text(back) == TEXT


@pytest.mark.parametrize("change", [
    {"model": "b" * 64}, {"tokenizer": None}, {"tokenizer": "c" * 64}, {"engine": "pcc-llm-engine-2"},
    {"prompt": [1, 9038]}, {"max_tokens": 21}, {"schema": None},
    {"schema": {**SCHEMA, "required": ["a", "b"]}}, {"tokens": [29871]}, {"tokens": [426, 29871]},
])
def test_every_field_changes_the_id(change):
    assert trace.trace_id(_trace(**change)) != trace.trace_id(_trace())


def _replace(old: str, new: str) -> str:
    assert TEXT.count(old) == 1, old
    return TEXT.replace(old, new)


@pytest.mark.parametrize("text, message", [
    ("", "not JSON"),
    ("[1]", "the keys must be"),
    (_replace('"trace":1,', ""), "the keys must be"),
    (_replace('"trace":1,', '"trace":1,"extra":0,'), "the keys must be"),
    (_replace('"trace":1,"model":"' + MODEL + '",', '"model":"' + MODEL + '","trace":1,'),
     "the keys must be"),
    (_replace('"trace":1', '"trace":2'), "the format must be 1"),
    (_replace('"trace":1', '"trace":true'), "the format must be 1"),
    (_replace(MODEL, "A" * 64), "model must be 64"),
    (_replace(MODEL, "a" * 63), "model must be 64"),
    (_replace('"model":"' + MODEL + '"', '"model":null'), "model must be 64"),
    (_replace(TOKENIZER, "g" * 64), "tokenizer must be 64"),
    (_replace('"engine":"pcc-llm-engine-1"', '"engine":""'), "engine must be"),
    (_replace('"engine":"pcc-llm-engine-1"', '"engine":7'), "engine must be"),
    (_replace('"sampling":"greedy"', '"sampling":"top-k"'), "sampling must be"),
    (_replace("[1,9038,2501]", "[]"), "the prompt is empty"),
    (_replace("[1,9038,2501]", "[1,true]"), "prompt must be"),
    (_replace("[1,9038,2501]", "[1,-2]"), "prompt must be"),
    (_replace("[1,9038,2501]", "[1,2.0]"), "prompt must be"),
    (_replace('"max_tokens":20', '"max_tokens":20.5'), "max_tokens must be"),
    (_replace('"tokens":[29871,426]', '"tokens":{}'), "tokens must be"),
    (_replace('"schema":{"type":"object"', '"schema":[{"type":"object"').replace(
        '["b","a"]},"tokens"', '["b","a"]}],"tokens"'), "schema must be"),
    (_replace('"trace":1,', '"trace": 1,'), "not the one trace_text writes"),
    (TEXT + "\n", "not the one trace_text writes"),
    (_replace('"engine":"pcc-llm-engine-1"', '"engine":"\\u0070cc-llm-engine-1"'),
     "not the one trace_text writes"),
    (_replace('"engine":"pcc-llm-engine-1"', '"engine":"pcc-llm-engine-é"'),
     "not the one trace_text writes"),
])
def test_trace_parse_refuses_other_text(text, message):
    with pytest.raises(ValueError, match=message):
        trace.trace_parse(text)


def test_identity_check_names_the_first_difference():
    same = trace.Identity(MODEL, TOKENIZER, "pcc-llm-engine-1")
    trace.identity_check(same, trace.Identity(MODEL, TOKENIZER, "pcc-llm-engine-1"))
    cases = [
        (trace.Identity("b" * 64, None, "x"), "model", MODEL, "b" * 64),
        (trace.Identity(MODEL, None, "x"), "tokenizer", TOKENIZER, None),
        (trace.Identity(MODEL, "c" * 64, "x"), "tokenizer", TOKENIZER, "c" * 64),
        (trace.Identity(MODEL, TOKENIZER, "x"), "engine", "pcc-llm-engine-1", "x"),
    ]
    for actual, field, recorded, value in cases:
        with pytest.raises(trace.IdentityMismatch) as caught:
            trace.identity_check(same, actual)
        assert isinstance(caught.value, ValueError)
        assert (caught.value.field, caught.value.recorded, caught.value.actual) == (field, recorded, value)
        assert f"the {field} differs" in str(caught.value)


def test_schema_copy_keeps_order_and_ignores_later_changes():
    schema = {"type": "object", "properties": {"z": {"type": "boolean"}, "y": {"type": "boolean"}},
              "required": ["z", "y"]}
    copy = trace.schema_copy(schema)
    schema["properties"]["x"] = {"type": "integer"}
    schema["required"].append("x")
    assert list(copy["properties"]) == ["z", "y"] and copy["required"] == ["z", "y"]
    assert trace.schema_copy(None) is None
