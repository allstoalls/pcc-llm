"""E6: llama2.c's stories15M on the owned Metal device.

Contract: PCC's docs/design/pcc-local-model-architecture.md, section 5, M5 plan, E6,
and the module docstring of ``pcc_llm/engine.py``. A program compiled
by host pcc opens the real ``stories15M.bin`` with its ``tokenizer.bin``
(both pinned by scripts/llama2c_models.py), tokenizes a fixed prompt, and
generates greedily. Its prompt
tokens are llama2.c's ``encode(prompt, bos=1, eos=0)``; every logit of every
position it runs, as the bytes the device wrote, and every token it returns
equal the binary32 oracle (``llama2c_oracle``, ``LANES`` reduction) run here
under CPython on the same file; the text ``engine_detokenize`` gives is the
oracle tokens' text. The engine reports the checkpoint's window of 256 and refuses a budget
that does not fit with the prompt.

The same program then continues the story with a JSON value of ``SCHEMA``:
its prompt is the first prompt and every generated token, so the engine runs
only the last generated token before the value. Every value token is the
oracle's masked choice among the tokens ``grammar`` allows, every logit row
of the value equals the oracle's, and the text is a complete value that
``json.loads`` reads and that conforms to ``SCHEMA``. The complete value
ends the sequence: a later decode returns None.

The engine's identity is the pinned SHA-256 of both files and the engine
revision. ``engine_run`` records the same value call as a trace whose text
equals the one CPython's ``trace`` module writes for the oracle's tokens. A
new engine replays the parsed text from an empty cache and returns the same
trace. An engine opened without the tokenizer refuses the trace before it
runs anything.
"""

from __future__ import annotations

import struct

import pytest

import json

from pcc_llm import grammar, llama2c, llama2c_oracle, llama2c_tokenizer, trace

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]

PROMPT = "Once upon a time"
BUDGET = 20
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 12},
        "age": {"type": "integer", "minimum": 1, "maximum": 9},
        "happy": {"type": "boolean"},
    },
    "required": ["name", "age", "happy"],
}
VALUE_BUDGET = 96
ENGINE_REVISION = "pcc-llm-engine-1"
# The value tokens of the oracle at each engine revision. A change that
# changes them needs a new revision; the old trace no longer replays.
REVISION_VALUES = {
    ENGINE_REVISION: [
        29871, 29912, 29908, 29876, 420, 29908, 29871, 6160, 29933, 5658, 372, 29915,
        29879, 29908, 29871, 29892, 376, 29874, 29887, 29872, 29908, 29871, 29901,
        29871, 29906, 29892, 29871, 29908, 2350, 29886, 29886, 29891, 29908, 29871,
        29901, 29871, 509, 29884, 29872, 29871, 128,
    ],
}


PROGRAM = """\
from pcc_llm import engine, grammar, trace


def main() -> None:
    e = engine.engine_open({model!r}, record_logits=True, tokenizer_path={tokenizer!r})
    limits = engine.engine_limits(e)
    print("limits", limits.context_window, limits.output_budget, limits.slots, e.owner)
    prompt = engine.engine_tokenize(e, {prompt!r})
    print("prompt", " ".join([str(t) for t in prompt]))
    try:
        engine.engine_prefill(e, prompt, limits.context_window - len(prompt) + 1)
    except engine.ContextExceeded as exc:
        print("refused", exc.tokens, exc.max_tokens, exc.window)
    engine.engine_prefill(e, prompt, {budget})
    produced = []
    token = engine.engine_decode(e)
    while token is not None:
        produced.append(token)
        token = engine.engine_decode(e)
    print("tokens", " ".join([str(t) for t in produced]))
    text = b""
    previous = prompt[0]
    for t in prompt[1:] + produced:
        text = text + engine.engine_detokenize(e, previous, t)
        previous = t
    print("text", text.decode("utf-8", "replace"))
    with open({rows!r}, "wb") as out:
        for row in e.rows:
            out.write(row)
    print("rows", len(e.rows))
    schema = {schema!r}
    value_grammar = engine.engine_grammar(e, schema)
    engine.engine_prefill(e, prompt + produced, {value_budget})
    value = engine.engine_decode_value(e, value_grammar)
    print("value", " ".join([str(t) for t in value.tokens]), grammar.constraint_complete(value))
    print("json", value.text.decode("utf-8"))
    print("after", engine.engine_decode(e))
    with open({value_rows!r}, "wb") as out:
        for row in e.rows:
            out.write(row)
    c = engine.engine_counters(e)
    print("counters", c.prefills, c.prompt_tokens, c.reused_tokens, c.generated_tokens, c.positions)
    i = engine.engine_identity(e)
    print("identity", i.model, i.tokenizer, i.engine)
    recorded = engine.engine_run(e, prompt + produced, {value_budget}, schema)
    text = trace.trace_text(recorded)
    print(text)
    print("id", trace.trace_id(recorded))
    engine.engine_close(e)
    fresh = engine.engine_open({model!r}, tokenizer_path={tokenizer!r})
    replayed = engine.engine_replay(fresh, trace.trace_parse(text))
    print("replayed", trace.trace_id(replayed))
    c = engine.engine_counters(fresh)
    print("counters", c.prefills, c.prompt_tokens, c.reused_tokens, c.generated_tokens, c.positions)
    engine.engine_close(fresh)
    bare = engine.engine_open({model!r})
    try:
        engine.engine_replay(bare, recorded)
    except trace.IdentityMismatch as exc:
        print("refused", exc.field, exc.recorded, exc.actual)
    c = engine.engine_counters(bare)
    print("counters", c.prefills, c.prompt_tokens, c.reused_tokens, c.generated_tokens, c.positions)
    engine.engine_close(bare)


main()
"""


@pytest.mark.models
def test_stories15m_tokens_and_logits_equal_the_oracle(tmp_path, run_on_metal, model_files):
    model = model_files["stories15M.bin"]
    tokenizer_path = model_files["tokenizer.bin"]
    data = model.read_bytes()
    config = llama2c.parse_header(data[:llama2c.HEADER_BYTES])
    assert (config.dim, config.n_layers, config.vocab_size, config.seq_len) == (288, 6, 32000, 256)
    tokenizer = llama2c_tokenizer.load_tokenizer(str(tokenizer_path), config.vocab_size)
    prompt = tokenizer.encode(PROMPT, True, False)
    assert prompt == [1, 9038, 2501, 263, 931]
    oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
    produced, rows = oracle.generate(prompt, len(prompt) + BUDGET - 1)
    # The prompt is a story's opening: the model continues it for the whole
    # budget, with no BOS and more than one distinct token.
    assert len(produced) == BUDGET and llama2c.BOS not in produced
    assert len(set(produced)) > BUDGET // 2
    text = b"".join(
        tokenizer.decode(previous, token)
        for previous, token in zip(prompt + produced, prompt[1:] + produced)
    )
    window = config.seq_len
    lines = [
        f"limits {window} {window - 1} 1 pcc-inprocess",
        "prompt " + " ".join(str(token) for token in prompt),
        f"refused {len(prompt)} {window - len(prompt) + 1} {window}",
        "tokens " + " ".join(str(token) for token in produced),
        "text " + text.decode("utf-8", "replace"),
        f"rows {len(rows)}",
    ]
    # The value continues the story. The oracle's cache holds every position
    # run so far; the engine's holds the same ones and runs from position 24.
    value_grammar = grammar.token_grammar(grammar.compile_schema(SCHEMA), tokenizer)
    constraint = grammar.constraint_start(value_grammar, produced[-1])
    position = len(prompt) + BUDGET - 1
    logits = oracle.forward(produced[-1], position)
    value_rows = [logits]
    while True:
        token = llama2c_oracle.argmax_allowed(logits, grammar.constraint_allowed(constraint))
        grammar.constraint_advance(constraint, token)
        if grammar.constraint_complete(constraint):
            break
        assert len(constraint.tokens) < VALUE_BUDGET
        position += 1
        logits = oracle.forward(token, position)
        value_rows.append(logits)
    assert constraint.tokens == REVISION_VALUES[ENGINE_REVISION]
    value = json.loads(constraint.text)
    assert list(value) == ["name", "age", "happy"]
    assert isinstance(value["name"], str) and len(value["name"]) <= 12
    assert type(value["age"]) is int and 1 <= value["age"] <= 9
    assert isinstance(value["happy"], bool)
    count = len(constraint.tokens)
    assert len(value_rows) == count
    lines.append("value " + " ".join(str(token) for token in constraint.tokens) + " True")
    lines.append("json " + constraint.text.decode("utf-8"))
    # A complete value ended the sequence.
    lines.append("after None")
    lines.append(
        f"counters 2 {len(prompt) * 2 + BUDGET} {len(prompt) + BUDGET - 1} "
        f"{BUDGET + count} {len(rows) + count}"
    )
    # The trace of the same call, written by CPython's json.
    from scripts.llama2c_models import FILES

    model_digest = FILES["stories15M.bin"]["sha256"]
    tokenizer_digest = FILES["tokenizer.bin"]["sha256"]
    lines.append(f"identity {model_digest} {tokenizer_digest} {ENGINE_REVISION}")
    expected = trace.Trace(
        trace.Identity(model_digest, tokenizer_digest, ENGINE_REVISION), "greedy",
        prompt + produced, VALUE_BUDGET, SCHEMA, list(constraint.tokens),
    )
    expected_id = trace.trace_id(expected)
    lines.append(trace.trace_text(expected))
    lines.append(f"id {expected_id}")
    lines.append(f"replayed {expected_id}")
    value_prompt = len(prompt) + BUDGET
    lines.append(f"counters 1 {value_prompt} 0 {count} {value_prompt + count - 1}")
    lines.append(f"refused tokenizer {tokenizer_digest} None")
    lines.append("counters 0 0 0 0 0")
    rows_path = tmp_path / "rows.bin"
    value_path = tmp_path / "value.bin"
    source = PROGRAM.format(
        model=str(model), tokenizer=str(tokenizer_path), prompt=PROMPT,
        budget=BUDGET, rows=str(rows_path), schema=SCHEMA, value_budget=VALUE_BUDGET,
        value_rows=str(value_path),
    )
    run_on_metal("stories15m", source, "\n".join(lines))
    width = config.vocab_size * 4
    for path, expected_rows in ((rows_path, rows), (value_path, value_rows)):
        written = path.read_bytes()
        assert len(written) == len(expected_rows) * width
        for position, row in enumerate(expected_rows):
            expected = struct.pack(f"<{len(row)}f", *row)
            assert written[position * width:(position + 1) * width] == expected, (path, position)
    print(f"stories15M: {text.decode('utf-8', 'replace')!r}")
    print(f"stories15M value: {constraint.text.decode('utf-8')}")
