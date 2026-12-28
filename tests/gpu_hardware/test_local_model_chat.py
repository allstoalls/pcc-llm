"""Chat completions on stories15M with Metal, against the oracle.

A pcc-compiled program opens the engine with the pinned stories15M checkpoint
and tokenizer and answers eight requests with ``chat_engine``. It writes each
answer's bytes to a file and prints the HTTP status and the engine's counters:

1. ``GET /v1/models``: the window, the output budget and the identity.
2. One user message with a budget of 12: the streamed text is the oracle's
   greedy continuation of the message's tokens, read here by an independent
   parser, and every byte equals the events written for the oracle's tokens.
3. The same request, cancelled before its third token: two text events and no
   final events. The prompt comes from the cache except its last token.
4. An agent request, with a system prompt, a tool and a user message, whose
   prompt does not fit the window: ``context_length_exceeded``, counted as a
   refusal with no position run.
5. A temperature of 0.7: ``unsupported``, before the engine is asked.
6. A user message that fills the window, without a budget: the budget of 1
   does not fit, and the engine refuses it.
7. An unsupported response schema, refused without another prefill.
8. A boolean schema with the exact budget needed by the masked oracle.
"""

from __future__ import annotations

import json

import pytest

from pcc_llm import chat, grammar, llama2c, llama2c_oracle, llama2c_tokenizer, trace

pytestmark = [pytest.mark.metal, pytest.mark.models, pytest.mark.xdist_group(name="metal")]

MODEL_ID = "stories15M"
ENGINE_REVISION = "pcc-llm-engine-1"
CREATED = 1765929600
BUDGET = 12
LONG = "The little dog ran to the park and played with a red ball. " * 30
TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file of the workspace",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
}}

PROGRAM = """\
from pcc_llm import chat, chat_engine, engine


class Sink:
    def __init__(self) -> None:
        self.data = b""

    def write(self, data: bytes) -> None:
        self.data = self.data + data


class Stopper:
    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.asked = 0

    def cancel(self) -> bool:
        self.asked = self.asked + 1
        return self.asked > self.tokens


def show(e) -> None:
    c = engine.engine_counters(e)
    print("counters", c.prefills, c.prompt_tokens, c.reused_tokens, c.generated_tokens,
          c.positions, c.context_refusals)


def answer(e, body: bytes, path: str, stop: int) -> None:
    sink = Sink()
    try:
        opened = chat_engine.chat_open(e, {model_id!r}, body)
        if stop < 0:
            chat_engine.chat_stream(e, opened, "chatcmpl-1", {created}, sink.write)
        else:
            stopper = Stopper(stop)
            chat_engine.chat_stream(e, opened, "chatcmpl-1", {created}, sink.write, stopper.cancel)
        print("status 200")
    except chat.ChatError as exc:
        print("status", exc.status)
        sink.write(chat.error_body(exc))
    with open(path, "wb") as out:
        out.write(sink.data)
    show(e)


def main() -> None:
    e = engine.engine_open({model!r}, tokenizer_path={tokenizer!r})
    with open({models_path!r}, "wb") as out:
        out.write(chat_engine.chat_models(e, {model_id!r}))
    requests = {requests!r}
    for body, path, stop in requests:
        answer(e, body, path, stop)
    print("after", engine.engine_decode(e))
    engine.engine_close(e)


main()
"""


def _request(**fields) -> bytes:
    record = {"model": MODEL_ID, "messages": [{"role": "user", "content": "Once upon a time"}],
              "stream": True, "stream_options": {"include_usage": True}, "max_tokens": BUDGET,
              "temperature": 0}
    record.update(fields)
    return json.dumps({key: value for key, value in record.items() if value is not ...}).encode()


def _refusal(body: bytes) -> chat.ChatError:
    with pytest.raises(chat.ChatError) as caught:
        chat.parse_chat(body, MODEL_ID)
    return caught.value


def _events(data: bytes) -> list:
    """The JSON records of a stream, checked independently of ``chat``."""
    assert data.isascii() and data.endswith(b"data: [DONE]\n\n")
    blocks = data.split(b"\n\n")
    assert blocks[-1] == b"" and blocks[-2] == b"data: [DONE]"
    records = []
    for block in blocks[:-2]:
        assert block.startswith(b"data: ") and b"\n" not in block
        records.append(json.loads(block[6:]))
    return records


def test_chat_completions_equal_the_oracle(tmp_path, run_on_metal, model_files):
    from scripts.llama2c_models import FILES

    model = model_files["stories15M.bin"]
    tokenizer_path = model_files["tokenizer.bin"]
    data = model.read_bytes()
    config = llama2c.parse_header(data[:llama2c.HEADER_BYTES])
    tokenizer = llama2c_tokenizer.load_tokenizer(str(tokenizer_path), config.vocab_size)
    window = config.seq_len
    identity = trace.Identity(
        FILES["stories15M.bin"]["sha256"], FILES["tokenizer.bin"]["sha256"], ENGINE_REVISION,
    )

    story = _request()
    prompt = tokenizer.encode(chat.parse_chat(story, MODEL_ID).text, True, False)
    assert prompt == [1, 9038, 2501, 263, 931]
    oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
    produced, rows = oracle.generate(prompt, len(prompt) + BUDGET - 1)
    assert len(produced) == BUDGET and llama2c.BOS not in produced
    pieces = [tokenizer.decode(previous, token) for previous, token in zip(prompt[-1:] + produced, produced)]

    stream = chat.ChatStream("chatcmpl-1", CREATED, MODEL_ID, identity, True)
    full = stream.start() + b"".join(stream.piece(piece) for piece in pieces)
    full += stream.finish("length", len(prompt), BUDGET)
    stream = chat.ChatStream("chatcmpl-1", CREATED, MODEL_ID, identity, True)
    cancelled = stream.start() + stream.piece(pieces[0]) + stream.piece(pieces[1])

    agent = _request(messages=[{"role": "system", "content": LONG}, {"role": "user", "content": "Hi"}],
                     tools=[TOOL], max_tokens=16)
    agent_tokens = len(tokenizer.encode(chat.parse_chat(agent, MODEL_ID).text, True, False))
    assert agent_tokens > window
    hot = _request(temperature=0.7)
    filled = _request(messages=[{"role": "user", "content": LONG}], max_tokens=...)
    filled_tokens = len(tokenizer.encode(chat.parse_chat(filled, MODEL_ID).text, True, False))
    assert filled_tokens >= window

    invalid = _request(response_format={"type": "json_schema", "json_schema": {
        "name": "answer", "schema": {"type": "number"},
    }})
    schema = {"type": "boolean"}
    bound = grammar.token_grammar(grammar.compile_schema(schema), tokenizer)
    value = grammar.constraint_start(bound, prompt[-1])
    logits = rows[len(prompt) - 1]
    stream = chat.ChatStream("chatcmpl-1", CREATED, MODEL_ID, identity, True)
    constrained = stream.start()
    while not grammar.constraint_complete(value):
        token = llama2c_oracle.argmax_allowed(logits, grammar.constraint_allowed(value))
        constrained += stream.piece(tokenizer.decode(value.prev, token))
        grammar.constraint_advance(value, token)
        if not grammar.constraint_complete(value):
            logits = oracle.forward(token, len(prompt) + len(value.tokens) - 1)
    assert type(json.loads(value.text)) is bool
    count = len(value.tokens)
    constrained += stream.finish("stop", len(prompt), count)
    masked = _request(max_tokens=count, response_format={"type": "json_schema", "json_schema": {
        "name": "answer", "schema": schema, "strict": True,
    }})

    expected_bodies = [
        full,
        cancelled,
        chat.error_body(chat.context_error(window, agent_tokens, 16)),
        chat.error_body(_refusal(hot)),
        chat.error_body(chat.context_error(window, filled_tokens, 1)),
        chat.error_body(_refusal(invalid)),
        constrained,
    ]
    inputs = [(story, -1), (story, 2), (agent, -1), (hot, -1), (filled, -1), (invalid, -1), (masked, -1)]
    paths = [tmp_path / f"answer{index}.bin" for index in range(len(inputs))]
    requests = [(body, str(path), stop) for (body, stop), path in zip(inputs, paths, strict=True)]
    ran = len(prompt) + BUDGET - 1
    lines = [
        "status 200", f"counters 1 5 0 {BUDGET} {ran} 0",
        "status 200", f"counters 2 10 4 {BUDGET + 2} {ran + 2} 0",
        "status 400", f"counters 2 10 4 {BUDGET + 2} {ran + 2} 1",
        "status 400", f"counters 2 10 4 {BUDGET + 2} {ran + 2} 1",
        "status 400", f"counters 2 10 4 {BUDGET + 2} {ran + 2} 2",
        "status 400", f"counters 2 10 4 {BUDGET + 2} {ran + 2} 2",
        "status 200", f"counters 3 15 8 {BUDGET + 2 + count} {ran + 2 + count} 2",
        "after None",
    ]
    models_path = tmp_path / "models.json"
    source = PROGRAM.format(
        model=str(model), tokenizer=str(tokenizer_path), model_id=MODEL_ID, created=CREATED,
        models_path=str(models_path), requests=requests,
    )
    run_on_metal("chat", source, "\n".join(lines))

    assert models_path.read_bytes() == chat.models_body(MODEL_ID, window, window - 1, identity, "pcc-inprocess")
    written = [path.read_bytes() for path in paths]
    for index, expected in enumerate(expected_bodies):
        assert written[index] == expected, index

    # The stream read without ``chat``: the oracle's text, its finish and usage.
    records = _events(written[0])
    fingerprint = trace.identity_fingerprint(identity)
    assert all(r["system_fingerprint"] == fingerprint and r["model"] == MODEL_ID for r in records)
    assert records[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(r["choices"][0]["delta"].get("content", "") for r in records if r["choices"])
    assert text == b"".join(pieces).decode("utf-8")
    assert [r["choices"][0]["finish_reason"] for r in records if r["choices"]][-1] == "length"
    assert records[-1]["choices"] == [] and records[-1]["usage"] == {
        "prompt_tokens": 5, "completion_tokens": BUDGET, "total_tokens": 5 + BUDGET,
    }
    stopped = written[1].split(b"\n\n")
    assert b"[DONE]" not in written[1] and len(stopped) == 4
    error = json.loads(written[2])["error"]
    assert (error["code"], error["param"]) == ("context_length_exceeded", "messages")
    masked_records = _events(written[6])
    assert masked_records[-2]["choices"][0]["finish_reason"] == "stop"
    assert masked_records[-1]["usage"]["completion_tokens"] == count
    assert json.loads(written[5])["error"]["code"] == "unsupported"
    print(f"stories15M chat: {text!r}")
