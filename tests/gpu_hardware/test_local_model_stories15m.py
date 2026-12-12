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
"""

from __future__ import annotations

import struct

import pytest

from pcc_llm import llama2c, llama2c_oracle, llama2c_tokenizer

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]

PROMPT = "Once upon a time"
BUDGET = 20


PROGRAM = """\
from pcc_llm import engine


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
    engine.engine_close(e)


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
    rows_path = tmp_path / "rows.bin"
    source = PROGRAM.format(
        model=str(model), tokenizer=str(tokenizer_path), prompt=PROMPT,
        budget=BUDGET, rows=str(rows_path),
    )
    run_on_metal("stories15m", source, "\n".join(lines))
    written = rows_path.read_bytes()
    width = config.vocab_size * 4
    assert len(written) == len(rows) * width
    for position, row in enumerate(rows):
        expected = struct.pack(f"<{len(row)}f", *row)
        assert written[position * width:(position + 1) * width] == expected, position
    print(f"stories15M: {text.decode('utf-8', 'replace')!r}")
