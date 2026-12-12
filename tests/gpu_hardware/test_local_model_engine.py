"""E4 and E5: the local-model engine on the owned Metal device.

Contract: PCC's docs/design/pcc-local-model-architecture.md, section 5, M5 plan, E4
and E5, and the module docstring of ``pcc_llm/engine.py``. A program
compiled by host pcc imports the engine, opens checkpoints written by
``llama2c.synthetic_checkpoint`` and generates greedily. Every logit of every
position it runs, as the bytes the device wrote, and every token it returns
equal the binary32 oracle (``llama2c_oracle``) with the ``LANES`` reduction
the engine's group kernels follow, run here under CPython. The
first sequence fills the context window exactly; a second one on the same
engine starts again at position 0; a model whose classifier shares the
embedding runs too, in another model a generated BOS ends the sequence
before its budget, and in a copy of the first model whose classifier gives
two tokens the same logit the first of them is chosen. The engine reports
the checkpoint's context window, refuses a prompt that does not fit before
running anything, has no tokenizer, stops after a cancel and refuses use
after close.
"""

from __future__ import annotations

import struct

import pytest

from pcc_llm import llama2c, llama2c_oracle

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]

PROMPT = [1, 17, 42, 5]
SECOND_PROMPT = [1, 60, 7]
# With seed 4, the second token generated after this prompt is BOS.
BOS_SEED = 4
BOS_PROMPT = [1, 63]


ENGINE_PROGRAM = """\
from pcc_llm import engine


def generate(e, prompt: list[int], max_tokens: int) -> None:
    engine.engine_prefill(e, prompt, max_tokens)
    produced = []
    token = engine.engine_decode(e)
    while token is not None:
        produced.append(token)
        token = engine.engine_decode(e)
    print("tokens", " ".join([str(t) for t in produced]))
    for row in e.rows:
        print(row.hex())


def run(path: str, prompts: list[list[int]], budgets: list[int]) -> None:
    e = engine.engine_open(path, record_logits=True)
    limits = engine.engine_limits(e)
    print("limits", limits.context_window, limits.output_budget, limits.slots, e.owner)
    for index in range(len(prompts)):
        generate(e, prompts[index], budgets[index])
    engine.engine_close(e)


def refusals(path: str) -> None:
    e = engine.engine_open(path)
    try:
        engine.engine_prefill(e, [1] * 30, 3)
    except engine.ContextExceeded as exc:
        print("refused", exc.tokens, exc.max_tokens, exc.window)
    try:
        engine.engine_tokenize(e, "hello")
    except engine.NoTokenizer as exc:
        print("tokenizer", exc)
    engine.engine_prefill(e, [1, 9], 5)
    first = engine.engine_decode(e)
    engine.engine_cancel(e)
    print("cancelled", first, engine.engine_decode(e))
    engine.engine_close(e)
    try:
        engine.engine_decode(e)
    except ValueError as exc:
        print("closed", exc)


def main() -> None:
    run({unshared!r}, [{prompt!r}, {second!r}], [{budget}, {second_budget}])
    run({shared!r}, [{prompt!r}], [{shared_budget}])
    run({bos!r}, [{bos_prompt!r}], [{bos_budget}])
    run({tie!r}, [{prompt!r}], [2])
    refusals({unshared!r})


main()
"""


def _generation_lines(
    data: bytes, prompt: list[int], max_tokens: int
) -> tuple[list[str], list[int]]:
    """The lines the engine prints for one sequence, from the oracle: its
    tokens without a final BOS, then the bytes of every row it ran. Also
    returns the oracle's tokens, a final BOS included."""
    oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
    produced, rows = oracle.generate(prompt, len(prompt) + max_tokens - 1)
    returned = produced
    if returned and returned[-1] == llama2c.BOS:
        returned = returned[:-1]
    lines = ["tokens " + " ".join(str(token) for token in returned)]
    lines.extend(struct.pack(f"<{len(row)}f", *row).hex() for row in rows)
    return lines, produced


def _with_tied_classifier_rows(data: bytes, config, low: int, high: int) -> bytes:
    """``data`` with the classifier row of token ``high`` replaced by that of
    ``low``: the two logits are then equal at every position."""
    offset = {name: at for name, at, count in llama2c.weight_layout(config)}["wcls"]
    width = config.dim * 4
    out = bytearray(data)
    out[offset + high * width:offset + (high + 1) * width] = (
        data[offset + low * width:offset + (low + 1) * width]
    )
    return bytes(out)


def test_engine_logits_and_tokens_equal_the_oracle(tmp_path, run_on_metal):
    unshared_config = llama2c.synthetic_config()
    unshared = llama2c.synthetic_checkpoint(unshared_config, llama2c.SYNTHETIC_SEED)
    shared = llama2c.synthetic_checkpoint(llama2c.synthetic_config(shared_classifier=True), 3)
    bos = llama2c.synthetic_checkpoint(unshared_config, BOS_SEED)
    unshared_path = tmp_path / "unshared.bin"
    shared_path = tmp_path / "shared.bin"
    bos_path = tmp_path / "bos.bin"
    unshared_path.write_bytes(unshared)
    shared_path.write_bytes(shared)
    bos_path.write_bytes(bos)
    window = unshared_config.seq_len
    budget = window - len(PROMPT)
    first, produced = _generation_lines(unshared, PROMPT, budget)
    tied_low, tied_high = produced[0], unshared_config.vocab_size - 1
    assert tied_low < tied_high
    tie = _with_tied_classifier_rows(unshared, unshared_config, tied_low, tied_high)
    tie_path = tmp_path / "tie.bin"
    tie_path.write_bytes(tie)
    second_budget, shared_budget, bos_budget = 6, 5, 10

    lines = [f"limits {window} {window - 1} 1 pcc-inprocess"]
    # The first sequence runs every position of the window and is not one
    # repeated token.
    assert len(first) == 1 + window - 1 and len(produced) == budget
    assert len(set(produced)) >= 10
    lines.extend(first)
    lines.extend(_generation_lines(unshared, SECOND_PROMPT, second_budget)[0])
    lines.append(f"limits {window} {window - 1} 1 pcc-inprocess")
    lines.extend(_generation_lines(shared, PROMPT, shared_budget)[0])
    lines.append(f"limits {window} {window - 1} 1 pcc-inprocess")
    ended, produced = _generation_lines(bos, BOS_PROMPT, bos_budget)
    assert produced[-1] == llama2c.BOS and len(produced) < bos_budget
    lines.extend(ended)
    lines.append(f"limits {window} {window - 1} 1 pcc-inprocess")
    tied, produced = _generation_lines(tie, PROMPT, 2)
    assert produced[0] == tied_low
    tied_row = llama2c_oracle.Oracle.from_bytes(tie, llama2c_oracle.LANES).generate(
        PROMPT, len(PROMPT),
    )[1][-1]
    assert tied_row[tied_low] == tied_row[tied_high] == max(tied_row)
    lines.extend(tied)
    lines.append(f"refused 30 3 {window}")
    lines.append("tokenizer a llama2.c checkpoint has no tokenizer")
    following = llama2c_oracle.Oracle.from_bytes(unshared, llama2c_oracle.LANES).generate(
        [1, 9], 2,
    )[0][0]
    lines.append(f"cancelled {None if following == llama2c.BOS else following} None")
    lines.append("closed the engine is closed")

    text = ENGINE_PROGRAM.format(
        unshared=str(unshared_path), shared=str(shared_path), prompt=PROMPT,
        second=SECOND_PROMPT, budget=budget, second_budget=second_budget,
        shared_budget=shared_budget, bos=str(bos_path), bos_prompt=BOS_PROMPT,
        bos_budget=bos_budget, tie=str(tie_path),
    )
    run_on_metal("engine_gate", text, "\n".join(lines))
