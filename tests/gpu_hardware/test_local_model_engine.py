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

A prompt runs only the positions the cache does not already hold. A
continuation of an earlier sequence, a prompt that leaves it after two
tokens, a prompt after a refusal and a prompt after a cancel each run
from the first position not in the cache, except that the last prompt
token always runs. Their rows are the oracle's rows of a run from position
0, from that position on. The counters after each step give the sequences,
prompt tokens, reused tokens, returned tokens, positions run and refusals.

Decoding with an allowed set returns the first largest logit among the
allowed tokens, as the oracle's masked argmax does: for a set of three
tokens, for every token but the unconstrained choice, for two tied tokens
given in either order, and for a set whose largest logit is BOS's, which
ends the sequence. An empty set and a set with a token outside the
vocabulary are refused before the pending token runs.

The engine's identity is the SHA-256 of the checkpoint, no tokenizer and the
engine revision. ``engine_run`` records a call as a trace whose text equals
the one CPython's ``trace`` module writes for the oracle's tokens.
Replaying the parsed text on the same engine returns the same trace and
takes the prompt from the cache. A trace replayed on a checkpoint that
differs in one row, or with another engine revision, is refused before
anything runs.
"""

from __future__ import annotations

import hashlib
import struct

import pytest

from pcc_llm import llama2c, llama2c_oracle, trace

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]

PROMPT = [1, 17, 42, 5]
SECOND_PROMPT = [1, 60, 7]
# With seed 4, the second token generated after this prompt is BOS.
BOS_SEED = 4
BOS_PROMPT = [1, 63]
# New text after a sequence, and a prompt that leaves PROMPT after two tokens.
FOLLOW_UP = [9, 33]
BRANCH = [1, 17, 50]
# Three tokens that the unconstrained choice after PROMPT is not among.
MASK = [7, 50, 91]
EOS_TOKEN = 2
TRACE_BUDGET = 5
ENGINE_REVISION = "pcc-llm-engine-1"


ENGINE_PROGRAM = """\
from pcc_llm import engine, trace


def generate(e, prompt: list[int], max_tokens: int) -> list[int]:
    engine.engine_prefill(e, prompt, max_tokens)
    produced = []
    token = engine.engine_decode(e)
    while token is not None:
        produced.append(token)
        token = engine.engine_decode(e)
    print("tokens", " ".join([str(t) for t in produced]))
    for row in e.rows:
        print(row.hex())
    return produced


def show(e) -> None:
    c = engine.engine_counters(e)
    print(
        "counters", c.prefills, c.prompt_tokens, c.reused_tokens,
        c.generated_tokens, c.positions, c.context_refusals,
    )


def refuse(e) -> None:
    try:
        engine.engine_prefill(e, [1] * 30, 3)
    except engine.ContextExceeded as exc:
        print("refused", exc.tokens, exc.max_tokens, exc.window)


def run(path: str, prompts: list[list[int]], budgets: list[int]) -> None:
    e = engine.engine_open(path, record_logits=True)
    limits = engine.engine_limits(e)
    print("limits", limits.context_window, limits.output_budget, limits.slots, e.owner)
    for index in range(len(prompts)):
        generate(e, prompts[index], budgets[index])
    show(e)
    engine.engine_close(e)


def reuse(path: str, first: list[int], follow_up: list[int], branch: list[int]) -> None:
    e = engine.engine_open(path, record_logits=True)
    produced = generate(e, first, 6)
    show(e)
    generate(e, first + produced + follow_up, 4)
    show(e)
    branched = generate(e, branch, 3)
    show(e)
    refuse(e)
    show(e)
    generate(e, branch + branched[:1], 2)
    show(e)
    engine.engine_close(e)


def refusals(path: str) -> None:
    e = engine.engine_open(path)
    show(e)
    refuse(e)
    show(e)
    try:
        engine.engine_tokenize(e, "hello")
    except engine.NoTokenizer as exc:
        print("tokenizer", exc)
    engine.engine_prefill(e, [1, 9], 5)
    first = engine.engine_decode(e)
    engine.engine_cancel(e)
    print("cancelled", first, engine.engine_decode(e))
    show(e)
    engine.engine_prefill(e, [1, 9, 4], 1)
    print("after cancel", engine.engine_decode(e))
    show(e)
    engine.engine_close(e)
    try:
        engine.engine_decode(e)
    except ValueError as exc:
        print("closed", exc)


def masked(path: str, prompt: list[int], sets: list[list[int]]) -> None:
    e = engine.engine_open(path, record_logits=True)
    engine.engine_prefill(e, prompt, 4)
    first = engine.engine_decode(e, "greedy", sets[0])
    second = engine.engine_decode(e, "greedy", sets[1])
    show(e)
    try:
        engine.engine_decode(e, "greedy", sets[3])
    except ValueError as exc:
        print("refused", exc)
    try:
        engine.engine_decode(e, "greedy", sets[4])
    except ValueError as exc:
        print("refused", exc)
    show(e)
    third = engine.engine_decode(e)
    ended = engine.engine_decode(e, "greedy", sets[2])
    print("masked", first, second, third, ended)
    for row in e.rows:
        print(row.hex())
    show(e)
    engine.engine_close(e)


def tied(path: str, prompt: list[int], sets: list[list[int]]) -> None:
    for allowed in sets:
        e = engine.engine_open(path)
        engine.engine_prefill(e, prompt, 1)
        print("tied", engine.engine_decode(e, "greedy", allowed))
        engine.engine_close(e)


def traces(path: str, other: str, prompt: list[int], max_tokens: int) -> None:
    e = engine.engine_open(path)
    i = engine.engine_identity(e)
    print("identity", i.model, i.tokenizer, i.engine)
    recorded = engine.engine_run(e, prompt, max_tokens)
    text = trace.trace_text(recorded)
    print(text)
    print("id", trace.trace_id(recorded))
    replayed = engine.engine_replay(e, trace.trace_parse(text))
    print("replayed", trace.trace_id(replayed))
    show(e)
    o = engine.engine_open(other)
    try:
        engine.engine_replay(o, recorded)
    except trace.IdentityMismatch as exc:
        print("refused", exc.field, exc.recorded, exc.actual)
    show(o)
    renamed = trace.trace_parse(text.replace(engine.ENGINE_REVISION, "pcc-llm-engine-0"))
    try:
        engine.engine_replay(e, renamed)
    except trace.IdentityMismatch as exc:
        print("refused", exc.field, exc.recorded, exc.actual)
    show(e)
    engine.engine_close(o)
    engine.engine_close(e)


def main() -> None:
    run({unshared!r}, [{prompt!r}, {second!r}], [{budget}, {second_budget}])
    run({shared!r}, [{prompt!r}], [{shared_budget}])
    run({bos!r}, [{bos_prompt!r}], [{bos_budget}])
    run({tie!r}, [{prompt!r}], [2])
    reuse({unshared!r}, {prompt!r}, {follow_up!r}, {branch!r})
    refusals({unshared!r})
    masked({unshared!r}, {prompt!r}, {mask_sets!r})
    tied({tie!r}, {prompt!r}, {tied_allowed!r})
    traces({unshared!r}, {tie!r}, {prompt!r}, {trace_budget})


main()
"""


class Tally:
    """The counters the engine should report, kept from the oracle's runs."""

    def __init__(self) -> None:
        self.prefills = self.prompt = self.reused = 0
        self.generated = self.positions = self.refusals = 0

    def sequence(self, prompt: list[int], reused: int, returned: list[int], ran: int) -> None:
        self.prefills += 1
        self.prompt += len(prompt)
        self.reused += reused
        self.generated += len(returned)
        self.positions += ran

    def line(self) -> str:
        return (
            f"counters {self.prefills} {self.prompt} {self.reused} "
            f"{self.generated} {self.positions} {self.refusals}"
        )


def _generation_lines(
    data: bytes, prompt: list[int], max_tokens: int, reused: int = 0,
    tally: Tally | None = None,
) -> tuple[list[str], list[int]]:
    """The lines the engine prints for one sequence whose first ``reused``
    positions come from the cache, from the oracle: its tokens without a
    final BOS, then the bytes of every row it ran, which are the rows of a
    run from position 0 from position ``reused`` on. Also returns the
    oracle's tokens, a final BOS included, and adds the sequence to
    ``tally``."""
    oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
    produced, rows = oracle.generate(prompt, len(prompt) + max_tokens - 1)
    returned = produced
    if returned and returned[-1] == llama2c.BOS:
        returned = returned[:-1]
    ran = rows[reused:]
    assert ran, "the last prompt token always runs"
    lines = ["tokens " + " ".join(str(token) for token in returned)]
    lines.extend(struct.pack(f"<{len(row)}f", *row).hex() for row in ran)
    if tally is not None:
        tally.sequence(prompt, reused, returned, len(ran))
    return lines, produced


def _first_token(data: bytes, prompt: list[int]) -> int | None:
    """The token the engine returns first after ``prompt``, or None for BOS."""
    oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
    token = oracle.generate(prompt, len(prompt))[0][0]
    return None if token == llama2c.BOS else token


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
    tally = Tally()
    first, produced = _generation_lines(unshared, PROMPT, budget, tally=tally)
    tied_low, tied_high = produced[0], unshared_config.vocab_size - 1
    assert tied_low < tied_high
    tie = _with_tied_classifier_rows(unshared, unshared_config, tied_low, tied_high)
    tie_path = tmp_path / "tie.bin"
    tie_path.write_bytes(tie)
    second_budget, shared_budget, bos_budget = 6, 5, 10
    limits = f"limits {window} {window - 1} 1 pcc-inprocess"

    lines = [limits]
    # The first sequence runs every position of the window and is not one
    # repeated token.
    assert len(first) == 1 + window - 1 and len(produced) == budget
    assert len(set(produced)) >= 10
    lines.extend(first)
    # The second prompt shares only BOS with the first sequence.
    assert SECOND_PROMPT[0] == PROMPT[0] and SECOND_PROMPT[1] != PROMPT[1]
    lines.extend(_generation_lines(unshared, SECOND_PROMPT, second_budget, 1, tally)[0])
    lines.append(tally.line())
    lines.append(limits)
    tally = Tally()
    lines.extend(_generation_lines(shared, PROMPT, shared_budget, tally=tally)[0])
    lines.append(tally.line())
    lines.append(limits)
    tally = Tally()
    ended, produced = _generation_lines(bos, BOS_PROMPT, bos_budget, tally=tally)
    assert produced[-1] == llama2c.BOS and len(produced) < bos_budget
    lines.extend(ended)
    lines.append(tally.line())
    lines.append(limits)
    tally = Tally()
    tied, produced = _generation_lines(tie, PROMPT, 2, tally=tally)
    assert produced[0] == tied_low
    tied_row = llama2c_oracle.Oracle.from_bytes(tie, llama2c_oracle.LANES).generate(
        PROMPT, len(PROMPT),
    )[1][-1]
    assert tied_row[tied_low] == tied_row[tied_high] == max(tied_row)
    lines.extend(tied)
    lines.append(tally.line())

    # Reuse. The first sequence returns six tokens and runs the first five,
    # so the cache holds the prompt and those five.
    tally = Tally()
    opening, produced = _generation_lines(unshared, PROMPT, 6, tally=tally)
    assert len(produced) == 6 and llama2c.BOS not in produced
    lines.extend(opening)
    lines.append(tally.line())
    # A continuation, as a conversation sends it: the earlier prompt, every
    # returned token and new text. The last returned token was never run.
    continued = PROMPT + produced + FOLLOW_UP
    lines.extend(_generation_lines(unshared, continued, 4, len(PROMPT) + 5, tally)[0])
    lines.append(tally.line())
    # A prompt that leaves the cache after two tokens.
    assert BRANCH[:2] == PROMPT[:2] and BRANCH[2] != PROMPT[2]
    branched, produced = _generation_lines(unshared, BRANCH, 3, 2, tally)
    assert len(produced) >= 2 and llama2c.BOS not in produced[:2]
    lines.extend(branched)
    lines.append(tally.line())
    # A refusal changes nothing but its counter.
    lines.append(f"refused 30 3 {window}")
    tally.refusals += 1
    lines.append(tally.line())
    # The cache holds the branch and its first returned token, but the last
    # prompt token runs again: its logits choose the next token.
    lines.extend(_generation_lines(unshared, BRANCH + produced[:1], 2, len(BRANCH), tally)[0])
    lines.append(tally.line())

    tally = Tally()
    lines.append(tally.line())
    lines.append(f"refused 30 3 {window}")
    tally.refusals += 1
    lines.append(tally.line())
    lines.append("tokenizer a llama2.c checkpoint has no tokenizer")
    following = _first_token(unshared, [1, 9])
    lines.append(f"cancelled {following} None")
    tally.sequence([1, 9], 0, [following] if following is not None else [], 2)
    lines.append(tally.line())
    # A cancel keeps the cache: only the new token runs.
    after = _first_token(unshared, [1, 9, 4])
    lines.append(f"after cancel {after}")
    tally.sequence([1, 9, 4], 2, [after] if after is not None else [], 1)
    lines.append(tally.line())
    lines.append("closed the engine is closed")

    # Allowed sets, chosen from the oracle's rows as the sequence goes on.
    oracle = llama2c_oracle.Oracle.from_bytes(unshared, llama2c_oracle.LANES)
    vocab = unshared_config.vocab_size
    rows = [oracle.forward(token, pos) for pos, token in enumerate(PROMPT)]
    first = llama2c_oracle.argmax_allowed(rows[-1], MASK)
    assert llama2c_oracle.argmax(rows[-1]) not in MASK
    rows.append(oracle.forward(first, len(PROMPT)))
    free = llama2c_oracle.argmax(rows[-1])
    others = [token for token in range(vocab) if token != free]
    second = llama2c_oracle.argmax_allowed(rows[-1], others)
    rows.append(oracle.forward(second, len(PROMPT) + 1))
    third = llama2c_oracle.argmax(rows[-1])
    rows.append(oracle.forward(third, len(PROMPT) + 2))
    lowest = min(range(EOS_TOKEN + 1, vocab), key=lambda token: rows[-1][token])
    assert rows[-1][llama2c.BOS] > rows[-1][lowest]
    ending = [lowest, llama2c.BOS]
    assert llama2c.BOS not in (first, second, third)
    mask_sets = [MASK, others, ending, [], [5, vocab]]
    tally = Tally()
    tally.sequence(PROMPT, 0, [first, second], len(PROMPT) + 1)
    lines.append(tally.line())
    lines.append("refused no token is allowed")
    lines.append(f"refused token {vocab} is outside the vocabulary of {vocab}")
    lines.append(tally.line())
    lines.append(f"masked {first} {second} {third} None")
    lines.extend(struct.pack(f"<{len(row)}f", *row).hex() for row in rows)
    tally.generated += 1
    tally.positions += 2
    lines.append(tally.line())
    # Of two tied logits the lower id wins, in either order of the set.
    lines.append(f"tied {tied_low}")
    lines.append(f"tied {tied_low}")

    # A recorded call, its replay, and two refused replays.
    unshared_digest = hashlib.sha256(unshared).hexdigest()
    tie_digest = hashlib.sha256(tie).hexdigest()
    assert unshared_digest != tie_digest
    lines.append(f"identity {unshared_digest} None {ENGINE_REVISION}")
    tally = Tally()
    returned = _generation_lines(unshared, PROMPT, TRACE_BUDGET, 0, tally)[0][0].split()[1:]
    expected = trace.Trace(
        trace.Identity(unshared_digest, None, ENGINE_REVISION), "greedy", PROMPT,
        TRACE_BUDGET, None, [int(token) for token in returned],
    )
    assert len(expected.tokens) == TRACE_BUDGET
    expected_id = trace.trace_id(expected)
    lines.append(trace.trace_text(expected))
    lines.append(f"id {expected_id}")
    lines.append(f"replayed {expected_id}")
    _generation_lines(unshared, PROMPT, TRACE_BUDGET, len(PROMPT) - 1, tally)
    lines.append(tally.line())
    lines.append(f"refused model {unshared_digest} {tie_digest}")
    lines.append("counters 0 0 0 0 0 0")
    lines.append(f"refused engine pcc-llm-engine-0 {ENGINE_REVISION}")
    lines.append(tally.line())


    text = ENGINE_PROGRAM.format(
        unshared=str(unshared_path), shared=str(shared_path), prompt=PROMPT,
        second=SECOND_PROMPT, budget=budget, second_budget=second_budget,
        shared_budget=shared_budget, bos=str(bos_path), bos_prompt=BOS_PROMPT,
        bos_budget=bos_budget, tie=str(tie_path), follow_up=FOLLOW_UP, branch=BRANCH,
        mask_sets=mask_sets, tied_allowed=[[tied_high, tied_low], [tied_low, tied_high]],
        trace_budget=TRACE_BUDGET,
    )
    run_on_metal("engine_gate", text, "\n".join(lines))
