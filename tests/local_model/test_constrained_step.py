"""One masked step must agree with whole-value decoding, including exhaustion."""

import pytest

from pcc_llm import engine, grammar


@pytest.mark.parametrize("budget", [2, 4, 9])
def test_masked_steps_match_whole_value(fixed_engine, budget):
    e = fixed_engine
    tokens = engine.engine_tokenize(e, "hi")
    bound = engine.engine_grammar(e, {"enum": ["ok"]})
    engine.engine_prefill(e, tokens, budget)
    expected = engine.engine_decode_value(e, bound)
    engine.engine_prefill(e, tokens, budget)
    value = grammar.constraint_start(bound, tokens[-1])
    steps = []
    while (token := engine.engine_decode_constrained(e, value)) is not None:
        steps.append(token)
    assert steps == expected.tokens == value.tokens
    assert value.text == expected.text == b'"ok"'[:budget]
    assert grammar.constraint_complete(value) == (budget >= 4)
    assert engine.engine_decode(e) is None
    assert engine.engine_counters(e).generated_tokens == 2 * min(budget, 4)
