"""Generate up to 20 tokens from a llama2.c checkpoint with PCC Metal."""

import sys

from pcc_llm import engine


def main() -> None:
    if len(sys.argv) != 4:
        raise ValueError("expected checkpoint path, tokenizer path and prompt")
    model = engine.engine_open(sys.argv[1], tokenizer_path=sys.argv[2])
    try:
        prompt = engine.engine_tokenize(model, sys.argv[3])
        engine.engine_prefill(model, prompt, 20)
        tokens = prompt[1:]
        token = engine.engine_decode(model)
        while token is not None:
            tokens.append(token)
            token = engine.engine_decode(model)
        text = b""
        previous = prompt[0]
        for token_id in tokens:
            text = text + engine.engine_detokenize(model, previous, token_id)
            previous = token_id
        print(text.decode("utf-8", "replace"))
    finally:
        engine.engine_close(model)


main()
