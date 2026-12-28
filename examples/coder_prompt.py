"""Render an offline chat prompt from a JSON list on stdin, without model weights."""

import json
import sys

from pcc_llm.coder_tokenizer import load_tokenizer


def main() -> None:
    if len(sys.argv) != 2:
        raise ValueError("expected the tokenizer directory")
    tokenizer = load_tokenizer(sys.argv[1])
    segments = tokenizer.chat_segments(json.load(sys.stdin))
    ids, _ = tokenizer.prepare_chat(segments)
    print(json.dumps({"text": tokenizer.bos_text + tokenizer.eos_text.join(segments),
                      "ids": ids, "prompt_tokens": len(ids)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
