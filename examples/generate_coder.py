"""Generate token IDs on a single PCC Metal session and print the replay trace."""

import sys

from pcc_llm import engine, trace
from pcc_llm.coder_engine import CoderEngine


def main() -> None:
    if len(sys.argv) < 7:
        raise ValueError("expected config, model, window, byte budget, max tokens and prompt IDs")
    window = int(sys.argv[3])
    budget_bytes = int(sys.argv[4])
    max_tokens = int(sys.argv[5])
    prompt = [int(value) for value in sys.argv[6:]]
    session = CoderEngine(sys.argv[1], sys.argv[2], window, budget_bytes=budget_bytes)
    try:
        answer = engine.engine_run(session, prompt, max_tokens)
        print(trace.trace_text(answer))
    finally:
        engine.engine_close(session)


if __name__ == "__main__":
    main()
