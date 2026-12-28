"""Run one llama2.c engine behind the loopback gateway with PCC Metal."""

import sys

from pcc_llm.chat_server import build_server


def main() -> None:
    if len(sys.argv) != 5:
        raise ValueError("expected model id, checkpoint path, tokenizer path and port")
    server = build_server(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    if server.run() != 0:
        raise RuntimeError("the chat server stopped with an error")


main()
