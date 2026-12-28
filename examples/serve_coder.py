"""Serve a local DeepSeek-Coder directory using PCC Metal on IPv4 loopback."""

import sys

from pcc_llm.coder_server import build_coder_server


def main() -> None:
    if len(sys.argv) != 5:
        raise ValueError("expected model directory, window, byte budget and port")
    server = build_coder_server(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    if server.run() != 0:
        raise RuntimeError("the chat server stopped with an error")


if __name__ == "__main__":
    main()
