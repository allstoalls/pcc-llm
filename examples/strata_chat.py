"""List local Strata text models or pass a complete chat request on stdin."""

import json
import sys

from pcc_llm.strata import StrataClient, StrataError


def emit(record):
    print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), flush=True)


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[2] not in ("models", "chat", "tokenize", "detokenize"):
        raise ValueError("expected port and models, chat, tokenize or detokenize")
    client = StrataClient(int(sys.argv[1]))
    if sys.argv[2] == "models":
        emit(client.models())
    else:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("expected a JSON object")
        if sys.argv[2] == "tokenize":
            emit(client.tokenize(request))
        elif sys.argv[2] == "detokenize":
            emit({"content": client.detokenize(request.get("model"), request.get("tokens"))})
        elif request.get("stream") is True:
            client.chat(request, emit)
        else:
            emit(client.chat(request))


if __name__ == "__main__":
    try:
        main()
    except (StrataError, ValueError) as error:
        raise SystemExit(str(error))
