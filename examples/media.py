"""Run one local media request from a JSON file or standard input."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from pcc_llm.media import plan, run
from pcc_llm.safetensors import json_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="?", default="-", help="JSON request or - for stdin")
    parser.add_argument("--check", action="store_true", help="validate the request and show resolved sources")
    args = parser.parse_args()
    arg = args.request
    try:
        if arg == "-":
            payload, root = sys.stdin.buffer.read(), Path.cwd()
        else:
            path = Path(arg).resolve(strict=True)
            payload, root = path.read_bytes(), path.parent
        request = json_object(payload)
        if args.check:
            with TemporaryDirectory() as tmp:
                nodes, jobs = plan(request, root, Path(tmp))
                results = [{"id": k, "type": nodes[k]["type"], "from": refs,
                            "path": str(nodes[k]["path"]),
                            **({"caption": opts["caption"]} if "caption" in opts else {})}
                           for k, refs, opts in jobs]
        else:
            results = run(request, base=root)
    except (OSError, RuntimeError, ArithmeticError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps({"version": 1, "outputs": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
