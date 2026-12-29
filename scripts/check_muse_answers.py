"""Small, reproducible text checks for a local Muse GGUF, without tool execution."""

import argparse
import ast
import json
import tempfile

from pcc_llm.muse_chat import MuseChat
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.muse_options import add_inference_options, compiler_command
from pcc_llm.packs import open_pack
from pcc_llm.safetensors import json_object

QUESTIONS = {
    "arithmetic": "请只用一个数字回答：17 乘以 23 等于多少？",
    "fact": "What is the capital of Japan? Reply with just the English city name.",
    "extraction": ('只输出一个合法的 JSON 对象。将“订单 A17 共 3 件，单价 12 元”提取为 '
                   'id（字符串）、quantity（整数）、total（整数，总价）三个字段。'),
    "python": ("Write a single Python expression that returns the squares of even integers "
               "in the list xs, in their original order. Use a list comprehension with "
               "the variable x. Return only the expression, without Markdown."),
}


def grade(name, answer):
    """Conservative exact and structural checks. Never evaluate generated code."""
    text = answer.strip()
    if name == "arithmetic":
        return text == "391"
    if name == "fact":
        return text == "Tokyo"
    if name == "extraction":
        try:
            data = json_object(text.encode())
        except ValueError:
            return False
        return (data == {"id": "A17", "quantity": 3, "total": 36}
                and type(data["quantity"]) is int and type(data["total"]) is int)
    if name == "python":
        try:
            candidate = ast.dump(ast.parse(text, mode="eval"))
        except (ValueError, SyntaxError, RecursionError):
            return False
        shapes = (f"[{square} for x in xs if {test}]"
                  for square in ("x*x", "x**2")
                  for test in ("x%2 == 0", "not x%2", "x&1 == 0", "not x&1"))
        return any(candidate == ast.dump(ast.parse(code, mode="eval")) for code in shapes)
    raise ValueError("unknown Muse question")


def run(model, chat, names, budget):
    for name in names:
        model.reset()
        result = chat.complete(model, [{"role": "user", "content": QUESTIONS[name]}],
                               budget, current_date="2026-12-28", reasoning_effort="low")
        message = result["message"]
        passed = (result["finish_reason"] == "stop" and grade(name, message["content"])
                  and not message.get("tool_calls"))
        yield {"case": name, "passed": passed, "answer": message["content"],
               "finish_reason": result["finish_reason"], "usage": result["usage"],
               "memory": model.memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cases", nargs="+", choices=QUESTIONS, default=list(QUESTIONS))
    parser.add_argument("--budget", type=int, default=256)
    add_inference_options(parser)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("expected a positive generation budget")
    with open_pack(args.model) as pack, tempfile.TemporaryDirectory() as work:
        chat = MuseChat(pack.metadata)
        runner = build_muse_runner(work, compiler=compiler_command(args.compiler))
        with MetalMuse(pack, runner, 512 + args.budget, batch_size=args.batch_size, kv_dtype=args.kv_dtype) as model:
            success = True
            for result in run(model, chat, args.cases, args.budget):
                print(json.dumps(result, ensure_ascii=False), flush=True)
                success &= result["passed"]
            if not success:
                raise SystemExit("one or more answers did not meet the strict checks")


if __name__ == "__main__":
    main()
