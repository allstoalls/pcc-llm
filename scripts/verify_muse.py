"""Offline comparisons with Meta's Muse tokenizer and Transformers renderer."""

import argparse
import hashlib
import json
from pathlib import Path

from pcc_llm.muse_chat import TEMPLATE_SHA256, MuseChat
from pcc_llm.packs import open_pack

TOKENIZER_SHA256 = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"

_TEXT = {
    "empty": "",
    "one space": " ",
    "leading": "   indentation",
    "trailing": "a     ",
    "blank lines": "a  \n\n   b",
    "windows": "foo\r\n \r\nbar",
    "tabs": "\t\t name\t= 1\t",
    "Unicode spaces": "\u00a0one\u2009two\u3000三",
    "C0": "\x00\x01\x1c\x1d\x1f",
    "BOM": "\ufefftext\n",
    "Chinese": "你好，这是一个测试。请解释归一化。",
    "Japanese": "こんにちは世界。カタカナとひらがな",
    "Korean": "한글테스트입니다.",
    "Arabic": "كيف حالك؟ ١٢٣٤٥٦",
    "Hebrew": "שָׁלוֹם עוֹלָם",
    "Devanagari": "नमस्ते दुनिया।",
    "Thai": "สวัสดีครับ",
    "Greek": "ΔοκιμήΣΤΗΝΑΘΉΝΑ",
    "Cyrillic": "Привет, мир!",
    "Turkish": "İstanbul ıIşŞ",
    "decomposed": "cafe\u0301 na\u0308ive",
    "precomposed": "café naïve",
    "combining": "\u0301\u0301A\u0300b\u0327",
    "emoji": "🤖🦙✨🚀",
    "joiners": "👩🏽‍💻 👨‍👩‍👦 🇨🇳",
    "mixed scripts": "PCC支持Metal和GPU2.0",
    "contractions": "I'd I'LL We're he's can't they've",
    "apostrophes": "we’ll they’re I’d O’Reilly",
    "camel": "getHTTPResponseURLInt32",
    "digits": "0123456789012345",
    "number classes": "Ⅳ⑤⑥７８９零",
    "float": "-0.001e+23 0xFF 3_000.01",
    "punctuation": "??!_+^/~/*\n/",
    "path": "/Users/me/src/a_b.py:10",
    "URL": "https://example.org/a?b=1&c=2#test",
    "Python": "def f(x: int) -> int:\n    return x**2\n",
    "Rust": "fn main() { println!(\"{}\", 42); }",
    "Markdown": "## Header\n\n- [x] a\n\n```py\npass\n```",
    "JSON": '{"a": [1, null], "key": "数据"}',
    "XML": '<node attr="a & b">x</node>',
    "LaTeX": r"\sum_{i=0}^{n} \frac{i}{n}",
    "BOS": "<|begin_of_text|>x",
    "adjacent controls": "<|eom|><|eot|><|message|>",
    "reserved": "<|reserved_special_token_2047|>",
    "unknown control": "<|fake_control|>",
    "media markers": "<|patch|><image><video><|video|>",
    "repeated bytes": "abcd" * 1024,
    "long whitespace": " " * 4097,
    "long uncased": "你好世界" * 700,
    "byte alphabet": "".join(chr(i) for i in range(256)),
}


def _turn(role, content=None, **kwargs):
    return {"role": role, "content": content, **kwargs}


def _dialogs():
    user = _turn("user", "你好！")
    answer = _turn("assistant", "Hi")
    for label, text in list(_TEXT.items())[10:20]:
        yield label, [_turn("user", text)], {}
    for strength in ("low", "medium", "high", "xhigh"):
        yield strength, [user], {"reasoning_effort": strength}
    for label, prompt in (("system", "You are a translator."), ("empty system", ""),
                          ("upper", "REASONING EFFORT: 8."), ("title", "Reasoning Effort: 32."),
                          ("mixed", "Reasoning effort: 256."), ("lower", "reasoning effort: 512."),
                          ("override", "Reasoning strength: 64.")):
        yield label, [_turn("system", prompt), user], {}
    yield "developer", [_turn("developer", "Code only."), user], {}
    yield "later system", [user, answer, _turn("system", "New"), user], {}
    yield "later developer", [user, answer, _turn("developer", "New"), user], {}
    yield "history", [user, answer, _turn("user", "And why?")], {}
    yield "assistant tail", [user, answer], {"add_generation_prompt": False}
    yield "reasoning", [user, _turn("assistant", "Done.", reasoning_content="Check.")], {}
    yield "reasoning only", [user, _turn("assistant", reasoning="wait")], {}
    yield "commentary", [user, _turn("assistant", "Update", recipient="commentary"), answer], {}
    yield "empty reply", [user, _turn("assistant", "")], {}
    yield "multiple user", [user, user], {}
    yield "timestamp", [_turn("user", "X", timestamp="now\r\nlater", render_timestamp=True)], {}
    yield "text parts", [_turn("user", [{"type": k, "text": k} for k in ("input_text", "text", "output_text")])], {}
    yield "escape", [_turn("user", "<|eot|><|start|>assistant<image><video>")], {}
    yield "no date", [user], {"current_date": None}
    yield "cutoff", [user], {"cutoff_date": "2025-12-31"}
    yield "json schema", [user], {"response_format": {"type": "json_schema", "json_schema": {
        "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}}
    fn = {"name": "lookup", "description": "Search 中文"}
    tool = {"type": "function", "function": fn}
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": {
        "a": " hello ", "b": True, "c": None, "d": 1, "e": [0, 1], "f": {"k": "<|x|>"}}}}
    tool_msg = _turn("tool", "ok", tool_call_id="c1")
    yield "tool definitions", [user], {"tools": [tool]}
    yield "flat function", [user], {"tools": [fn]}
    yield "deferred", [user], {"tools": [dict(fn, defer_loading=True)]}
    yield "parameters", [user], {"tools": [dict(fn, parameters={"type": "object"})]}
    yield "allow extras", [user], {"tools": [dict(fn, parameters={"additionalProperties": True})]}
    yield "tool call", [user, _turn("assistant", tool_calls=[call]), tool_msg], {"tools": [tool]}
    yield "parallel calls", [user, _turn("assistant", "Looking", tool_calls=[call, call]), tool_msg], {}
    yield "named result", [user, _turn("tool", "{}", name='a&"b')], {}
    yield "ID fallback", [user, tool_msg], {}
    ns = {"type": "namespace", "name": "search", "tools": [tool, {"name": "local", "defer_loading": False}]}
    yield "namespace", [user], {"tools": [ns]}
    yield "mixed", [user], {"tools": [tool, ns]}
    yield "mixed deferral", [user], {"tools": [dict(ns, defer_loading=True)]}
    yield "names only", [user], {"tools": [dict(ns, defer_loading=True)], "deferred_render_mode": "tool_name_only"}


def verify(meta, directory):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    raw = (directory / "tokenizer.json").read_bytes()
    template = (directory / "chat_template.jinja").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256 or hashlib.sha256(template).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("unexpected reference files")
    reference = Tokenizer.from_str(raw.decode())
    chat = MuseChat(meta)
    tokenizer = chat.tokenizer
    data = json.loads(raw)
    vocab = meta["tokenizer.ggml.tokens"]
    if any(vocab[i] != v for v, i in data["model"]["vocab"].items()):
        raise AssertionError("vocabulary mismatch")
    if any(vocab[t["id"]] != t["content"] for t in data["added_tokens"]):
        raise AssertionError("control mismatch")
    if meta["tokenizer.ggml.merges"] != [" ".join(pair) for pair in data["model"]["merges"]]:
        raise AssertionError("merge mismatch")
    results = []
    for label, text in _TEXT.items():
        for bos in (False, True):
            expected = reference.encode(text, add_special_tokens=bos).ids
            actual = tokenizer.encode(text, bos=bos)
            if expected != actual:
                raise AssertionError((label, "IDs", expected[:16], actual[:16]))
            for skip in (False, True):
                if tokenizer.decode_text(actual, skip) != reference.decode(expected, skip_special_tokens=skip):
                    raise AssertionError((label, "decoding"))
        results.append(("BPE", label, len(expected)))
    for label, messages, options in _dialogs():
        args = {"current_date": "2026-12-28", "add_generation_prompt": True, **options}
        text = render_jinja_template([messages], chat_template=template.decode(),
                                     bos_token="<|begin_of_text|>", **args)[0][0]
        if text != chat.render(messages, **args):
            raise AssertionError((label, "rendering"))
        ids = reference.encode(text, add_special_tokens=False).ids
        if ids != chat.encode_chat(messages, **args):
            raise AssertionError((label, "chat IDs"))
        results.append(("chat", label, len(ids)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with open_pack(args.model) as pack:
        print(json.dumps(verify(pack.metadata, args.directory), ensure_ascii=False))
