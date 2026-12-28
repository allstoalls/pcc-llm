"""One hundred named offline comparisons against Transformers' fast tokenizer.

Run as a module with the two pinned tokenizer files.
The reference library is a development dependency. It never loads weights,
runs model code or fetches assets. Each line reports one independent case.
"""

from __future__ import annotations

import random
import sys

from pcc_llm.coder_tokenizer import load_tokenizer


TEXT = [
    ("empty", ""), ("one-byte", "a"), ("space", " "), ("leading", "  return x"),
    ("trailing", "return x  "), ("tabs", "\t\t\tdef\tfoo():\t"), ("line-feed", "a\nb\n"),
    ("carriage-return", "a\rb"), ("windows-lines", "a\r\nb\r\n"), ("blank-lines", "\n\n\n"),
    ("no-break", "x\u00a0y"), ("thin-space", "\u2009a\u2009!"), ("full-space", "中　文"),
    ("line-separator", "\u2028ab\u2029"), ("controls", "\x00\x01\x1c!\x7f"),
    ("punctuation", "punct...!?__"), ("digit-run", "01234567890123456789"),
    ("unicode-numeric", "Ⅻ１２٣¼²②"), ("scientific", "-1.032e-19 + 0xDEADBEEF"),
    ("urls", "https://host.test/a?q=abc&x=1#here"), ("email", "foo+bar@example.org"),
    ("english", "Once upon a time"), ("contractions", "I'll don't they'd we're"),
    ("chinese", "写一个返回最大值的函数。"), ("chinese-latin", "中文Abc漢字def"),
    ("boundaries", "\u07ff\u0800\u4e00\u9fa5\u9fa6\uabff\uac00\ud7a3"),
    ("korean", "한글_알파"), ("japanese", "次のコードを修正する。"), ("greek", "αβγ δΣ"),
    ("cyrillic", "Исправьте ошибку"), ("arabic", "مرحبا بالعالم ٣٫١٤"),
    ("devanagari", "नमस्ते दुनिया"), ("thai", "สวัสดี"), ("hebrew", "שלום עולם"),
    ("latin-nfc", "café"), ("latin-nfd", "cafe\u0301"), ("emoji", "👋🏽 💻🌐"),
    ("zwj", "👩‍💻👨‍👩‍👦"), ("flags", "🇨🇳🇬🇧"), ("variation", "♥️♥︎"),
    ("four-byte", "𠮷𝕏𠀀"), ("added-byte-literals", "õ÷ÁýÀÿøúþüùöû"),
    ("python", "def f(x: int) -> int:\n    return x ** 2\n"),
    ("rust", "fn main() { println!(\"你好\"); }"),
    ("js", "const add = (a, b) => a + b;"), ("sql", "SELECT * FROM t WHERE id=42;"),
    ("json", '{"x":[true,null,3],"a":"中文"}'), ("markdown", "```py\nprint('a')\n```"),
    ("diff", "@@ -1,1 +1,1 @@\n-a\n+b\n"), ("paths", "src/a_b.py:10:5 C:\\Temp\\foo"),
    ("indented", " " * 129 + "x"), ("punctuation-run", "!?" * 513),
    ("long-word", "abracadabra" * 513), ("long-comment", "// abc 123 注释\n" * 257),
    ("overlap", "aaaaaaaaaaaaa"), ("rank-order", "the the there hence"),
    ("hex", "0xff0000 0b1101"), ("astral-surround", "x🧑🏾‍🔬.y"),
    ("unicode-max", "A\U0010ffffB"), ("regex", r"^\w+(?:-\d+)?$"),
]

DIALOGS = [
    ("hello", [("user", "Hello")]),
    ("empty-user", [("user", "")]),
    ("system-only", [("system", "short")]),
    ("empty-system", [("system", ""), ("user", "hi")]),
    ("explicit-system", [("system", "You write code."), ("user", "x")]),
    ("system-newline", [("system", "You write code.\n"), ("user", "x")]),
    ("later-system", [("user", "a"), ("system", "b")]),
    ("two-systems", [("system", "a"), ("system", "b"), ("user", "c")]),
    ("assistant-only", [("assistant", "OK")]),
    ("empty-assistant", [("user", "a"), ("assistant", ""), ("user", "b")]),
    ("history", [("user", "a"), ("assistant", "b"), ("user", "c")]),
    ("ends-in-answer", [("user", "sum"), ("assistant", "42")]),
    ("two-users", [("user", "a"), ("user", "b")]),
    ("two-answers", [("assistant", "a"), ("assistant", "b")]),
    ("mixed-history", [("system", "编程"), ("user", "λ?"), ("assistant", "函数"), ("user", "用 Python")]),
    ("verbatim", [("user", "  one\r\ntwo \t ")]),
    ("code-block", [("user", "```\nprint(1)\n```"), ("assistant", "1")]),
    ("empty-lines", [("assistant", "\n\n"), ("user", "\n")]),
    ("template-looking", [("user", "{{ bos_token }} {% endfor %}")]),
    ("long-history", [("user", "input"), ("assistant", "output")] * 32 + [("user", "next")]),
]


def verify(directory: str) -> None:
    import tokenizers
    import transformers

    ours = load_tokenizer(directory)
    reference = transformers.AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False,
    )
    assert reference.is_fast and len(reference) == ours.vocab_size
    print(f"Transformers {transformers.__version__}, tokenizers {tokenizers.__version__}, {ours.digest}")
    results = []

    def record(kind, name, n):
        label = f"{kind}/{name}"
        assert label not in results
        results.append(label)
        print(f"{len(results):03d} PASS {label} ({n} tokens)")

    def compare(name, text):
        ids = ours.encode(text)
        assert ids == reference.encode(text), name
        assert ours.encode(text, False) == reference.encode(text, add_special_tokens=False), name
        for skip in (False, True):
            assert ours.decode_text(ids, skip) == reference.decode(ids, skip_special_tokens=skip), name
        record("text", name, len(ids))

    for name, text in TEXT:
        compare(name, text)
    for token in range(32013, 32022):
        marker = reference.convert_ids_to_tokens(token)
        compare(f"added-{token}", "left" + marker * 2 + "right")
    compare("fim", "<｜fim▁begin｜>def f(x):<｜fim▁hole｜>return x<｜fim▁end｜>")

    for name, turns in DIALOGS:
        messages = [dict(role=role, content=text) for role, text in turns]
        for generate in (False, True):
            kwargs = dict(add_generation_prompt=generate)
            text = reference.apply_chat_template(messages, tokenize=False, **kwargs)
            ids = reference.apply_chat_template(messages, tokenize=True, **kwargs)
            assert ours.render_chat(messages, generate) == text, name
            assert ours.encode_chat(messages, generate) == ids, name
            actual, history = ours.prepare_chat(ours.chat_segments(messages, generate))
            assert actual == ids, name
            ours.remember_chat(history)
        record("dialog", name, len(ids))

    alphabet = "abZ中 、🔥≠한_.!\t\r\n0123456Ⅳーô우ü✕①¼\0☀\u0301\u3000\u2028👨‍👦\u00a0[]!?\x1c>，。"
    for seed in range(10):
        rng = random.Random(seed)
        count = 0
        for _ in range(100):
            text = "".join(rng.choices(alphabet, k=rng.randint(1, 160)))
            ids = ours.encode(text)
            assert ids == reference.encode(text), (seed, text)
            assert ours.decode_text(ids) == reference.decode(ids), (seed, text)
            count += len(ids)
        record("random", f"seed-{seed}", count)
    assert len(results) == 100, len(results)
    print("100 comparisons passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise ValueError("expected the directory containing the pinned tokenizer pair")
    verify(sys.argv[1])
