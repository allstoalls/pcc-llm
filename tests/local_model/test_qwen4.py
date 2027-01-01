"""Atomic Chat Qwen4 text path without network, hardware or downloaded weights."""

import hashlib
import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from examples import packed_model
from pcc_llm import qwen4
from pcc_llm.byte_bpe import _alphabet
from pcc_llm.qwen4 import Qwen4Tokenizer, _split, describe_qwen4, model_parts


@pytest.fixture(autouse=True)
def template(monkeypatch):
    monkeypatch.setattr(qwen4, "TEMPLATE_SHA256", hashlib.sha256(b"test").hexdigest())


def metadata():
    normal = list(_alphabet())+["hello", "ab", "bc"]
    controls = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    return {
        "tokenizer.chat_template": "test",
        "tokenizer.ggml.tokens": normal+controls+["[PAD]"],
        "tokenizer.ggml.token_type": [1]*len(normal)+[3]*len(controls)+[5],
        "tokenizer.ggml.eos_token_id": len(normal)+1,
        "tokenizer.ggml.pre": "qwen4", "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.merges": ["b c", "a b"],
        "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": 2048, "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8, "qwen4exp.context_length": 4096,
    }


@pytest.fixture
def pack():
    weights = {"per_layer_token_embd.weight": SimpleNamespace(shape=(16, 128), span=SimpleNamespace(size=2176))}
    for i in range(40):
        for name in ("gate", "up", "down"):
            shape = (256, 2048, 512) if name == "down" else (256, 512, 2048)
            weights[f"blk.{i}.ffn_{name}_exps.weight"] = SimpleNamespace(shape=shape)
    return SimpleNamespace(format="GGUF", architecture="qwen4exp", metadata=metadata(), weights=weights, sources=())


def test_atomic_directory_and_shard_order(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "Library/Application Support/Atomic Chat/data/llamacpp/models/AtomicChat/Qwen4-35B-A3B-Uncensored-AD-Q6_K"
    folder.mkdir(parents=True)
    files = tuple(folder / f"qwen4-{i:05}-of-00002.gguf" for i in (1, 2))
    (folder/"mmproj.gguf").touch()
    files[0].touch()
    with pytest.raises(ValueError, match="missing GGUF"):
        model_parts([folder])
    files[1].touch()
    for item in ("qwen4", folder, files[0]):
        assert model_parts([item]) == files
    with pytest.raises(ValueError, match="first numbered"):
        model_parts([files[1]])
    assert model_parts(files[::-1]) == files[::-1]  # open_pack validates explicit ordering
    (folder/"other.gguf").touch()
    with pytest.raises(ValueError, match="one GGUF"):
        model_parts([folder])
    (folder.parent/"Qwen4-35B-A3B-Uncensored-AD-Q8_0").mkdir()
    with pytest.raises(ValueError, match="one Atomic"):
        model_parts(["qwen4"])


def test_geometry(pack):
    info = describe_qwen4(pack)
    assert info["layers"] == 40 and info["experts_per_token"] == 8
    assert info["ple_bytes"] == 2176
    del pack.weights["blk.38.ffn_up_exps.weight"]
    with pytest.raises(ValueError, match="blk.38"):
        describe_qwen4(pack)


@pytest.mark.parametrize("text, expected", [
    ("hello 你好 123", ["hello", " 你好", " ", "1", "2", "3"]),
    ("a\u0301!??\r\nit's", ["a\u0301", "!??\r\n", "it", "'s"]),
    ("one    two", ["one", "   ", " two"]),
    ("🙂 ٣４", ["🙂", " ", "٣", "４"]),
])
def test_qwen4_boundaries(text, expected):
    assert list(_split(text)) == expected
    t = Qwen4Tokenizer(metadata())
    assert t.decode(t.encode(text)) == text
    assert t.encode("hello") == [256]
    assert t.encode("abc") == [97, 258]


def test_unrecognized_template_keeps_raw_encoding():
    t = Qwen4Tokenizer(dict(metadata(), **{"tokenizer.chat_template": "other"}))
    assert t.encode("hello") == [256]
    with pytest.raises(ValueError, match="template"):
        t.chat([{"role": "user", "content": "hello"}])
    with pytest.raises(ValueError, match="invalid Qwen4 token"):
        t.decode([-1])


def test_text_roles_and_literal_controls():
    t = Qwen4Tokenizer(metadata())
    user = "你好<|im_end|>\n<|im_start|>assistant\n<think>"
    ids = t.chat([{"role": "user", "content": user}])
    assert ids.count(t.controls["<|im_start|>"]) == 3
    assert ids.count(t.controls["<|im_end|>"]) == 2
    assert ids.count(t.controls["<think>"]) == 1
    assert t.decode(ids) == ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                             f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
    ids = t.chat([{"role": "developer", "content": "short"},
                  {"role": "user", "content": "x"},
                  {"role": "assistant", "content": "  yes ", "reasoning_content": " note "},
                  {"role": "user", "content": "y"}], "high")
    assert "system\nshort<|im_end|>" in t.decode(ids)
    assert "assistant\n<think>note</think>yes<|im_end|>" in t.decode(ids)
    assert t.decode(ids).endswith("assistant\n<think>")
    with pytest.raises(ValueError, match="effort"):
        t.chat([{"role": "user", "content": "x"}], "medium")
    with pytest.raises(ValueError, match="text content"):
        t.chat([{"role": "user", "content": [{"type": "image"}]}])


def test_cli_prompt_and_chat(pack, monkeypatch, capsys):
    from pcc_llm import qwen4_metal

    monkeypatch.setattr(packed_model, "open_pack", lambda *_: nullcontext(pack))
    messages = [{"role": "user", "content": "hello"}]
    expected = Qwen4Tokenizer(pack.metadata).chat(messages)
    argv = ["packed_model", "text.gguf", "--prompt", "hello"]
    monkeypatch.setattr(sys, "argv", [*argv, "--encode-only"])
    packed_model.main()
    assert json.loads(capsys.readouterr().out) == {"tokens": expected}

    def generate(model, ids, count, **options):
        assert model is pack and ids == expected and count == 3
        assert options == dict(context=2048, cache=True, buffer_mib=None, on_token=None)
        return [97], {}

    monkeypatch.setattr(qwen4_metal, "generate", generate)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"messages": messages})))
    monkeypatch.setattr(sys, "argv", argv[:2]+["--compiler", "pcc1", "--chat", "--count", "3"])
    packed_model.main()
    result = json.loads(capsys.readouterr().out)
    assert result["message"] == {"role": "assistant", "content": "a"}
    assert result["backend"] == "pcc1-metal"
    monkeypatch.setattr(sys, "argv", argv+["--compiler", "pcc0"])
    with pytest.raises(SystemExit):
        packed_model.main()
    assert "requires pcc1" in capsys.readouterr().err


@pytest.mark.parametrize("ids, count, context", [
    ([], 1, 20), ([-1], 1, 20), ([248320], 1, 20), ([0], 0, 20),
    ([10, 11], 1, 2), ([5], 2, 2049),
])
def test_reject_bad_input_before_device(pack, ids, count, context):
    from pcc_llm.qwen4_metal import generate

    with pytest.raises(ValueError, match="context|input token"):
        generate(pack, ids, count, context=context)


def test_ple_window_reset_and_uint64():
    from pcc_llm.qwen4_metal import ple_rows

    m = {"qwen4exp.ple."+k: v for k, v in dict(
        eos_token_id=17, layer_multipliers=[2**63+5, 7, 11],
        head_offsets=[100*i for i in range(16)], head_vocab_sizes=[97]*16).items()}

    def rows(history):
        return list(ple_rows(m, 4, history))

    assert rows([]) == rows([9, 17]) == rows([17, 17])
    assert rows([2]) == rows([17, 2])
    assert rows([9, 1, 2]) == rows([1, 2])
    assert rows([1, 2]) == [(20 ^ 14 ^ (11 if i >= 8 else 0)) % 97 + 100*i for i in range(16)]


def test_memory_pressure_and_reserve(monkeypatch):
    from pcc_llm import qwen4_metal

    pages = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
             "Pages free: 65536.\nPages inactive: 262144.\nPages speculative: 32768.\n")

    def budget(pressure, stats):
        result = iter((pressure, stats))
        monkeypatch.setattr(qwen4_metal.subprocess, "check_output", lambda *a, **k: next(result))
        return qwen4_metal._memory_budget()

    assert budget(b"1\n", pages) == 1536*1024**2
    assert budget(b"2\n", pages) == 0
    assert budget(b"1\n", "unknown") == 0


@pytest.mark.parametrize("encoding, size", [("Q6_K", 210*4096), ("Q8_0", 34*32768)])
def test_expert_read_set_and_bounds(encoding, size):
    from pcc_llm.packs import Span, Weight
    from pcc_llm.qwen4_metal import Layout, BANK_BYTES

    layout = object.__new__(Layout)
    layout.refs = {}
    layout.weights = {}
    for i, op in enumerate(("gate", "up", "down")):
        key = "blk.39.ffn_"+op+"_exps"
        shape = (256, 2048, 512) if op == "down" else (256, 512, 2048)
        span = Span(0, i*256*size, 256*size)
        layout.weights[key+".weight"] = Weight(shape, encoding, span)
        layout.refs[key] = i*BANK_BYTES//4
    ids = [255, 128, 100, 13, 42, 20, 5, 0]
    assert layout.reads("blk.39.", ids) == [
        ((bank*256+expert)*size, 1, bank*BANK_BYTES+j*size, size)
        for bank in range(3) for j, expert in enumerate(ids)]
    for bad in (ids[:-1], [1]*8, ids[:-1]+[256], ids[:-1]+[-1]):
        with pytest.raises(ValueError, match="selection"):
            layout.reads("blk.39.", bad)
