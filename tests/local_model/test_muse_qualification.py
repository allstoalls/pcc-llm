"""Offline model acquisition, grading and per-position verification contracts."""

import argparse
import hashlib
import io
import json
import math
import struct
import sys
from types import SimpleNamespace

import pytest

from pcc_llm.muse_options import add_inference_options, compiler_command
from scripts import muse_model as downloader
from scripts.check_muse_answers import grade, run
from scripts.measure_muse_chat import intervals, measure, peak_footprint, strata_runs, trajectory
from scripts.verify_muse_sequence import compare, read_header, score


def test_packed_model_compiler_help():
    parser = argparse.ArgumentParser()
    add_inference_options(parser, flash=True)
    help_text = " ".join(parser.format_help().split())
    assert "Muse accepts pcc1, pcc0" in help_text
    assert "Flash requires pcc1" in help_text
    assert parser.parse_args([]).compiler == "pcc1"


def test_muse_metal_defaults_and_overrides():
    parser = argparse.ArgumentParser()
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--strata")
    add_inference_options(parser, engine=engines)
    opts = parser.parse_args([])
    assert compiler_command(opts.compiler) == ["pcc1"]
    assert (opts.batch_size, opts.kv_dtype) == (64, "f16")
    opts = parser.parse_args(["--compiler", "pcc0", "--batch-size", "8", "--kv-dtype", "f32"])
    assert compiler_command(opts.compiler) == [sys.executable, "-m", "pcc"]
    assert (opts.batch_size, opts.kv_dtype) == (8, "f32")
    assert compiler_command("/custom/bin/pcc1") == ["/custom/bin/pcc1"]
    assert parser.parse_args(["--strata", "glimmer"]).strata == "glimmer"
    with pytest.raises(SystemExit):
        parser.parse_args(["--compiler", "pcc0", "--strata", "glimmer"])


@pytest.mark.parametrize("extra, effort", [
    (["--prompt", "Hello"], "low"),
    (["--prompt", "Hello", "--reasoning-effort", "high"], "high"),
    (["--chat"], None),
])
def test_pack_prompt_effort_preserves_structured_requests(monkeypatch, extra, effort):
    from contextlib import nullcontext

    from examples import packed_model
    from pcc_llm import muse_chat

    requests = []

    def encode(**request):
        requests.append(request)
        return [1]

    chat = SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=4), encode_chat=encode)
    pack = SimpleNamespace(architecture="muse-glimmer", metadata={})
    monkeypatch.setattr(muse_chat, "MuseChat", lambda _: chat)
    monkeypatch.setattr(packed_model, "open_pack", lambda _: nullcontext(pack))
    monkeypatch.setattr(packed_model, "describe", lambda _: {"vocab": 4})
    monkeypatch.setattr(sys, "argv", ["packed_model", "local.gguf", "--encode-only", *extra])
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"messages":[{"role":"user","content":"Hello"}]}'))
    packed_model.main()
    expected = {"messages": [{"role": "user", "content": "Hello"}]}
    if effort is not None:
        expected["reasoning_effort"] = effort
    assert requests == [expected]


def test_contiguous_decode_intervals():
    assert intervals([], 20) == []
    assert intervals([100_000_000, 150_000_000, 50_000_000], 2) == [
        {"first_step": 1, "steps": 2, "tokens_per_second": 8.0},
        {"first_step": 3, "steps": 1, "tokens_per_second": 20.0},
    ]
    for samples, width in (([0], 1), ([1], 0)):
        with pytest.raises(ValueError):
            intervals(samples, width)


def test_engine_peak_uses_footprint_not_rss(tmp_path):
    stats = tmp_path/"engine.time"
    stats.write_text("     123  maximum resident set size\n")
    with pytest.raises(RuntimeError, match="footprint"):
        peak_footprint(stats)
    stats.write_text("     123  maximum resident set size\n     456  peak memory footprint\n")
    assert peak_footprint(stats) == 456


def test_natural_chat_measurement():
    warmups = []
    resets = []
    model = SimpleNamespace(
        plan=SimpleNamespace(context=12, batch_size=2), reset=lambda: resets.append(1),
        generate=lambda ids, count: warmups.append((ids, count)), reused=0,
        step_ns=[10, 20, 30], last_generation={"decode_positions": 3},
        memory=lambda: {"peak": 100}, trajectory="same",
    )

    def complete(engine, prompt, count):
        assert engine is model and prompt == [1, 2, 3] and count == 6
        return {"finish_reason": "stop"}

    chat = SimpleNamespace(complete_prompt=complete)
    runs = measure(chat, model, [1, 2, 3], 6, 2, 2)
    first = next(runs)
    assert warmups == [([1, 2], 3)] and len(resets) == 2
    assert first["finish_reason"] == "stop" and first["intervals"][-1]["steps"] == 1
    model.trajectory = "changed"
    with pytest.raises(RuntimeError, match="trajectory"):
        next(runs)
    model.reused = 1
    with pytest.raises(RuntimeError, match="inconsistent"):
        next(measure(chat, model, [1, 2, 3], 6, 1, 2))
    with pytest.raises(ValueError):
        next(measure(chat, model, [1, 2, 3], 10, 1, 2))


def test_strata_chat_uses_identical_ids_without_prefix_reuse(monkeypatch):
    prompt = list(range(80))
    args = SimpleNamespace(strata="strata-glimmer", model="local.gguf", kv_dtype="f16",
                           batch_size=64, context=128, repeats=1, count=8)
    answer = {"n": 80, "ids": [8, 9, 10], "seconds": 0.25, "pp_s": 0.5, "cached_tokens": 0}

    def run_cli(command, **kwargs):
        assert command[:2] == ["meter", "strata-glimmer"]
        assert command[command.index("--suffix")+1] == "0"
        assert command[command.index("--kv-swa")+1] == "fp16"
        warmup, actual = map(json.loads, kwargs["input"].splitlines())
        assert warmup["ids"] == prompt[:64]
        assert actual == {"ids": prompt, "temperature": 0, "reuse": False, "max_tokens": 8}
        return SimpleNamespace(stdout="\n".join(map(json.dumps, [{"ready": True}, {"ids": [5]}, answer])))

    monkeypatch.setattr("scripts.measure_muse_chat.subprocess.run", run_cli)
    chat = SimpleNamespace(response=lambda ids: {"content": "ok"})
    result, = strata_runs(chat, prompt, args, prefix=["meter"])
    assert result["timing"]["prefill_tokens_per_second"] == 160
    assert result["timing"]["decode_tokens_per_second"] == 8
    assert result["trajectory_sha256"] == trajectory(answer["ids"])
    assert "ids" not in result
    answer["cached_tokens"] = 1
    with pytest.raises(RuntimeError, match="cached"):
        list(strata_runs(chat, prompt, args, prefix=["meter"]))
    args.kv_dtype = "f32"
    with pytest.raises(ValueError, match="f16"):
        list(strata_runs(chat, prompt, args))


@pytest.fixture
def download(monkeypatch):
    data = b"complete GGUF sample"
    monkeypatch.setattr(downloader, "SIZE", len(data))
    monkeypatch.setattr(downloader, "BLOCK", 5)
    monkeypatch.setattr(downloader, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(downloader, "FILENAME", "model.gguf")
    return data


def test_resume_revalidates_ranges(tmp_path, monkeypatch, download):
    seen = []

    def fetch(start, length):
        seen.append(start)
        return download[start:start+length]

    part = tmp_path / "model.gguf.part"
    log = tmp_path / "model.gguf.ranges"
    part.write_bytes(download[:5]+b"wrong")
    log.write_text("".join(f"{p} {hashlib.sha256(download[p:p+5]).hexdigest()}\n" for p in [0, 5]))
    monkeypatch.setattr(downloader, "_range", fetch)
    path = downloader.fetch(tmp_path, workers=2)
    assert sorted(seen) == [5, 10, 15]
    assert path.read_bytes() == download and not part.exists() and not log.exists()
    seen.clear()
    assert downloader.fetch(tmp_path) == path and not seen
    path.write_bytes(b"x"*len(download))
    with pytest.raises(ValueError, match="SHA-256"):
        downloader.fetch(tmp_path)
    assert not seen and path.read_bytes() == b"x"*len(download)


def test_bad_digest_not_published(tmp_path, monkeypatch, download):
    monkeypatch.setattr(downloader, "_range", lambda start, length: b"_" * length)
    with pytest.raises(ValueError, match="SHA-256"):
        downloader.fetch(tmp_path)
    assert not (tmp_path / "model.gguf").exists()
    assert not (tmp_path / "model.gguf.ranges").read_text()
    monkeypatch.setattr(downloader, "_range", lambda start, length: download[start:start+length])
    assert downloader.fetch(tmp_path).read_bytes() == download


@pytest.mark.parametrize("code, bounds", [(200, "bytes 0-4/20"), (206, "bytes 5-9/20"), (206, "bytes 0-4/99")])
def test_wrong_http_range(monkeypatch, download, code, bounds):
    response = io.BytesIO(download[:5])
    response.status = code
    response.headers = {"Content-Range": bounds}
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="byte range"):
        downloader._range(0, 5)


@pytest.mark.parametrize("name,answer,ok", [
    ("arithmetic", "391\n", True),
    ("arithmetic", "The answer is 391.", False),
    ("fact", "Tokyo", True),
    ("fact", "Tokyo.", False),
    ("extraction", '{"quantity":3,"id":"A17","total":36}', True),
    ("extraction", '{"quantity":3.0,"id":"A17","total":36}', False),
    ("extraction", '{"quantity":1,"quantity":3,"id":"A17","total":36}', False),
    ("extraction", "[]", False),
    ("python", "[x ** 2 for x in xs if x % 2 == 0]", True),
    ("python", "[x * x for x in xs if x % 2]", False),
    ("python", "print(7)", False),
    ("python", "not code!", False),
])
def test_strict_grading(name, answer, ok):
    assert grade(name, answer) is ok


def test_unfinished_answer_rejected():
    model = SimpleNamespace(reset=lambda: None, memory=dict)

    def complete(*args, **kwargs):
        return {"message": {"content": "391"}, "finish_reason": "length", "usage": {}}

    reply, = run(model, SimpleNamespace(complete=complete), ["arithmetic"], 16)
    assert not reply["passed"]


def test_token_rank_ties_and_shift():
    assert score([2, 2, 1], 1)["rank"] == 2
    assert score([0, 0, 0], 2)["nll"] == pytest.approx(math.log(3))
    assert score([1, 3, 2], None) == {"choice": 1}
    data = struct.pack("<6f", 0, 1, 2, 4, 3, 2)
    model = SimpleNamespace(step=lambda t, **kw: (2, [0, 1, 2]) if t == 1 else (0, [4, 3, 2]))
    result = compare(model, [1, 2], 3, io.BytesIO(data), 0)
    assert result["top1"] == result["reference_agreement"] == 2
    assert result["compared_logits"] == 6
    assert [r["logits_sha256"] for r in result["rows"]] == [
        hashlib.sha256(data[:12]).hexdigest(), hashlib.sha256(data[12:]).hexdigest(),
    ]
    # A different reference must not change the digest of the GPU row.
    other = compare(model, [1, 2], 3, io.BytesIO(struct.pack("<f", 0.1) + data[4:]))
    assert other["rows"][0]["logits_sha256"] == result["rows"][0]["logits_sha256"]
    assert result["max_absolute_error"] == 0
    assert compare(model, [1, 2], 3, io.BytesIO(data))["scored_targets"] == 1
    for raw in (data[:-1], data+b"x", struct.pack("<f", math.nan)+data[4:]):
        with pytest.raises(ValueError):
            compare(model, [1, 2], 3, io.BytesIO(raw))


def test_reference_metadata():
    pack = SimpleNamespace(weights={"output.weight": SimpleNamespace(shape=(3, 2))},
                           sources=[SimpleNamespace(size=16)], metadata={"muse-glimmer.block_count": 2})
    info = {"vocab": 3, "layers": 2, "model_bytes": 16, "tokens": [0, 1, 2]}

    def header(**kwargs):
        return read_header(io.BytesIO(json.dumps({**info, **kwargs}).encode()), pack)

    assert header() == ([0, 1, 2], 3)
    for changes in ({"vocab": 4}, {"layers": 1}, {"tokens": [3]}, {"tokens": [False]}):
        with pytest.raises(ValueError):
            header(**changes)
