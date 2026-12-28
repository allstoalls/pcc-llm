"""Run the actual launch sequence using PCC's test-only Python lane simulator.

The reference is a separate forward pass over the same checkpoint. This
host check exercises cache writes, reductions and readbacks, not a Metal
device. The bf16 marker selects the PCC source checkout with these helpers.
"""

import inspect
import json
from pathlib import Path
import struct

import pytest

from pcc import gpu
from pcc_llm import coder_engine, coder_oracle, coder_weights, deepseek_coder, engine, llama2c, llama2c_oracle, trace
from scripts.coder_fixture import tiny_checkpoint

pytestmark = pytest.mark.bf16


class Buffer:
    def __init__(self, device, data, size):
        self.data = data
        self.size = size
        self.released = False
        self.device = device
        device.buffers.append(self)

    def release(self):
        assert not self.released
        self.released = True

    def read(self):
        assert not self.released
        self.device.reads += 1
        return self.data.tobytes()


class Mapping(Buffer):
    def __len__(self):
        return self.size

    def tensor(self, dtype, start, count):
        assert not self.released and start % 2 == 0
        width = 2 if dtype is gpu.bf16 else 4
        return self.device.tensor(dtype, self.data[start:start + width * count])


class HostLanes:
    def __init__(self):
        from tests.gpu_hardware import test_gpu_group_kernels as lanes
        from tests.gpu_hardware import test_gpu_kernel_launch as buffers

        self.lanes = lanes
        self.types = buffers
        kernels = [
            f for module in (engine, coder_weights, coder_engine)
            for f in vars(module).values() if hasattr(f, "__pcc_kernel_ir_entry__")
        ]
        source = "\n".join(inspect.getsource(f) for f in kernels)
        # GroupGpu has no BF16 marker. The buffer itself widens on each load.
        self.functions, self.gpu = lanes._group_kernels(source.replace("gpu.ptr_bf16", "object"))
        self.buffers = []
        self.reads = 0
        self.launches = []
        self.fail_alloc = None
        self.fail_launch = None

    def tensor(self, dtype, data):
        if dtype is gpu.bf16:
            values = self.types._Bf16Buffer(data)
        else:
            assert dtype is gpu.f32
            values = self.types._Array("f", data)
        return Buffer(self, values, len(data))

    def zeros(self, dtype, count):
        if len(self.buffers) == self.fail_alloc:
            raise MemoryError("allocation failed")
        return self.tensor(dtype, bytes(count * 4))

    def map_file(self, path):
        raw = Path(path).read_bytes()
        return Mapping(self, raw, len(raw))

    def launch(self, kernel, *args, count, group=1):
        assert all(not arg.released for arg in args if isinstance(arg, Buffer))
        name = kernel.__name__
        self.launches.append(name)
        if self.fail_launch == name:
            raise RuntimeError("interrupted kernel")
        buffers = [arg.data if isinstance(arg, Buffer) else arg for arg in args]
        grid, shape = self.lanes._dims(count), self.lanes._dims(group)
        for y in range(grid[1] // shape[1]):
            for x in range(grid[0] // shape[0]):
                failure = self.lanes._run_group(
                    self.functions[name], self.gpu, buffers, shape, (x, y, 0),
                )
                assert failure is None, (name, failure)


@pytest.fixture
def device(monkeypatch):
    runner = HostLanes()
    for name in ("tensor", "zeros", "map_file", "launch"):
        monkeypatch.setattr(gpu, name, getattr(runner, name))
    yield runner
    assert all(b.released for b in runner.buffers)


def _rows(values):
    return [struct.pack(f"<{len(row)}f", *row) for row in values]


def _reference(config, path, prompt, budget):
    with coder_oracle.open_oracle(config, path, 16) as model:
        tokens, rows = model.generate(prompt, len(prompt) + budget - 1)
        if tokens and tokens[-1] == model.stop_token:
            tokens.pop()
        return tokens, _rows(rows)


def test_full_forward_and_cached_branch_match_every_lane_row(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    e = coder_engine.CoderEngine(config, path, 16, record_logits=True)
    try:
        for prompt, reused in [([15, 3, 16, 6], 0), ([15, 3, 2], 2), ([15, 3, 2], 2)]:
            expected, rows = _reference(config, path, prompt, 3)
            before = e.counters()
            result = engine.engine_run(e, prompt, 3)
            assert result.tokens == expected
            assert e.rows == rows[reused:]
            assert e.counters().reused_tokens - before.reused_tokens == reused
            assert e.counters().positions == e.counters().logit_rows == device.reads
        with pytest.raises(engine.ContextExceeded):
            engine.engine_prefill(e, [15], 16)
        assert e.counters().context_refusals == 1
        assert e.counters().positions == device.reads
        assert e.plan.total_bytes == sum(b.size for b in device.buffers if not isinstance(b, Mapping)
                                         and not isinstance(b.data, device.types._Bf16Buffer)) + Path(path).stat().st_size
    finally:
        engine.engine_close(e)
        engine.engine_close(e)


def test_only_last_prompt_row_reaches_the_head(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    e = coder_engine.CoderEngine(config, path, 16)
    prompt = [15, 4, 16, 7, 11]
    try:
        expected, rows = _reference(config, path, prompt, 3)
        engine.engine_prefill(e, prompt, 3)
        assert device.launches.count("_project") == 7 * 2 * len(prompt) + 1
        assert device.reads == 1 and e._last == rows[len(prompt)-1] and not e.rows
        actual = []
        while (token := engine.engine_decode(e)) is not None:
            actual.append(token)
        assert actual == expected
        assert device.reads == len(rows) - len(prompt) + 1
        assert e.counters().positions == len(rows)
        engine.engine_prefill(e, prompt, 2)
        assert e.counters().reused_tokens == len(prompt) - 1
        assert engine.engine_decode(e, allowed=[1]) == 1
        assert engine.engine_decode(e, allowed=[16]) is None
        assert engine.engine_decode(e) is None
    finally:
        e.close()


def test_f32_llama_retains_its_output_and_stop_token(tmp_path, device):
    config = llama2c.Config(8, 16, 1, 2, 1, 18, 8, False)
    data = llama2c.synthetic_checkpoint(config, 42)
    path = tmp_path / "tiny.bin"
    path.write_bytes(data)
    prompt = [1, 3, 4]
    expected, rows = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES).generate(prompt, 4)
    e = engine.engine_open(str(path))
    try:
        got = engine.engine_run(e, prompt, 2)
        assert got.tokens == [t for t in expected if t != llama2c.BOS]
        assert e._last == _rows(rows)[-1]
        assert device.reads == len(rows) - 2
        assert device.launches.count("_matmul") == 7 * len(rows) + device.reads
        engine.engine_prefill(e, prompt, 1)
        assert engine.engine_decode(e, allowed=[1]) is None
    finally:
        e.close()


def test_cancelled_or_failed_prefill_reuses_only_completed_positions(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    e = coder_engine.CoderEngine(config, path, 16)
    prompt = [15, 2, 3, 6]
    try:
        with pytest.raises(engine.PrefillCancelled):
            engine.engine_prefill(e, prompt, 2, lambda: e.counters().positions == 2)
        assert device.reads == 0 and e.counters().positions == 2
        with pytest.raises(ValueError, match="no sequence"):
            engine.engine_decode(e)
        device.fail_launch = "_attention"
        with pytest.raises(RuntimeError, match="interrupted kernel"):
            engine.engine_prefill(e, [15, 2, 10], 2)
        assert e.counters().positions == 2
        device.fail_launch = None
        expected, _ = _reference(config, path, prompt, 2)
        assert engine.engine_run(e, prompt, 2).tokens == expected
        assert e.counters().reused_tokens == 4
    finally:
        e.close()


def test_traces_bind_config_checkpoint_and_window(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    e = coder_engine.CoderEngine(config, path, 8)
    try:
        recorded = engine.engine_run(e, [15, 3], 2)
        assert trace.trace_text(engine.engine_replay(e, recorded)) == trace.trace_text(recorded)
        assert recorded.identity.engine == coder_engine.CODER_REVISION
    finally:
        e.close()
    for change in ("window", "config", "weight"):
        cfg, model, _ = tiny_checkpoint(tmp_path)
        if change == "config":
            Path(cfg).write_text(json.dumps(dict(json.loads(Path(cfg).read_bytes()), rope_theta=5000)))
        if change == "weight":
            data = bytearray(Path(model).read_bytes())
            data[-1] ^= 1
            Path(model).write_bytes(data)
        other = coder_engine.CoderEngine(cfg, model, 9 if change == "window" else 8)
        try:
            with pytest.raises(trace.IdentityMismatch):
                engine.engine_replay(other, recorded)
            assert other.counters().positions == 0
        finally:
            other.close()


def test_fits_exactly_or_refuses_before_mapping(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    _, plan = deepseek_coder.plan_checkpoint(config, path, 16)
    assert plan.kv_per_position == 2 * 2 * 8 * 4
    assert plan.kv_bytes == 16 * plan.kv_per_position
    with pytest.raises(MemoryError, match="budget"):
        coder_engine.CoderEngine(config, path, 16, budget_bytes=plan.total_bytes - 1)
    assert not device.buffers
    e = coder_engine.CoderEngine(config, path, 16, budget_bytes=plan.total_bytes)
    e.close()
    with pytest.raises(ValueError, match="closed"):
        e.prefill([15], 1)


def test_allocation_failure_releases_activations_and_weights(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    device.fail_alloc = 1 + 21 + 2 + 5
    with pytest.raises(MemoryError, match="allocation failed"):
        coder_engine.CoderEngine(config, path, 16)
    assert len(device.buffers) == device.fail_alloc


def test_token_cli_reports_a_replayable_trace(tmp_path, device, monkeypatch, capsys):
    from examples import generate_coder, inspect_coder

    config, path, _ = tiny_checkpoint(tmp_path)
    _, plan = deepseek_coder.plan_checkpoint(config, path, 8)
    report = inspect_coder.inspect_checkpoint(config, path, 8)
    assert f"{plan.total_bytes} bytes in the file and device tensors" in report
    monkeypatch.setattr("sys.argv", ["generate_coder", config, path, "8", str(plan.total_bytes), "2", "15", "3"])
    generate_coder.main()
    recorded = trace.trace_parse(capsys.readouterr().out.strip())
    e = coder_engine.CoderEngine(config, path, 8)
    try:
        assert recorded.prompt == [15, 3]
        assert trace.trace_id(engine.engine_replay(e, recorded)) == trace.trace_id(recorded)
        with pytest.raises(engine.NoTokenizer, match="requires token IDs"):
            engine.engine_tokenize(e, "hi")
        with pytest.raises(ValueError):
            engine.engine_prefill(e, [True], 2)
        with pytest.raises(ValueError):
            engine.engine_decode(e, allowed=[1.5])
    finally:
        e.close()


def test_coder_entry_resolves_installed_kernels_and_lowers_launches(tmp_path, package_site, monkeypatch):
    from pcc.frontends.python import pipeline_dependency_closure as closure
    from pcc.kernel_ir.entry import prepare_gpu_kernels_for_source

    source = tmp_path / "generate_coder.py"
    source.write_text((Path(__file__).resolve().parents[2] / "examples" / source.name).read_text())
    monkeypatch.setenv("PCC_PACKAGE_SITE", str(package_site))
    sources, names = closure._collect_relative_module_closure(str(source))
    resolved = dict(zip(names, sources, strict=True))
    closure._expand_required_native_builtin_providers(sources, names, resolved)
    assert "pcc_llm.coder_oracle" not in resolved and "pcc_llm.llama2c_oracle" not in resolved
    for name in ("engine", "coder_engine", "coder_weights", "deepseek_coder", "safetensors"):
        assert Path(resolved["pcc_llm." + name]) == package_site / "pcc_llm" / (name + ".py")
    module = Path(resolved["pcc_llm.coder_engine"])
    host, artifacts = prepare_gpu_kernels_for_source(
        module.read_text(), str(module), backend="metal", artifact_dir=tmp_path,
    )
    assert {a.name for a in artifacts} == {"_split_rope", "_rms_bf16", "_embed_bf16"}
    assert "gpu.launch(" not in host
    for artifact in artifacts:
        assert artifact.metal_path.read_text() == artifact.launch.source


def test_prefill_across_a_lane_group_then_branch(tmp_path, device):
    config, path, _ = tiny_checkpoint(tmp_path)
    cfg = Path(config)
    cfg.write_text(json.dumps(dict(json.loads(cfg.read_bytes()), max_position_embeddings=40)))
    e = coder_engine.CoderEngine(config, path, 40)
    try:
        prefix = [15] + [i % 15 for i in range(32)]
        for last in (3, 7):
            prompt = prefix + [last]
            with coder_oracle.open_oracle(config, path, 40) as oracle:
                _, rows = oracle.generate(prompt, len(prompt))
            e.prefill(prompt, 1)
            assert e._last == _rows(rows)[-1]
        assert e.counters().positions == 35
        assert e.counters().reused_tokens == 33
        assert device.reads == e.counters().logit_rows == 2
    finally:
        e.close()


def test_coder_template_and_schema_on_the_kernel_sequence(tmp_path, device, byte_coder, monkeypatch):
    from pcc_llm import chat, chat_engine

    settings = dict(vocab_size=272, max_position_embeddings=120, bos_token_id=byte_coder.bos_id,
                    eos_token_id=byte_coder.eos_id)
    config, path, _ = tiny_checkpoint(tmp_path, text_vocab=settings)
    monkeypatch.setattr(coder_engine, "load_tokenizer", lambda directory: byte_coder)
    e = coder_engine.CoderEngine(config, path, 120, tokenizer_dir="synthetic")
    try:
        assert e.identity().tokenizer == byte_coder.digest
        assert engine.engine_tokenize(e, "abc") == [byte_coder.bos_id, 258]
        assert e._logits.size == 4 * byte_coder.vocab_size < 4 * settings["vocab_size"]
        with pytest.raises(ValueError, match="vocabulary"):
            e.prefill([byte_coder.vocab_size], 1)
        messages = [dict(role="system", content="S"), dict(role="user", content="a"),
                    dict(role="assistant", content="b"), dict(role="user", content="c")]
        spec = dict(type="json_schema", json_schema=dict(name="quote", schema={"enum": ["!"]}))
        request = dict(model="coder", stream=True, messages=messages, max_tokens=5,
                       response_format=spec, stream_options=dict(include_usage=True))
        opened = chat_engine.chat_open(e, "coder", json.dumps(request).encode())
        assert opened.tokens == byte_coder.encode_chat(messages)
        assert opened.tokens.count(byte_coder.bos_id) == opened.tokens.count(byte_coder.eos_id) == 1
        assert opened.call.text == byte_coder.render_chat(messages)
        events = []
        chat_engine.chat_stream(e, opened, "id", 123, events.append)
        body = b"".join(events)
        assert body.endswith(b"data: [DONE]\n\n")
        records = [json.loads(item[6:]) for item in body.split(b"\n\n")[:-2]]
        text = "".join(r["choices"][0]["delta"].get("content", "") for r in records[:-1])
        assert json.loads(text) == "!"
        assert records[-1]["usage"]["prompt_tokens"] == len(opened.tokens)
        assert records[-2]["choices"][0]["finish_reason"] == "stop"
        before = e.counters()
        refused = dict(request, messages=[dict(role="user", content="x" * 150)])
        with pytest.raises(chat.ChatError) as caught:
            chat_engine.chat_open(e, "coder", json.dumps(refused).encode())
        assert caught.value.code == "context_length_exceeded"
        assert e.counters().positions == before.positions
        chat_engine.chat_open(e, "coder", json.dumps(request).encode())
        assert byte_coder.last_reused > 0
        assert e.counters().positions == before.positions + 1
        assert e.counters().reused_tokens == len(opened.tokens) - 1
        with pytest.raises(ValueError, match="vocabulary"):
            engine.engine_decode(e, allowed=[byte_coder.vocab_size])
    finally:
        e.close()


def test_tokenizer_mismatch_releases_weights(tmp_path, device, byte_coder, monkeypatch):
    config, path, _ = tiny_checkpoint(tmp_path)
    monkeypatch.setattr(coder_engine, "load_tokenizer", lambda directory: byte_coder)
    with pytest.raises(ValueError, match="BOS or EOS"):
        coder_engine.CoderEngine(config, path, 8, tokenizer_dir="synthetic")
    assert device.buffers and all(b.released for b in device.buffers)


@pytest.mark.gateway
@pytest.mark.coder_files
def test_official_tokenizer_through_the_coder_server(tmp_path, device):
    """Real tokenizer and gateway dispatch, tiny synthetic weights, CPU lane simulator."""
    import os
    import shutil
    from pcc_gateway.web import BodyStream, Request
    from pcc_llm.coder_server import build_coder_server
    from pcc_llm.coder_tokenizer import FILES, load_tokenizer

    directory = os.environ["PCC_CODER_TOKENIZER"]
    for name in FILES:
        shutil.copyfile(Path(directory) / name, tmp_path / name)
    tiny_checkpoint(tmp_path, text_vocab=dict(vocab_size=32256, max_position_embeddings=64,
                                              bos_token_id=32013, eos_token_id=32021))
    tokenizer = load_tokenizer(str(tmp_path))
    server = build_coder_server(str(tmp_path), 64, 2_000_000, 8115)
    assert server.host == "127.0.0.1"
    server.app.startup()
    try:
        models = json.loads(server.app.dispatch(Request("GET", "/v1/models")).body)
        model = models["data"][0]
        assert model["engine"]["tokenizer"] == tokenizer.digest
        messages = [dict(role="system", content="S"), dict(role="user", content="你好")]
        record = dict(model=model["id"], stream=True, stream_options=dict(include_usage=True),
                      max_tokens=1, messages=messages)
        body = BodyStream()
        body.feed(json.dumps(record).encode())
        body.finish()
        response = server.app.dispatch(Request("POST", "/v1/chat/completions", body=body))
        assert response.status == 200
        data = b"".join(response.body)
        assert data.endswith(b"data: [DONE]\n\n")
        usage = json.loads(data.split(b"\n\n")[-3][6:])["usage"]
        assert usage["prompt_tokens"] == len(tokenizer.encode_chat(messages))
        assert device.reads == 1
        assert any(b.size == 4 * 32022 for b in device.buffers)
    finally:
        server.app.shutdown()
