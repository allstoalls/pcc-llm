"""An independent tiny Llama checkpoint, a binary64 forward pass and device view checks."""

import math
import struct

import pytest

from examples.inspect_coder import inspect_checkpoint
from pcc_llm import coder_oracle, coder_weights, deepseek_coder, llama2c_oracle
from tests.coder_fixture import TINY, tiny_checkpoint


@pytest.mark.parametrize("fields", [
    dict(architectures=["DeepseekV2ForCausalLM"]), dict(model_type="other"), dict(torch_dtype="float16"),
    dict(tie_word_embeddings=True), dict(hidden_act="gelu"), dict(pretraining_tp=2),
    dict(pretraining_tp=True), dict(rms_norm_eps=1e-100), dict(mlp_bias=True), dict(attention_bias=True), dict(hidden_size=True), dict(hidden_size=9),
    dict(num_attention_heads=4, num_key_value_heads=2), dict(head_dim=2),
    dict(max_position_embeddings=0), dict(num_hidden_layers=1.5), dict(rms_norm_eps=float("inf")),
    dict(rope_theta=0), dict(rope_scaling={"type": "dynamic", "factor": 4}),
    dict(rope_scaling={"type": "linear", "factor": True}),
    dict(bos_token_id=-1), dict(eos_token_id=17), dict(eos_token_id=15),
])
def test_config_rejects_incompatible_models(fields):
    with pytest.raises(ValueError):
        deepseek_coder.CoderConfig(dict(TINY, **fields))


@pytest.mark.parametrize("window", [False, 0, -1, 17])
def test_window_is_explicit_and_never_extended(window):
    with pytest.raises(ValueError, match="window"):
        deepseek_coder.CoderConfig(TINY, window)


def test_layout_is_in_layer_order_and_preserves_classifier(tmp_path):
    config, path, values = tiny_checkpoint(tmp_path)
    report = inspect_checkpoint(config, path)
    assert report.startswith("2 layers, width 8, 2 heads, 16 positions\n21 BF16 tensors, 1448 parameters,")
    with coder_oracle.open_oracle(config, path, 4) as model:
        w = model.w
        assert w["wcls"][:] == values["lm_head"] != w["token_embedding_table"][:]
        assert w["wq"][:] == sum((values[f"model.layers.{i}.self_attn.q_proj"] for i in range(2)), [])
        assert w["w2"][-1] == values["model.layers.1.mlp.down_proj"][-1]
        assert len(model.key_cache[0]) == 4 * 8
        with pytest.raises(TypeError):
            w["wq"].mapping[0] = 0
    assert w["wq"].mapping.closed
    with pytest.raises(ValueError):
        _ = w["wq"][0]


@pytest.mark.parametrize("corrupt", ["wrong shape", "missing", "extra", "renamed"])
def test_layout_refuses_incomplete_or_incompatible_tensors(tmp_path, corrupt):
    def change(header):
        if corrupt == "wrong shape":
            header["lm_head.weight"]["shape"] = [8, 17]
        elif corrupt == "missing":
            del header["model.norm.weight"]
        elif corrupt == "extra":
            header["extra.weight"] = header["model.norm.weight"]
        else:
            header["unused.weight"] = header.pop("lm_head.weight")
    config, path, _ = tiny_checkpoint(tmp_path, change)
    with pytest.raises(ValueError):
        inspect_checkpoint(config, path)


def test_scaled_tables_and_split_halves():
    config = deepseek_coder.CoderConfig(TINY, 5)
    cos, sin = deepseek_coder.rope_tables(config)
    angles = [(pos / 4) / divisor for pos in range(5) for divisor in (1, math.sqrt(100000))]
    assert cos == struct.pack("<10f", *map(math.cos, angles))
    assert sin == struct.pack("<10f", *map(math.sin, angles))
    q = list(range(8))
    k = list(range(10, 18))
    llama2c_oracle.rope(q, k, [0, 1], [1, 0], 0, 4, split_half=True)
    assert q == [-2, 1, 0, 3, -6, 5, 4, 7]
    assert k == [-12, 11, 10, 13, -16, 15, 14, 17]


def _reference(weights, prompt):
    """Binary64, recomputing all causal positions without a KV cache."""
    def mat(name, x):
        w = weights[name]
        n = len(x)
        return [math.sumprod(w[i:i+n], x) for i in range(0, len(w), n)]

    def norm(name, x):
        scale = math.sqrt(math.sumprod(x, x) / len(x) + 1e-6)
        return [a * b / scale for a, b in zip(x, weights[name])]

    def rotate(x, position):
        result = list(x)
        for start in (0, 4):
            for j in (0, 1):
                angle = position / (4 * 100000 ** (j / 2))
                pair = complex(x[start+j], x[start+j+2]) * complex(math.cos(angle), math.sin(angle))
                result[start+j], result[start+j+2] = pair.real, pair.imag
        return result

    rows = [weights["model.embed_tokens"][8*t:8*t+8] for t in prompt]
    for layer in range(2):
        base = f"model.layers.{layer}."
        att = base + "self_attn."
        inputs = [norm(base + "input_layernorm", row) for row in rows]
        keys = [rotate(mat(att + "k_proj", x), t) for t, x in enumerate(inputs)]
        values = [mat(att + "v_proj", x) for x in inputs]
        for t, x in enumerate(inputs):
            q = rotate(mat(att + "q_proj", x), t)
            merged = []
            for h in (0, 4):
                scores = [math.sumprod(q[h:h+4], k[h:h+4]) / 2 for k in keys[:t+1]]
                factors = [math.exp(score - max(scores)) for score in scores]
                for j in range(h, h+4):
                    merged.append(math.sumprod(factors, [v[j] for v in values[:t+1]]) / sum(factors))
            x = [a+b for a, b in zip(rows[t], mat(att + "o_proj", merged))]
            normalized = norm(base + "post_attention_layernorm", x)
            g = mat(base + "mlp.gate_proj", normalized)
            u = mat(base + "mlp.up_proj", normalized)
            ff = mat(base + "mlp.down_proj", [a*b / (1 + math.exp(-a)) for a, b in zip(g, u)])
            rows[t] = [a+b for a, b in zip(x, ff)]
    return [mat("lm_head", norm("model.norm", x)) for x in rows]


def test_mapped_oracle_matches_independent_forward_pass(tmp_path):
    config, path, weights = tiny_checkpoint(tmp_path)
    prompt = [15, 4, 16, 7, 11]
    reference = _reference(weights, prompt)
    with coder_oracle.open_oracle(config, path, len(prompt)) as model:
        produced, rows = model.generate(prompt, len(prompt))
        assert len(rows) == len(prompt)
        assert model.reduction == llama2c_oracle.LANES
        for got, expected in zip(rows, reference, strict=True):
            assert got == pytest.approx(expected, abs=2e-6, rel=0)
            assert got.index(max(got)) == expected.index(max(expected))
        assert produced == [reference[-1].index(max(reference[-1]))]


def test_only_generated_eos_ends_a_coder_sequence(tmp_path):
    config, path, _ = tiny_checkpoint(tmp_path)
    with coder_oracle.open_oracle(config, path, 8) as model:
        def fixed(token, pos):
            logits = [0.0] * 17
            logits[1 if pos < 3 else 16] = 1
            return logits
        model.forward = fixed
        produced, rows = model.generate([15, 16, 2], 8)
        assert produced == [1, 16] and len(rows) == 4


class RecordingDevice:
    """Track mapping offsets and ownership only. No device execution."""

    bf16 = object()
    f32 = object()

    class Resource:
        def __init__(self, value):
            self.value = value
            self.releases = 0

        def release(self):
            self.releases += 1

    class Mapping(Resource):
        def __init__(self, path, device):
            with open(path, "rb") as src:
                super().__init__(src.read())
            self.device = device

        def __len__(self):
            return len(self.value)

        def tensor(self, dtype, offset, count):
            assert dtype is self.device.bf16
            return self.device.allocate(memoryview(self.value)[offset:offset + 2*count])

    def __init__(self, fail_after):
        self.fail_after = fail_after
        self.resources = []

    def map_file(self, path):
        self.mapping = self.Mapping(path, self)
        return self.mapping

    def tensor(self, dtype, data):
        assert dtype is self.f32
        return self.allocate(data)

    def allocate(self, data):
        if self.fail_after == len(self.resources):
            raise RuntimeError("allocation failed")
        resource = self.Resource(data)
        self.resources.append(resource)
        return resource


@pytest.mark.parametrize("fail_after", [0, 11, 21, 22, None])
def test_device_views_release_once_even_on_partial_open(tmp_path, monkeypatch, fail_after):
    config, path, values = tiny_checkpoint(tmp_path)
    device = RecordingDevice(fail_after)
    monkeypatch.setattr(coder_weights, "gpu", device)
    if fail_after is not None:
        with pytest.raises(RuntimeError, match="allocation failed"):
            coder_weights.CoderWeights(config, path, 3)
        assert len(device.resources) == fail_after
    else:
        weights = coder_weights.CoderWeights(config, path, 3)
        assert len(device.resources) == 23
        assert all(t.value.obj is device.mapping.value for t in device.resources[:21])
        for name, key in [("wcls", "lm_head"), ("token_embedding_table", "model.embed_tokens"),
                          ("w1", "model.layers.0.mlp.gate_proj"), ("w3", "model.layers.0.mlp.up_proj")]:
            assert weights.groups[name][0].value == b"".join(struct.pack("<f", v)[2:] for v in values[key])
        assert (weights.cosines.value, weights.sines.value) == deepseek_coder.rope_tables(weights.config)
        weights.close()
        weights.close()
        assert not weights.groups
        with pytest.raises(ValueError, match="closed"):
            weights.classify(None, None)
    assert device.mapping.releases == 1
    assert all(t.releases == 1 for t in device.resources)


def test_bad_layout_releases_mapping_before_any_tensor(tmp_path, monkeypatch):
    config, path, _ = tiny_checkpoint(tmp_path, lambda h: h.pop("lm_head.weight"))
    device = RecordingDevice(None)
    monkeypatch.setattr(coder_weights, "gpu", device)
    with pytest.raises(ValueError):
        coder_weights.CoderWeights(config, path, 3)
    assert device.mapping.releases == 1 and not device.resources


@pytest.mark.bf16
def test_installed_projection_lowers_to_metal(package_site, tmp_path):
    from pcc.kernel_ir.entry import prepare_gpu_kernels_for_source

    module = package_site / "pcc_llm" / "coder_weights.py"
    _, artifacts = prepare_gpu_kernels_for_source(
        module.read_text(), str(module), backend="metal", artifact_dir=tmp_path,
    )
    assert [artifact.name for artifact in artifacts] == ["_project"]
    assert artifacts[0].metal_path.read_text() == artifacts[0].launch.source
