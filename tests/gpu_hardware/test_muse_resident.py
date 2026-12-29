"""One PCC self-backend process executing the entire synthetic text tower."""

import platform

import pytest
from pcc import inspect_artifact

from pcc_llm import muse_metal
from pcc_llm.muse import Muse
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack
from pcc_llm.quant import reference_matvec
from scripts.pack_fixture import muse_image


@pytest.mark.metal
def test_muse_resident(tmp_path):
    assert platform.system() == "Darwin" and platform.machine() == "arm64"
    runner = build_muse_runner(tmp_path, compiler=None)
    binary = inspect_artifact(runner)
    assert binary["kind"] == "executable" and binary["architecture"] == "aarch64"
    libraries = [item["name"] for item in binary["declared_dependencies"]]
    assert libraries and all("libSystem" in name for name in libraries)
    path = tmp_path / "tiny.gguf"
    path.write_bytes(muse_image(layers=3, head_size=128))
    errors = []
    with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=3, kv_dtype="f32") as engine:
        reference = Muse(pack, reference_matvec, 8)
        memory = engine.memory()
        assert memory['driver_rss_bytes'] > 0 and memory['metal_allocated_bytes'] >= engine.plan.arena_bytes
        prompt = [2, 7, 4, 8]
        for token in prompt:
            expected = reference.step(token)
            actual_token, actual = engine.step(token, logits=True)
            errors.append(max(abs(a - b) for a, b in zip(expected, actual, strict=True)))
            assert actual == pytest.approx(expected, rel=5e-5, abs=1e-5)
            assert actual_token == expected.index(max(expected))
        first = engine.launches
        assert first == 4 * engine.plan.op_count
        assert engine.generate(prompt, 1) == [actual_token]
        assert engine.launches == first and engine.reused == 4
        assert engine.last_generation["prefill_tokens_per_second"] is None
        assert engine.last_generation["decode_tokens_per_second"] is None
        # Extending an identical prefix executes only new positions.
        prompt.append(actual_token)
        expected = reference.step(actual_token)
        assert engine.generate(prompt, 1) == [expected.index(max(expected))]
        assert engine.reused == 4 and engine.launches == first + engine.plan.op_count
        # Rewind past an evicted window. Recompute, skipping all intermediate logits.
        before = engine.launches
        assert engine.generate([2, 7, 4], 2) == reference.generate([2, 7, 4], 2)
        assert engine.reused == 0 and engine.launches - before == 2 * engine.plan.op_count
        assert engine.last_generation["prefill_positions"] == 3
        assert engine.last_generation["decode_positions"] == 1
        assert engine.last_generation["decode_tokens_per_second"] > 0
        # A batch wider than the two-position local window must preserve
        # the earliest query's old K/V entries until all queries finish.
        tokens = [7, 0, 2, 3, 4, 10, 8, 7]
        reference.reset()
        oracle = [reference.step(token) for token in tokens]
        engine.reset()
        before = engine.counters()
        token, logits = engine.prefill(tokens, logits=True)
        assert token == oracle[-1].index(max(oracle[-1]))
        assert logits == pytest.approx(oracle[-1], abs=1e-5)
        assert engine.command_buffers - before["command_buffers"] == 3
        assert engine.launches - before["metal_launches"] == 2*engine.plan.body_count + engine.plan.op_count
        # The same session switches between single-position and tiled
        # projection pipelines. Check the entire odd-sized vocabulary.
        engine.reset()
        for item in tokens[:-1]:
            engine.step(item)
        assert engine.step(tokens[-1], logits=True) == (token, logits)
        engine.reset()
        assert engine.prefill(tokens[:4], project_last=False) is None
        assert engine.prefill(tokens[4:], logits=True)[1] == pytest.approx(logits, abs=1e-6)
        before = engine.launches
        with pytest.raises(ValueError, match="budget"):
            engine.generate([2] * 8, 1)
        with pytest.raises(InterruptedError):
            engine.generate([2], 1, cancel=lambda: True)
        assert engine.launches == before
        after = engine.memory()
        assert after["driver_peak_rss_bytes"] >= memory["driver_peak_rss_bytes"] > 0
        assert after["metal_allocated_bytes"] >= engine.plan.arena_bytes
        assert after["metal_peak_observed_bytes"] >= after["metal_allocated_bytes"]
        print("PCC Metal", libraries, engine.launches, "launches, max logit error", max(errors))
    with pytest.raises(ValueError, match="closed"):
        engine.step(2)
    with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=5, kv_dtype="f16") as half:
        half.prefill(tokens[:2], project_last=False)
        token, logits = half.prefill(tokens[2:], logits=True)
        assert token == oracle[-1].index(max(oracle[-1]))
        assert logits == pytest.approx(oracle[-1], abs=0.002)
        assert half.command_buffers == 3

    # Test all tail sizes, including a second tile with only one live
    # position. Compare every vocabulary score and the following step.
    with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=8, kv_dtype="f32") as tiled:
        serial = [tiled.step(item, logits=True) for item in tokens]
        for length in range(1, len(tokens)+1):
            tiled.reset()
            assert tiled.prefill(tokens[:length], logits=True) == serial[length-1]
            if length < len(tokens):
                assert tiled.step(tokens[length], logits=True) == serial[length]

    # Compare every logit across score tiles, full slabs, tails and
    # repeated ring wraps. The fallback uses the original key layout.
    ends = (1, 31, 32, 33, 37, 45, 63, 64, 65, 255, 256, 257, 301)
    path.write_bytes(muse_image(layers=2, head_size=128, context=ends[-1], window=37))
    stream = [i % 11 for i in range(ends[-1])]

    def replay(cache_type):
        with open_pack(path) as pack, MetalMuse(
            pack, runner, len(stream), batch_size=8, kv_dtype=cache_type
        ) as model:
            return [model.prefill(stream[model.position:end], logits=True) for end in ends]

    for dtype in ("f32", "f16"):
        parallel = replay(dtype)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(muse_metal, "_ATTENTION_WIDTH", 0)
            assert parallel == replay(dtype)

    # Switch to striped attention at position 512, then return to prompt
    # batches. Compare with the four-group kernel across non-aligned local
    # ring wraps and the growing global history, at the same KV precision.
    path.write_bytes(muse_image(layers=3, head_size=128, context=1100, window=513))

    def long_history():
        data = [(i*7+i//11) % 11 for i in range(1100)]
        results = []
        with open_pack(path) as pack, MetalMuse(pack, runner, 1100, batch_size=8, kv_dtype="f16") as model:
            for end in (511, 512, 513, 519, 520, 521, 527, 528, 529, 1039, 1040, 1041, 1100):
                if model.position < end-1:
                    model.prefill(data[model.position:end-1], project_last=False)
                results.append(model.step(data[end-1], logits=True))
        return results

    striped = long_history()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(muse_metal, "_DECODE_ATTENTION_MIN", 1101)
        reference_history = long_history()
    assert striped[0] == reference_history[0]
    for (actual_id, actual), (expected_id, expected) in zip(striped, reference_history, strict=True):
        assert actual_id == expected_id
        assert actual == pytest.approx(expected, abs=0.002)

    # Three 256-value blocks cover a pair and a tail. Force multiple
    # queue drains and exercise all three response modes with timestamps.
    path.write_bytes(muse_image(layers=3, width=768, head_size=128))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(muse_metal.MusePlan, "group_limit", 3)
        with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=4, kv_dtype="f32") as traced:
            expected = traced.prefill(tokens, logits=True)
            assert not traced.last_gpu_intervals
            traced.reset()
            traced.profile_metal = True
            for mode in (0, 1, 2):
                previous = traced.command_buffers
                if mode == 0:
                    traced.prefill(tokens[:6], project_last=False)
                elif mode == 1:
                    traced.step(tokens[6])
                else:
                    assert traced.step(tokens[7], logits=True) == expected
                intervals = traced.last_gpu_intervals
                # The six-token prefill submits chunks of four and two.
                # The driver exposes the intervals for the last chunk.
                submissions = 2 if mode == 0 else 1
                assert len(intervals) > 8
                assert submissions*len(intervals) == traced.command_buffers-previous
                assert all(0 < a < b for a, b in intervals)
                assert traced.memory()["metal_allocated_bytes"] > 0
            traced.profile_metal = False
            traced.reset()
            assert traced.prefill(tokens, logits=True) == expected
            assert not traced.last_gpu_intervals

    # Compare the single-position projection variants with the same
    # three-block rows and every vocabulary score, including after reset.
    def single_steps():
        with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=4, kv_dtype="f16") as session:
            assert session.plan.quad_projections > 0
            session.prefill(tokens[:4], project_last=False)
            scores = [session.step(t, logits=True) for t in tokens[4:]]
            session.reset()
            scores.append(session.step(tokens[0], logits=True))
            return scores

    setup = muse_metal.MusePlan.setup

    def two_rows(self, fd):
        self.records[27::96] = bytes(self.op_count)
        return setup(self, fd)

    actual = single_steps()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(muse_metal.MusePlan, "setup", two_rows)
        assert single_steps() == actual

    # Exercise both halves of each panel, an odd tail, the first decode
    # and a wrap with a nonzero starting position. Keep the KV dtype fixed.
    path.write_bytes(muse_image(layers=3, head_size=128, context=140, window=37))
    with open_pack(path) as pack, MetalMuse(pack, runner, 140) as tiled:
        def traverse(chunk):
            result = []
            tiled.reset()
            for end in (5, 69, 70, 134, 139):
                while end - tiled.position > chunk:
                    tiled.prefill(stream[tiled.position:tiled.position+chunk], project_last=False)
                result.append(tiled.prefill(stream[tiled.position:end], logits=True))
            result.append(tiled.step(stream[139], logits=True))
            return result

        assert (tiled.plan.batch_size, tiled.plan.kv_dtype) == (64, "f16")
        assert tiled.plan.matrix_projections > 0
        for (token, logits), (expected, scores) in zip(traverse(64), traverse(16), strict=True):
            assert token == expected
            assert logits == pytest.approx(scores, abs=0.002)

    # K and V share one input tile, but only V may bypass head RMS and
    # rotation. Exercise both a partial tile and a local cache wrap.
    path.write_bytes(muse_image(layers=1, paired_kv=True))
    with open_pack(path) as pack, MetalMuse(pack, runner, 8, batch_size=5, kv_dtype="f32") as fused:
        expected = Muse(pack, reference_matvec, 8)
        for item in tokens:
            scores = expected.step(item)
        choice, logits = fused.prefill(tokens, logits=True)
        assert choice == scores.index(max(scores))
        assert logits == pytest.approx(scores, abs=1e-5)
        fused.reset()
        for item in tokens[:-1]:
            fused.step(item)
        assert fused.step(tokens[-1], logits=True) == (choice, logits)
