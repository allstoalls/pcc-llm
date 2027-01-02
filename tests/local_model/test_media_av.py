"""Frame order, native LTX audio and a complete local many-to-many request."""

import json
import math
import os
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

from pcc_llm import captions, ltx, media
from pcc_llm.ltx_audio import AudioDecoder, KERNELS, skip_filter
from pcc_llm.ltx_vae import encode_video


def test_frame_indices():
    assert media.frame_indices(125, 5) == [0, 31, 62, 93, 124]
    assert media.frame_indices(6, 1) == [3]
    assert media.frame_indices(1, 5) == [0]
    assert media.frame_indices(3, 5) == [0, 1, 2]
    with pytest.raises(ValueError):
        media.frame_indices(0, 2)


@pytest.mark.parametrize("field,value", [
    ("frames", False), ("frames", 0), ("frames", 13), ("frames", 3.5),
    ("audio", 1), ("audio", "false"), ("caption", "unknown"), ("caption", "movie"),
    ("caption", "later"), ("caption", []),
])
def test_bad_av_request(tmp_path, field, value):
    (tmp_path/"source.mp4").touch()
    video = {"type": "video", "id": "movie", "path": "source.mp4"}
    job = {"type": "video", "path": "out.mp4"}
    (video if field == "frames" else job)[field] = value
    request = {"inputs": [video, {"type": "text", "text": "a duck"}],
               "outputs": [job, {"type": "text", "path": "later.txt", "id": "later"}]}
    with pytest.raises(ValueError):
        media.plan(request, tmp_path, tmp_path)


def test_multiple_frames_reused_and_caption_is_separate_from_prompt(tmp_path, monkeypatch):
    source = tmp_path/"source.mp4"
    source.touch()
    images = [tmp_path/f"{i}.png" for i in range(3)]
    reads = []

    def select(path, directory, count):
        assert path == source and count == 3
        reads.append(path)
        return images

    def recognize(*args, **kwargs):
        raise captions.NoSpeech("no audio track")

    def answer(prompt, paths):
        assert paths == images and "Images 1 through 3" in prompt
        return "first to last"

    def generate(prompt, dest, caption, audio):
        assert prompt == "a duck" and caption == "first to last" and audio
        dest.write_bytes(b"video")

    monkeypatch.setattr(media, "_frames", select)
    monkeypatch.setattr(captions, "recognize", recognize)
    monkeypatch.setattr(media, "_answer", answer)
    monkeypatch.setattr(ltx, "generate", generate)
    media.run({"inputs": [{"id": "movie", "type": "video", "path": source.name, "frames": 3},
                          {"id": "prompt", "type": "text", "text": "a duck"}],
               "outputs": [{"id": "description", "type": "text", "from": "movie", "path": "a.txt"},
                           {"type": "text", "from": "movie", "path": "b.txt"},
                           {"type": "video", "from": "prompt", "caption": "description",
                            "audio": True, "path": "output.mp4"}]}, base=tmp_path)
    assert reads == [source]


def test_decoder_timing_and_lowpass():
    taps = list(skip_filter())
    assert len(taps) == 43 and taps == pytest.approx(taps[::-1])
    for phase in range(3):
        assert sum(taps[phase::3]) == pytest.approx(1., abs=.003)
    for frames in range(9, ltx.MAX_FRAMES+1, 8):
        _, audio = ltx.positions(256, 160, frames)
        decoder = AudioDecoder(len(audio))
        assert 0 <= frames*2000-decoder.samples*3 < 2400
    with pytest.raises(ValueError):
        AudioDecoder(0)


def _streams(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_name,sample_rate,channels,nb_frames,duration,width,height", str(path)]))["streams"]


def _decode(path, *args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), *args, "-"])


def _check_sound(path, frames):
    video, audio = _streams(path)
    assert video["codec_name"] == "h264" and int(video["nb_frames"]) == frames
    assert audio["codec_name"] == "aac" and audio["sample_rate"] == "48000"
    assert audio["channels"] == 2
    for stream in (video, audio):
        assert float(stream["duration"]) == pytest.approx(frames/24, abs=.001)
    pcm = array("f", _decode(path, "-map", "0:a:0", "-f", "f32le"))
    for ch in (pcm[::2], pcm[1::2]):
        assert all(map(math.isfinite, ch)) and max(map(abs, ch)) > .0001


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")
                         and Path("/System/Library/Fonts/STHeiti Medium.ttc").is_file()),
                    reason="uses the local macOS font and FFmpeg")
def test_real_frames_overlay_and_mux(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    pixels = b"".join(bytes([v, v, v])*(256*160) for v in range(30, 211, 20))
    # Two staggered impulses, intentionally shorter than the ten-frame picture.
    pcm = array("f", [0.])*38000
    pcm[1000], pcm[2001] = .4, -.2
    dest = tmp_path/"both.mp4"
    encode_video(dest, 256, 160, pixels, pcm, "Rendered text")
    _check_sound(dest, 10)
    colors = []
    for path in media._frames(dest, tmp_path/"frames", 3):
        with Image.open(path) as frame:
            colors.append(frame.getpixel((20, 20))[0])
            assert frame.crop((0, 112, 256, 160)).convert("L").getextrema()[1] > 230
    assert colors == pytest.approx([30, 130, 210], abs=5)
    silent = tmp_path/"silent.mp4"
    encode_video(silent, 256, 160, pixels)
    assert len(_streams(silent)) == 1


@pytest.mark.models
@pytest.mark.metal
def test_stereo_audio_kernels_against_scalar():
    """Exercise real BF16 weights, including both edges of each resampling filter."""
    from pcc_llm.media_metal import Model, bf16_pack
    from pcc_llm.muse_driver import flash_runner
    from pcc_llm.quant import decode_row

    path = ltx.model_paths()[4]
    if not path.is_file():
        pytest.skip("requires local LTX-2.3 audio weights")
    net = AudioDecoder(2)
    n, c = 7, 16
    x = [((i*37)%113-56)/73 for i in range(n*c)]
    with flash_runner() as (runner, stats), bf16_pack(path) as pack, Model(pack, runner, net, KERNELS) as m:
        assert stats["compiler"] == "pcc1"

        def read(key):
            w = pack.weights["vocoder.bwe_generator."+key]
            return list(decode_row("BF16", pack.read(w.span), math.prod(w.shape)))

        up = read("act_post.upsample.filter")
        down = read("act_post.downsample.lowpass.filter")
        alpha, beta = read("act_post.act.alpha"), read("act_post.act.beta")
        net_size = len(x)
        m.put(net.x, x)
        net.activation(m, "vocoder.bwe_generator.act_post", net.x, net.y, n, c)
        actual = m.get(net.y, net_size)
        high = []
        for t in range(2*n):
            for ch in range(c):
                value = 0.
                for i in range(-5, n+5):
                    tap = t+5-2*i
                    if 0 <= tap < 12:
                        value += 2*x[min(n-1, max(0, i))*c+ch]*up[tap]
                high.append(value+math.sin(value*math.exp(alpha[ch]))**2/(math.exp(beta[ch])+1e-9))
        expected = [sum(v*high[max(0, min(2*n-1, 2*t+i-5))*c+ch] for i, v in enumerate(down))
                    for t in range(n) for ch in range(c)]
        assert actual == pytest.approx(expected, abs=2e-5)
        weight = read("ups.4.weight")
        ref, _ = m.tensor("vocoder.bwe_generator.ups.4.weight", (32, 16, 4))
        m.put(net.x, x[:96])
        m.add("av_transpose", (1, 1, 1), 128, 96, net.x, net.y, ref, 32, 16, 2, 4, 3)
        actual = m.get(net.y, 96)
        expected = [0.]*96
        for t in range(3):
            for i in range(32):
                for out in range(16):
                    for k in range(4):
                        j = t*2+k-1
                        if 0 <= j < 6:
                            expected[j*16+out] += x[t*32+i]*weight[(i*16+out)*4+k]
        assert actual == pytest.approx(expected, abs=2e-5)


def check_example(folder):
    from PIL import Image

    text = (folder/"summary.txt").read_text().lower()
    assert "red kettle" in text and "green" in text and text.index("green") < text.index("blue")
    assert "3 apples" in text or "three apples" in text
    with Image.open(folder/"picture.png") as img:
        assert img.size == (384, 384) and img.convert("L").getextrema()[1] > 120
    _check_sound(folder/"scene.mp4", 49)
    # Compare the decoded video pixels against the caption glyphs. A
    # separate subtitle track or a captioned filename cannot pass this.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        line = (folder/"summary.txt").read_text().strip()
        captions.overlay([(0, 2042, line)], Path(tmp), 384, 224)
        with Image.open(next(Path(tmp).glob("*-0-0.png"))) as layer:
            glyphs = [(i, r) for i, (r, _, _, alpha) in enumerate(zip(*[plane.tobytes() for plane in layer.split()]))
                      if alpha == 255 and r in (0, 255)]
        raw = _decode(folder/"scene.mp4", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo")
        strip = raw[-384*48:]
        for level in (0, 255):
            errors = [abs(strip[i]-level) for i, value in glyphs if value == level]
            assert errors and sum(errors)/len(errors) < 35
    assert len(_streams(folder/"original-captioned.mp4")) == 2
    audio = ("-map", "0:a:0", "-c", "copy", "-f", "hash")
    assert _decode(folder/"input.mp4", *audio) == _decode(folder/"original-captioned.mp4", *audio)


@pytest.mark.models
@pytest.mark.metal
def test_full_media_av_example(tmp_path):
    """Requires the green-to-blue clip with spoken apple count and the red kettle still."""
    if not os.environ.get("PCC_LLM_AV_INPUTS"):
        pytest.skip("set PCC_LLM_AV_INPUTS to the staged fixture directory")
    source = Path(os.environ["PCC_LLM_AV_INPUTS"])
    for name in ("reference.png", "input.mp4"):
        shutil.copyfile(source/name, tmp_path/name)
    request = tmp_path/"request.json"
    shutil.copyfile(Path("examples/media_av.json"), request)
    subprocess.run([sys.executable, "-m", "examples.media", str(request)], check=True)
    check_example(tmp_path)
