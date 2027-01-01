"""Local media request and composition checks without model downloads."""

import base64
from array import array

import pytest

from pcc_llm import captions, media
from pcc_llm.qwen_image import guided, png, position_table, schedule
from pcc_llm.qwen_vae import MEAN, unpack
from pcc_llm.voxtral import mel_filters


def test_transcript_is_shared_and_summary_feeds_speech(tmp_path, monkeypatch):
    from pcc_llm import qwen_speech

    source = tmp_path/"clip.mp4"
    source.write_bytes(b"original")
    (tmp_path/"item.png").touch()
    reads = []

    def recognize(path, language):
        reads.append((path, language))
        return [(200, 600, "three apples")]

    def answer(prompt, images):
        assert "three apples" in prompt and "summarize" in prompt
        assert images == [tmp_path/"item.png", source]
        return "red kettle and three apples"

    monkeypatch.setattr(captions, "recognize", recognize)
    monkeypatch.setattr(captions, "render", lambda src, dst, *a: dst.write_bytes(b"captioned"))
    monkeypatch.setattr(media, "_frame", lambda path, dest: path)
    monkeypatch.setattr(media, "_answer", answer)
    monkeypatch.setattr(qwen_speech, "synthesize", lambda text: text)
    monkeypatch.setattr(qwen_speech, "write_wave", lambda path, text: path.write_text(text))
    request = {
        "version": 1,
        "inputs": [{"id": "clip", "type": "video", "path": source.name, "language": "en"},
                   {"id": "ref", "type": "image", "path": "item.png"},
                   {"id": "q", "type": "text", "text": "summarize"}],
        "outputs": [{"type": "subtitles", "path": "clip.srt"},
                    {"type": "captioned_video", "path": "new.mp4"},
                    {"type": "text", "id": "summary", "from": ["ref", "clip", "q"], "path": "summary.txt"},
                    {"type": "speech", "from": "summary", "path": "voice.wav"}],
    }
    result = media.run(request, base=tmp_path)
    assert len(result) == 4 and reads == [(source, "en")]
    assert (tmp_path/"voice.wav").read_text() == "red kettle and three apples"
    assert (tmp_path/"clip.srt").read_text() == "1\n00:00:00,200 --> 00:00:00,600\nthree apples\n\n"
    assert source.read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        media.run(request, base=tmp_path)


def test_no_partial_outputs_on_failure(tmp_path, monkeypatch):
    from pcc_llm import qwen_speech

    def fail(text):
        raise RuntimeError("failed synthesizer")

    monkeypatch.setattr(media, "_answer", lambda *a: "hello")
    monkeypatch.setattr(qwen_speech, "synthesize", fail)
    request = {"inputs": [{"type": "text", "text": "hello"}],
               "outputs": [{"type": "text", "path": "a.txt"}, {"type": "speech", "path": "a.wav"}]}
    with pytest.raises(RuntimeError):
        media.run(request, base=tmp_path)
    assert not list(tmp_path.iterdir())


def test_message_content(tmp_path):
    data = base64.b64encode(b"bytes").decode()
    req = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"+data}},
        {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}]}],
        "outputs": [{"type": "text", "path": "summary.txt"}]}
    nodes, jobs = media.plan(req, tmp_path, tmp_path)
    assert jobs == [("out1", ["in1", "in2", "in3"], {})]
    assert nodes["in2"]["path"].read_bytes() == nodes["in3"]["path"].read_bytes() == b"bytes"
    req["messages"][0]["content"][1]["image_url"]["url"] = "https://example.org"
    with pytest.raises(ValueError, match="local"):
        media.plan(req, tmp_path, tmp_path)


@pytest.mark.parametrize("change", [
    {"version": 2}, {"version": True}, {"inputs": []}, {"messages": []},
    {"outputs": [{"type": "speech", "path": "out.wav", "from": "unknown"}]},
    {"outputs": [{"type": "image", "path": "out.png", "size": 255}]},
    {"outputs": [{"type": "text", "path": "out.txt", "count": True}]},
    {"outputs": [{"type": "text", "path": "out.txt", "model": "other"}]},
    {"outputs": [{"type": "text", "path": "out.wav"}]},
    {"outputs": [{"type": "text", "path": "a.txt", "id": "in1"}]},
    {"outputs": [{"type": "subtitles", "path": "a.srt"}]},
])
def test_reject_invalid_graph_before_execution(tmp_path, change):
    req = {"inputs": [{"type": "text", "text": "a"}], "outputs": [{"type": "text", "path": "a.txt"}]}
    with pytest.raises(ValueError):
        media.plan(req | change, tmp_path, tmp_path)


def test_silence_and_separate_utterances():
    quiet = array("h", [0])*16000
    voice = array("h", [1000])*16000
    assert not list(captions.speech_windows(quiet))
    chunks = list(captions.speech_windows(quiet+voice+quiet+voice))
    assert [(s, e) for s, e, _ in chunks] == [(900, 2150), (2900, 4000)]
    assert captions.stamp(3723004) == "01:02:03,004"


def test_signal_layout_and_guidance():
    mel = mel_filters()
    assert len(mel) == 128*201 and min(mel) >= 0 and max(mel) > 0
    assert schedule(3, 1) == [1., 2/3, 1/3, 0.]
    x = [2., 0.]*32
    assert guided(x, [0.]*64, 3.) == array("f", x)
    assert len(position_table(2, 4, 3)) == 11*128
    assert unpack([0.]*64, 2) == pytest.approx(MEAN*4)
    assert png(bytes(12), 2).startswith(b"\x89PNG\r\n\x1a\n")


def test_responses_parts_and_chat_parts_have_identical_order(tmp_path):
    image = "data:image/png;base64,YQ=="
    text = "What color is the cup?"
    jobs = [{"type": "text", "path": "answer.txt"}]
    req = {"input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": image}, {"type": "input_text", "text": text}]}],
        "outputs": jobs}
    other = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": text}]}],
        "outputs": jobs}
    assert media.plan(req, tmp_path, tmp_path) == media.plan(other, tmp_path, tmp_path)
    assert media.plan({"input": text, "outputs": jobs}, tmp_path, tmp_path)[0]["in1"]["text"] == text
    with pytest.raises(ValueError, match="exactly one"):
        media.plan(req | other, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="fields"):
        media.plan({"messages": [{"role": "user", "content": [
            {"type": "text", "text": text, "input_audio": {}}]}], "outputs": jobs}, tmp_path, tmp_path)


def test_video_without_speech_provides_visual_input_only(tmp_path, monkeypatch):
    def silent(path, language):
        raise captions.NoSpeech("no audio track")

    source = tmp_path/"silent.mp4"
    source.touch()
    monkeypatch.setattr(captions, "recognize", silent)
    monkeypatch.setattr(media, "_frame", lambda path, dest: path)
    monkeypatch.setattr(media, "_answer", lambda prompt, images: prompt if images == [source] else "")
    request = {"inputs": [{"type": "video", "path": source.name}],
               "outputs": [{"type": "text", "path": "description.txt"}]}
    media.run(request, base=tmp_path)
    assert (tmp_path/"description.txt").read_text() == "Image 1 is the middle frame of in1.\n"
    request["outputs"] = [{"type": "subtitles", "path": "clip.srt"}]
    with pytest.raises(captions.NoSpeech):
        media.run(request, base=tmp_path)
    assert not (tmp_path/"clip.srt").exists()


@pytest.mark.models
@pytest.mark.metal
def test_local_media_end_to_end(tmp_path):
    """Opt in with a staged Apple silicon model set. No model downloads."""
    import json
    import os
    import subprocess
    import sys
    import wave

    if os.environ.get("PCC_LLM_MEDIA_E2E") != "1":
        pytest.skip("set PCC_LLM_MEDIA_E2E=1 with the local media checkpoints installed")
    from PIL import Image

    def command(*args):
        return subprocess.check_output(args, cwd=tmp_path)

    # Only the input fixture uses the system voice. All recognition, visual
    # inference and output speech use the local PCC model implementations.
    command("say", "-v", "Samantha", "-o", "source.aiff",
            "Good morning. There are three red apples on the table.")
    command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=640x360:r=25:d=5",
            "-itsoffset", "0.6", "-i", "source.aiff", "-c:v", "libx264", "-c:a", "aac", "clip.mp4")
    request = {
        "version": 1,
        "inputs": [{"id": "clip", "type": "video", "path": "clip.mp4", "language": "en"},
                   {"id": "task", "type": "text", "text": "In one English sentence name the color "
                    "of the cup in the photo and the fruit mentioned in the transcript."},
                   {"id": "art", "type": "text", "text": "A small green ceramic cup of tea on a "
                    "wooden table, a single white flower in a glass vase by the window, daylight, "
                    "product photograph"}],
        "outputs": [{"type": "subtitles", "path": "clip.srt"},
                    {"type": "captioned_video", "path": "burned.mp4"},
                    {"id": "cup", "type": "image", "from": "art", "path": "cup.png",
                     "size": 256, "steps": 10, "scale": 3, "seed": 7},
                    {"id": "summary", "type": "text", "from": ["cup", "clip", "task"],
                     "path": "summary.txt", "count": 44},
                    {"type": "speech", "from": "summary", "path": "voice.wav",
                     "speaker": "ryan", "language": "english"}]}
    path = tmp_path/"request.json"
    path.write_text(json.dumps(request))
    result = json.loads(subprocess.check_output([sys.executable, "-m", "examples.media", str(path)]))
    assert len(result["outputs"]) == 5
    assert "three red apples" in (tmp_path/"clip.srt").read_text().lower()
    with Image.open(tmp_path/"cup.png") as image:
        assert image.size == (256, 256)
    summary = (tmp_path/"summary.txt").read_text().lower()
    assert "green" in summary and "apple" in summary
    with wave.open(str(tmp_path/"voice.wav")) as audio:
        assert audio.getframerate() == 24000 and audio.getnframes() > 12000

    def track(file, *args):
        return command("ffmpeg", "-v", "error", "-i", file, *args, "-f", "hash", "-")

    for flags, same in [(("-map", "0:a", "-c", "copy"), True), (("-map", "0:v"), False)]:
        assert (track("clip.mp4", *flags) == track("burned.mp4", *flags)) == same
