"""Speech windows, SRT and burned captions for local video files."""

import json
import os
import shutil
import subprocess
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory


def speech_windows(samples, *, max_seconds=12):
    """Group 20 ms energy frames into caption-sized clips, in milliseconds."""
    if not 1 <= max_seconds <= 29:
        raise ValueError("caption length must be between 1 and 29 seconds")
    start = end = None
    for i in range(0, len(samples), 320):
        frame = samples[i:i+320]
        active = sum(x*x for x in frame) >= len(frame)*220**2
        if active and start is None:
            start = max(0, i-1600, end or 0)
        if active:
            end = min(len(samples), i+320)
        if start is None:
            continue
        if i+320-start >= max_seconds*16000 or i-end >= 6400:
            end = min(len(samples), i+320, end+2400)
            yield start//16, (end+15)//16, samples[start:end]
            start = None
    if start is not None:
        end = min(len(samples), end+2400)
        yield start//16, (end+15)//16, samples[start:end]


def stamp(ms):
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def srt(cues):
    return "".join(f"{i}\n{stamp(t)} --> {stamp(end)}\n{text}\n\n"
                   for i, (t, end, text) in enumerate(cues, 1))


def _wrap(text, font, width):
    rows, line = [], ""
    for c in text:
        if font.getlength(line+c) > width:
            head, _, tail = line.rpartition(" ")
            if head and len(head) > len(line)//2:
                rows.append(head)
                line = tail
            else:
                rows.append(line)
                line = ""
        line = (line+c).lstrip()
    return rows+([line] if line else [])


def _layers(cues, folder, width, height, font_path):
    from PIL import Image, ImageDraw, ImageFont

    size = max(12, min(height//18, width//16))
    font = ImageFont.truetype(str(font_path), size)
    stroke = max(1, size//16)
    blank = Image.new("RGBA", (width, size*4))
    blank.save(folder/"blank.png")
    changes = {0: "blank.png"}
    for start, stop, text in cues:
        rows = _wrap(text, font, width*.9)
        for i in range(0, len(rows), 2):
            img = blank.copy()
            draw = ImageDraw.Draw(img)
            draw.multiline_text((width/2, size*2), "\n".join(rows[i:i+2]), font=font,
                                fill="white", stroke_width=stroke, stroke_fill="black",
                                anchor="mm", align="center", spacing=stroke*3)
            name = f"{len(changes)}-{start}-{i}.png"
            img.save(folder/name)
            changes[start+(stop-start)*i//len(rows)] = name
        changes[stop] = "blank.png"
    with (folder/"cues.ffconcat").open("w") as f:
        f.write("ffconcat version 1.0\n")
        ticks = sorted(changes)
        for i, t in enumerate(ticks):
            f.write(f"file {changes[t]}\noption framerate 1000\n")
            if i+1 < len(ticks):
                f.write(f"duration {(ticks[i+1]-t)/1000:.3f}\n")


def overlay(cues, directory, width, height, font_path="/System/Library/Fonts/STHeiti Medium.ttc"):
    """Add the caption images as input 1 and burn them into video input 0."""
    _layers(cues, directory, width, height, font_path)
    # The manifest and graph contain only generated names, never caption text.
    return (["-f", "concat", "-safe", "0", "-i", str(directory/"cues.ffconcat")],
            ["-filter_complex", "[0:v:0][1:v:0]overlay=0:H-h:eof_action=repeat,format=yuv420p[v]",
             "-map", "[v]"])


def render(source, target, cues, font_path):
    """Only the frame compositing and media codecs are delegated to FFmpeg."""
    source, target = Path(source).resolve(), Path(target).absolute()
    if source == target or target.exists():
        raise FileExistsError(target)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height:stream_side_data=rotation", "-of", "json", str(source)]))
    if not info.get("streams"):
        raise ValueError("expected a video stream")
    video = info["streams"][0]
    width, height = video["width"], video["height"]
    if any(int(d.get("rotation", 0))%180 for d in video.get("side_data_list", [])):
        width, height = height, width
    with TemporaryDirectory(dir=target.parent) as work:
        directory = Path(work)
        captions, graph = overlay(cues, directory, width, height, font_path)
        dest = directory/"captioned.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
                        *captions, *graph, "-map", "0:a:0", "-c:a", "copy", "-c:v", "libx264",
                        "-crf", "18", "-movflags", "+faststart", str(dest)], check=True)
        os.link(dest, target)


class NoSpeech(ValueError):
    """A valid media file with no usable speech."""


def recognize(path, directory=None, language=None):
    from .voxtral import transcribe

    streams = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(path)])
    if not streams.strip():
        raise NoSpeech("no audio track")
    samples = array("h", subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
        "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]))
    chunks = list(speech_windows(samples))
    if not chunks:
        raise NoSpeech("no speech above the segmentation threshold")
    transcript = transcribe((c[2] for c in chunks), directory, language=language)
    cues = [(t, e, " ".join(text.split())) for (t, e, _), text in zip(chunks, transcript, strict=True)
            if text.strip()]
    if not cues:
        raise NoSpeech("empty transcript")
    return cues


def caption(path, directory=None, *, language=None, burn=False, font=None):
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is required to read audio")
    path = Path(path).resolve(strict=True)
    out = path.with_suffix(".srt")
    video = path.with_name(path.stem+".captioned.mp4")
    if out.exists() or (burn and video.exists()):
        raise FileExistsError("caption output already exists")
    cues = recognize(path, directory, language)
    with out.open("x", encoding="utf8") as f:
        f.write(srt(cues))
    if burn:
        render(path, video, cues, font or "/System/Library/Fonts/STHeiti Medium.ttc")
    return out, video if burn else None
