"""Version 1 of the local, ordered media request format."""

import base64
import math
import os
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from . import captions


INPUTS = {"text", "image", "audio", "video"}
OUTPUTS = {"text": ".txt", "speech": ".wav", "image": ".png", "video": ".mp4",
           "subtitles": ".srt", "captioned_video": ".mp4"}
OPTIONS = {"text": {"count", "model"}, "speech": {"speaker", "language", "seed"},
           "image": {"size", "steps", "seed", "scale", "negative"},
           "video": {"width", "height", "frames", "seed"},
           "subtitles": set(), "captioned_video": {"font"}}


def _source_type(node):
    """Generated media can be reused by the same consumers as local files."""
    kind = node["type"]
    return {"speech": "audio", "captioned_video": "video"}.get(kind, kind)


def _fields(obj, allowed):
    if not isinstance(obj, dict) or not obj.keys() <= allowed:
        raise ValueError(f"expected an object with fields {sorted(allowed)}")


def _string(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return value


def _identifier(node, default, nodes):
    key = _string(node.get("id", default))
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,63}", key) or key in nodes:
        raise ValueError(f"invalid or duplicate media ID {key}")
    return key


def _messages(messages, tmp, *, responses):
    """Normalize a single local user turn from either OpenAI input format."""
    if responses and isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    text_type, image_type = ("input_text", "input_image") if responses else ("text", "image_url")
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("expected one user turn")
    msg = messages[0]
    _fields(msg, {"role", "content", "type"} if responses else {"role", "content"})
    if msg.get("role") != "user" or msg.get("type", "message") != "message":
        raise ValueError("expected a user message")
    parts = msg.get("content")
    if isinstance(parts, str):
        parts = [{"type": text_type, "text": parts}]
    if not isinstance(parts, list):
        raise ValueError("expected text or content parts")
    for i, part in enumerate(parts):
        _fields(part, {"type", "text", "image_url", "input_audio"})
        kind = part.get("type")
        if kind == text_type:
            _fields(part, {"type", "text"})
            yield {"type": "text", "text": _string(part.get("text"))}
            continue
        if kind == image_type:
            _fields(part, {"type", "image_url"})
            image = part.get("image_url")
            if not responses:
                _fields(image, {"url"})
                image = image.get("url")
            url = _string(image)
            match = re.fullmatch(r"data:image/(jpeg|png|webp);base64,(.+)", url)
            if not match:
                raise ValueError("image_url requires a local base64 data URL")
            ext, payload = match.groups()
            media = "image"
        elif kind == "input_audio" and not responses:
            _fields(part, {"type", "input_audio"})
            audio = part.get(kind)
            _fields(audio, {"data", "format"})
            ext = audio.get("format")
            if ext not in ("wav", "mp3"):
                raise ValueError("expected wav or mp3")
            payload = _string(audio.get("data"))
            media = "audio"
        else:
            raise ValueError("unsupported message content part")
        file = tmp/f"input-{i}.{ext}"
        file.write_bytes(base64.b64decode(payload, validate=True))
        yield {"type": media, "path": str(file)}


def _options(kind, options):
    limits = {"count": (1, 2047), "steps": (1, 100), "size": (128, 1024)}
    if kind == "video":
        from .ltx import dimensions
        dimensions(**{k: v for k, v in options.items() if k != "seed"})
    for key, value in options.items():
        if kind == "video" and key != "seed":
            continue
        if key in limits:
            low, high = limits[key]
            if type(value) is not int or not low <= value <= high or (key == "size" and value%16):
                raise ValueError(f"invalid {kind} {key}")
        elif key == "seed":
            if type(value) is not int:
                raise ValueError("seed must be an integer")
        elif key == "scale":
            if type(value) not in (int, float) or not 1 <= value <= 12:
                raise ValueError("expected guidance scale in 1..12")
        elif key == "negative":
            if not isinstance(value, str):
                raise ValueError("negative prompt must be text")
        else:
            _string(value)
    if options.get("model", "qwen4") not in ("qwen4", "qwen3.5"):
        raise ValueError("unknown local text model")


def plan(request, base, tmp):
    _fields(request, {"version", "inputs", "outputs", "messages", "input"})
    if type(request.get("version", 1)) is not int or request.get("version", 1) != 1:
        raise ValueError("unsupported media request version")
    keys = request.keys() & {"inputs", "input", "messages"}
    if len(keys) != 1:
        raise ValueError("supply exactly one of inputs, input and messages")
    source = keys.pop()
    inputs = request[source]
    if source != "inputs":
        inputs = list(_messages(inputs, tmp, responses=source == "input"))
    outputs = request.get("outputs")
    if not all(isinstance(v, list) and v for v in (inputs, outputs)):
        raise ValueError("expected nonempty inputs and outputs arrays")
    nodes, paths = {}, set()
    for i, item in enumerate(inputs, 1):
        _fields(item, {"id", "type", "text", "path", "language"})
        kind = _string(item.get("type"))
        if kind not in INPUTS:
            raise ValueError(f"unsupported input {kind}")
        key = _identifier(item, f"in{i}", nodes)
        if kind == "text":
            _fields(item, {"id", "type", "text"})
            nodes[key] = dict(type=kind, text=_string(item.get("text")))
        else:
            _fields(item, {"id", "type", "path"} | ({"language"} if kind != "image" else set()))
            path = (base/Path(_string(item.get("path"))).expanduser()).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"expected a local file {path}")
            if "language" in item and not re.fullmatch("[a-z]{2}", _string(item["language"])):
                raise ValueError("expected a two-letter transcription language")
            nodes[key] = dict(type=kind, path=path, language=item.get("language"))
    original = list(nodes)
    latest = None
    jobs = []
    for i, item in enumerate(outputs, 1):
        if not isinstance(item, dict) or _string(item.get("type")) not in OUTPUTS:
            raise ValueError("unknown output type")
        kind = item["type"]
        _fields(item, {"id", "type", "path", "from"} | OPTIONS[kind])
        key = _identifier(item, f"out{i}", nodes)
        path = (base/Path(_string(item.get("path"))).expanduser()).absolute()
        if path.suffix.lower() != OUTPUTS[kind] or not path.parent.is_dir():
            raise ValueError(f"expected an existing directory and a {OUTPUTS[kind]} output")
        if path.exists() or path.is_symlink() or path.resolve() in paths:
            raise FileExistsError(path)
        paths.add(path.resolve())
        allowed = {"text": INPUTS, "speech": {"text"}, "image": {"text"}, "video": {"text"},
                   "subtitles": {"audio", "video"}, "captioned_video": {"video"}}[kind]
        default = [k for k in original if nodes[k]["type"] in allowed]
        if latest and kind in ("speech", "image", "video"):
            default = [latest]
        refs = item.get("from", default)
        if isinstance(refs, str):
            refs = [refs]
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(k, str) or k not in nodes or _source_type(nodes[k]) not in allowed for k in refs)
                or len(set(refs)) != len(refs)
                or (kind in ("subtitles", "captioned_video") and len(refs) != 1)):
            raise ValueError(f"missing, ambiguous or invalid sources for {key}")
        if kind in ("subtitles", "captioned_video") and nodes[refs[0]].get("silent"):
            raise ValueError("generated video is silent and cannot supply speech")
        options = {k: item[k] for k in OPTIONS[kind] if k in item}
        _options(kind, options)
        if options.get("model") == "qwen3.5" and any(_source_type(nodes[k]) in ("image", "video") for k in refs):
            raise ValueError("Qwen3.5 supports text and transcripts only")
        if "font" in options:
            options["font"] = (base/Path(_string(options["font"])).expanduser()).resolve(strict=True)
        nodes[key] = dict(type=kind, path=path)
        if kind == "video":
            nodes[key]["silent"] = True
        jobs.append((key, refs, options))
        if kind == "text":
            latest = key
    return nodes, jobs


def _frame(path, tmp):
    duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", str(path)]))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("expected a finite video duration")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", str(duration*.5),
                    "-i", str(path), "-frames:v", "1", str(tmp)], check=True)
    if not tmp.is_file():
        raise ValueError(f"cannot extract frame from {path}")
    return tmp


def _answer(prompt, images, count=128, model="qwen4"):
    if model == "qwen3.5":
        from .qwen35 import generate
        return generate(prompt, count=count)
    from .packs import open_pack
    from .qwen4 import Qwen4Tokenizer, model_parts
    from .qwen4_metal import generate
    from .qwen_vision import visual_prompt

    with open_pack(*model_parts(["qwen4"])) as pack:
        tok = Qwen4Tokenizer(pack.metadata)
        if images:
            ids, visual = visual_prompt(pack, tok, prompt, images)
        else:
            ids = tok.chat([{"role": "user", "content": prompt}])
            visual = None
        result, _ = generate(pack, ids, count, visual=visual)
        return tok.decode(result)


def run(request, *, base=None):
    """Validate dependencies before GPU work. Reuse transcripts within this call only."""
    base = Path(base or ".").resolve()
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        nodes, jobs = plan(request, base, tmp)
        transcripts, frames, result, staged = {}, {}, [], []

        def cues(key, *, optional=False):
            node = nodes[key]
            if node.get("silent"):
                return []
            if key not in transcripts:
                try:
                    transcripts[key] = captions.recognize(node["path"], language=node.get("language"))
                except captions.NoSpeech:
                    if _source_type(node) != "video":
                        raise
                    transcripts[key] = []
            if not transcripts[key] and not optional:
                raise captions.NoSpeech(f"video {key} needs speech for captions")
            return transcripts[key]

        for key, refs, options in jobs:
            node = nodes[key]
            kind, target = node["type"], node["path"]
            work = Path(stack.enter_context(TemporaryDirectory(dir=target.parent)))
            dest = work/target.name
            node["path"] = dest
            if kind == "subtitles":
                dest.write_text(captions.srt(cues(refs[0])), encoding="utf8")
            elif kind == "captioned_video":
                source = refs[0]
                transcripts[key] = cues(source)
                captions.render(nodes[source]["path"], dest, transcripts[key],
                                options.get("font", "/System/Library/Fonts/STHeiti Medium.ttc"))
            elif kind == "text":
                text, images = [], []
                for source in refs:
                    obj = nodes[source]
                    source_kind = _source_type(obj)
                    if source_kind == "text":
                        text.append(obj["text"])
                    if source_kind in ("audio", "video"):
                        lines = " ".join(c[2] for c in cues(source, optional=True))
                        if lines:
                            text.append(f"Transcript of {source}:\n{lines}")
                    if source_kind == "video":
                        if source not in frames:
                            frames[source] = _frame(obj["path"], tmp/(source+".png"))
                        images.append(frames[source])
                        text.append(f"Image {len(images)} is the middle frame of {source}.")
                    if source_kind == "image":
                        images.append(obj["path"])
                        text.append(f"Image {len(images)} is {source}.")
                node["text"] = _answer("\n".join(text), images, **options)
                dest.write_text(node["text"]+"\n", encoding="utf8")
            elif kind == "speech":
                from .qwen_speech import synthesize, write_wave
                write_wave(dest, synthesize("\n".join(nodes[k]["text"] for k in refs), **options))
            elif kind == "video":
                from .ltx import generate
                generate("\n".join(nodes[k]["text"] for k in refs), dest, **options)
            else:
                from .qwen_image import generate
                dest.write_bytes(generate("\n".join(nodes[k]["text"] for k in refs), **options))
            staged.append((dest, target))
            result.append(dict(id=key, type=kind, path=str(target)))
        published = []
        try:
            for dest, target in staged:
                os.link(dest, target)
                published.append((dest, target))
        except OSError:
            for dest, target in published:
                if target.exists() and dest.samefile(target):
                    target.unlink()
            raise
        return result
