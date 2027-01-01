# Local media requests, version 1

Run a graph of text, image, audio and video inputs locally on an Apple
silicon Mac. Install the [PCC compiler](../README.md#install), Pillow
and a build of FFmpeg with ffprobe, overlay and libx264.

```sh
python -m pip install '.[media]'
python -m examples.media --check request.json
python -m examples.media request.json
```

The first invocation validates the paths and graph and prints the resolved
dependencies without loading weights. Omit the file or pass `-` to read
JSON from stdin. Relative paths are based on the request file's directory
or the working directory for stdin. Run the commands in a source checkout.
The tool creates new files only. Output folders must already exist.

## One request, several outputs

```json
{
  "version": 1,
  "inputs": [
    {"id": "clip", "type": "video", "path": "clip.mp4", "language": "en"},
    {"id": "photo", "type": "image", "path": "reference.png"},
    {"id": "task", "type": "text", "text": "In one short sentence, name the object in the photo and the fruit mentioned in the recording."}
  ],
  "outputs": [
    {"type": "subtitles", "from": "clip", "path": "clip.srt"},
    {"type": "captioned_video", "from": "clip", "path": "with-captions.mp4"},
    {"id": "summary", "type": "text", "from": ["photo", "clip", "task"], "path": "summary.txt"},
    {"type": "speech", "from": "summary", "speaker": "ryan", "language": "english", "path": "narration.wav"}
  ]
}
```

Each ID is unique, starts with an ASCII letter, and may contain letters,
digits, underscores and hyphens. The maximum length is 64. IDs default to
`in1`, `in2`, ... and `out1`, `out2`, ... in array order. An output can use
one ID or an array of distinct IDs in `from`. Inputs and earlier results
are available. Forward references and duplicate destinations are rejected.
The JSON report lists the ID, type and absolute path of every output.

| Input | Fields |
| --- | --- |
| `text` | `text` |
| `image` | Local `path` |
| `audio`, `video` | Local `path`, optional two-letter transcription `language` such as `en` or `zh` |

| Output | Required extension | Sources and options |
| --- | --- | --- |
| `text` | .txt | Defaults to all inputs. `model` defaults to `qwen4`. `qwen3.5` accepts text and audio transcripts only. `count` limits generated tokens. |
| `subtitles` | .srt | One speech recording or video with speech. Set `from` if more than one matches. |
| `captioned_video` | .mp4 | One video with speech. Optional `font` path. Re-encodes H.264, copies the first audio stream and draws permanent captions. The original audio codec must work in MP4. |
| `speech` | .wav | Text sources. Optional `speaker`, `language` and integer `seed`. Writes mono PCM at 24 kHz. |
| `image` | .png | Text sources. Optional square `size` (128 to 1024 in steps of 16), `steps` (1 to 100), guidance `scale` (1 to 12), integer `seed` and `negative` prompt. |

Speech and image generation consume the most recent text result by
default. Without one they use the text inputs. Use explicit source IDs
to keep unrelated tasks independent. A screenshot can be generated
and read back in one request by referencing the image output from a
later text job.

## Chat content parts

Choose exactly one input form. All three use the same local `outputs`
array and return the same file report. Choose the model on the text
output. There is no HTTP call, API key or cloud fallback.

- `inputs` names local files or text and supports video.
- [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
  uses `messages` with one user turn. Its `content` is a string or an array
  of `text`, `image_url` and `input_audio` parts. Use `image_url.url` for
  the image and `input_audio.data` for base64 audio with `format` set to
  `wav` or `mp3`.
- [Responses](https://developers.openai.com/api/docs/guides/images-vision)
  uses `input` with plain text or one user turn containing `input_text` and
  `input_image` parts. The latter takes an `image_url` string directly.

Both adapters accept local base64 data URLs for PNG, JPEG or WebP.
They reject remote URLs and unsupported fields. The parts become
`in1`, `in2`, ... in order. These adapters cover input syntax only.
The example below uses Chat Completions content parts.

```json
{
  "version": 1,
  "messages": [{"role": "user", "content": [{"type": "text", "text": "Read the green sign."}]}],
  "outputs": [{"type": "speech", "path": "voice.wav", "speaker": "ryan", "language": "english"}]
}
```

The same speech request can also use plain Responses input.

```json
{
  "input": "Read the green sign.",
  "outputs": [{"type": "speech", "path": "voice.wav", "speaker": "ryan", "language": "english"}]
}
```

## Models and limits

The local examples open the following checkpoints in the default macOS
Atomic Chat data directory under `~/Library/Application Support/Atomic Chat/data`.
The application can be closed. No external inference library, server or
model download is used. Python schedules PCC workers and the model-specific
Metal kernels. FFmpeg handles demuxing, audio resampling, frame extraction,
overlay and encoding. Pillow decodes and resizes still images and draws text.

- Qwen4 uses the [AD-Q6_K shards](qwen4.md) and the matching `mmproj.gguf`
  for images. A video contributes **one midpoint frame** and a transcript
  if speech is available. Silent videos can still be described.
  A single frame cannot represent every action in a clip. The 2,048-token
  context includes image patches and the requested output.
- Qwen3.5-9B uses the two MLX 8-bit affine safetensors files, config and
  tokenizer from `~/Models/Qwen3.5-9B-8bit`. It accepts up to 1,024 tokens
  including output. The implementation directly reads the packed numbers.
- Voxtral Mini 3B 2507 uses `llamacpp/models/ggml-org/Voxtral-Mini-3B-2507-Q4_K_M`.
  The two files are `model.gguf` and `mmproj.gguf`. The engine detects
  utterances by energy in 20 ms frames, then transcribes each clip.
  Caption timing is approximate, with no word-level alignment. Use short
  recordings with clear speech. PCM is currently held in host memory.
- Qwen3-TTS uses `audio/models/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf`.
  The preset speaker defaults to `ryan`. Use `vivian` with `chinese` for
  Chinese speech. Keep inputs short, up to 230 text tokens and 128 generated
  codec frames. It does not clone voices.
- Qwen-Image uses `diffusion/models/qwen-image/qwen-image-Q4_K_M.gguf`,
  the Qwen2.5-VL 7B Instruct Q4_K_M encoder and the BF16 Qwen-Image VAE in
  `diffusion/models/shared`. It generates a still image from text.

Each call reuses a source transcript across outputs. Independent requests
start with new model state. If a model fails, the request does not switch to
a remote provider. A standalone caption command is also available.

```sh
python -m examples.caption clip.mp4 --language en --burn
```

This writes `clip.srt` and `clip.captioned.mp4`. Omit `--burn` for SRT alone.

## End-to-end regression

With all checkpoints staged, the following test uses the macOS Samantha
voice for the input fixture only. It generates a cup image, combines that
image and a spoken recording in one answer, synthesizes the answer and
checks the captions and audio stream. It invokes the public CLI.

```sh
PCC_LLM_MEDIA_E2E=1 python -m pytest -o addopts= -q tests/local_model/test_media.py::test_local_media_end_to_end
```
