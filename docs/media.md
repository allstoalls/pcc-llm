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
| `audio` | Local `path`, optional two-letter transcription `language` such as `en` or `zh` |
| `video` | Local `path`, optional transcription `language` and `frames` (1 to 12 samples, default 5) |

| Output | Required extension | Sources and options |
| --- | --- | --- |
| `text` | .txt | Defaults to all inputs. `model` defaults to `qwen4`. `qwen3.5` accepts text and audio transcripts only. `count` limits generated tokens. |
| `subtitles` | .srt | One speech recording or video with speech. Set `from` if more than one matches. |
| `captioned_video` | .mp4 | One video with speech. Optional `font` path. Re-encodes H.264, copies the first audio stream and draws permanent captions. The original audio codec must work in MP4. |
| `video` | .mp4 | Text sources. Generates a new 24 fps clip with stereo audio. Optional `width`, `height`, `frames`, integer `seed`, boolean `audio` and `caption` text ID. |
| `speech` | .wav | Text sources. Optional `speaker`, `language` and integer `seed`. Writes mono PCM at 24 kHz. |
| `image` | .png | Text sources. Optional square `size` (128 to 1024 in steps of 16), `steps` (1 to 100), guidance `scale` (1 to 12), integer `seed` and `negative` prompt. |

Speech, image and video generation consume the most recent text result by
default. Without one they use the text inputs. Use explicit source IDs
to keep unrelated tasks independent. A later text job can reference
generated images, video, speech or a captioned video. A subtitles job
can reference generated speech or a video containing speech.

## Compose a scene from an image, video and text

[media_av.json](../examples/media_av.json) is a complete request. Place
it next to `reference.png` and `input.mp4`, then run the following in the
checkout with the path to that directory.

```sh
python -m examples.media --check "$dir/media_av.json"
python -m examples.media "$dir/media_av.json"
```

The example asks Qwen4 to identify an object in the photo, the first and
last colors of a video, and a spoken apple count. It sends the answer to
both Qwen-Image and LTX. Change the three text inputs for other material.

| File | Source |
| --- | --- |
| `summary.txt` | Photo, ordered video frames, speech transcript and question |
| `picture.png` | Still-image instructions and the summary |
| `scene.mp4` | Video instructions and the summary, with sound decoded from LTX and the summary drawn into the frames |
| `original-captioned.mp4` | Input footage with Voxtral speech captions and the original audio |

For a generated video, `"caption": "summary"` refers to a text input or an
earlier text result. It displays that text over the clip, splitting long
captions into two-line groups. It does not assume that sound effects are
speech. To transcribe actual dialogue, use a `captioned_video` job with
the source video's ID. Both paths render permanent subtitles.

On video inputs, `frames` controls the number of sampled images. The
sampler chooses distinct frames in order, including the first and last.
It uses fewer images if the clip is shorter. Set `frames` to 1 for the
midpoint alone. On video outputs, `frames` is the number of frames to
generate. Use `"audio": false` for silent output without the audio VAE.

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

## Generate a video and describe it

In this example only the first input reaches LTX. Qwen4 receives the
generated clip and the second input. This lets you check the result
without showing Qwen4 the original prompt.

```json
{
  "version": 1,
  "input": [{"role": "user", "content": [
    {"type": "input_text", "text": "A yellow rubber duck floats in a blue pool. The yellow duck bobs gently as ripples spread around it in the sparkling water. Close camera in bright daylight."},
    {"type": "input_text", "text": "In one sentence identify the floating object and the color of the water in the video."}
  ]}],
  "outputs": [
    {"id": "scene", "type": "video", "from": "in1", "path": "scene.mp4"},
    {"type": "text", "from": ["scene", "in2"], "count": 40, "path": "description.txt"}
  ]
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
  for images. Video frames are encoded as ordered images together with
  the transcript when speech is available. Events between samples may be
  missed. The 8,192-token Qwen4 limit includes the prompt, visual tokens and
  output budget. Image resolution is reduced when needed. If even the
  minimum size will not fit, reduce the number of frames or output tokens.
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
- LTX-2.3 uses `diffusion/models/ltx-2/ltx-2.3-22b-distilled-Q4_K_M.gguf`,
  the Gemma 3 12B IT QAT UD-Q4_K_XL encoder in
  `diffusion/models/shared/unsloth--gemma-3-12b-it-qat-GGUF` and the
  matching distilled embeddings connectors, video VAE and
  `ltx-2.3-22b-distilled_audio_vae.safetensors` in
  `diffusion/models/shared/unsloth--LTX-2.3-GGUF`. The eight-step sampler
  updates both latent streams. The audio decoder produces a stereo mel
  spectrogram. The vocoder synthesizes 16 kHz audio and the bandwidth
  extension network adds high frequencies at 48 kHz. The MP4 muxer pads
  the short final audio tail to the video duration and encodes AAC.
  No spatial upscaler is used. The defaults are
  256 × 160 pixels, 17 frames and seed 42. Use 128 to 512 pixels per axis
  in multiples of 32, 9 to 121 frames in increments of 8 and at most 128
  prompt tokens. The product of `width / 32`, `height / 32` and
  `(frames - 1) / 8 + 1` must fit 2,048 latent positions. For example,
  384 × 224 at 121 frames uses 1,344 positions. At 512 × 512 the same
  budget allows 57 frames. The 1,024 text connector positions remain
  independent of the video buffer size.

Each call reuses a source transcript across outputs. Independent requests
start with new model state. If a model fails, the request does not switch to
a remote provider. A standalone caption command is also available.

```sh
python -m examples.caption clip.mp4 --language en --burn
```

This writes `clip.srt` and `clip.captioned.mp4`. Omit `--burn` for SRT alone.

## Measuring latency

Run the same request in two fresh directories with identical input files
and no existing outputs. On macOS, use the installed PCC wheel and run
one measurement at a time from a checkout.

```sh
python -m scripts.measure_media "$dir/media_av.json" > "$dir/timing.json"
```

The JSON separates driver preparation from request wall time. Stage times
are exclusive. The two setup entries include loading, host-side processing
and any work outside the named model calls. The macOS footprint sampler
sums the Python host and active Metal workers every 100 ms. It excludes
FFmpeg and can miss short peaks. It does not count all file-backed weights
as resident. Use the mapped model size separately for capacity planning.

Qwen-Image shares timestep projections between positive and negative
guidance passes. Qwen-Image and LTX use vectorized quantized-weight loads,
32- or 64-row matrix tiles and four-query attention with FP32 accumulation.
The image step count, guidance strength and LTX sampler are unchanged.

### Local comparison with d063697

A 96 GiB Apple silicon Mac ran [the example](../examples/media_av.json)
once per revision in separate processes. Both used CPython 3.15.3, the
installed python-cc 0.1.8 pcc1 compiler, the same full checkpoints and
the same measurement script. The Qwen-Image output was 384 × 384 with
15 steps, guidance 3 and seed 7. LTX generated 49 frames at 384 × 224
with stereo audio and seed 42. The answer, PNG, generated MP4 and
captioned source MP4 matched byte for byte.

| Stage | d063697 (s) | Optimized (s) |
| --- | ---: | ---: |
| Speech recognition and frame extraction | 8.97 | 7.54 |
| Qwen4 vision and answer | 20.49 | 10.97 |
| Qwen-Image setup and text encoding | 5.14 | 3.78 |
| Qwen-Image denoising | 291.74 | 86.25 |
| Image decoding | 0.79 | 0.69 |
| LTX setup and text encoding | 7.17 | 6.12 |
| LTX denoising | 233.02 | 54.70 |
| Video decoding | 9.19 | 5.98 |
| Audio decoding | 0.72 | 0.71 |
| MP4 encoding and source captions | 0.36 | 0.37 |
| **Request** | **577.59** | **177.12** |
| Cold driver preparation | 32.24 | 32.22 |
| **Entire run including process startup** | **611.12** | **210.85** |

Peak sampled host and worker physical footprint was 686.8 versus
681.7 MiB. Peak process-tree RSS sampled at 250 ms was 404.7 versus
406.8 MiB. Both measures omit much of the shared file mapping. The
Qwen4 trunk alone maps about 29 GiB. Treat memory as roughly unchanged.
A single pair of runs cannot separate OS page caching and host load
from small differences in the shorter stages.

## End-to-end regression

With all checkpoints staged, the following test uses the macOS Samantha
voice for the input fixture only. It generates a cup image, combines that
image and a spoken recording in one answer, synthesizes the answer and
checks the captions and audio stream. It invokes the public CLI.

```sh
PCC_LLM_MEDIA_E2E=1 python -m pytest -o addopts= -q tests/local_model/test_media.py::test_local_media_end_to_end
```

For a separate video generation check, stage LTX-2.3 and Qwen4 with
its vision projector. The test checks stereo sound and geometry and asks
the vision model to describe the generated scene.

```sh
PCC_LLM_LTX_E2E=1 python -m pytest -o addopts= -q tests/local_model/test_media.py::test_video_roundtrip
```

To repeat the full example test, put a red kettle image in `reference.png`
and a green-to-blue clip with a spoken count of three apples in
`input.mp4`. Set `PCC_LLM_AV_INPUTS` to their directory. The test writes
to a fresh directory and checks the shared answer, image, video streams,
audio duration and original audio packets.

```sh
PCC_LLM_AV_INPUTS="$dir" python -m pytest -o addopts= -q tests/local_model/test_media_av.py::test_full_media_av_example
```
