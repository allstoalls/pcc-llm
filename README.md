# pcc-llm

Run language models locally with [PCC](https://github.com/allstoalls/pcc)
and Metal on Apple silicon. Python handles tokenization and schedules
the model over a local pipe. A native arm64 process runs Metal kernels
and reads weights from the SSD. No HTTP server is required.

For [one request with multiple inputs and outputs](docs/media.md),
use `python -m examples.media request.json`. A video, a photo and a
question can produce captions, an annotated MP4, a summary and a spoken
version of the summary.

## What runs here

For controlled inference experiments see [attention bias](docs/llama2c.md#steering-attention)
and [local edits on image and video latent buffers](docs/latent.md).

| Model | Support in pcc-llm |
| --- | --- |
| [Muse Glimmer 1.5 30B](docs/muse.md) | Local text generation from a quantized GGUF, with batched prefill and a reusable KV cache |
| [llama2.c](docs/llama2c.md) | Local generation, constrained JSON, replay and a loopback server |
| [DeepSeek V4.1 Flash 1214](docs/flash.md) | Local text generation from the TQ2 GGUF, with SSD streaming for experts and Engram embeddings |
| [Qwen4-35B-A3B](docs/qwen4.md) | Text, photos and sampled video frames with resident or SSD-backed experts |
| [Qwen3.5-9B](docs/media.md) | Text generation from MLX affine 8-bit shards |
| [Voxtral Mini 3B](docs/media.md) | Local speech transcription and subtitles |
| [Qwen3-TTS 1.7B](docs/media.md) | Text to 24 kHz speech with CustomVoice presets |
| [Qwen-Image](docs/media.md) | Text to PNG with a Qwen2.5-VL encoder and a Wan decoder |
| [LTX-2.3 22B distilled](docs/media.md#generate-a-video-and-describe-it) | Generate short MP4 clips with stereo sound and optional hard subtitles |
| [Other GGUF and Strata packs](docs/model-packs.md) | Support varies by model, from file inspection to individual operators. [Strata](docs/strata.md) can serve complete models separately. |

## Install

Use Python 3.13 or later on an Apple silicon Mac. The `python-cc` wheel
provides the PCC Python package and the native `pcc1` compiler. No PCC
source checkout or `PYTHONPATH` setting is needed.

The compiler extra requires `python-cc>=0.1.8`. If that version is not
yet on PyPI, use a [local candidate wheel](docs/muse.md#build-the-driver)
in place of the final install command below.

```sh
git clone https://github.com/allstoalls/pcc-llm.git
cd pcc-llm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[compiler]'
```

Run the commands from the pcc-llm checkout. If your shell's `python`
cannot import `pcc`, the default `pcc1` path can also build the driver
using the checkout's `.venv` without activation. A `pcc1` executable on
`PATH` alone does not supply the Python backend used for linking.
With `--stats`, `driver.compiler_env` shows `.venv` when this happens.

## Run Qwen4 with pcc1

If you have one [Qwen4 AD-Q6_K download](docs/qwen4.md) in Atomic Chat's
default macOS folder, quit the app to free memory and run

```sh
python -m examples.packed_model qwen4 --prompt "What is 17 times 23?" --stream
```

You can replace `qwen4` with the folder or first shard. PCC reads the
files directly. The text path supports up to 2,048 tokens including output.

## Run Muse with pcc1

Download the [complete text checkpoint](docs/muse.md#checkpoint) once
(about 11 GiB). The downloader verifies existing files before reuse.

```sh
python -m scripts.muse_model
```

Set `model` to the file from the previous step. Ask a question with
`examples.packed_model`. The answer is in `message.content`.

```sh
model="$HOME/Models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
python -m examples.packed_model "$model" --prompt "What is the capital of Japan?"
```

Here `python` is CPython in the virtual environment. The default
`--compiler pcc1` builds the native Metal driver with the installed
compiler. For Muse, `--compiler pcc0` builds the same driver with
`python -m pcc`. Each compiler has its own driver cache.

```sh
python -m examples.packed_model "$model" --compiler pcc0 --prompt "What is the capital of Japan?"
```

Muse stores the KV cache in FP16 and prefills up to 64 tokens at once.
A single `--prompt` uses low reasoning effort and up to 256 new tokens.
Use `--stats` to see
timing and memory, or [change the defaults](docs/muse.md#send-a-prompt).
For repeated requests,
[build once and reuse the driver](docs/muse.md#reuse-a-muse-driver-from-python).
The inference host then needs only Python, pcc-llm, the driver and the model.

## Run DeepSeek V4.1 Flash 1214 with pcc1

Use the [single-file TQ2 checkpoint](docs/flash.md#checkpoint) on a
local SSD. The 40-layer text path sizes its expert cache at startup.
The 4,608-token context fits 4,096 input tokens and 512 new tokens.
Set `model` to your downloaded file.

```sh
model="$HOME/Models/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf"
python -m examples.packed_model "$model" --compiler pcc1 --prompt "What is 17 times 23?" --stream
```

Flash requires `pcc1`, the default. The `--compiler pcc1` flag is optional.
Remove `--stream` for JSON. In Python, use
[`FlashEngine` with separate sessions](docs/flash.md#share-one-engine-across-conversations)
to share one model across conversations. See [Flash requirements, limits
and the 4,096-token comparison with ds4](docs/flash.md).

## Performance and development

On a 96 GiB M2 Max, the full Muse model averaged **62.62 tokens/s for
prefill and 9.04 tokens/s for decode** across three 4096-token requests
with the pcc1 build. The observed Metal allocation peaked at 11.14 GiB.
Sustained decode still varied with GPU frequency.

- [Benchmark settings, results and numerical checks](docs/muse-validation.md)
- [Metal kernels, batching and memory budgets](docs/muse-metal.md)
- [Development setup and tests](docs/validation.md)
