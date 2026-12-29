# pcc-llm

Run language models locally with [PCC](https://github.com/allstoalls/pcc)
and Metal on Apple silicon. For Muse, Python handles tokenization and
chat, and a native arm64 driver runs all 52 layers on the GPU. They
communicate over a local pipe without an HTTP server.

## What runs here

| Model | Support in pcc-llm |
| --- | --- |
| [Muse Glimmer 1.5 30B](docs/muse.md) | Local text generation from a quantized GGUF, with batched prefill and a reusable KV cache |
| [llama2.c](docs/llama2c.md) | Local generation, constrained JSON, replay and a loopback server |
| [DeepSeek V4.1 Flash 1214](docs/model-packs.md#deepseek-v41-flash-1214-storage) | Inspect GGUF tensors and locate experts. Generate with [ds4](https://github.com/antirez/ds4) separately. |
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

Keep this environment active and run the commands from the pcc-llm checkout.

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

Here `python` is CPython in the virtual environment. By default, the
example builds the driver once with the installed `pcc1`, then reuses it.
It stores the KV cache in FP16 and prefills up to 64 tokens at once. A single `--prompt`
uses low reasoning effort and up to 256 new tokens. Use `--stats` to see
timing and memory, or [change the defaults](docs/muse.md#send-a-prompt).
For repeated requests,
[build once and reuse the driver](docs/muse.md#reuse-a-muse-driver-from-python).
The inference host then needs only Python, pcc-llm, the driver and the model.

## Performance and development

On a 96 GiB M2 Max, the full Muse model averaged **62.62 tokens/s for
prefill and 9.04 tokens/s for decode** across three 4096-token requests
with the pcc1 build. The observed Metal allocation peaked at 11.14 GiB.
Sustained decode still varied with GPU frequency.

- [Benchmark settings, results and numerical checks](docs/muse-validation.md)
- [Metal kernels, batching and memory budgets](docs/muse-metal.md)
- [Development setup and tests](docs/validation.md)
