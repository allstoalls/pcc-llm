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

## Run Muse

Use Python 3.13 or later. Run the examples from the source checkout.
Start with an existing GGUF or [download the tested model](docs/muse.md#checkpoint)
(about 11 GiB).

```sh
git clone https://github.com/allstoalls/pcc-llm.git
cd pcc-llm
model="$HOME/Models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
```

You can inspect the model and tokenize a prompt with Python alone.

```sh
python -m examples.packed_model "$model"
python -m examples.packed_model "$model" --prompt "Hello" --encode-only
```

For generation, point `PYTHONPATH` at a [compatible PCC checkout](docs/muse.md#build-the-driver).
This command builds the driver and prints a chat response.

```sh
echo '{"messages":[{"role":"user","content":"What is the capital of Japan?"}],"reasoning_effort":"low"}' | \
  PYTHONPATH=/path/to/pcc python -m examples.packed_model "$model" \
    --chat --count 256 --kv-dtype f16 --batch-size 64 --stats
```

The answer is in `message.content`. The `--stats` option adds timing and memory data.

**The compiler is needed only to build the Muse driver.** The default
build runs PCC under CPython (`pcc0`). A native compiler (`pcc1`) is
optional. [Build once and reuse the driver](docs/muse.md#reuse-a-muse-driver-from-python)
to run from ordinary Python without installing PCC on the inference host.

## Performance and development

On a 96 GiB M2 Max, the full Muse model averaged **62.62 tokens/s for
prefill and 9.04 tokens/s for decode** across three 4096-token requests
with the pcc1 build. The observed Metal allocation peaked at 11.14 GiB.
Sustained decode still varied with GPU frequency.

- [Benchmark settings, results and numerical checks](docs/muse-validation.md)
- [Metal kernels, batching and memory budgets](docs/muse-metal.md)
- [Development setup and tests](docs/validation.md)
