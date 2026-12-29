# Muse Glimmer 1.5 30B

Run the commands in this guide from the pcc-llm repository root.
For repeated requests, [reuse a driver](#reuse-a-muse-driver-from-python)
and keep the session open. For one request, use the [chat example](#send-a-prompt).

## Checkpoint

The explicit download command below fetches the complete 52-layer text
checkpoint used for the local checks, including the tokenizer and template.
It does not fetch a vision adapter or speculative drafter. The 11,805,729,024
byte file comes from [ISTA-DASLab revision 910b6e20](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394).
The downloader resumes verified ranges and checks the full SHA-256 before
publishing a local file. It refuses to replace a mismatched existing file.

```sh
python -m scripts.muse_model
python -m scripts.muse_model --verify-only
model="$HOME/Models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
```

The pinned SHA-256 is `fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0`.
For another local Muse GGUF, chat requires the embedded Llama 4 byte
vocabulary, merges and [Meta's 1.5 chat template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja).

## Build the driver

Use the [installation steps](../README.md#install) to install PCC in the
same Python environment as pcc-llm. If you have a local macOS arm64
candidate wheel, replace the final install command with the following,
using the actual path to the wheel.

```sh
python -m pip install /path/to/python_cc-0.1.8-py3-none-macosx_12_0_arm64.whl '.[compiler]'
python -c 'import pcc; print(pcc.__file__)'
command -v pcc1
```

The installed wheel at [d15db3988](https://github.com/allstoalls/pcc/commit/d15db3988)
was tested with both frontends on macOS arm64. The
[performance comparison](muse-validation.md#muse-metal-results) used a
later compiler revision, c8bfcece5.

## Send a prompt

From the pcc-llm checkout, `python -m examples.packed_model` runs
[examples/packed_model.py](../examples/packed_model.py). Without a prompt
it inspects the file. With `--encode-only` it tokenizes without a GPU.
For generation it builds the driver with the installed `pcc1`.
The chat benchmark, fixed-length benchmark and answer checker share
these settings.

| Option | Default | When to override |
| --- | --- | --- |
| `--compiler` | `pcc1` | Choose `pcc0` for the CPython frontend or pass an explicit native executable path. |
| `--kv-dtype` | `f16` | Use `f32` for the numerical reference path. |
| `--batch-size` | `64` | Reduce the prefill chunk to save scratch space. The full 64-token FP16 path uses matrix multiplication. |

Single-message `--prompt` uses low reasoning effort so a short answer
can fit the default budget. Set `--reasoning-effort` to `medium`, `high` or
`xhigh` and increase `--count` for longer reasoning. Structured `--chat`
requests keep the model template defaults unless the request overrides them.

The example reserves the prompt length plus the output budget by default.
The chat benchmark reserves 4608 positions and defaults to 256 new tokens.
A 4096-token input with that budget needs at least 4352 positions.
Set `--context` to the total capacity. The batch size affects prefill only.

```sh
python -m examples.packed_model "$model"
python -m examples.packed_model "$model" --prompt "What is the capital of Japan?" --count 256 --stats
python -m scripts.check_muse_answers "$model"
```

```sh
python -m examples.packed_model "$model" --prompt "Explain a circular buffer" --encode-only
python -m examples.packed_model "$model" --prompt "Explain a circular buffer" --count 512
echo '{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}],"reasoning_effort":"low"}' | python -m examples.packed_model "$model" --chat --count 256
python -m examples.packed_model "$model" --tokens 200000 42 --count 1
```

`--encode-only` works without Metal. The chat JSON accepts `messages`,
`tools`, `reasoning_effort`, `current_date`, `cutoff_date`,
`deferred_render_mode` and `response_format`. The date defaults to the local
date. Set it explicitly to reproduce a prompt. The effort options are
`low`, `medium`, `high` and the template default `xhigh`. Tool descriptions,
namespace deferral, calls, results and JSON schema instructions are rendered
into the prompt. The command never executes a tool. Schema guidance here
does not constrain individual token choices. Media inputs are refused.

The response separates user-visible text, commentary and completed tool
calls. A budget that expires before the public answer can return empty
content with `finish_reason` set to `length`. Increase `--count` in that case.
Chat defaults to 256 new tokens. The raw token mode defaults to one.
Decoding is greedy. EOM separates messages, while EOT and EOS end a turn.

## Command-line startup

With an installed PCC wheel, `examples.packed_model` reuses the native
driver across launches. It keeps a private image under
`~/Library/Caches/pcc-llm`. The cache contains no prompts, generated
tokens, KV state or weights. The executable for each session is a
temporary copy. The GPU still loads the model and initializes pipelines.

Use `--stats` to see `driver.compiler`, `driver.cache` and `driver.prepare_ms`.
A hit reuses an intact image. A miss builds and saves one. A bypass builds
without saving, for example with `--no-driver-cache`, a PCC source override,
an unrelated compiler binary or an unavailable private cache directory.
Compiler and driver changes invalidate the image. A compiler error still
ends the request. The measurement scripts build from scratch.

## Reuse a Muse driver from Python

Build once on the Mac with `pcc1` from the active environment. Pass
`compiler=None` to use the host API. Rebuild after changing
the driver or its protocol. The build directory contains intermediate
sources and IR alongside the executable.

```sh
python -c 'from pcc_llm.muse_metal import build_muse_runner; print(build_muse_runner("build/muse"))'
```

The example below uses the default download path. Adjust it for a different file.
In a Python environment with the matching `pcc_llm` package, pass the
executable to `MetalMuse`. This step needs neither the PCC source tree
nor a compiler on `PATH`. Only run a driver you trust. Keep the session
open across requests to reuse a conversation prefix.

```python
from pathlib import Path

from pcc_llm.muse_chat import MuseChat
from pcc_llm.muse_metal import MetalMuse
from pcc_llm.packs import open_pack

runner = Path("build/muse/muse-runner").resolve()
with open_pack(Path.home() / "Models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf") as pack:
    chat = MuseChat(pack.metadata)
    with MetalMuse(pack, runner, context=4096) as model:
        messages = [{"role": "user", "content": "What is the capital of Japan?"}]
        reply = chat.complete(model, messages, 256, reasoning_effort="low")
        print(reply["message"])
```

`model.generate` reuses an exact retained token prefix. Divergence starts
at position zero so an overwritten local window is never read as history.
Budget and token validation precede dispatch. Cancelling an in-flight device
request closes the session. A device failure raises an error.

See [Metal execution](muse-metal.md) for cache sizing and [validation](muse-validation.md) for numerical checks.
