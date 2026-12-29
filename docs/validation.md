# Development and validation

Use Python 3.13 or later from the repository root. Install the Python
package with `python -m pip install .` to use it from another directory.
The example modules and test helpers are part of the source checkout.

Choose the revision and prerequisites for the path under test.

- [Muse on Metal](muse.md#build-the-driver) and [full-model checks](muse-validation.md)
- [Local GGUF and Strata readers](model-packs.md#packed-operations)
- [llama2.c generation](llama2c.md#run-a-llama2c-model) and [loopback server](llama2c.md#loopback-server)
- [Dense checkpoint and tokenizer fixtures](coder-reference.md)
- [External Strata protocol](strata.md#model-coverage)

## Source overrides for compiler development

The [installed wheel](../README.md#install) supplies the compiler and its
Python modules. To work on PCC itself, set `PYTHONPATH` to the repository
root that contains `pcc/__init__.py`. The `--compiler` argument of the
Muse benchmark accepts the path to the executable file, or `pcc1` when
the matching executable is on `PATH`. Keep both at the same revision.

## Host and device checks

Set `PYTHONPATH` to a compatible PCC source checkout. The default host checks install the source
package into a temporary PCC site, resolve an external consumer, lower all
seven kernels to Metal source and compare the reference implementation
against independent calculations. The schema automaton is checked against
`json.loads` and an independent schema check, and the trace text against a
line written by hand. The second command checks the
real tokenizer and random walks over its allowed tokens. The last two commands
require actual device execution.

```sh
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v tests/local_model
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m models tests/local_model
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m 'metal and not models and not gateway and not bf16' tests/gpu_hardware
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m 'metal and models' tests/gpu_hardware
```

The Metal tests compile with host pcc0 and the self backend. They inspect
declared Mach-O dependencies, execute the program and compare every token
and every logit byte with the binary32 `LANES` oracle. The synthetic model
needs no download. Its test also checks decoding with allowed tokens, a
trace and its replay, and refused replays.

The chat test answers eight requests on stories15M. A streamed answer equals
the oracle's tokens byte for byte. A cancelled answer stops after two tokens.
An agent request and a message that fill the window are refused by the
engine. Sampling other than greedy and an unsupported response schema are
refused before prefill. A boolean response must match the masked oracle up
to and including a stop on the last budgeted token.

The stories15M test requires both pinned files and checks 20 generated tokens
and 24 logit rows. It then continues the story with a JSON value of a schema:
the value tokens must be the oracle's masked choices, and every value row is
compared. The same call is then recorded as a trace, and a new engine
replays it from an empty cache. A missing requested prerequisite fails the
test. Native pcc1 and
Harness integration have separate acceptance criteria.

## Origin

The engine was extracted from PCC. The
[device and engine design](https://github.com/allstoalls/pcc/blob/0dba50e0f9b7f049c4be80819af1400023f48285/docs/design/pcc-local-model-architecture.md)
describes the division between compiler, runtime and inference code.
