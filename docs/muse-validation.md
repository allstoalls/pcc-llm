# Muse measurements and validation

Run these commands from the repository root with the [Muse checkpoint and PCC](muse.md). Set `model` to your GGUF path.

## Muse Metal results

The full 52-layer IQ2_S model ran on a 96 GiB M2 Max with macOS 27.2.1.
Both PCC frontends used c8bfcece5 and generated identical IR and arm64
executables. The reference was Strata's unmodified Glimmer 0.1.94 Metal
engine from the v0.2.44 manifest. All three received the same rendered
prompt IDs, one sequence, FP16 KV, a 64-token chunk and a limit of 256
new tokens. Sampling was greedy with natural stops, no speculation and
no prefix reuse. Context limits were 512 and 4608. After one warmup the
same process ran two short or three long requests without profiling.
Rates divide total positions by total phase time.

| Input tokens | Engine | Prefill tokens/s | Decode tokens/s | Process peak MiB | Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 64.33 | 7.74 | 47.25 | 11.03 |
| 203 | pcc1 | 61.50 | 7.64 | 47.64 | 11.03 |
| 203 | Strata | 74.78 | 6.52 | 14416.84 | 13.88 |
| 4096 | pcc0 | 58.63 | 8.74 | 160.33 | 11.14 |
| 4096 | pcc1 | 62.62 | 9.04 | 160.11 | 11.14 |
| 4096 | Strata | 62.07 | 5.98 | 14423.37 | 13.93 |

Process peaks use the engine's macOS physical footprint, excluding most
of PCC's clean mapped weights. The Metal column reports PCC's observed
peak allocation and Strata's startup allocation. These are different
measurements. A 160 MiB process footprint still requires the full model
file and GPU memory.

At 4096 input tokens the pcc1 turns decoded at 8.68, 8.97 and 9.50
tokens/s. Only one of 15 complete 20-step intervals exceeded 10 tokens/s
for each PCC build. Strata exposed only whole-turn timing. Its long
response used 117 tokens compared with 111 for PCC. All three produced
the same visible answers. The two PCC paths matched the baseline token
sequences on both prompts. Separate processes saw different device
conditions, even with identical executables.

A second comparison alternated [55cd43f](https://github.com/allstoalls/pcc-llm/commit/55cd43f828872669d93aa7fda4d0157ebdebfe21)
and the new pcc1 driver. It reversed the order after each pair of
64-token prompt chunks or 20-step decode intervals, including shorter
tails. Both drivers returned bit-identical full-vocabulary float32
scores at all 100 forced positions following the 4096-token prompt.

| Input tokens | Prefill tokens/s | Decode tokens/s | GPU J/decode token | System GB read/decode token |
| ---: | ---: | ---: | ---: | ---: |
| 203 | 58.12 → 61.96 | 8.01 → 8.73 | 2.420 → 2.195 | 24.36 → 23.90 |
| 4096 | 58.92 → 59.67 | 7.98 → 8.55 | 2.375 → 2.121 | 24.85 → 24.47 |

Device energy and memory controller traffic include other system users.
The counters were sampled at chunk boundaries. The short prompt has
only four prefill chunks. Both drivers spent the full long decode in
SLOWCLTM. Under these conditions the new driver processed 7.2% more
tokens per second at 10.7% less GPU energy per token. Useful packed
projection bandwidth rose from 72.61 to 77.83 GB/s, calculated from
9,097,324,288 bytes per position. Treat the differences as local observations.

In a separate three-turn baseline trace, the GPU power zone counter
first reported SLOWCLTM about 73 seconds after the first prompt began.
GPU clocks during decode averaged 1175, 847 and 555 MHz across the three
turns. PWR_ZONE accounted for over 99% of both later decode phases.
The new driver also encountered sustained power limits. Its last
diagnostic turn averaged 983 MHz and 9.99 tokens/s. These counters show
power control activity without identifying a particular thermal sensor
or the process that triggered it.

[PMetal v0.10.0](https://github.com/Epistates/pmetal/releases/tag/v0.10.0)
rejected GGUF type 42 (Q2_0) in this pack before inference. The
[upstream type reader](https://github.com/Epistates/pmetal/blob/42a2463fd286a01ea8f3780bb67e4ebd68af6316/crates/pmetal-gguf/src/types.rs#L134-L146)
also lacks that type. No PMetal speed comparison was possible.

[Earlier measurements and reproduction commands](muse-metal-history.md)

## Comparing real chat turns

Supply a chat request with an explicit date, a fixed reasoning effort and
the same messages to every run. The benchmark warms a short prefix, resets
state, measures through natural stop or the generation limit and disables
prefix reuse. It returns the public answer, a digest of all generated IDs
and separate prefill and decode rates. For PCC, it also reports per-step
durations and contiguous intervals. A short trailing interval is labeled
by its actual step count. Model setup, compilation and tokenization are
outside the inference times.

Use [the installed compiler](muse.md#build-the-driver) and run the commands
from the repository root. Set `pcc1="$(command -v pcc1)"` and, for the
optional comparison, set `glimmer` to the Strata executable. The default
build uses the host API. Selecting pcc0 invokes CPython with the PCC
module. An explicit pcc1 path uses that binary.
Both CLI paths emit freestanding library IR with the self backend and
caching disabled. The same PCC object emitter and Mach-O linker then
build the driver. The chat host and compilation harness run on CPython.
The reported build time includes driver generation and linking.

```sh
python -m scripts.measure_muse_chat "$model" --context 4608 --batch-size 16 --repeats 3 < request.json
python -m scripts.measure_muse_chat "$model" --compiler pcc0 --kv-dtype f16 --batch-size 64 < request.json
python -m scripts.measure_muse_chat "$model" --compiler "$pcc1" --kv-dtype f16 --batch-size 64 < request.json
python -m scripts.measure_muse_chat "$model" --strata "$glimmer" --kv-dtype f16 --batch-size 64 < request.json
```

The optional external comparison sends the same rendered prompt IDs to
the official strata-glimmer binary over stdio with one slot, greedy
selection, no draft model and suffix speculation disabled. It uses the
engine's own prefill and decode clocks. The upstream Metal engine uses
a minimum prefill chunk of 64 and supports FP16 KV. Confirm both the
generated lengths and the answers when comparing different engines.

Add `--peak-memory` on macOS to run either native engine under
`/usr/bin/time -l`. Each turn reports the same process lifetime maximum
in `memory.engine_peak_footprint_bytes` after the engine exits. This
includes setup and warmup but excludes the Python host and compiler.
Clean file mappings can be absent from the footprint. Report mapped
model size and Metal allocations separately. Do not add these counters.

To combine repeated trials, pass JSONL from one engine, build and
prompt at a time. Check that the prompt IDs and settings match before
combining files. Equal lengths alone cannot verify matching inputs.
The summary divides total positions by total time, checks output digests
and counts complete intervals within each turn. Short tails still count
toward total throughput. Missing memory counters remain unavailable.

```sh
python -m scripts.summarize_muse_chat first.jsonl second.jsonl --interval 20 --target 10
```

## Diagnosing sustained inference

Run the same prompt repeatedly in one process without reusing prefixes.
Collect extra GPU timings in a separate diagnostic pass.

```sh
python -m scripts.measure_muse_chat "$model" --compiler "$pcc1" --context 4608 --batch-size 64 --kv-dtype f16 --repeats 3 --profile-metal < request.json > trace.jsonl
python -m scripts.summarize_muse_chat trace.jsonl --interval 20
```

For PCC, `--profile-metal` requests the GPU start and end timestamps of
each completed command buffer. The optional `metal_samples` array has
one record per prefill chunk or decode step. Its position and count are
in tokens. Only `start_ns` is a Unix timestamp for alignment with
external samples. Elapsed time uses a steady host clock. GPU duration
and gaps between buffers use differences on the Metal clock. These
timings cover command execution, including any GPU scheduling stalls.
They do not measure dedicated shader occupancy. The summary reports
execution and gap fractions of measured submission time separately for
each phase. It rejects mixed profiled and unprofiled trials.

Use `--counters deltas.jsonl` with the summary command to align externally
collected device counters with each turn. Each JSON line covers a
contiguous wall-clock interval in Unix nanoseconds. The example shows
a 250 ms delta with GPU energy in nJ, system reads and writes in bytes
and optional raw state residency ticks.

```json
{"from_ns":1700000000000000000,"to_ns":1700000000250000000,"GPU Energy":5000000000,"RD":45000000000,"WR":500000000,"PZRSDNCY":{"SLOWCLTM":6000000},"PWRCTRL":{"PWR_ZONE":6000000}}
```

The summary uses each phase's first submission through its last completion.
It prorates boundary samples by time overlap and rejects gaps and incomplete
coverage. These estimates include other device users. The counter source
is external so inference has no dependency on a system telemetry library.

## Tokenizer and device fixtures

The 52-layer GSQ-RCO IQ2_S directory passed shape, encoding and dispatch
planning checks, including all 731 tensors. Its tokenizer matched the
official 200,000 base and 2,048 special tokens and 439,802 ordered merges.
The 100 offline comparisons below cover raw text and chat. The device tests
use a random mixed-quantization model for numerical checks and a separate
fixed transition model for two turns with real text metadata. They do not
establish full-weight 30B quality, speed or memory use. Supply the local
`tokenizer.json` and `chat_template.jinja` from Meta revision `4bc2b405`
for the first command. Neither command fetches a checkpoint.

```sh
uv run --no-project --python 3.14 --with transformers==5.27.1 --with tokenizers==0.23.3 --with jinja2 python -m scripts.verify_muse model.gguf /path/to/meta-files
python -m scripts.verify_muse_metal model.gguf
```

## Complete checkpoint validation

On an M2 Max with 96 GiB of unified memory, the full IQ2_S checkpoint
passed the four strict text checks in `scripts.check_muse_answers` with
greedy decoding and low reasoning effort. They cover multiplication, a
factual answer, extraction into a JSON object and a Python expression.
The checker compares syntax trees without executing generated code. This
is a small smoke test. It does not estimate performance on a broad task set.

For a separate 100-position teacher-forced passage with English, Chinese
and Python, all 100 Metal greedy choices matched the independent NumPy
reference. Maximum absolute error across 20,204,800 logits was 0.000156
rounded up. Model agreement with the actual next passage token was 63/100
at rank one and 86/100 in the top five. Reference agreement measures the
implementation. Next-token prediction depends on the selected passage.

The following commands reproduce the numerical check with the pinned
model. `scripts.verify_muse_sequence` streams one reference row at a time.
It checks the entire vocabulary, the GPU choice against the returned
logits and the GPU choice against the reference. Each row also reports
`logits_sha256` over the device scores in vocabulary order as little-endian
float32. Compare these digests on the same device and input sequence to
detect even changes that leave the greedy choice unchanged.

```sh
uv run --no-project --python 3.14 --with gguf==0.19.0 --with numpy python -m scripts.muse_reference "$model" muse.bin --passage
python -m scripts.verify_muse_sequence "$model" muse.bin --last-target 1289 --atol 0.001
```

## Checking a local checkpoint

To compare a model against an independent reference, give both commands
the same local GGUF and use token IDs from its vocabulary. The NumPy
reference runs the full tower in bounded weight tiles for up to 128 input
positions. It writes a new file containing prompt IDs and float32 logits.
Keep it local if the input is private. The Metal comparison checks every
logit and the greedy choice at the selected boundaries. With multiple
cases it splits prefill at distinct offsets, then checks the next forced
token where available. There are at most `N * (N + 1) / 2` splits.

```sh
uv run --no-project --python 3.14 --with gguf==0.19.0 --with numpy python -m scripts.muse_reference model.gguf prompt.bin --tokens 200000 5098 4219 586 60 3892 7346
python -m scripts.verify_muse_batch model.gguf prompt.bin --batch-size 8 --cases 1 --atol 0.0001
python -m scripts.measure_muse model.gguf --tokens 200000 5098 4219 586 60 3892 7346 --steps 8 --repeats 5
```

The last command measures warmed prompt processing including the first
choice, then fixed-length greedy decoding even across stop tokens. It
excludes runner compilation, initial mapping and tokenization. Use an
idle device. Report the checkpoint, context, batch and precision alongside
any timings. The 100 split checks during development used a local slice
of [the GSQ-RCO IQ2_S checkpoint](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394).
It contained all of block zero, the final normalization, and 128 matching
embedding and output rows. Its restricted vocabulary and single block
test only those computations. No full-model throughput or quality follows
from the slice.
