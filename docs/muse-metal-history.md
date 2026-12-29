# Muse Metal measurement history

Each section records a separate experiment on an M2 Max. Compiler versions,
context lengths, batch sizes and power conditions vary. Compare results
within each experiment. See the [current comparison](muse-validation.md#muse-metal-results)
for the latest execution settings and memory definitions.

## Sustained inference at 55cd43f

On an M2 Max with 96 GiB of unified memory, a diagnostic run on the
52-layer Muse IQ2_S model repeated the 4096-token turn three times.
Each request reset the prefix. Decode measured 11.28, 9.15 and 6.99
tokens/s. The five complete 20-step intervals in each turn averaged
1222, 1051 and 799 MHz on the GPU respectively, with near-full device
utilization. GPU command execution accounted for 99.13% of decode
submission time, with 0.0022% between buffers. These observations
associate slower decode with lower device frequency. They do not identify
what caused the frequency changes.

The following independent runs disabled profiling and machine sampling.
Both PCC frontends used c8bfcece5 and produced identical IR and arm64
drivers. The reference was the unmodified Strata Glimmer 0.1.94 Metal
binary selected by v0.2.44. The OS was macOS 27.2.1. All runs used the
same rendered IDs, greedy sampling, one sequence, FP16 KV, 64-token
chunks, no speculation and no prefix reuse. Each engine warmed up once
per process and ran two short or three long turns in that process.
The context limits were 512 and 4608. Rates divide total positions by
total phase time. The Metal column shows PCC observed peak allocation
and Strata startup allocation. The footprint excludes most of PCC's
read-only GGUF mapping and includes in-flight command buffer overhead.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Process peak MiB | Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 61.78 | 7.53 | 157.22 | 11.03 |
| 203 | pcc1 | 68.69 | 7.66 | 157.11 | 11.03 |
| 203 | Strata | 61.38 | 5.72 | 14416.90 | 13.88 |
| 4096 | pcc0 | 61.38 | 8.10 | 270.53 | 11.14 |
| 4096 | pcc1 | 63.10 | 8.23 | 270.56 | 11.14 |
| 4096 | Strata | 63.39 | 6.42 | 14422.80 | 13.93 |

The pcc1 long-turn rates were 8.03, 8.22 and 8.45 tokens/s. Neither
PCC build exceeded 10 tokens/s over a complete 20-step interval in
these long-turn measurements. The reference CLI supplied whole-turn
timings only. Performance differences between separate processes
include changing system conditions.

A separate run alternated the previous and new pcc1 drivers in chunks
of 64 prompt tokens and 20 decode steps, reversing the order each time.
At 4096 tokens prefill went from 61.45 to 62.25 tokens/s and decode
from 8.12 to 8.37 tokens/s. Across 100 teacher-forced steps after the
same long input, the two drivers returned identical float32 vocabulary
rows. Both PCC builds generated the same IDs as the baseline on both
chat turns. This checks these specific inputs. The long-turn process
footprint was about 90 MiB higher than in the previous comparison while
observed Metal allocation stayed at 11.14 GiB.

## Single-token weight loads and long-context decode at 2ee126f

The full 52-layer Muse IQ2_S model ran on a 96 GiB M2 Max with macOS
27.2.1. The pcc0 and native pcc1 frontends at c8bfcece5 produced
identical IR and arm64 binaries. Strata used the official Glimmer
0.1.94 engine selected by the v0.2.44 release manifest. Each engine
received identical rendered prompt IDs, one sequence, FP16 KV and
64-token chunks. Generation was greedy to natural stop with no prefix
reuse, draft model or suffix speculation.

Both turns used two separate processes per engine with the order
reversed on the second pass. The context limits were 512 and 4608.
The last column counts complete non-overlapping 20-step intervals
above 10 tokens/s. Strata reports only whole-turn timings. Peak MiB
uses the macOS process footprint described above. Metal GiB uses the
observed PCC high-water mark and the Strata startup allocation.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Peak MiB | Metal GiB | Above target |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 88.64 | 11.07 | 67.58 | 11.03 | 10/10 |
| 203 | pcc1 | 89.86 | 11.43 | 67.45 | 11.03 | 10/10 |
| 203 | Strata | 92.46 | 11.67 | 14416.72 | 13.88 | n/a |
| 4096 | pcc0 | 69.30 | 8.68 | 180.08 | 11.14 | 2/10 |
| 4096 | pcc1 | 51.02 | 6.63 | 180.00 | 11.14 | 0/10 |
| 4096 | Strata | 68.15 | 7.30 | 14422.35 | 13.93 | n/a |

The long turn did not sustain the target. Run-to-run variation was
large even with the same executable. For example, pcc0 prefilled at
84.40 and 58.79 tokens/s. The unchanged Strata engine measured 76.81
and 61.23. These figures do not establish a compiler speed difference.

A separate comparison alternated which pcc1 driver went first after
every 64 input tokens and every 20 decode steps. Both drivers stayed
resident and ran serially. The table shows rates in tokens/s for the
same generated sequences. This comparison controls for changing machine
load more closely than comparing separate processes several minutes apart.

| Input | dffc73d prefill | New prefill | dffc73d decode | New decode | Decode change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 203 | 53.41 | 55.91 | 7.81 | 8.42 | +7.8% |
| 4096 | 67.96 | 68.50 | 6.87 | 8.62 | +25.5% |

Both drivers generated identical token IDs on both turns. The public
answers matched Strata, whose long generation took 117 tokens versus
111 for PCC. A separate pass fed back the same 100 tokens after the
4096-token input. All 100 next-token choices agreed across the two PCC
drivers. Across 20,204,800 logits, the largest absolute difference was
0.03966 and the mean absolute difference was 0.00051. This numerical
comparison covers one input. Broader quality remains unmeasured.

## Full-panel matrix prefill at dffc73d

The complete 52-layer IQ2_S checkpoint ran on a 96 GiB M2 Max under
macOS 27.2.1. Both PCC frontends used revision c8bfcece5 and emitted
identical IR and arm64 driver bytes. The host used CPython 3.15.3.
The [Strata v0.2.44](https://github.com/Niko1221/Strata/releases/tag/v0.2.44)
release manifest selected Glimmer 0.1.94 (20026432573c). All three
received the same prompt IDs, FP16 KV, 64-token chunks, one sequence,
greedy selection and no prefix reuse. Context limits were 512 and 4608.
The 203-token turn asked for a Python list repair. The 4096-token turn
required looking up dimensions near the start of a 430-row table.

Each engine ran twice per prompt in separate processes, with the order
reversed on the second pass. Rates divide total tokens by total stage
time. Peak footprint is the larger process measurement. The Metal column
uses PCC's observed allocation high-water mark and Strata's reported
device allocation at startup. The latter is not a Metal peak.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Engine peak MiB | Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 83.76 | 9.52 | 66.61 | 11.03 |
| 203 | pcc1 | 92.05 | 9.71 | 66.38 | 11.03 |
| 203 | Strata | 95.26 | 10.23 | 14414.47 | 13.88 |
| 4096 | pcc0 | 72.81 | 7.13 | 179.30 | 11.14 |
| 4096 | pcc1 | 64.64 | 6.50 | 179.36 | 11.14 |
| 4096 | Strata | 72.57 | 7.24 | 14420.91 | 13.93 |

The PCC engines mapped the full 11,805,729,024-byte file. Their small
process footprints exclude most of that mapping. All 312 eligible body
projections used matrix tiles on full chunks. In a fresh f0d7f72
baseline on the same toolchain, pcc1 prefilled at 30.58 and 26.92
tokens/s respectively. Performance varied during sustained runs, including
on the unchanged Strata binary. Neither PCC frontend sustained 10 decode
tokens/s across the complete 20-step intervals.

To isolate decode, a separate run kept old and new pcc1 drivers resident
and alternated which went first every 20 steps. The short turn measured
7.31 versus 7.33 tokens/s and the long turn 6.48 versus 6.52. The
difference was below 1% in both cases. The clear improvement was in
prefill.

Both PCC builds reproduced the baseline generation IDs on both turns.
All three engines returned the same public answers. Generation lengths
were 105 tokens on the short turn, 111 for PCC and 117 for Strata on
the long turn. Four additional text checks passed. In the FP32 KV path,
all 100 vocabulary row hashes matched the previous driver. For FP16 KV,
25 distinct offsets each exercised a 64-token panel and three subsequent
decode steps. All 100 choices matched the previous FP16 path and the
independent NumPy reference. The maximum absolute logit difference from
the previous FP16 path was 0.01257 or less. These checks cover specific
inputs and do not measure general model quality.

## Earlier comparison at f0d7f72

On the same M2 Max, the following comparison used matching PCC frontend
revisions, the same full IQ2_S file, FP16 KV, chunk size 64, one sequence
and identical prompt IDs. The official [Strata Glimmer 0.1.94 Metal build](https://github.com/Niko1221/Strata/releases/tag/v0.2.42)
ran without a draft model. The shorter question ran twice per engine,
the longer one once. Rates exclude engine startup and weight repacking.

| Input tokens | Engine | Prefill tokens/s | Decode tokens/s | Output tokens |
| ---: | --- | ---: | ---: | ---: |
| 203 | PCC host compiler | 24.56 | 8.65 | 105 |
| 203 | Native pcc1 | 26.27 | 9.01 | 105 |
| 203 | Strata | 85.49 | 8.27 | 105 |
| 4096 | PCC host compiler | 24.04 | 8.32 | 111 |
| 4096 | Native pcc1 | 23.29 | 8.32 | 111 |
| 4096 | Strata | 88.24 | 8.92 | 117 |

The two compilers emitted identical IR and the same arm64 driver.
Their measured variation cannot be attributed to different machine
code. All engines returned the same public answers. The full sequences
matched for the shorter turn but differed across engines for the longer
turn. These are text-only checks on two inputs.

## Earlier 32-token baseline at 91a0161

On the same M2 Max, three revisions ran a 32-token prompt with PCC
`65eb6c959`, context 512, batch size 16, float32 KV and greedy decoding.
Each process warmed up once. The first three ran in table order with two
timed trials each. Three fresh processes ran in reverse order with three
trials each. Rates use the median of five durations per phase and revision.
The first choice and all 20 following choices matched across trials.

| Version | Prefill (tokens/s) | Decode (tokens/s) | Effective projection GB/s | Peak observed Metal (GiB) | Driver peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [adbf6fc](https://github.com/allstoalls/pcc-llm/commit/adbf6fc7efa92a1951fcfb59e981d50a63367a8a) | 19.15 | 6.27 | 57.02 | 11.0494 | 19.59 |
| [eaed5ff](https://github.com/allstoalls/pcc-llm/commit/eaed5ff42f61959f328453d2c839ae8ea5478971) | 20.16 | 9.87 | 89.82 | 11.0494 | 19.33 |
| [91a0161](https://github.com/allstoalls/pcc-llm/commit/91a01619b998128b1fdc1b66ccf5dd2f266b163c) | 29.91 | 11.37 | 103.46 | 11.0494 | 19.64 |

The plan's `decode_projection_bytes` counts the packed matrices read for
one decode including the output head. It excludes embedding lookup, norms,
KV traffic and gaps between tensors. The benchmark reports
`effective_projection_gb_per_second` as 9,097,324,288 bytes times
decode tokens/s divided by 1e9 for this checkpoint. This is a measure of
useful work per second. Actual DRAM bandwidth depends on caching and
other traffic and requires hardware counters.

Use the first 32 IDs from the passage. Change `--repeats` to 3 for the
last three processes. These are local warmed rates for one sequence.

```sh
python -m scripts.measure_muse "$model" --context 512 --batch-size 16 --kv-dtype f32 \
  --steps 20 --repeats 2 --tokens 200000 954 7963 323 11698 373 13796 26 589 1660 5305 55390 583 220 30 24 \
  220 31 24 220 33 24 220 35 341 220 825 335 29933 32057 13940 89380
```

All 100 sequential vocabulary digests matched `eaed5ff`. The following
100 short prefix cases also matched that revision's sequential digests
both at the prompt boundary and after the next forced token.

For short prompts, keep the full reference passage and limit the
prefix length. Each case includes the first decode after the split
prompt when the reference has another row. Compare the two row digests
to positions `length - 1` and `length` in the sequential report. The limit
does not truncate the reference or remove the next decode target.

```sh
python -m scripts.verify_muse_batch "$model" muse.bin --batch-size 16 --max-prefix 32 --cases 100 --atol 0.001
```

## Metal attention and chat throughput

The complete 52-layer IQ2_S model ran on the same M2 Max with float32
KV, batch size 16 and greedy decoding. Each chat started at position
zero after a separate warmup. The 203-token Python repair question ran
three times per revision. A 4,096-token lookup and code generation
question crossed the 2,048-token sliding window and ran once per
revision. Counts include control tokens. The rates use total positions
divided by total phase time. A passing interval has 20 consecutive
decode steps above 10 tokens/s on average.

| Prompt tokens | Engine | Prefill tokens/s | Decode tokens/s | Passing intervals | Peak observed Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | 91a0161 | 22.62 | 8.44 | 0/15 | 11.0494 |
| 203 | Tiled attention | 22.40 | 8.81 | 0/15 | 11.0494 |
| 4096 | 91a0161 | 21.72 | 3.60 | 0/5 | 11.2663 |
| 4096 | Tiled attention | 22.16 | 8.07 | 0/5 | 11.2663 |

Both revision pairs produced identical token sequences. These are local
measurements. Compare revisions within the same run since machine load
and power conditions can move the absolute rates.
