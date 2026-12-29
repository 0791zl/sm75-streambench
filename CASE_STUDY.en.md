# Field notes: what actually matters for long-context inference on dual RTX 2080 Ti

**A measured SM75 case study, not a new engine or a leaderboard.**  
Two RTX 2080 Ti cards modified to 22 GiB each, with NVLink and both GPUs on
the same CPU NUMA domain. Experiments from 25–29 December 2026 are summarized
from archived measurements on the physical machine.

If you have comparable hardware, these are the three most useful findings:

- Hardware transport works: a 512 MiB peer transfer measured about **47.1
  GB/s**, versus **6.2 GB/s** when staged through local NUMA-bound pinned
  host memory. That's a copy result, not 7.6× model throughput.
- On **two real 256K-length natural-text/code test inputs**, a larger vLLM
  startup KV pool did not materially improve decoding. A synthetic repeated
  continuation ran at **455 tok/s**; the natural pair ran at **92–93 tok/s**
  during overlapping decoding. Different workload and draft acceptance
  make the synthetic rate an unsuitable prediction for long-context use.
- An idle-peer FFN candidate improved a controlled 37,713-token cold
  model prefill by **39.5%**. The same approach gave **23.9%** at a
  131,192-token input with a 512K allocation. Outputs were short, the helper
  was idle, and the result is not four- or eight-user throughput.

See the [anonymized observations](observations.json), included
[arithmetic verifier](verify_observations.py), and [中文摘要](CASE_STUDY.zh-CN.md).

## 1. Scope, hardware and evidence

| Parameter | Recorded experiment |
| --- | --- |
| GPU | 2 × RTX 2080 Ti, SM75, 22 GiB modified VRAM per card |
| Interconnect/placement | NV2 reported; both GPUs on one CPU NUMA domain |
| vLLM | 2080Ti-dedicated community release v0.3.8, vLLM 0.34.0, CUDA 13.0, FlashInfer 0.7.3 |
| vLLM model route | Muse Glimmer 1.5 30B INT4, W4A8/fractional Q4, TP2, FP8 target KV, FP16 draft KV, DFlash2 depth 7 |
| Turbo | Local v0.2.0-derived SM75 build of the same model family; independent per-GPU 524,288-token allocations |
| Long inputs | 256,185 and 256,158 input tokens, 1,536 output-token budget each, zero cache hits; matching input-token fingerprints in all compared arms |
| Quality gate | Three controlled retrieval checks per lane; check output identity separately from visible correctness |

This report intentionally distinguishes four kinds of evidence: engine
experiments with natural test inputs, actual engine execution of synthetic
prompts, standalone CUDA microbenchmarks, and theoretical estimates.
None of the engine runs described below is a new measurement performed for
this publication. Archived numeric results were rechecked, including six
SSE archive checksum matches and direct comparison of retained vLLM output
ID arrays. Individual prompts and responses, private output IDs, original
private scripts, model files and logs are not released. The published
arithmetic verifier checks the disclosed numeric data, not the authenticity
of those unreleased artifacts. Exact numerical reproduction by a third
party therefore still requires a new public fixture experiment. The steps
below are a way to test the same hypotheses with your own data.

The vLLM community project's [v0.3.8 selected profile](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env)
and [benchmark reference](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/docs/muse-glimmer-benchmarks.md)
are the public reference points. The reference has different GPUs
(Tesla T10) from this case; do not claim directly comparable speedups.
The Turbo comparison uses the [unofficial SM75 port](https://github.com/munggae-dev/glimmer-turbo-sm75),
with additional locally developed experiments. It is **not** an unmodified
build of the latest upstream release.

## 2. Static allocation vs extensible allocation: increased capacity, almost unchanged long throughput

An initial vLLM launch used a 524,288-token maximum plus extensible KV.
The later parity run deliberately reproduced the release's non-extensible
262,144-token, two-sequence profile. Both completed the same two cold
natural inputs with identical actual input fingerprints and 1,536
completion tokens per lane.

| Measured field | Extensible, max 524,288 | Non-extensible, max 262,144 |
| --- | ---: | ---: |
| KV pool at startup, tokens | 1,911,496 | 2,393,938 |
| Effective cold combined input rate, tok/s | 1,552.29 | 1,554.32 |
| First generated token latency, lane A/B (s) | 330.021 / 328.126 | 329.592 / 327.703 |
| Common overlap duration (s) | 30.181 | 29.818 |
| Tokens delivered in common overlap, A/B | 1,535 / 1,242 | 1,535 / 1,242 |
| Overlap decode, lane A/B (tok/s) | 50.86 / 41.15 | 51.48 / 41.65 |
| **Aggregate overlap decode** (tok/s) | **92.01** | **93.13** |
| Aggregate end-to-end output (tok/s) | 8.397 | 8.416 |
| Visible checks | 6/6 | 6/6 |
| Raw output IDs across the two configurations | reference | 3,072 / 3,072 equal |

The pools are observed startup allocation capacities, not proven
multipliers of usable context or concurrency. There was **25.2% more
startup KV capacity**, **1.22%** more overlap decoding, and **0.13%** more
effective cold input rate in this paired case. The context cap, extensibility,
and logging/statistics settings differed, so it is not a one-variable
experiment isolating the KV flag. We do not conclude that the flag causes
the measured gain. Neither lane reached a 70 tok/s sustained-overlap target.

Measurement definitions matter:

- Input rate = total cold input tokens divided by time from the **earliest
  request start** until the latest first generated token (330.056 s and
  329.625 s respectively). It is not the sum of per-GPU kernel rates, nor
  exactly the maximum of separately measured request TTFTs.
- Overlap decoding = tokens counted inside the common stream output window
  divided by that window's wall time, summed over lanes.
- End-to-end output throughput includes input processing, scheduling,
  generation and request delivery. Its denominator is the full common
  request wall interval, not just decoding.

### Why synthetic results can be much higher

On the parity profile, the release's repeated-continuation synthetic suite
passed all six cases. Three 4K/128 single-stream decode measurements were
256.94, 256.54 and 257.74 tok/s. The synthetic 32K/512 case measured
3,241.55 tok/s input processing and 261.69 tok/s decoding. With **128
input tokens and 8,096 generated tokens per lane**, measured aggregate
overlap decoding was **454.72 tok/s**.

The key controlled observations are different draft behavior, context size,
and output targets:

| | Repeated synthetic continuation | Natural 256K pair |
| --- | ---: | ---: |
| Drafted tokens | 14,168 | 10,108 |
| Accepted draft tokens | 14,168 | 1,626 |
| Acceptance | 100% | 16.09% |
| Verification steps | 2,024 | 1,444 |
| Mean accepted + bonus tokens/step | 8.000 | 2.126 |

The native per-step arrays for the two long vLLM configurations are
identical; archived dynamic Prometheus counts match the SSE counts.
Disabling log stats hid the Prometheus values in the static run, but the
native SSE statistics were still present. A parser must not invent a
zero acceptance rate when a statistics field is absent.

The difference in acceptance is real. It does **not** establish that
acceptance alone causes the 455-vs-93 difference: long attention,
prompt processing, runtime scheduling and output lengths also differ.
Do not extrapolate a repeated-digit synthetic test to interactive coding.

### Short natural input precision and repeatability

At approximately 4K input, the first static run improved aggregate overlap
from 130.87 to 137.87 tok/s. A repeated static run measured 119.45 tok/s
instead. The initial two static runs had matching fixture checks, but
not identical output arrays. A later fixed-depth-7 series of three paired
runs gave 129.77–136.64 tok/s (median 131.14), with two matching paired
outputs and one divergence. Two later serial runs agreed in raw IDs;
the full paired series did not. All visible checks passed.

This is why we require repeats, matched serial controls, and output
identity checks before claiming a throughput improvement. Raw output
divergence does not by itself demonstrate a lower semantic quality score.

## 3. Two independent Turbo lanes: better here, but not a blanket engine verdict

The locally modified **v0.2.0-derived** Turbo old baseline and candidate
used two independent context allocations on the two cards, rather than
vLLM TP2. Both had the same long input-token fingerprints as vLLM and
the same output budget with zero cache hits.

| Actual long case | A/B overlap (tok/s) | Combined overlap (tok/s) |
| --- | ---: | ---: |
| Turbo fixed-draft baseline | 56.81 / 45.35 | 102.16 |
| Turbo fixed-draft candidate | 57.23 / 45.28 | 102.50 |
| Turbo experimental adaptive draft budget | 58.21 / 45.76 | 103.97 |
| vLLM non-extensible profile | 51.48 / 41.65 | 93.13 |

Turbo's overlap is measured with its in-engine/gateway progress sampler,
while the vLLM measurement uses SSE token-delivery timings; the comparison
has matched workload but not completely identical instrumentation.
Turbo's engine-reported long prefill in the fixed candidate was
874.55 / 913.03 tok/s per lane. Do not add these isolated engine timing
rates and use the result as the combined vLLM client wall-rate metric.

The fixed Turbo arms have matching stored output fingerprints for both
lanes. The adaptive-budget candidate gains only **1.43%** in combined
overlap over the fixed candidate and changes both output fingerprints,
despite passing the fixture checks. It was not accepted.
The vLLM long output fingerprints differ from Turbo too; the stored
Turbo results have fingerprints rather than full raw ID arrays, so an
exact first-divergence comparison across engines is not available.

In this case the 93.13 vLLM overlap is about 9.1% below the fixed Turbo
candidate's 102.50. Neither reaches 70 tok/s per lane. These results are
not a proof about all models, other context lengths, or 4/8 independent
requests. In particular, the released vLLM profile studied here admits
**two** sequences. Test 4/8 on a suitable independently configured
profile before claiming that concurrency.

### New upstream release, separately attributed

The SM75 Turbo maintainer has since released
[experimental v0.3.0](https://github.com/munggae-dev/glimmer-turbo-sm75/releases/tag/v0.3.0)
(commit 65a1138). Their reported TITAN RTX 24 GiB tests (not our hardware)
used three 131,072-token coding inputs. Reported pooled prefill was
1,008.2 → 1,226.3 tok/s, generation 134.1 → 136.9 tok/s, and total
time 525.0 → 452.9 s; a 32K late-edit test was 20.65 → 4.03 s with
checkpoints. They report one warm run per task/configuration, no prefix
reuse in the three-task comparison, and identical answers in that test,
including a build failure. Clock/thermal variation remains a limitation.
The shared unpacked-KV path is for eligible 72-SM Turing devices, so do
not assume it applies to the 68-SM RTX 2080 Ti. **We have not benchmarked
v0.3.0 locally.** The older results above must not be presented as
measurements of the new release.

## 4. NVLink, CPU placement and what peer cooperation can actually save

### Copy path: measure it before trying to split layers

A synthetic CUDA 512 MiB payload, eight repetitions, verified every copied
value. Decimal GB/s uses the logical payload size per transfer; pinned
host staging accounts for both device→host and host→device time.

| Path | ms per transfer | Effective GB/s |
| --- | ---: | ---: |
| Same process, direct peer | 11.400 | 47.094 |
| Independent processes, IPC peer | 11.398 | 47.102 |
| Isolated process visibility, IPC peer | 11.398 | 47.104 |
| Pinned host roundtrip, no NUMA binding | 196.363 | 2.734 |
| Pinned host roundtrip, local NUMA binding | 86.648 | 6.196 |

All copy verification error counts were zero. Local NUMA placement helped
the host-staged path by about 2.27×; direct peer copy was essentially
unchanged. The direct peer rate was about 7.6× the bound host-staged
payload rate. IPC handle opening was measured separately (3.116 ms in
the isolated process case). Direct peer transfer plus confirmed NV2
topology is evidence of the available high-speed path; the hardware
NVLink traffic counter was unavailable in this particular measurement.
This is not an end-to-end model acceleration multiplier.

### Whole-model idle-peer prefill: amortize transfer cost

A locally authored experimental approach used already-resident weights
on an idle peer to split FFN prefill work. The important engineering
constraint is to relinquish the helper when it has a real request;
an idle-card optimization is not a reason to delay other requests.
The real controlled model fixtures, zero cached input, observed:

| Allocated context; actual input | Engine prefill baseline → candidate (tok/s) | TTFT baseline → candidate (s) |
| --- | ---: | ---: |
| 64K; 37,713 tokens | 1,515.80 → 2,114.05 (+39.47%) | 25.162 → 18.115 |
| 512K; 131,192 tokens | 1,178.48 → 1,459.83 (+23.87%) | 111.982 → 90.507 |

Both matched their controlled fixture checks, and cached input was zero.
Only 72 and 81 tokens were generated,
respectively, so their engine-reported decode measurements are **short**
samples, not sustained-generation rates. No full 512K input, simultaneous
helper availability across users, bitwise output equivalence or general
batching speedup is established by these cases. The candidate implementation
and fixture are not distributed here; this is a direction worth independently
reproducing, not an installable patch.

### Attention microbenchmarks: preserve numerical equality first

For one controlled long attention workload (K=131,072 and M=1,536),
the same C6 configuration measured **57.84884 → 29.86475 ms** by splitting
work over peer heads with compact data transport. Output comparison was
bitwise equal in that fixture. For the same C5 comparison, old peer heads
→ compact peer heads took 32.92224 → 31.72059 ms. Recorded payload fell
from 70.23 to 54.40 MB. These wall times include the pack/transfer/join
work, not just kernels.

An alternative split-K C6 arm measured 30.48644 ms but changed 4,879,701
raw floating-point outputs (relative RMS error about 1.21e-7).
Small numerical error is not bitwise equality, and it is not an automatic
license to change sampling or generation. The controlled microbenchmark
does not prove an attention-speed increase of the same magnitude for
natural end-to-end model inference.

### C40: a useful negative result

A paired 11-repetition micro-test on the long-shape W8 attention path
(K=256,192, M=8, C=40), preserving the original reduction order, measured
a median **1.31283 → 1.30522 ms**, with zero raw, metadata, final-output
or nonfinite mismatches. That is only about 0.58% local throughput.
Using the prior profiled 18.81% wall fraction, Amdahl's estimate is
approximately **0.11%** whole-program improvement if all other costs
remain identical. That is theoretical, not measured. We rejected an
integrated trial/production promotion of this candidate. A tiny exact
kernel win is not worth pretending to be a meaningful release.

## 5. Reproduce on your own machine without disturbing a serving system

1. **Record hardware first.** On an idle test system, inspect GPU memory,
   CPU affinity, peer access and NVLink; do not assume a bridge or a
   modified VRAM capacity guarantees working peer access.

   ```sh
   nvidia-smi -L
   nvidia-smi topo -m
   nvidia-smi topo -p2p r
   nvidia-smi nvlink -s
   numactl --hardware
   ```

   NVIDIA's [SMI guide](https://docs.nvidia.com/deploy/nvidia-smi/) describes
   topology and link checks. Validate actual peer access and a checked,
   pinned-host staging control using the [CUDA multi-GPU guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html),
   [simpleP2P sample](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/0_Introduction/simpleP2P/README.md)
   and [IPC guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html).
   Use the local node reported by your topology, for example
   `numactl --cpunodebind=NODE --membind=NODE YOUR_COPY_TEST`; do not
   copy a NUMA-node number from someone else's system. Verify data
   correctness, copy sizes, direction, stream synchronization and
   multiple repeats before comparing bandwidth.

2. **Pin the dedicated v0.3.8 release profile.** Obtain the engine and
   authorized weights from their publishers. Read the versioned profile
   and benchmark reference linked above. Before a GPU experiment, inspect
   the actual resolved launcher arguments; the tested non-extensible arm
   had these relevant settings:

   | Setting | Value |
   | --- | --- |
   | Tensor parallelism / concurrent sequences | 2 / 2 |
   | Maximum model context | 262144 |
   | KV / draft KV | FP8 / FP16 |
   | Quantization / draft depth | fractional Q4 W4A8 / DFlash2 7 |
   | GPU memory fraction / maximum batched tokens | 0.91 / 1024 |
   | Long-prefill threshold / scheduling interval | 512 / 1 |
   | KV extensibility | disabled (`--no-enable-extensible-kv-cache`) |
   | Prefix cache | disabled for cold experiments |

   These are test conditions, not a production command. Use matching
   upstream software and verify effective arguments, rather than
   assuming an edited launch script is equivalent. The static profile
   still allocates a pool automatically; non-extensible does not mean
   a hard-coded MiB budget.

3. **Separate JIT from model testing.** A first startup was cut short
   while compiling SM75 FlashInfer kernels; it provided no performance
   result. In the same runtime image, an isolated CPU-only prebuild
   compiled four matching modules in approximately 247.2, 113.6, 100.0,
   and 100.1 s. Subsequent independent CPU cache loads took 0.013–0.025 s
   and the recorded binaries targeted SM75. The later real startup
   reused the artifacts. This is an infrastructure-time saving, not
   tok/s improvement.

   FlashInfer 0.7.3's [JIT environment source](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/env.py)
   defines `FLASHINFER_WORKSPACE_BASE`. Use a **separate** directory,
   matching package/compiler/CUDA/Torch ABI and the exact kernel
   signatures; check generated architecture with the CUDA binary tools.
   Do not replace an active engine's cache, copy unmatched binaries, or
   treat CPU module loading as a successful GPU inference test.

4. **First reproduce the reference synthetic suite.** Follow the
   upstream experiment method; record exact token counts, output cap,
   cold cache setting, verification mode and measured stream completion.
   Then use owned natural/code inputs of approximately the same target
   token counts, not merely a matching character count. Keep prompt IDs,
   sampling controls, model, output budget, cache state, and stop
   conditions equal. Our long target was 256185/256158 inputs and 1536
   outputs per request, with a low reasoning setting embedded in the
   fixed input tokens. Do not compare long natural results to repeated
   synthetic continuations as if they were the same workload.

5. **Use SM75 Streambench for the controllable client layer.** The
   preview CLI has no engine-specific raw-ID or speculative-metrics
   decoder, and its `aggregate_output_tok_s` is end-to-end phase
   throughput, **not** the token-aligned overlap metric in this report.
   Against your own isolated compatible endpoint, prepare two prompts
   in JSONL that you are allowed to benchmark; use your engine's
   tokenizer to confirm lengths. Example:

   ```sh
   sm75-streambench run \
     --base-url http://127.0.0.1:8000/v1 --model YOUR_MODEL_ID \
     --fixture owned-long-fixture.jsonl --reuse-fixtures \
     --concurrency 2 --requests 2 --rounds 3 \
     --max-tokens 1536 --temperature 0 --output long-run.json
   ```

   Explicit fixture reuse is appropriate **only if** cache conditions
   are controlled and recorded. Use distinct fixtures or a deliberate
   warm-cache test when that is the question. If a server rejects the
   stream usage option, explicitly rerun with `--usage omit`; missing
   usage is unknown, never a numeric zero or a guess.

6. **For token-exact overlap and precision**, your authorized local SSE
   capture must have per-event generated-token counts or actual IDs.
   Use the same local monotonic clock for both requests. Let the
   overlap start at the later first generated-token observation and end
   at the earlier final generated-token observation; count token IDs
   observed inside that common interval and divide by its duration.
   Record the precise boundary convention. If an engine only returns
   text fragments, which may contain multiple tokens, do not substitute
   fragment counts for tokens. Mark that overlap result unknown.
   Compare raw arrays privately, or report equality only at the level
   of the retained fingerprint if the arrays are unavailable. Run
   independent content/needle correctness tests.

7. **Measure and make a decision.** Alternate baseline/candidate order,
   repeat at least three times, include serial controls, record failure
   counts, report both client wall rates and engine-reported rates
   with separate labels, and record actual GPU utilization, clock and
   power conditions. Do not promote on a capacity number, an isolated
   operator test, or a single favorable draw from a variable short
   workload. Never schedule a benchmark over active serving requests
   without a protected maintenance window.

At the time of writing, the vLLM community project's
[PR #366](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/366) (TP-group
peer addressing for DP>1) and [PR #370](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/370)
(exact-input prefill and correctness gate) are open work, not results
included in this tested release. Follow their status and retest the
actual merge/build before relying on them.

## 6. Limitations and next useful work

This case does not prove 70 tok/s per lane at two long contexts, nor
4–8-way long-context concurrency. It is not a universal comparison of
vLLM, Strata and Turbo. The independent-peer prefill and attention
experiments are not published engine patches; their conceptual paths
are shared without copying proprietary/private or third-party source.
Exact natural fixtures are not publicly distributed, so the public
reproduction recipe is deliberately a methodology, not a promise of
the same numerical outcome.

The next useful contributions are a reproducible publicly releasable
long fixture, native token-count/draft metrics with explicit absence,
controlled single-variable static-vs-dynamic allocation experiments
at the same context cap, evaluated new Turbo releases on actual 68-SM
cards, and repeated mixed 4/8-request benchmarks with correctness
checks. We include negative outcomes because keeping the wrong candidate
out of production is an engineering result too.

All own report material is intended under the accompanying project's MIT
license; upstream projects and models retain their own respective
licenses and conditions. No affiliation with upstream maintainers
is implied.
