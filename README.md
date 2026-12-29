# SM75 Streambench

## 🇨🇳 双 RTX 2080 Ti 魔改 22GB：SM75 本地大模型长上下文优化实测

两张2018年老显卡，通过NVLink和同一NUMA域协作，探索Muse Glimmer 1.5 30B INT4长上下文预填、并发聚合、缓存与首字延迟。**硬件：2×RTX 2080 Ti/TU102/SM75，单卡22GiB、NVLink NV2。平台：vLLM-2080Ti-Definitive v0.3.8（vLLM 0.34.0、CUDA 13.0、FlashInfer 0.7.3），及本地Turbo SM75 v0.2.0衍生档。**

| 真机实验 | 优化前 → 优化后 | 结果 |
| --- | ---: | --- |
| 空闲第二卡协作FFN，37,713词元冷预填 | 1515.8 → 2114.1 tok/s | **+39.5%** |
| 512K分配下，131,192词元冷预填 | 1178.5 → 1459.8 tok/s | **+23.9%** |
| NVLink直传，等量512MiB | 6.20 → 47.09 GB/s | **7.6倍传输**（不是整模倍数） |
| vLLM双自然256K，静态KV池 | 92.01 → 93.13 tok/s 聚合 | KV启动容量+25.2%，3072个输出ID全一致 |
| Turbo双独立512K分配，同自然256K输入 | 102.16 → 102.50 tok/s 聚合 | 固定草稿输出指纹一致 |
| vLLM双路短输入合成长续写 | **454.72 tok/s** 聚合 | 草稿接受率100%；真实长文仅16.09% |

**如何复刻：**

1. 先执行 `nvidia-smi topo -m`、`nvidia-smi nvlink -s`、`numactl --hardware`，确认双卡P2P和NUMA拓扑。
2. 按[vLLM官方社区v0.3.8版本配置](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env)设TP2、2路、262144上下文、FP8 KV、FP16草稿KV、DFlash2深度7、显存比例0.91、batch 1024、关闭可扩展KV，使用相同256185/256158词元冷输入及1536输出上限做至少3次配对，检查输出与首字、重叠吞吐。
3. Turbo方向：利用空闲卡常驻FFN权重、NVLink传中间激活；有新请求立即归还辅助卡。FlashInfer方向：独立预编译SM75 JIT缓存（真实冷编译100–247秒，随后CPU缓存加载0.013–0.025秒），不混淆启动与解码速度。
4. [下载完整中英文技术报告、脱敏数据和算术复算脚本](https://github.com/0791zl/sm75-streambench/releases/download/v0.1.0-preview/sm75-case-study-public.tar.gz)。[下载完整工具源码或wheel](https://github.com/0791zl/sm75-streambench/releases/tag/v0.1.0-preview)。按报告的正式版本、参数、安全测试流程和自有夹具复现；不要在正在服务用户的机器上直接压测。

说明：以上是此前真实双卡实验，而不是本工具的GPU成绩；512K是分配容量，不是此次满512K输入实测；FFN协作候选补丁和原始私人夹具暂未公开，尚不能仅凭下载实现一键复刻。未达每路70 tok/s的多路长文和新Turbo v0.3.0尚未通过实机验收，不将其说成已优化成功。后续公布可独立复刻的补丁与夹具。

---


**Hardware and platforms.** Two RTX 2080 Ti cards modified to 22 GiB each (TU102, compute capability 7.5), NVLink NV2, both on the same CPU NUMA domain. Experiments: vLLM-2080Ti-Definitive v0.3.8 (vLLM 0.34.0/CUDA 13.0/FlashInfer 0.7.3) and a local Turbo SM75 v0.2.0-derived build; Muse Glimmer 1.5 30B INT4.

### What changed and how to reproduce

- **Peer-aware FFN prefill:** reuse already-resident FFN weights on the idle second GPU and exchange intermediate activations over the direct peer path; immediately yield the helper to its own requests. Compare cold 37,713 and 131,192 token inputs, same model, cache state, output budget and quality checks. The report specifies measured TTFT and limitations. Local candidate patch and private fixtures are not yet distributed, so exact reproduction of this candidate requires an independently implemented equivalent, not merely installing the CLI.
- **Static vLLM KV pool:** use the versioned [upstream SM75 TP2 / 2×262K profile](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env): TP2, 2 sequences, 262144 max context, FP8 target KV, FP16 draft KV, depth 7, GPU memory fraction 0.91, batch 1024, long-prefill threshold 512, extensible KV disabled. Same 256185/256158-token natural input lengths and 1536 output tokens, cold cache, compare at least three repeated pairs and serial controls. The cap also changed versus the extensible baseline; the +25.2% startup KV capacity is not a single-flag causal claim.
- **SM75 JIT:** prebuild the exact FlashInfer modules with a separate `FLASHINFER_WORKSPACE_BASE`, matching CUDA/Torch ABI and architecture; CPU cache load 0.013–0.025 s vs initial 100–247 s module compilation. Startup saving, not decode throughput.
- **NVLink and NUMA:** `nvidia-smi topo -m`, `nvidia-smi nvlink -s`, `numactl --hardware`; checked peer vs pinned-host roundtrip with identical 512 MiB payload and repeated synchronized copies.

Use [versioned reproduction documentation](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/docs/muse-glimmer-benchmarks.md) for the upstream synthetic baseline; use our full report and included JSON/verifier for natural-test methodology and the actual measurements. Never confuse synthetic throughput with sustained natural generation.


**Dual RTX 2080 Ti (22 GiB × 2, SM75, NVLink): measured results**

| What we measured | Baseline → experiment | Observed result |
| --- | ---: | ---: |
| Idle-peer cold prefill, 37,713 input tokens | 1,515.8 → 2,114.1 tok/s | **+39.5%** |
| Idle-peer cold prefill, 131,192 inputs, 512K allocated context | 1,178.5 → 1,459.8 tok/s | **+23.9%** |
| 512 MiB checked peer copy vs NUMA-bound host staging | 6.20 → 47.09 GB/s | **7.6× transport**, not model speed |
| vLLM v0.3.8 two cold natural 256K inputs, static vs extensible KV | 92.01 → 93.13 tok/s aggregate overlap | +1.22%; 3,072 output IDs identical |
| Local Turbo v0.2.0-derived, same natural long pair | 102.16 → 102.50 tok/s aggregate overlap | Fixed-draft fingerprints matched |
| vLLM synthetic two-stream repeated continuation, short input | 454.72 tok/s aggregate overlap | **100%** draft acceptance; natural 256K was 16.09% |

[**Download the full hardware case study (English + 中文), anonymized data and offline verifier**](https://github.com/0791zl/sm75-streambench/releases/download/v0.1.0-preview/sm75-case-study-public.tar.gz). These are archived measurements on our physical dual-Turing hardware, **not benchmarks of the preview CLI**. The prefill gains use an idle helper and short outputs; the 512K figure is allocated context, not a full-window input measurement. Natural long pairs did not reach 70 tok/s per lane; the synthetic peak is not representative of those requests. No new v0.3.0 results are claimed. See the report for exact versions, test conditions, limitations, and reproduction steps.

[**Install the v0.1.0 preview wheel or obtain its complete source archive**](https://github.com/0791zl/sm75-streambench/releases/tag/v0.1.0-preview) (the main tree is being imported in stages).


Small, engine-independent measurements for **local** OpenAI-compatible chat
completion services. It is intended for reproducible experiments on older
accelerators such as NVIDIA SM75 (Turing) and for comparing vLLM, Strata and
Turbo/llama.cpp-based serving stacks under the same workload.

**Release status:** v0.1.0 is an initial measurement tool. Its protocol, request
concurrency, calculations and failure handling are tested using a deterministic
loopback HTTP/SSE fixture. Those tests do **not** benchmark a GPU, establish
SM75 compatibility of any model or engine, or prove an optimization's speedup.
No engine source, model weight, production configuration or private workload is
included.

## Install and run

Python 3.10+; no runtime dependencies.

```sh
python -m pip install .
sm75-streambench --help
```

From this source tree without installation:

```sh
PYTHONPATH=src python -m sm75_streambench --help
```

An example **you may run only against your own available service** (replace the
model and address with yours). The default is one wave per concurrency level.

```sh
sm75-streambench run \
  --base-url http://127.0.0.1:8000/v1 \
  --model YOUR_MODEL_ID --model-label YOUR_PUBLIC_MODEL_LABEL \
  --engine-label YOUR_ENGINE_VERSION \
  --concurrency 4 8 --requests 8 --rounds 2 \
  --prompt-records 32 --max-tokens 128 --temperature 0 \
  --output run.json
```

The CLI requires an explicit model and endpoint. It accepts numeric loopback
addresses by default; add `--allow-lan` for an explicit RFC1918/ULA private LAN
address. It does not resolve arbitrary hostnames, follow redirects or use
environmental HTTP proxies. No paid/cloud destination is contacted
automatically. If authentication is required, put the credential in an
environment variable and use `--api-key-env VARIABLE_NAME`. Never paste keys in
a URL. Do not use an in-service production endpoint unless you have authorized
the benchmark load.

The client requests `stream_options.include_usage` by default. Some compatible
engines reject this option: run a **separate, explicit** test with
`--usage omit`. No automatic retry or hidden duplicate request occurs. A
`--generation-seed` is optional and sent only when supplied; unsupported engine
options may fail visibly. Temperature zero is not a guarantee of bit-for-bit
reproducibility across engines.

## Diagnose mixed long/short request latency

Older GPUs and constrained serving configurations can suffer from short requests
waiting behind long inputs. Measure that problem rather than infer it from peak
tokens/s. The mixed scenario makes a paired short-only control and a mixed
phase (one long prompt plus shorts) at each requested concurrency and round.

```sh
sm75-streambench run --base-url http://127.0.0.1:8000/v1 \
  --model YOUR_MODEL_ID --concurrency 4 8 --requests 8 \
  --scenario mixed --prompt-records 32 --long-prompt-records 2048 \
  --mixed-short-delay 0.1 --max-tokens 64 --output mixed.json
```

This performs **twice** the ordinary phase attempts, so size the workload for
your own test service. The initial short requests are dispatched after a
specified client-side delay; actual request start/end offsets and short
starts during the long request's interval are recorded. This verifies client
request overlap, **not** that the server was internally in prefill.
Separate short/long buckets report TTFT, prompt-token coverage, decode and
failure distributions. Paired short median TTFT ratios are unknown if
either phase lacks complete successful TTFT coverage. A ratio is an observed
client latency difference, not proof of an engine bottleneck or causation.
Use `--fixture` for short inputs and `--long-fixture` for original long inputs.
Distinct synthetic prompts are generated for each phase to avoid deliberately
reusing whole inputs; common prefixes and engine caches may still affect runs.
Pair order alternates by round by default; use `--mixed-order` to select
a fixed order. Repeat experiments, compare actual input/output usage, and
verify cache state and correctness before claiming an engine improvement.

## Fixtures and reproducibility

The default synthetic fixture contains deterministic numeric records generated
from a seed and request index, with distinct prompts across phases. A record
count is **not** a token count. Check the engine's reported prompt usage, and
compare like-length token workloads rather than assuming that different
tokenizers produce the same number of tokens.

Use a JSONL file of prompts you own or may redistribute:

```json
{"prompt":"A short original test prompt. Describe the pattern: 2, 4, 8."}
```

```sh
sm75-streambench run --base-url http://127.0.0.1:8000/v1 \
  --model YOUR_MODEL_ID --fixture examples/owned-fixture.jsonl \
  --concurrency 1 --requests 2
```

There must be enough prompts for all attempts. Reuse is **explicit** via
`--reuse-fixtures`: repeated prompts may warm prefix caches and are not a cold
prefill benchmark. The same exact bytes are fingerprinted per request. A
single run may evaluate several concurrency levels; phases run sequentially
and the first wave starts together, with later requests dispatched to a
bounded worker pool. There are no hidden warmups, cache resets or retries.
To compare cold and warm behavior, manage cache state separately under your
engine's documented procedure; alternate level ordering and repeat
experiments, record settings, and compare full distributions. See
[reproduction checklist](docs/reproduction.md).

## What the numbers mean

| Field | Definition |
| --- | --- |
| `ttft_s` | Request start to first nonempty generated text fragment (including exposed reasoning text); role-only metadata and usage events do not qualify. |
| `visible_ttft_s` | Request start to first nonempty visible content fragment. |
| `decode_span_s` | First-to-last observed generated-text fragment interval. |
| `decode_tok_s_estimate` | (Reported completion tokens − 1) / decode span, only with multiple generated fragments, positive span, explicit usage and no tool-call fragments. An **estimate**, because SSE fragments may contain several tokens, network buffers may coalesce events, and usage may include hidden generation. |
| `aggregate_output_tok_s` | Sum of reported completion tokens / entire phase wall time, only when every attempted request completed and every completed request reports usage. Includes prefill, queueing, transport and scheduling—not the sum of per-request decode rates. |
| `completed_only_output_tok_s` | Same wall denominator, only successful-request output, reported when every success has known completion usage; not a full throughput measurement if requests failed. |
| `completion_usage_coverage` | Known usage count, completed requests and attempted requests. |
| `request_elapsed_s` | Time to terminal stream event or complete JSON response. |

Each phase also reports attempts, completed/failed count, sanitized failure
codes, sample counts, median and nearest-rank p95 of successful measured
requests. Missing measurements are JSON `null`, never zero. Usage comes only
from explicit `usage.prompt_tokens/completion_tokens` or
`usage.input_tokens/output_tokens`; characters and fragments are **not** token
counts. A nonstream JSON response can contribute reported usage and elapsed
time, but has no measured TTFT or decode rate. Truncated streams without
`[DONE]` or explicit finish reason are failures; HTTP errors, malformed
events, error events and timeouts are failures. A normal finish reason
`length` is a completed bounded generation, not a proof of output quality.

The timeout is a socket timeout plus an elapsed deadline checked as stream
data is received; it is not a server-side cancellation guarantee.

No quality, correctness, cache-hit rate, power, or hardware utilization score
is inferred from these timings. The CLI does not download models, change
engine configuration, restart services or collect GPU metrics.

## Privacy and exit codes

JSON does not contain the base URL, API key, raw model ID, prompts, model
responses, or raw server error text. It contains model/prompt SHA-256
fingerprints, lengths, supplied labels, run parameters and timing metrics.
Fingerprints are not anonymization: small predictable private inputs might be
guessable. Review any report and any self-supplied labels before sharing.
Use only synthetic or authorized fixture data in public results.

Exit codes: 0 = every attempt completed (missing usage can still make
metrics unknown); 1 = one or more attempts failed; 2 = invalid configuration
or file access failure. JSON is emitted even when measured requests fail.
`--output` refuses to overwrite an existing file.

## Run the verification suite

After installation:

```sh
python -m unittest discover -s tests -v
```

Or without installation: `PYTHONPATH=src python -m unittest discover -s tests -v`.
The suite binds an ephemeral port on 127.0.0.1 and performs only synthetic
HTTP/SSE requests. There is no real model, GPU timing, paid request, or
production service involved.

## Contributions and roadmap

Reports and fixes should include reproducible fixture, engine/version,
hardware and run conditions. We welcome measured regressions, corrections
and unsuccessful experiments—not only speedups.

See [roadmap](docs/roadmap.md) for incremental, evidence-gated improvements.
This project does not claim affiliation with model or engine maintainers.
MIT license; see [LICENSE](LICENSE).
