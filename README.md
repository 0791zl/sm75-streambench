# SM75 Streambench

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
