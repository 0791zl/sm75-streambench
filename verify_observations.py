#!/usr/bin/env python3
"""Recompute reported arithmetic from the disclosed anonymous measurements.

This checks arithmetic, NOT authenticity of unreleased source logs, token IDs,
hardware, or model output quality. It makes no network requests.
"""
import json
import math
import statistics
from pathlib import Path

d = json.loads(Path(__file__).with_name("observations.json").read_text())
natural = d["natural_long"]
dynamic = natural["vllm_dynamic"]
static = natural["vllm_static"]
official = d["official_synthetic"]

def equal(a, b, rel=1e-8):
    if not math.isclose(a, b, rel_tol=rel, abs_tol=1e-8):
        raise ValueError(f"inconsistent disclosed arithmetic: {a} != {b}")

def pct(new, old):
    return (new / old - 1) * 100

def output(name, value, unit="%"):
    print(f"{name}: {value:.4f}{unit}")

for row in (dynamic, static):
    equal(sum(row["tokens_in_overlap"]) / row["decode_overlap_s"], row["aggregate_decode_tok_s"])
    equal(sum(natural["input_tokens"]) / max(row["relative_first_output_offsets_s"]),
          row["effective_combined_prompt_tokens_per_last_ttft_s"])
    for start,first,ttft in zip(row["relative_start_offsets_s"],row["relative_first_output_offsets_s"],row["ttft_s"]):
        equal(first-start,ttft)
    equal(sum(natural["completion_tokens_each"])/max(row["relative_end_offsets_s"]),row["aggregate_end_to_end_output_tok_s"])
    assert row["visible_checks_passed"] == natural["visible_quality_checks_per_arm"]

equal(official["tokens_in_overlap_total"] / official["decode_overlap_s"], official["aggregate_decode_tok_s"])
assert official["accepted_draft_tokens"] == official["drafted_tokens"]
assert natural["vllm_static_vs_dynamic_equal_output_ids"] == sum(natural["completion_tokens_each"])

output("vLLM startup KV pool change", pct(static["startup_pool_tokens"], dynamic["startup_pool_tokens"]))
output("vLLM long overlap change", pct(static["aggregate_decode_tok_s"], dynamic["aggregate_decode_tok_s"]))
output("vLLM effective cold combined rate change", pct(static["effective_combined_prompt_tokens_per_last_ttft_s"], dynamic["effective_combined_prompt_tokens_per_last_ttft_s"]))
output("vLLM long end-to-end rate change", pct(static["aggregate_end_to_end_output_tok_s"], dynamic["aggregate_end_to_end_output_tok_s"]))
output("Synthetic draft acceptance", 100 * official["accepted_draft_tokens"] / official["drafted_tokens"])
output("Natural draft acceptance", 100 * static["accepted_draft_tokens"] / static["drafted_tokens"])
output("Natural mean accepted+bonus tokens per verification step", (static["accepted_draft_tokens"] + static["draft_steps"]) / static["draft_steps"], " tokens")
output("Official synthetic 4K median decode", statistics.median(official["short_4k_decode_tok_s"]), " tok/s")

base = sum(natural["turbo_fixed_reference"]["overlap_rate_per_lane_tok_s"])
fixed = sum(natural["turbo_fixed_candidate"]["overlap_rate_per_lane_tok_s"])
auto = sum(natural["turbo_auto_budget_candidate"]["overlap_rate_per_lane_tok_s"])
output("Turbo fixed reference overlap", base, " tok/s")
output("Turbo fixed candidate overlap", fixed, " tok/s")
output("Turbo auto-budget overlap", auto, " tok/s")
output("Turbo auto vs fixed candidate overlap change", pct(auto, fixed))
output("Static vLLM vs fixed Turbo candidate overlap difference", pct(static["aggregate_decode_tok_s"], fixed))
output("Static vLLM vs experimental Turbo auto overlap difference", pct(static["aggregate_decode_tok_s"], auto))
short = d["natural_short"]
output("Natural short initial static vs dynamic difference", pct(short["static_first_overlap_tok_s"], short["dynamic_overlap_tok_s"]))
output("Natural short static repeat vs first difference", pct(short["static_repeat_overlap_tok_s"], short["static_first_overlap_tok_s"]))
output("Later paired short median", statistics.median(short["later_fixed_depth7_pair_overlap_tok_s"]), " tok/s")

copy = d["peer_copy"]
for rate, ms in (("same_process_peer_gb_s", "same_process_peer_ms"),
                 ("unbound_pinned_host_roundtrip_gb_s", "unbound_pinned_host_roundtrip_ms"),
                 ("numa_local_pinned_host_roundtrip_gb_s", "numa_local_pinned_host_roundtrip_ms")):
    equal(copy[rate], copy["one_way_payload_bytes"] / 1e6 / copy[ms], rel=0.001)
output("Peer/local pinned-host payload rate ratio", copy["same_process_peer_gb_s"] / copy["numa_local_pinned_host_roundtrip_gb_s"], "x")
output("Local/unbound pinned-host payload rate ratio", copy["numa_local_pinned_host_roundtrip_gb_s"] / copy["unbound_pinned_host_roundtrip_gb_s"], "x")
for row in d["idle_peer_prefill"]:
    output(f"Idle peer {row['input_tokens']} prefill rate change", pct(row["candidate_engine_prefill_tok_s"], row["baseline_engine_prefill_tok_s"]))
    output(f"Idle peer {row['input_tokens']} TTFT change", pct(row["candidate_ttft_s"], row["baseline_ttft_s"]))
    output(f"Idle peer {row['input_tokens']} short-output engine decode change", pct(row["candidate_engine_decode_tok_s"], row["baseline_engine_decode_tok_s"]))
attention = d["attention_micro"]
output("Attention same-C6 wall-time reduction", -pct(attention["compact_dual_head_c6_ms"], attention["same_c6_single_ms"]))
output("Attention same-C5 old-to-compact wall-time reduction", -pct(attention["compact_dual_head_c5_ms"], attention["old_dual_head_c5_ms"]))
output("Attention payload reduction", -pct(attention["compact_payload_bytes"], attention["old_dual_payload_bytes"]))
c40 = d["c40_micro"]
gain = c40["baseline_ms_median"] / c40["candidate_ms_median"]
fraction = c40["previous_actual_trace_wall_fraction"]
output("C40 micro throughput change", (gain - 1) * 100)
output("C40 Amdahl model estimate", (1 / ((1-fraction)+fraction/gain)-1) * 100)
assert not any(c40[k] for k in ("raw_mismatches", "meta_mismatches", "output_mismatches", "nonfinite"))
print("Arithmetic PASS. Archived evidence provenance and GPU claims are not independently proven by this script.")
