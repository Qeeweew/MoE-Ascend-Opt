"""Unified Modern Agent Evaluation Harness (OpenAI /v1/chat/completions SSE).

Implements AGENTS.md Section 6 end-to-end across all three thesis model tiers:
  - ``qwen4_35b``:   Qwen4-35B-A3B (`--reasoning-parser qwen4 --tool-call-parser qwen4`)
  - ``qwen38_next``: Qwen3.8-Flash-Next (`--reasoning-parser qwen4 --tool-call-parser qwen4`)
  - ``dsv41``:       DeepSeek-V4.1-Flash (`--reasoning-parser deepseek-v41 --tool-call-parser deepseekv41`)

Design invariants:
  1. Single-stream BS=1 decode (`--max-running-requests 1 --cuda-graph-bs-decode 1`)
     and 32K streaming prefill chunks (`--chunked-prefill-size 32768 --max-prefill-tokens 32768`).
  2. ALL inference requests go through OpenAI-compatible ``POST /v1/chat/completions``
     with ``stream=True`` (never raw ``/generate``).
  3. Accurate SSE streaming timing separates:
     - Cold prefill TTFT (s) & prefill throughput (tok/s) (via ``/flush_cache``);
     - Multi-turn Radix KV prefix reuse & incremental prefill latency;
     - ``reasoning_content`` phase tokens, TPOT (ms/tok), and tok/s;
     - ``content`` / ``tool_calls`` phase tokens, TPOT (ms/tok), and tok/s;
     - Overall decode tok/s;
     - Objective quality graders (tool-call JSON parse validity, tool name/arg
       accuracy, competition math exact match, isolated Python unit-test execution,
       and exact long-context multi-needle / multi-hop / metric QA retrieval);
     - Live adaptive speculation telemetry parsed from ``SGLANG_ADAPTIVE_SPEC_TRACE_PATH``.
  4. Supports both standalone client mode (``--url http://127.0.0.1:PORT``) and
     managed server ablation mode (``--suite ... --only-case ... --device N``),
     with incremental atomic JSON saving after every evaluated sample/track/case.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_agent_datasets import (  # noqa: E402
    DEFAULT_OUTPUT_DIR as DEFAULT_DATASET_DIR,
    hydrate_record_context,
    load_dataset_track,
)

ALL_TRACKS = ("long_context", "coding_agent", "reasoning", "tool_call")

TRACK_FILES: Dict[str, str] = {
    "long_context": "long_context_retrieval.jsonl",
    "coding_agent": "coding_agent_multiturn.jsonl",
    "reasoning": "reasoning_math_code.jsonl",
    "tool_call": "bfcl_tool_calling.jsonl",
}


# =============================================================================
# Model Suite Definitions (AGENTS.md Section 3 & Section 6)
# =============================================================================


@dataclass(frozen=True)
class ModelSuiteSpec:
    suite_id: str
    model_path: str
    reasoning_parser: str
    tool_call_parser: str
    context_length: int
    max_total_tokens: int
    chunked_prefill_size: int = 32768
    spec_algorithm: str = "NEXTN"
    spec_max_steps: int = 3
    spec_draft_tokens: int = 4
    mem_fraction_static: float = 0.72
    default_cache_slots: int = 2048
    offload_quant_type: str = "quarot_g32"
    npu_prefill_min_tokens: int = 512
    default_chat_template_kwargs: Optional[Dict[str, Any]] = None


MODEL_SUITES: Dict[str, ModelSuiteSpec] = {
    "qwen4_35b": ModelSuiteSpec(
        suite_id="qwen4_35b",
        model_path="/mnt/models/Qwen4-35B-A3B-quarot-int4-g32-v2",
        reasoning_parser="qwen4",
        tool_call_parser="qwen4",
        context_length=262144,
        max_total_tokens=262144,
        chunked_prefill_size=32768,
        spec_algorithm="NEXTN",
        spec_max_steps=3,
        spec_draft_tokens=4,
        mem_fraction_static=0.72,
        default_cache_slots=2048,
        offload_quant_type="quarot_g32",
        npu_prefill_min_tokens=512,
    ),
    "qwen38_next": ModelSuiteSpec(
        suite_id="qwen38_next",
        model_path="/mnt/models/Qwen3.8-Flash-Next-quarot-int4-g32-v2",
        reasoning_parser="qwen4",
        tool_call_parser="qwen4",
        context_length=262144,
        max_total_tokens=163840,
        chunked_prefill_size=32768,
        spec_algorithm="NEXTN",
        spec_max_steps=3,
        spec_draft_tokens=4,
        mem_fraction_static=0.84,
        default_cache_slots=12288,
        offload_quant_type="quarot_g32",
        npu_prefill_min_tokens=512,
    ),
    "dsv41_mxfp4": ModelSuiteSpec(
        suite_id="dsv41_mxfp4",
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017",
        reasoning_parser="deepseek-v41",
        tool_call_parser="deepseekv41",
        context_length=1048576,
        max_total_tokens=163840,
        chunked_prefill_size=32768,
        spec_algorithm="DSPARK",
        spec_max_steps=5,
        spec_draft_tokens=6,
        mem_fraction_static=0.84,
        default_cache_slots=1280,
        offload_quant_type="mxfp4",
        npu_prefill_min_tokens=3072,
        default_chat_template_kwargs={"thinking": True},
    ),
    "dsv41": ModelSuiteSpec(
        suite_id="dsv41",
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017-quarot-int4-g32-v2",
        reasoning_parser="deepseek-v41",
        tool_call_parser="deepseekv41",
        context_length=1048576,
        max_total_tokens=163840,
        chunked_prefill_size=32768,
        spec_algorithm="DSPARK",
        spec_max_steps=5,
        spec_draft_tokens=6,
        mem_fraction_static=0.84,
        default_cache_slots=1280,
        offload_quant_type="quarot_g32",
        npu_prefill_min_tokens=3072,
        default_chat_template_kwargs={"thinking": True},
    ),
}


def build_suite_cases(suite_id: str) -> List[Dict[str, Any]]:
    """Build standard ablation server cases for a given thesis model suite.

    All cases keep Radix KV cache ENABLED so multi-turn coding_agent tracks
    exercise real KV prefix reuse, while cold long_context tests flush cache
    explicitly via ``/flush_cache``.
    """
    spec = MODEL_SUITES[suite_id]

    common_args = [
        "--model-path",
        spec.model_path,
        "--trust-remote-code",
        "--mem-fraction-static",
        str(spec.mem_fraction_static),
        "--context-length",
        str(spec.context_length),
        "--max-total-tokens",
        str(spec.max_total_tokens),
        "--chunked-prefill-size",
        str(spec.chunked_prefill_size),
        "--max-prefill-tokens",
        str(spec.chunked_prefill_size),
        "--max-running-requests",
        "1",
        "--cuda-graph-bs-decode",
        "1",
        "--reasoning-parser",
        spec.reasoning_parser,
        "--tool-call-parser",
        spec.tool_call_parser,
    ]

    if spec.spec_algorithm == "NEXTN":
        spec_fixed_args = [
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-steps",
            str(spec.spec_max_steps),
            "--speculative-num-draft-tokens",
            str(spec.spec_draft_tokens),
        ]
        spec_adaptive_args = spec_fixed_args + [
            "--speculative-adaptive",
            "--speculative-adaptive-policy",
            "hetero_moe",
        ]
    else:
        common_args.extend(
            [
                "--device", "npu",
                "--dtype", "bfloat16",
                "--kv-cache-dtype", "bfloat16",
                "--page-size", "128",
                "--attention-backend", "dsv4",
                "--mm-attention-backend", "ascend_attn",
                "--image-processor-backend", "pil",
                "--enable-decoder-swa-bounded-replay",
                "--enable-encoder-swa-bounded-replay",
                "--watchdog-timeout", "1800",
            ]
        )
        spec_fixed_args = [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-dspark-block-size",
            str(spec.spec_max_steps),
        ]
        spec_adaptive_args = list(spec_fixed_args)

    is_dsv41 = suite_id.startswith("dsv41")
    offload_env = {
        "MOE_CPU_OFFLOAD": "1",
        "MOE_CPU_OFFLOAD_NPU_PREFILL": "1",
        "DSV41_NPU_PREFILL_MIN_TOKENS": str(spec.npu_prefill_min_tokens),
        "NANOVLLM_TP_SIZE": "2" if suite_id == "qwen4_35b" else "4",
        "NANOVLLM_TP_THREADS_PER_NODE": "20",
        "SGLANG_QUAROT_G32_DENSE_W8A16": "1",
        "SGLANG_QUAROT_G32_MTP_W8A16": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }
    if is_dsv41:
        offload_env.update(
            {
                "ASCEND_DEVICE_ID": "0",
                "SGLANG_DSV41_910B": "1",
                "TASK_QUEUE_ENABLE": "0",
                "SGLANG_ENABLE_WAR_BARRIER": "1",
                "OMP_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,per_process_memory_fraction:0.94",
                "SGLANG_RAGGED_VERIFY_MODE": "static",
                "SGLANG_DSPARK_USE_GREEDY_DRAFT": "1",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0",
            }
        )

    offload_base_args = [
        "--enable-moe-offload",
        "--disable-shared-experts-fusion",
        "--moe-offload-quant-type",
        spec.offload_quant_type,
    ]

    cases: List[Dict[str, Any]] = []
    if suite_id == "qwen4_35b":
        cases.append(
            {
                "name": "qwen4_35b_full_npu_no_spec",
                "module": "sglang.launch_server",
                "args": common_args,
                "env": {"SGLANG_QUAROT_G32_DENSE_W8A16": "1", "SGLANG_QUAROT_G32_MTP_W8A16": "1"},
            }
        )
        cases.append(
            {
                "name": "qwen4_35b_full_npu_fixed_spec",
                "module": "sglang.launch_server",
                "args": common_args + spec_fixed_args,
                "env": {"SGLANG_QUAROT_G32_DENSE_W8A16": "1", "SGLANG_QUAROT_G32_MTP_W8A16": "1"},
            }
        )
        cases.append(
            {
                "name": "qwen4_35b_full_npu_adaptive",
                "module": "sglang.launch_server",
                "args": common_args + spec_adaptive_args,
                "env": {
                    "SGLANG_ADAPTIVE_SPEC_POLICY": "hetero_moe",
                    "SGLANG_QUAROT_G32_DENSE_W8A16": "1",
                    "SGLANG_QUAROT_G32_MTP_W8A16": "1",
                },
            }
        )
        bf16_common = [
            "/mnt/models/Qwen4-35B-A3B" if a == spec.model_path else a
            for a in common_args
        ]
        cases.append(
            {
                "name": "qwen4_35b_bf16_tp4_full_npu",
                "module": "sglang.launch_server",
                "args": bf16_common + ["--tp", "4"],
                "env": {},
            }
        )
        cases.append(
            {
                "name": "qwen4_35b_pure_cpu_4numa_no_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + ["--moe-cache-slots", "0", "--moe-cache-policy", "off"],
                "env": {**offload_env, "NANOVLLM_TP_SIZE": "4"},
            }
        )
        cases.append(
            {
                "name": "qwen4_35b_pure_cpu_4numa_fixed_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + ["--moe-cache-slots", "0", "--moe-cache-policy", "off"]
                + spec_fixed_args,
                "env": {**offload_env, "NANOVLLM_TP_SIZE": "4"},
            }
        )
        cases.append(
            {
                "name": f"qwen4_35b_cache{spec.default_cache_slots}_4numa_no_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ],
                "env": {**offload_env, "NANOVLLM_TP_SIZE": "4"},
            }
        )
        cases.append(
            {
                "name": f"qwen4_35b_cache{spec.default_cache_slots}_4numa_fixed_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ]
                + spec_fixed_args,
                "env": {**offload_env, "NANOVLLM_TP_SIZE": "4"},
            }
        )
        cases.append(
            {
                "name": f"qwen4_35b_cache{spec.default_cache_slots}_4numa_adaptive",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ]
                + spec_adaptive_args,
                "env": {
                    **offload_env,
                    "NANOVLLM_TP_SIZE": "4",
                    "SGLANG_ADAPTIVE_SPEC_POLICY": "hetero_moe",
                },
            }
        )

    host_mapped_env = {
        "SGLANG_QUAROT_G32_HOST_MAPPED_VRAM": "1",
        "SGLANG_QUAROT_G32_DENSE_W8A16": "1",
        "SGLANG_QUAROT_G32_MTP_W8A16": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }
    if is_dsv41:
        host_mapped_env.update(
            {
                "ASCEND_DEVICE_ID": "0",
                "SGLANG_DSV41_910B": "1",
                "TASK_QUEUE_ENABLE": "0",
                "SGLANG_ENABLE_WAR_BARRIER": "1",
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,per_process_memory_fraction:0.94",
                "SGLANG_RAGGED_VERIFY_MODE": "static",
                "SGLANG_DSPARK_USE_GREEDY_DRAFT": "1",
                "SGLANG_DSPARK_HETERO_ADAPTIVE": "0",
            }
        )

    dspark_fixed_env = (
        {
            "SGLANG_DSPARK_HETERO_ADAPTIVE": "0",
            "SGLANG_DSPARK_HETERO_CANDIDATE_STEPS": str(spec.spec_max_steps),
        }
        if spec.spec_algorithm == "DSPARK"
        else {}
    )

    cases.extend(
        [
            {
                "name": f"{suite_id}_host_mapped_vram_no_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args + ["--moe-host-mapped-vram"],
                "env": dict(host_mapped_env),
            },
            {
                "name": f"{suite_id}_host_mapped_vram_fixed_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args + ["--moe-host-mapped-vram"] + spec_fixed_args,
                "env": dict(host_mapped_env),
            },
            {
                "name": f"{suite_id}_pure_cpu_no_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + ["--moe-cache-slots", "0", "--moe-cache-policy", "off"],
                "env": dict(offload_env),
            },
            {
                "name": f"{suite_id}_pure_cpu_fixed_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + ["--moe-cache-slots", "0", "--moe-cache-policy", "off"]
                + spec_fixed_args,
                "env": {**offload_env, **dspark_fixed_env},
            },
            {
                "name": f"{suite_id}_cache{spec.default_cache_slots}_warmstart_no_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ],
                "env": dict(offload_env),
            },
            {
                "name": f"{suite_id}_cache{spec.default_cache_slots}_warmstart_fixed_spec",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ]
                + (["--moe-keep-dspark-on-npu"] if is_dsv41 else [])
                + spec_fixed_args,
                "env": {**offload_env, **dspark_fixed_env},
            },
            {
                "name": f"{suite_id}_4pillar_cache{spec.default_cache_slots}_adaptive",
                "module": "moe_ascend_npu.serve",
                "args": common_args
                + offload_base_args
                + [
                    "--moe-cache-slots",
                    str(spec.default_cache_slots),
                    "--moe-cache-policy",
                    "cost_aware",
                    "--moe-prefill-warmstart",
                ]
                + (["--moe-keep-dspark-on-npu"] if is_dsv41 else [])
                + spec_adaptive_args,
                "env": {
                    **offload_env,
                    "SGLANG_ADAPTIVE_SPEC_POLICY": "hetero_moe",
                    **(
                        {"SGLANG_DSPARK_HETERO_ADAPTIVE": "1"}
                        if spec.spec_algorithm == "DSPARK"
                        else {}
                    ),
                },
            },
        ]
    )
    return cases


# =============================================================================
# SSE Streaming Client & Phase Timing Accumulator (/v1/chat/completions)
# =============================================================================


@dataclass
class StreamChatResult:
    """Complete parsed response and phase-separated timing from one SSE chat call."""

    model: str = ""
    finish_reason: Optional[str] = None
    reasoning_content: str = ""
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    ttft_s: float = 0.0
    decode_s: float = 0.0
    e2e_s: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    reasoning_s: float = 0.0
    reasoning_tpot_ms: Optional[float] = None
    reasoning_tok_s: Optional[float] = None
    answer_s: float = 0.0
    answer_tpot_ms: Optional[float] = None
    answer_tok_s: Optional[float] = None
    sse_events: int = 0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.8)))


class SSEChatAccumulator:
    """Incremental parser & phase timer for OpenAI ``/v1/chat/completions`` SSE."""

    def __init__(self, t_start: float) -> None:
        self.t_start = float(t_start)
        self.t_first_token: Optional[float] = None
        self.t_last_token: Optional[float] = None

        self.reasoning_parts: List[str] = []
        self.content_parts: List[str] = []
        self.tool_calls_by_index: Dict[int, Dict[str, Any]] = {}

        self.reasoning_chunks: int = 0
        self.reasoning_first_ts: Optional[float] = None
        self.reasoning_last_ts: Optional[float] = None

        self.answer_chunks: int = 0
        self.answer_first_ts: Optional[float] = None
        self.answer_last_ts: Optional[float] = None

        self.model: str = ""
        self.finish_reason: Optional[str] = None
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.completion_tokens: int = 0
        self.usage_reasoning_tokens: Optional[int] = None
        self.sse_events: int = 0

    def feed_event(self, payload: Dict[str, Any], now_ts: float) -> None:
        self.sse_events += 1
        if payload.get("model"):
            self.model = str(payload["model"])

        usage = payload.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                self.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                self.completion_tokens = int(usage["completion_tokens"])
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                self.cached_tokens = int(ptd["cached_tokens"])
            ctd = usage.get("completion_tokens_details")
            if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
                self.usage_reasoning_tokens = int(ctd["reasoning_tokens"])

        choices = payload.get("choices") or []
        if not choices:
            return
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            self.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return

        has_reasoning = False
        rc = delta.get("reasoning_content")
        if isinstance(rc, str) and rc != "":
            has_reasoning = True
            self.reasoning_parts.append(rc)
            self.reasoning_chunks += 1
            if self.reasoning_first_ts is None:
                self.reasoning_first_ts = now_ts
            self.reasoning_last_ts = now_ts

        has_answer = False
        ct = delta.get("content")
        if isinstance(ct, str) and ct != "":
            has_answer = True
            self.content_parts.append(ct)

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            for item in tcs:
                if not isinstance(item, dict):
                    continue
                idx = int(item.get("index", 0))
                slot = self.tool_calls_by_index.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if item.get("id"):
                    slot["id"] = str(item["id"])
                if item.get("type"):
                    slot["type"] = str(item["type"])
                fn = item.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                        has_answer = True
                    if fn.get("arguments") is not None and fn.get("arguments") != "":
                        slot["function"]["arguments"] += str(fn["arguments"])
                        has_answer = True

        if has_answer:
            self.answer_chunks += 1
            if self.answer_first_ts is None:
                self.answer_first_ts = now_ts
            self.answer_last_ts = now_ts

        if has_reasoning or has_answer:
            if self.t_first_token is None:
                self.t_first_token = now_ts
            self.t_last_token = now_ts

    def finalize(
        self,
        t_end: float,
        *,
        fallback_prompt_tokens: int = 0,
    ) -> StreamChatResult:
        reasoning_text = "".join(self.reasoning_parts)
        content_text = "".join(self.content_parts)
        ordered_tcs = [
            self.tool_calls_by_index[idx] for idx in sorted(self.tool_calls_by_index)
        ]

        prompt_toks = self.prompt_tokens if self.prompt_tokens > 0 else int(fallback_prompt_tokens)
        total_chunks = self.reasoning_chunks + self.answer_chunks

        # Determine reasoning vs content/tool_call token breakdown cleanly.
        if self.completion_tokens > 0:
            comp_toks = self.completion_tokens
        else:
            tool_text = "".join(
                tc["function"]["name"] + tc["function"]["arguments"] for tc in ordered_tcs
            )
            comp_toks = max(
                total_chunks,
                _approx_tokens(reasoning_text) + _approx_tokens(content_text + tool_text),
            )

        if self.usage_reasoning_tokens is not None:
            r_toks = min(comp_toks, max(0, self.usage_reasoning_tokens))
            a_toks = max(0, comp_toks - r_toks)
        elif self.reasoning_chunks > 0 and self.answer_chunks == 0:
            r_toks = comp_toks
            a_toks = 0
        elif self.answer_chunks > 0 and self.reasoning_chunks == 0:
            r_toks = 0
            a_toks = comp_toks
        elif total_chunks > 0:
            r_toks = int(round(comp_toks * (self.reasoning_chunks / float(total_chunks))))
            a_toks = max(0, comp_toks - r_toks)
        else:
            r_toks = 0
            a_toks = 0

        e2e_s = max(1e-6, t_end - self.t_start)
        first_ts = self.t_first_token if self.t_first_token is not None else t_end
        last_ts = self.t_last_token if self.t_last_token is not None else t_end
        ttft_s = max(1e-6, first_ts - self.t_start)
        decode_s = max(1e-6, last_ts - first_ts)

        prefill_tok_s = (prompt_toks / ttft_s) if prompt_toks > 0 else 0.0
        decode_tok_s = (
            (max(1, comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / e2e_s)
        )

        # Phase-separated TPOT & tok/s
        r_s = 0.0
        r_tpot_ms: Optional[float] = None
        r_tps: Optional[float] = None
        if self.reasoning_first_ts is not None and self.reasoning_last_ts is not None and r_toks > 1:
            if self.reasoning_chunks >= 2 and self.reasoning_last_ts > self.reasoning_first_ts:
                r_s = self.reasoning_last_ts - self.reasoning_first_ts
                r_denom = max(1, r_toks - 1)
                r_tpot_ms = (r_s * 1000.0) / r_denom
                r_tps = r_denom / r_s
            elif (
                self.reasoning_chunks == 1
                and self.answer_first_ts is not None
                and self.answer_first_ts > self.reasoning_first_ts
            ):
                r_s = self.answer_first_ts - self.reasoning_first_ts
                r_tpot_ms = (r_s * 1000.0) / max(1, r_toks)
                r_tps = max(1, r_toks) / r_s

        a_s = 0.0
        a_tpot_ms: Optional[float] = None
        a_tps: Optional[float] = None
        if self.answer_first_ts is not None and self.answer_last_ts is not None and a_toks > 1:
            # Measure from end of reasoning (if reasoning preceded answer) to end of answer,
            # or answer_first_ts -> answer_last_ts if answer was the sole phase.
            a_start = (
                self.reasoning_last_ts
                if (
                    self.reasoning_last_ts is not None
                    and self.reasoning_last_ts <= self.answer_first_ts
                )
                else self.answer_first_ts
            )
            a_s = max(1e-6, self.answer_last_ts - a_start)
            denom = a_toks if a_start != self.answer_first_ts else max(1, a_toks - 1)
            a_tpot_ms = (a_s * 1000.0) / max(1, denom)
            a_tps = max(1, denom) / a_s

        return StreamChatResult(
            model=self.model,
            finish_reason=self.finish_reason,
            reasoning_content=reasoning_text,
            content=content_text,
            tool_calls=ordered_tcs,
            prompt_tokens=prompt_toks,
            cached_tokens=self.cached_tokens,
            completion_tokens=comp_toks,
            reasoning_tokens=r_toks,
            answer_tokens=a_toks,
            ttft_s=round(ttft_s, 4),
            decode_s=round(decode_s, 4),
            e2e_s=round(e2e_s, 4),
            prefill_tok_s=round(prefill_tok_s, 2),
            decode_tok_s=round(decode_tok_s, 2),
            reasoning_s=round(r_s, 4),
            reasoning_tpot_ms=round(r_tpot_ms, 3) if r_tpot_ms is not None else None,
            reasoning_tok_s=round(r_tps, 2) if r_tps is not None else None,
            answer_s=round(a_s, 4),
            answer_tpot_ms=round(a_tpot_ms, 3) if a_tpot_ms is not None else None,
            answer_tok_s=round(a_tps, 2) if a_tps is not None else None,
            sse_events=self.sse_events,
        )


def stream_chat_completion(
    base_url: str,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    timeout_s: float = 900.0,
) -> StreamChatResult:
    """Send a streaming OpenAI ``POST /v1/chat/completions`` request and parse SSE."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    endpoint = f"{path_prefix}/v1/chat/completions"

    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs

    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    fallback_prompt_toks = sum(
        _approx_tokens(str(m.get("content", ""))) for m in messages
    )

    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    acc = SSEChatAccumulator(t_start=t_start)
    try:
        conn.request(
            "POST",
            endpoint,
            body=raw_body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            res = acc.finalize(time.perf_counter(), fallback_prompt_tokens=fallback_prompt_toks)
            res.error = f"HTTP {resp.status}: {err_body}"
            return res

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            acc.feed_event(evt, now_ts=time.perf_counter())
        return acc.finalize(time.perf_counter(), fallback_prompt_tokens=fallback_prompt_toks)
    except Exception as exc:
        res = acc.finalize(time.perf_counter(), fallback_prompt_tokens=fallback_prompt_toks)
        res.error = f"{type(exc).__name__}: {exc}"
        return res
    finally:
        conn.close()


def flush_server_cache(base_url: str, timeout_s: float = 70.0) -> bool:
    """POST ``/flush_cache`` to guarantee cold prefill measurements."""
    url = base_url.rstrip("/") + "/flush_cache?timeout=60"
    req = urllib.request.Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def detect_server_model(base_url: str, timeout_s: float = 15.0) -> str:
    """Query ``/v1/models`` to resolve the served model identifier."""
    url = base_url.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict) and models[0].get("id"):
            return str(models[0]["id"])
    except Exception:
        pass
    return "default"


# =============================================================================
# Objective Quality Graders (Tool Calling, Reasoning Math/Code, Retrieval)
# =============================================================================


def _get_nested(obj: Dict[str, Any], dot_path: str) -> Tuple[bool, Any]:
    cur: Any = obj
    for part in dot_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, (int, float)) and not isinstance(actual, bool):
            return math.isclose(float(actual), float(expected), rel_tol=1e-4, abs_tol=1e-4)
        return False
    if isinstance(expected, str):
        return isinstance(actual, str) and expected.strip().lower() in actual.strip().lower()
    return actual == expected


def grade_tool_calls(
    tool_calls: Sequence[Dict[str, Any]],
    expected: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate tool-call JSON parseability, function name match, and argument accuracy."""
    parsed_calls: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    json_valid_count = 0

    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            parsed_calls.append(("", None))
            continue
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, dict):
            parsed_calls.append((name, raw_args))
            json_valid_count += 1
        elif isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args) if raw_args.strip() else {}
                if isinstance(loaded, dict):
                    parsed_calls.append((name, loaded))
                    json_valid_count += 1
                else:
                    parsed_calls.append((name, None))
            except json.JSONDecodeError:
                parsed_calls.append((name, None))
        else:
            parsed_calls.append((name, None))

    total_emitted = len(parsed_calls)
    if total_emitted > 0:
        json_valid_rate = json_valid_count / float(total_emitted)
    else:
        json_valid_rate = 1.0 if expected.get("expect_no_tool_call") else 0.0

    # Case 1: Abstention (irrelevance) — model must NOT call any tool.
    if expected.get("expect_no_tool_call"):
        passed = total_emitted == 0
        return {
            "total_emitted_calls": total_emitted,
            "json_valid_calls": json_valid_count,
            "json_parse_valid_rate": json_valid_rate,
            "tool_name_match": passed,
            "tool_arg_match": passed,
            "exact_pass": passed,
        }

    # Case 2: Coding-agent turn spec (allowed_tool_names + required_args + substrings).
    if "allowed_tool_names" in expected:
        allowed = set(expected["allowed_tool_names"])
        req_args = list(expected.get("required_args", []))
        sub_map = dict(expected.get("expected_arg_substrings", {}))
        any_sub = expected.get("required_substring_in_args")

        name_ok = False
        arg_ok = False
        for name, args_dict in parsed_calls:
            if name in allowed:
                name_ok = True
                if args_dict is None:
                    continue
                if all(k in args_dict and args_dict[k] not in (None, "") for k in req_args):
                    sub_ok = True
                    for k, sub in sub_map.items():
                        if sub.lower() not in str(args_dict.get(k, "")).lower():
                            sub_ok = False
                    if any_sub:
                        joined = json.dumps(args_dict, ensure_ascii=False).lower()
                        if str(any_sub).lower() not in joined:
                            sub_ok = False
                    if sub_ok:
                        arg_ok = True
                        break
        return {
            "total_emitted_calls": total_emitted,
            "json_valid_calls": json_valid_count,
            "json_parse_valid_rate": json_valid_rate,
            "tool_name_match": name_ok,
            "tool_arg_match": arg_ok,
            "exact_pass": bool(name_ok and arg_ok and json_valid_rate == 1.0),
        }

    # Case 3: BFCL expected_calls list (single or parallel multi-call, order-insensitive).
    exp_calls = list(expected.get("expected_calls", []))
    used = [False] * len(parsed_calls)
    names_matched = 0
    args_matched = 0

    for exp in exp_calls:
        exp_name = str(exp["name"])
        req_args = list(exp.get("required_args", []))
        arg_vals = dict(exp.get("arg_values", {}))
        nested_vals = dict(exp.get("nested_values", {}))

        # Prefer an unused emitted call matching BOTH name and args; fallback to name-only match.
        best_idx: Optional[int] = None
        best_full = False
        for idx, (act_name, act_args) in enumerate(parsed_calls):
            if used[idx] or act_name != exp_name:
                continue
            full_ok = False
            if act_args is not None:
                req_ok = all(k in act_args for k in req_args)
                val_ok = all(
                    k in act_args and _values_match(act_args[k], v)
                    for k, v in arg_vals.items()
                )
                nest_ok = True
                for dot_k, v in nested_vals.items():
                    found, actual_v = _get_nested(act_args, dot_k)
                    if not found or not _values_match(actual_v, v):
                        nest_ok = False
                        break
                full_ok = req_ok and val_ok and nest_ok
            if full_ok:
                best_idx = idx
                best_full = True
                break
            if best_idx is None:
                best_idx = idx

        if best_idx is not None:
            used[best_idx] = True
            names_matched += 1
            if best_full:
                args_matched += 1

    n_exp = max(1, len(exp_calls))
    all_names = names_matched == len(exp_calls) and total_emitted == len(exp_calls)
    all_args = args_matched == len(exp_calls) and total_emitted == len(exp_calls)
    return {
        "total_emitted_calls": total_emitted,
        "json_valid_calls": json_valid_count,
        "json_parse_valid_rate": json_valid_rate,
        "name_match_ratio": names_matched / float(n_exp),
        "arg_match_ratio": args_matched / float(n_exp),
        "tool_name_match": all_names,
        "tool_arg_match": all_args,
        "exact_pass": bool(all_names and all_args and json_valid_rate == 1.0),
    }


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last ``\\boxed{...}`` supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _normalize_int_answer(raw: str) -> Optional[str]:
    cleaned = raw.replace(",", "").replace("$", "").replace(" ", "").strip()
    m = re.search(r"-?\d+", cleaned)
    if not m:
        return None
    return str(int(m.group(0)))


def _extract_python_code(text: str, function_name: Optional[str] = None) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if function_name:
            fn_pat = re.compile(rf"^\s*def\s+{re.escape(function_name)}\b", flags=re.MULTILINE)
            matching = [b.strip() for b in blocks if fn_pat.search(b)]
            if matching:
                return matching[-1]
            # Fallback: concatenate all fenced blocks in case helper & def were split
            return "\n\n".join(b.strip() for b in blocks)
        return blocks[-1].strip()
    return text.strip()


def _run_python_unit_tests(
    code_str: str,
    function_name: str,
    tests: Sequence[Dict[str, Any]],
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """Execute generated Python code against unit tests in an isolated subprocess."""
    harness = (
        "import json, sys\n"
        f"{code_str}\n\n"
        f"_fn = locals().get({function_name!r})\n"
        "if not callable(_fn):\n"
        "    print(json.dumps({'passed': 0, 'total': 0, 'error': 'function_not_found'}))\n"
        "    sys.exit(0)\n"
        f"_tests = json.loads({json.dumps(list(tests))!r})\n"
        "_passed = 0\n"
        "_err = None\n"
        "for _t in _tests:\n"
        "    try:\n"
        "        _got = _fn(*_t['args'])\n"
        "        if _got == _t['expected']:\n"
        "            _passed += 1\n"
        "    except Exception as _exc:\n"
        "        _err = f'{type(_exc).__name__}: {_exc}'\n"
        "print(json.dumps({'passed': _passed, 'total': len(_tests), 'error': _err}))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(harness)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if lines:
            try:
                res = json.loads(lines[-1])
                passed = int(res.get("passed", 0))
                total = int(res.get("total", len(tests))) or len(tests)
                return {
                    "tests_passed": passed,
                    "tests_total": total,
                    "exact_pass": passed == len(tests),
                    "error": res.get("error"),
                }
            except json.JSONDecodeError:
                pass
        return {
            "tests_passed": 0,
            "tests_total": len(tests),
            "exact_pass": False,
            "error": (proc.stderr or "execution_failed").strip()[:200],
        }
    except subprocess.TimeoutExpired:
        return {
            "tests_passed": 0,
            "tests_total": len(tests),
            "exact_pass": False,
            "error": "timeout",
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def grade_reasoning(
    content_text: str,
    reasoning_text: str,
    expected: Dict[str, Any],
) -> Dict[str, Any]:
    """Grade competition math (``boxed_int``) or algorithmic coding (``python_unit_tests``)."""
    exp_type = expected.get("type")
    combined = f"{reasoning_text}\n{content_text}".strip()
    if exp_type == "boxed_int":
        target = _normalize_int_answer(str(expected["answer"]))
        boxed = _extract_last_boxed(content_text) or _extract_last_boxed(combined)
        extracted = _normalize_int_answer(boxed) if boxed is not None else None
        if extracted is None:
            nums = re.findall(r"-?\d+", content_text or combined)
            extracted = str(int(nums[-1])) if nums else None
        return {
            "expected": target,
            "extracted": extracted,
            "exact_pass": extracted is not None and extracted == target,
        }
    if exp_type == "python_unit_tests":
        fn_name = str(expected["function_name"])
        code = _extract_python_code(
            content_text if content_text.strip() else combined,
            function_name=fn_name,
        )
        return _run_python_unit_tests(
            code,
            function_name=fn_name,
            tests=expected["tests"],
        )
    return {"exact_pass": False, "error": f"unknown_expected_type:{exp_type}"}


def grade_retrieval(
    content_text: str,
    reasoning_text: str,
    expected: Dict[str, Any],
) -> Dict[str, Any]:
    """Grade long-context multi-needle / multi-hop / metric QA retrieval."""
    req_subs = [str(s) for s in expected.get("required_substrings", [])]
    haystack = f"{content_text}\n{reasoning_text}"
    hits = [sub for sub in req_subs if sub in haystack]
    ratio = (len(hits) / float(len(req_subs))) if req_subs else 1.0
    return {
        "hits": len(hits),
        "total": len(req_subs),
        "recall": round(ratio, 4),
        "missing": [s for s in req_subs if s not in hits],
        "exact_pass": len(hits) == len(req_subs),
    }


# =============================================================================
# Adaptive Speculation Telemetry Trace Parser
# =============================================================================


def count_trace_lines(trace_path: Optional[Path]) -> int:
    if trace_path is None or not trace_path.is_file():
        return 0
    try:
        with trace_path.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def parse_adaptive_spec_trace(
    trace_path: Optional[Path],
    *,
    start_line: int = 0,
) -> Optional[Dict[str, Any]]:
    """Summarize ``SGLANG_ADAPTIVE_SPEC_TRACE_PATH`` JSONL records from ``start_line``."""
    if trace_path is None or not trace_path.is_file():
        return None
    rows: List[Dict[str, Any]] = []
    try:
        with trace_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx < start_line or not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return None

    if not rows:
        return {"records": 0, "switches": 0, "steps_seen": [], "step_distribution": {}}

    step_dist: Dict[str, int] = {}
    switches = 0
    hits: List[float] = []
    accepts: List[float] = []
    alphas: List[float] = []
    obs_ms: List[float] = []

    for r in rows:
        cs = str(r.get("current_steps"))
        step_dist[cs] = step_dist.get(cs, 0) + 1
        if r.get("switched"):
            switches += 1
        if r.get("cache_hit_rate") is not None:
            hits.append(float(r["cache_hit_rate"]))
        if r.get("batch_mean_accept") is not None:
            accepts.append(float(r["batch_mean_accept"]))
        if r.get("ema_alpha_geom") is not None:
            alphas.append(float(r["ema_alpha_geom"]))
        if r.get("observed_step_ms") is not None:
            obs_ms.append(float(r["observed_step_ms"]))

    steps_seen = sorted(int(k) for k in step_dist if k.isdigit())
    return {
        "records": len(rows),
        "switches": switches,
        "steps_seen": steps_seen,
        "step_distribution": step_dist,
        "cache_hit_rate_first": round(hits[0], 4) if hits else None,
        "cache_hit_rate_last": round(hits[-1], 4) if hits else None,
        "cache_hit_rate_mean": round(statistics.mean(hits), 4) if hits else None,
        "cache_hit_rate_max": round(max(hits), 4) if hits else None,
        "mean_accept_drafts": round(statistics.mean(accepts), 3) if accepts else None,
        "mean_alpha_geom": round(statistics.mean(alphas), 3) if alphas else None,
        "median_obs_step_ms": round(statistics.median(obs_ms), 2) if obs_ms else None,
    }


# =============================================================================
# Track Evaluation Runners & Incremental Atomic JSON Saver
# =============================================================================


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _mean_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(statistics.mean(clean), 3) if clean else None


def _stratified_take(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Round-robin across context length / category / kind buckets so small limits cover all regimes (e.g., 32K+64K+128K)."""
    if limit <= 0 or limit >= len(rows):
        return rows
    buckets: Dict[Any, List[Dict[str, Any]]] = {}
    order: List[Any] = []
    for r in rows:
        key = (
            r.get("target_context_tokens")
            or r.get("category")
            or r.get("subtype")
            or r.get("task_type")
            or r.get("kind")
            or (r.get("id", "").split("_")[0] if isinstance(r.get("id"), str) else "all")
        )
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(r)
    picked: List[Dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        progressed = False
        for key in order:
            if idx < len(buckets[key]):
                picked.append(buckets[key][idx])
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return picked


def evaluate_tracks_against_url(
    *,
    base_url: str,
    model_name: str,
    tracks: Sequence[str],
    dataset_dir: Path,
    tokenizer: Any = None,
    trace_path: Optional[Path] = None,
    max_samples_per_track: Optional[int] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    on_progress: Optional[Any] = None,
    warmup_prefill_tokens: int = 0,
    longctx_max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Run requested Agent evaluation tracks against a live OpenAI-compatible server."""
    results_by_track: Dict[str, Any] = {}

    if warmup_prefill_tokens > 0 and any(t in ("long_context", "coding_agent") for t in tracks):
        # One-shot untimed prefill warmup to eliminate first-request JIT/allocator/page-table noise.
        flush_server_cache(base_url)
        filler_unit = "Warmup token sequence for streaming prefill kernel compilation and memory pool initialization. "
        approx_reps = max(16, warmup_prefill_tokens // 14)
        warmup_text = filler_unit * approx_reps
        if tokenizer is not None:
            try:
                toks = tokenizer.encode(warmup_text, add_special_tokens=False)
                if len(toks) > warmup_prefill_tokens:
                    warmup_text = tokenizer.decode(toks[:warmup_prefill_tokens], skip_special_tokens=True)
            except Exception:
                pass
        try:
            _ = stream_chat_completion(
                base_url,
                model=model_name,
                messages=[{"role": "user", "content": warmup_text + "\nReply with OK."}],
                max_tokens=16,
                temperature=0.0,
                chat_template_kwargs=chat_template_kwargs,
            )
        except Exception:
            pass
        flush_server_cache(base_url)

    for track in tracks:
        raw_records = load_dataset_track(dataset_dir, TRACK_FILES[track])
        if max_samples_per_track is not None and max_samples_per_track > 0:
            raw_records = _stratified_take(raw_records, max_samples_per_track)

        sample_outputs: List[Dict[str, Any]] = []
        track_trace_start = count_trace_lines(trace_path)

        for rec in raw_records:
            hydrated = hydrate_record_context(rec, tokenizer=tokenizer)
            sample_trace_start = count_trace_lines(trace_path)

            if track == "long_context":
                flushed = flush_server_cache(base_url)
                res = stream_chat_completion(
                    base_url,
                    model=model_name,
                    messages=hydrated["messages"],
                    max_tokens=int(longctx_max_tokens or max(1536, int(hydrated.get("max_tokens", 1536)))),
                    temperature=0.0,
                    chat_template_kwargs=chat_template_kwargs,
                )
                grade = grade_retrieval(res.content, res.reasoning_content, hydrated["expected"])
                sample_entry = {
                    "id": hydrated["id"],
                    "subtype": hydrated.get("subtype"),
                    "target_context_tokens": hydrated.get("target_context_tokens"),
                    "hydrated_context_tokens": hydrated.get("hydrated_context_tokens"),
                    "cache_flushed": flushed,
                    "metrics": res.to_dict(),
                    "grade": grade,
                    "adaptive_trace": parse_adaptive_spec_trace(
                        trace_path, start_line=sample_trace_start
                    ),
                }

            elif track == "coding_agent":
                # Flush BEFORE Turn 1 for clean cold prefill; keep Radix Cache HOT across Turns 2 & 3!
                flushed = flush_server_cache(base_url)
                messages: List[Dict[str, Any]] = [
                    {"role": "system", "content": hydrated["system_prompt"]}
                ]
                tools = hydrated["tools"]
                turn_results: List[Dict[str, Any]] = []
                max_toks = max(1024, int(hydrated.get("max_tokens_per_turn", 1024)))

                for turn in hydrated["turns"]:
                    turn_trace_start = count_trace_lines(trace_path)
                    messages.append({"role": "user", "content": turn["user_content"]})
                    res = stream_chat_completion(
                        base_url,
                        model=model_name,
                        messages=messages,
                        tools=tools,
                        max_tokens=max_toks,
                        temperature=0.0,
                        chat_template_kwargs=chat_template_kwargs,
                    )
                    grade = grade_tool_calls(res.tool_calls, turn["expected"])
                    turn_results.append(
                        {
                            "turn_index": turn["turn_index"],
                            "metrics": res.to_dict(),
                            "grade": grade,
                            "adaptive_trace": parse_adaptive_spec_trace(
                                trace_path, start_line=turn_trace_start
                            ),
                        }
                    )

                    # Append assistant + simulated tool response to preserve exact KV prefix for next turn.
                    if "followup_tool_call" in turn and "followup_tool_response" in turn:
                        if res.tool_calls:
                            used_tc = res.tool_calls[0]
                            tc_id = used_tc.get("id") or turn["followup_tool_call"]["id"]
                            assistant_msg: Dict[str, Any] = {
                                "role": "assistant",
                                "content": res.content or None,
                                "tool_calls": [
                                    {
                                        "id": tc_id,
                                        "type": "function",
                                        "function": used_tc["function"],
                                    }
                                ],
                            }
                        else:
                            tc_id = turn["followup_tool_call"]["id"]
                            assistant_msg = {
                                "role": "assistant",
                                "content": res.content or None,
                                "tool_calls": [turn["followup_tool_call"]],
                            }
                        messages.append(assistant_msg)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": turn["followup_tool_response"],
                            }
                        )

                sample_entry = {
                    "id": hydrated["id"],
                    "subtype": hydrated.get("subtype"),
                    "target_context_tokens": hydrated.get("target_context_tokens"),
                    "hydrated_context_tokens": hydrated.get("hydrated_context_tokens"),
                    "cache_flushed_before_turn1": flushed,
                    "turns": turn_results,
                    "adaptive_trace": parse_adaptive_spec_trace(
                        trace_path, start_line=sample_trace_start
                    ),
                }

            elif track == "tool_call":
                res = stream_chat_completion(
                    base_url,
                    model=model_name,
                    messages=hydrated["messages"],
                    tools=hydrated.get("tools"),
                    max_tokens=int(hydrated.get("max_tokens", 512)),
                    temperature=0.0,
                    chat_template_kwargs=chat_template_kwargs,
                )
                grade = grade_tool_calls(res.tool_calls, hydrated["expected"])
                sample_entry = {
                    "id": hydrated["id"],
                    "subtype": hydrated.get("subtype"),
                    "metrics": res.to_dict(),
                    "grade": grade,
                    "adaptive_trace": parse_adaptive_spec_trace(
                        trace_path, start_line=sample_trace_start
                    ),
                }

            elif track == "reasoning":
                res = stream_chat_completion(
                    base_url,
                    model=model_name,
                    messages=hydrated["messages"],
                    max_tokens=int(hydrated.get("max_tokens", 1536)),
                    temperature=0.0,
                    chat_template_kwargs=chat_template_kwargs,
                )
                grade = grade_reasoning(res.content, res.reasoning_content, hydrated["expected"])
                sample_entry = {
                    "id": hydrated["id"],
                    "subtype": hydrated.get("subtype"),
                    "metrics": res.to_dict(),
                    "grade": grade,
                    "adaptive_trace": parse_adaptive_spec_trace(
                        trace_path, start_line=sample_trace_start
                    ),
                }
            else:
                raise ValueError(f"Unknown track: {track}")

            sample_outputs.append(sample_entry)
            results_by_track[track] = {
                "summary": summarize_track(track, sample_outputs),
                "adaptive_trace": parse_adaptive_spec_trace(
                    trace_path, start_line=track_trace_start
                ),
                "samples": sample_outputs,
            }
            if on_progress is not None:
                on_progress(results_by_track)

    return results_by_track


def _is_buffered_sse_turn(m: Dict[str, Any], g: Optional[Dict[str, Any]] = None) -> bool:
    """Detect single-chunk SSE tool-call parser bursts whose decode_s does not reflect true TPOT."""
    ct = int(m.get("completion_tokens") or 0)
    ds = float(m.get("decode_s") or 0.0)
    rt = int(m.get("reasoning_tokens") or 0)
    sse = int(m.get("sse_events") or 0)
    emitted = int((g or {}).get("total_emitted_calls") or 0)
    return (rt <= 1 and sse <= 6 and emitted > 0) or (ds <= 0.05) or (ct < 8)


def _micro_json_valid_rate(grades: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], int, int]:
    """Compute micro-averaged JSON parse validity strictly across actual emitted tool calls."""
    valid = sum(int(g.get("json_valid_calls") or 0) for g in grades)
    emitted = sum(int(g.get("total_emitted_calls") or 0) for g in grades)
    rate = round(valid / float(emitted), 4) if emitted > 0 else None
    return rate, valid, emitted


def summarize_track(track: str, samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute clean aggregate performance and quality metrics for one track."""
    if not samples:
        return {"num_samples": 0}

    if track == "coding_agent":
        t1_metrics = [s["turns"][0]["metrics"] for s in samples if s.get("turns")]
        inc_metrics = [
            t["metrics"]
            for s in samples
            for t in s.get("turns", [])[1:]
        ]
        all_turns = [t for s in samples for t in s.get("turns", [])]
        all_m = [t["metrics"] for t in all_turns]
        all_g = [t["grade"] for t in all_turns]
        clean_tok = 0
        clean_sec = 0.0
        clean_tps_list: List[float] = []
        buffered_turns = 0
        for t in all_turns:
            m = t["metrics"]
            g = t["grade"]
            if _is_buffered_sse_turn(m, g):
                buffered_turns += 1
            else:
                ct = int(m.get("completion_tokens") or 0)
                ds = float(m.get("decode_s") or 0.0)
                clean_tok += max(1, ct - 1)
                clean_sec += ds
                clean_tps_list.append(float(m["decode_tok_s"]))
        clean_weighted_tps = round(clean_tok / clean_sec, 4) if clean_sec > 0 else None
        json_rate, json_valid_n, emitted_n = _micro_json_valid_rate(all_g)
        return {
            "num_trajectories": len(samples),
            "num_turns": len(all_turns),
            "buffered_tool_turns": buffered_turns,
            "turn1_cold_ttft_s_mean": _mean_or_none([m["ttft_s"] for m in t1_metrics]),
            "turn1_cold_prefill_tok_s_mean": _mean_or_none([m["prefill_tok_s"] for m in t1_metrics]),
            "radix_incremental_ttft_s_mean": _mean_or_none([m["ttft_s"] for m in inc_metrics]),
            "radix_cached_tokens_mean": _mean_or_none([m["cached_tokens"] for m in inc_metrics]),
            "decode_tok_s_mean": _mean_or_none(clean_tps_list) if clean_tps_list else _mean_or_none([m["decode_tok_s"] for m in all_m]),
            "decode_tok_s_mean_raw": _mean_or_none([m["decode_tok_s"] for m in all_m]),
            "decode_tok_s_weighted_clean": clean_weighted_tps,
            "reasoning_tpot_ms_mean": _mean_or_none([m["reasoning_tpot_ms"] for m in all_m]),
            "answer_tpot_ms_mean": _mean_or_none([m["answer_tpot_ms"] for m in all_m]),
            "tool_json_valid_calls": json_valid_n,
            "tool_total_emitted_calls": emitted_n,
            "tool_json_parse_valid_rate": json_rate,
            "tool_name_accuracy": _mean_or_none([1.0 if g["tool_name_match"] else 0.0 for g in all_g]),
            "tool_exact_pass_rate": _mean_or_none([1.0 if g["exact_pass"] else 0.0 for g in all_g]),
        }

    all_m = [s["metrics"] for s in samples]
    all_g = [s["grade"] for s in samples]
    clean_tps_list = []
    clean_tok = 0
    clean_sec = 0.0
    buffered_samples = 0
    for m, g in zip(all_m, all_g):
        if track == "tool_call" and _is_buffered_sse_turn(m, g):
            buffered_samples += 1
        else:
            ct = int(m.get("completion_tokens") or 0)
            ds = float(m.get("decode_s") or 0.0)
            if ct > 1 and ds > 0:
                clean_tok += max(1, ct - 1)
                clean_sec += ds
            clean_tps_list.append(float(m["decode_tok_s"]))

    base: Dict[str, Any] = {
        "num_samples": len(samples),
        "ttft_s_mean": _mean_or_none([m["ttft_s"] for m in all_m]),
        "prefill_tok_s_mean": _mean_or_none([m["prefill_tok_s"] for m in all_m]),
        "decode_tok_s_mean": _mean_or_none(clean_tps_list) if clean_tps_list else _mean_or_none([m["decode_tok_s"] for m in all_m]),
        "decode_tok_s_weighted_clean": round(clean_tok / clean_sec, 4) if clean_sec > 0 else None,
        "reasoning_tpot_ms_mean": _mean_or_none([m["reasoning_tpot_ms"] for m in all_m]),
        "reasoning_tok_s_mean": _mean_or_none([m["reasoning_tok_s"] for m in all_m]),
        "answer_tpot_ms_mean": _mean_or_none([m["answer_tpot_ms"] for m in all_m]),
        "answer_tok_s_mean": _mean_or_none([m["answer_tok_s"] for m in all_m]),
        "exact_pass_count": sum(1 for g in all_g if g.get("exact_pass")),
        "exact_pass_rate": _mean_or_none([1.0 if g.get("exact_pass") else 0.0 for g in all_g]),
    }

    if track == "tool_call":
        json_rate, json_valid_n, emitted_n = _micro_json_valid_rate(all_g)
        base["buffered_tool_samples"] = buffered_samples
        base["decode_tok_s_mean_raw"] = _mean_or_none([m["decode_tok_s"] for m in all_m])
        base["tool_json_valid_calls"] = json_valid_n
        base["tool_total_emitted_calls"] = emitted_n
        base["tool_json_parse_valid_rate"] = json_rate
        base["tool_name_accuracy"] = _mean_or_none(
            [1.0 if g["tool_name_match"] else 0.0 for g in all_g]
        )
        base["tool_arg_accuracy"] = _mean_or_none(
            [1.0 if g["tool_arg_match"] else 0.0 for g in all_g]
        )
    elif track == "long_context":
        by_len: Dict[str, Dict[str, Any]] = {}
        for length in sorted({int(s["target_context_tokens"]) for s in samples if s.get("target_context_tokens")}):
            sub = [s for s in samples if int(s.get("target_context_tokens", 0)) == length]
            by_len[str(length)] = {
                "n": len(sub),
                "ttft_s_mean": _mean_or_none([s["metrics"]["ttft_s"] for s in sub]),
                "prefill_tok_s_mean": _mean_or_none([s["metrics"]["prefill_tok_s"] for s in sub]),
                "decode_tok_s_mean": _mean_or_none([s["metrics"]["decode_tok_s"] for s in sub]),
                "retrieval_recall": _mean_or_none([s["grade"]["recall"] for s in sub]),
                "exact_pass_rate": _mean_or_none(
                    [1.0 if s["grade"]["exact_pass"] else 0.0 for s in sub]
                ),
            }
        base["by_context_length"] = by_len
    return base


# =============================================================================
# Managed Server Lifecycle (Only Invoked When --url Is Not Supplied)
# =============================================================================


def _wait_server_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 900.0) -> float:
    t0 = time.monotonic()
    health_url = base_url.rstrip("/") + "/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                if getattr(resp, "status", 200) == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server did not become healthy within {timeout_s:.0f}s")


def _terminate_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def run_managed_case(
    *,
    case: Dict[str, Any],
    suite_spec: ModelSuiteSpec,
    device: str,
    port: int,
    tracks: Sequence[str],
    dataset_dir: Path,
    log_dir: Path,
    tokenizer: Any,
    max_samples_per_track: Optional[int],
    chat_template_kwargs: Optional[Dict[str, Any]],
    on_case_update: Any,
    warmup_prefill_tokens: int = 0,
    longctx_max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{case['name']}.server.log"
    trace_path = log_dir / f"{case['name']}.spec_trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["SGLANG_ADAPTIVE_SPEC_TRACE_PATH"] = str(trace_path)
    env.update(case.get("env", {}))

    cmd = [
        sys.executable,
        "-m",
        case["module"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *case["args"],
    ]
    base_url = f"http://127.0.0.1:{port}"

    case_record: Dict[str, Any] = {
        "name": case["name"],
        "suite": suite_spec.suite_id,
        "model": suite_spec.model_path,
        "device": str(device),
        "cmd": cmd,
        "server_log": str(log_path),
        "trace_path": str(trace_path),
        "status": "starting",
    }
    on_case_update(case_record)

    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
        )
        try:
            ready_s = _wait_server_ready(base_url, proc)
            case_record["ready_s"] = round(ready_s, 2)
            case_record["status"] = "running"
            model_id = detect_server_model(base_url)

            def _progress(partial_tracks: Dict[str, Any]) -> None:
                case_record["tracks"] = partial_tracks
                on_case_update(case_record)

            tracks_res = evaluate_tracks_against_url(
                base_url=base_url,
                model_name=model_id,
                tracks=tracks,
                dataset_dir=dataset_dir,
                tokenizer=tokenizer,
                trace_path=trace_path,
                max_samples_per_track=max_samples_per_track,
                chat_template_kwargs=chat_template_kwargs,
                on_progress=_progress,
                warmup_prefill_tokens=warmup_prefill_tokens,
                longctx_max_tokens=longctx_max_tokens,
            )
            case_record["tracks"] = tracks_res
            case_record["adaptive_trace_overall"] = parse_adaptive_spec_trace(trace_path)
            case_record["status"] = "completed"
            on_case_update(case_record)
            return case_record
        finally:
            _terminate_process_group(proc)


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=sorted(MODEL_SUITES.keys()),
        default="qwen38_next",
        help="Target thesis model suite (sets parser contracts & server presets).",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=list(ALL_TRACKS),
        choices=list(ALL_TRACKS),
        help="Subset of Agent evaluation tracks to run.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Standalone client mode: connect to an already-running server URL.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional model name override for /v1/chat/completions (auto-detected if omitted).",
    )
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=None,
        help="Optional SGLANG_ADAPTIVE_SPEC_TRACE_PATH JSONL file in --url mode.",
    )
    parser.add_argument(
        "--only-case",
        type=str,
        default=None,
        help="Managed server mode: run only the named preset case.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Explicit ASCEND_RT_VISIBLE_DEVICES card ID for managed server mode.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=31100,
        help="Local TCP port for managed server mode.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing datasets/agent_eval/*.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON results path (atomically updated after every sample).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/update cases inside an existing --output JSON file.",
    )
    parser.add_argument(
        "--max-samples-per-track",
        type=int,
        default=None,
        help="Optional cap on samples per track for smoke runs.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HF tokenizer path for exact context hydration (defaults to suite model if local).",
    )
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Skip loading HF AutoTokenizer and use fast approximate hydration (useful for lightweight tests).",
    )
    parser.add_argument(
        "--chat-template-kwargs",
        type=str,
        default=None,
        help="Optional JSON dict passed as chat_template_kwargs to /v1/chat/completions.",
    )
    parser.add_argument(
        "--warmup-prefill-tokens",
        type=int,
        default=None,
        help="Untimed prefill warmup prompt length (defaults to 32768 in managed mode, 0 in --url mode).",
    )
    parser.add_argument(
        "--longctx-max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens override for long_context track (e.g. 1024 to avoid <think> truncation).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    suite_spec = MODEL_SUITES[args.suite]
    ct_kwargs = (
        json.loads(args.chat_template_kwargs)
        if args.chat_template_kwargs
        else (dict(suite_spec.default_chat_template_kwargs) if suite_spec.default_chat_template_kwargs else None)
    )
    warmup_prefill_tokens = (
        int(args.warmup_prefill_tokens)
        if args.warmup_prefill_tokens is not None
        else (0 if args.url else 32768)
    )

    # Best-effort load real HF tokenizer for exact 32K/64K/128K hydration.
    tokenizer = None
    if not args.no_tokenizer:
        tok_path = args.tokenizer or suite_spec.model_path
        if tok_path and Path(tok_path).is_dir():
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
            except Exception:
                tokenizer = None

    all_results: List[Dict[str, Any]] = []
    if args.append and args.output.is_file():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        if isinstance(existing, list):
            all_results = existing

    def _upsert_case(rec: Dict[str, Any]) -> None:
        for i, prev in enumerate(all_results):
            if prev.get("name") == rec.get("name"):
                all_results[i] = rec
                break
        else:
            all_results.append(rec)
        atomic_write_json(args.output, all_results)

    if args.url:
        model_id = args.model_name or detect_server_model(args.url)
        case_name = args.only_case or f"{args.suite}_standalone"
        rec: Dict[str, Any] = {
            "name": case_name,
            "suite": args.suite,
            "url": args.url,
            "model": model_id,
            "status": "running",
        }
        _upsert_case(rec)

        def _prog(partial: Dict[str, Any]) -> None:
            rec["tracks"] = partial
            _upsert_case(rec)

        tracks_res = evaluate_tracks_against_url(
            base_url=args.url,
            model_name=model_id,
            tracks=args.tracks,
            dataset_dir=args.dataset_dir,
            tokenizer=tokenizer,
            trace_path=args.trace_path,
            max_samples_per_track=args.max_samples_per_track,
            chat_template_kwargs=ct_kwargs,
            on_progress=_prog,
            warmup_prefill_tokens=warmup_prefill_tokens,
            longctx_max_tokens=args.longctx_max_tokens,
        )
        rec["tracks"] = tracks_res
        rec["adaptive_trace_overall"] = parse_adaptive_spec_trace(args.trace_path)
        rec["status"] = "completed"
        _upsert_case(rec)
        return 0

    cases = build_suite_cases(args.suite)
    if args.only_case:
        cases = [c for c in cases if c["name"] == args.only_case]
        if not cases:
            available = [c["name"] for c in build_suite_cases(args.suite)]
            raise SystemExit(f"Unknown --only-case {args.only_case!r}. Available: {available}")

    log_dir = args.output.parent / f"{args.output.stem}_logs"
    for case in cases:
        run_managed_case(
            case=case,
            suite_spec=suite_spec,
            device=args.device,
            port=args.port,
            tracks=args.tracks,
            dataset_dir=args.dataset_dir,
            log_dir=log_dir,
            tokenizer=tokenizer,
            max_samples_per_track=args.max_samples_per_track,
            chat_template_kwargs=ct_kwargs,
            on_case_update=_upsert_case,
            warmup_prefill_tokens=warmup_prefill_tokens,
            longctx_max_tokens=args.longctx_max_tokens,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
