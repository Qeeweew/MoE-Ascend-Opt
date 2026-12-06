"""Prepare the unified modern Agent evaluation dataset suite.

Generates compact, reproducible JSONL datasets + manifest under
``datasets/agent_eval/`` covering all four tracks in AGENTS.md Section 6:
  1. ``coding_agent_multiturn.jsonl`` — SWE-bench-style 3-turn Coding Agent
     trajectories (32K / 64K / 128K repo contexts, OpenAI tools, Radix KV reuse).
  2. ``bfcl_tool_calling.jsonl`` — 30 multi-tool Function Calling samples
     (simple typed, multi-tool selection, parallel calls, nested schemas, abstention).
  3. ``reasoning_math_code.jsonl`` — 20 verifiable competition math (AIME-style)
     and algorithmic coding problems for BF16 vs W4A8 accuracy evaluation.
  4. ``long_context_retrieval.jsonl`` — 9 LongBench v2 / RULER-style exact
     32K / 64K / 128K multi-needle, multi-hop, and technical-QA retrieval tasks.

Large 32K-128K contexts are stored compactly as deterministic ``context_recipe``
specs referencing real repository source files and hydrated on demand via
``hydrate_record_context()`` (with real model tokenizers when available) so the
git repository stays lightweight while producing exact-length, high-entropy
technical/code prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "agent_eval_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "agent_eval"
DEFAULT_SGLANG_ROOT = Path("/root/workspace/dsv4.1-npu-opt/sglang")

# Curated real source files (relative to MoE-Ascend-Opt or SGLang) used to build
# high-entropy, realistic 32K / 64K / 128K technical & code contexts.
CORPUS_SOURCE_FILES: List[Tuple[str, str]] = [
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/offload/expert_cache.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/offload/hybrid_executor.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/offload/quarot_prefill.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/offload/prefill.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/offload/bridge.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/integrations/qwen4.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/integrations/sglang.py"),
    ("moe", "moe_ascend_npu/src/moe_ascend_npu/integrations/routed.py"),
    ("moe", "cpu_moe/src/core/quarot_g32.cpp"),
    ("moe", "cpu_moe/src/core/quarot_moe.cpp"),
    ("moe", "cpu_moe/src/core/quarot_export.cpp"),
    ("moe", "cpu_moe/src/core/numa_threadpool.h"),
    ("moe", "cpu_moe/src/core/packed_storage.h"),
    ("moe", "cpu_moe/src/core/swiglu_neon.h"),
    ("moe", "scripts/benchmarks/benchmark_dsv41_decode.py"),
    ("moe", "scripts/benchmarks/benchmark_cache_policies.py"),
    ("sglang", "python/sglang/srt/speculative/hetero_adaptive_policy.py"),
    ("sglang", "python/sglang/srt/speculative/hetero_moe_telemetry.py"),
    ("sglang", "python/sglang/srt/speculative/dspark_components/dspark_planner.py"),
    ("sglang", "python/sglang/srt/speculative/adaptive_runtime_state.py"),
]

# Built-in fallback corpus blocks if running outside the full workspace.
_FALLBACK_TECHNICAL_BLOCKS: List[str] = [
    (
        "### Subsystem Note: Unified QuaRot H32 + INT4 G32 Quantization\n"
        "The quarot_h32_int4_g32_v1 weight layout applies block-diagonal 32x32 Walsh-Hadamard "
        "rotation across every 32-element group, packing two signed 4-bit codes per byte with "
        "a 4-bit integer multiplier t in [1, 16] and per-row FP32 unit scale (4.125 bits/weight). "
        "Both Kunpeng 920 ARM NEON SDOT kernels and Ascend 910B3 1C2V AIC/AIV kernels consume "
        "bit-exact packed expert payloads exported by copy_expert_packed_npu.\n"
    ),
    (
        "### Subsystem Note: Unified Cross-Layer Expert Cache Pool\n"
        "UnifiedG32ExpertPool allocates a fixed-address HBM buffer during model loading and "
        "exposes a global slot_table supporting up to 65,536 active slots across layers. "
        "CostAwareEMALFUController schedules asynchronous CPU-to-HBM replacements into spare "
        "slots and publishes atomically on stream order so NPU Graph capture stays 100% static "
        "with zero recapture.\n"
    ),
    (
        "### Subsystem Note: Chunked Streaming Prefill & Warmstart\n"
        "Long-context prefills (32K-256K+) execute in 32,768-token chunks to amortize PCIe "
        "transfers. Cache-resident experts run a single batched int4_g32_grouped GEMM directly "
        "in HBM, while streamed miss experts double-buffer through super-slots and perform "
        "zero-PCIe HBM-to-HBM warmstart promotion for immediate decode acceleration.\n"
    ),
    (
        "### Subsystem Note: Heterogeneous Adaptive Speculative Decoding\n"
        "Under CPU-offloaded MoE decoding, verifying M = B * (s + 1) tokens increases unique "
        "active experts per layer according to E_act(M) = E * (1 - (1 - k/E)**(1 + (M-1)*gamma)). "
        "HeteroMoEAdaptivePolicy combines right-censored acceptance estimation with an online "
        "outlier-filtered step-latency model to preserve zero exploration tax at high acceptance "
        "while rapidly downshifting during low-acceptance reasoning spans.\n"
    ),
]


def probe_hf_connectivity(timeout_s: float = 5.0) -> Optional[str]:
    """Quick bounded probe to see if HuggingFace or hf-mirror is reachable."""
    candidates: List[str] = []
    env_ep = os.environ.get("HF_ENDPOINT", "").strip()
    if env_ep:
        candidates.append(env_ep.rstrip("/"))
    candidates.extend(["https://hf-mirror.com", "https://huggingface.co"])
    seen = set()
    for base in candidates:
        if base in seen:
            continue
        seen.add(base)
        url = f"{base}/api/datasets?limit=1"
        req = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= getattr(resp, "status", 200) < 400:
                    return base
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return None


def _estimate_tokens_approx(text: str) -> int:
    """Fast deterministic token estimator (~3.7 chars/tok for code+English)."""
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.7)))


def _make_token_counter(tokenizer: Any = None) -> Tuple[Callable[[str], int], Callable[[str, int], str]]:
    """Return ``(count_tokens, truncate_to_tokens)`` backed by HF tokenizer or fallback."""
    if tokenizer is not None:
        def _count(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        def _trunc(text: str, max_toks: int) -> str:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) <= max_toks:
                return text
            return tokenizer.decode(ids[:max_toks], skip_special_tokens=True)

        return _count, _trunc

    def _count_approx(text: str) -> int:
        return _estimate_tokens_approx(text)

    def _trunc_approx(text: str, max_toks: int) -> str:
        max_chars = max(1, int(max_toks * 3.7))
        if len(text) <= max_chars:
            return text
        return text[:max_chars]

    return _count_approx, _trunc_approx


def _load_corpus_chunks(
    source_specs: Sequence[Tuple[str, str]],
    *,
    moe_root: Path = REPO_ROOT,
    sglang_root: Path = DEFAULT_SGLANG_ROOT,
) -> List[Tuple[str, str]]:
    """Read real repo files into ``(display_path, content)`` pairs with fallback."""
    roots = {"moe": moe_root, "sglang": sglang_root}
    chunks: List[Tuple[str, str]] = []
    for repo_key, rel_path in source_specs:
        base = roots.get(repo_key)
        if base is None:
            continue
        p = base / rel_path
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if text.strip():
                chunks.append((rel_path, text))
    if not chunks:
        for i, blk in enumerate(_FALLBACK_TECHNICAL_BLOCKS):
            chunks.append((f"docs/architecture_note_{i:02d}.md", blk))
    return chunks


def build_exact_length_document(
    *,
    target_tokens: int,
    source_specs: Sequence[Tuple[str, str]],
    injections: Sequence[Tuple[float, str]],
    header: str = "",
    footer: str = "",
    seed: int = 0,
    tokenizer: Any = None,
    moe_root: Path = REPO_ROOT,
    sglang_root: Path = DEFAULT_SGLANG_ROOT,
) -> Tuple[str, int]:
    """Assemble a high-entropy real-code/doc context of exact ``target_tokens`` length.

    Places each ``(depth_fraction, text)`` injection at the requested relative
    position in ``[0.0, 1.0]`` without truncating any injection or header/footer.
    """
    count_toks, trunc_toks = _make_token_counter(tokenizer)
    raw_files = _load_corpus_chunks(source_specs, moe_root=moe_root, sglang_root=sglang_root)
    # Deterministic rotation per case so different samples see distinct file orders.
    offset = seed % len(raw_files)
    ordered_files = raw_files[offset:] + raw_files[:offset]

    sorted_inj = sorted(injections, key=lambda x: x[0])
    fixed_budget = (
        count_toks(header)
        + count_toks(footer)
        + sum(count_toks(f"\n{txt}\n") for _, txt in sorted_inj)
        + 64
    )
    body_budget = max(512, int(target_tokens) - fixed_budget)

    # Build a rich, non-identical body stream by cycling through real source files
    # with distinct section/revision headers so Radix blocks don't artificially collapse.
    segments: List[str] = []
    cur_toks = 0
    cycle = 0
    while cur_toks < body_budget + 512:
        for rel_path, content in ordered_files:
            tag = f"\n# === FILE: {rel_path} [snapshot_rev={seed + 1}.{cycle}] ===\n"
            piece = tag + content + "\n"
            segments.append(piece)
            cur_toks += count_toks(piece)
            if cur_toks >= body_budget + 512:
                break
        cycle += 1

    full_body = "".join(segments)
    body_exact = trunc_toks(full_body, body_budget)

    # Split body_exact at injection depth fractions (in character space, proportional to tokens).
    out_parts: List[str] = []
    if header:
        out_parts.append(header.rstrip() + "\n")
    prev_pos = 0
    n_chars = len(body_exact)
    for frac, inj_text in sorted_inj:
        clamped = max(0.02, min(0.98, float(frac)))
        pos = int(n_chars * clamped)
        # Snap to nearest newline for clean formatting.
        nl = body_exact.find("\n", pos)
        if nl != -1 and nl - pos < 400:
            pos = nl + 1
        pos = max(prev_pos, min(n_chars, pos))
        out_parts.append(body_exact[prev_pos:pos])
        out_parts.append(f"\n{inj_text.strip()}\n")
        prev_pos = pos
    out_parts.append(body_exact[prev_pos:])
    if footer:
        out_parts.append("\n" + footer.lstrip())

    assembled = "".join(out_parts)
    actual_tokens = count_toks(assembled)
    return assembled, actual_tokens


def hydrate_record_context(
    record: Dict[str, Any],
    *,
    tokenizer: Any = None,
    moe_root: Path = REPO_ROOT,
    sglang_root: Path = DEFAULT_SGLANG_ROOT,
) -> Dict[str, Any]:
    """Hydrate a compact dataset record into full exact-length messages.

    Returns a deep-copied dict with ``{{HYDRATED_CONTEXT}}`` replaced in-place
    and ``hydrated_context_tokens`` recorded. Records without ``context_recipe``
    are returned unchanged.
    """
    out = json.loads(json.dumps(record))
    recipe = out.get("context_recipe")
    if not recipe:
        return out

    sources = [tuple(x) for x in recipe.get("source_files", CORPUS_SOURCE_FILES)]
    injections = [(float(d), str(t)) for d, t in recipe.get("injections", [])]
    doc, actual_toks = build_exact_length_document(
        target_tokens=int(recipe["target_tokens"]),
        source_specs=sources,
        injections=injections,
        header=str(recipe.get("header", "")),
        footer=str(recipe.get("footer", "")),
        seed=int(recipe.get("seed", 0)),
        tokenizer=tokenizer,
        moe_root=moe_root,
        sglang_root=sglang_root,
    )
    out["hydrated_context_tokens"] = actual_toks

    def _replace_in_messages(msgs: List[Dict[str, Any]]) -> None:
        for m in msgs:
            if isinstance(m.get("content"), str) and "{{HYDRATED_CONTEXT}}" in m["content"]:
                m["content"] = m["content"].replace("{{HYDRATED_CONTEXT}}", doc)

    if "messages" in out:
        _replace_in_messages(out["messages"])
    if "turns" in out:
        for turn in out["turns"]:
            if isinstance(turn.get("user_content"), str):
                turn["user_content"] = turn["user_content"].replace(
                    "{{HYDRATED_CONTEXT}}", doc
                )
    return out


# =============================================================================
# Track 1: SWE-bench Style Multi-Turn Coding Agent Trajectories (32K/64K/128K)
# =============================================================================

CODING_AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex or literal symbol across repository files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern or symbol name."},
                    "path": {"type": "string", "description": "Directory or file path to search."},
                    "file_glob": {"type": "string", "description": "Optional glob filter such as '*.py' or '*.cpp'."},
                },
                "required": ["pattern", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific line range of a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative file path."},
                    "start_line": {"type": "integer", "description": "1-based inclusive start line."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line."},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted string replacement patch to a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative file path."},
                    "old_str": {"type": "string", "description": "Exact existing snippet to replace."},
                    "new_str": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on a targeted unit test file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_path": {"type": "string", "description": "Path to the pytest test file."},
                    "pytest_args": {"type": "string", "description": "Optional extra flags, e.g. '-k outlier -q'."},
                },
                "required": ["test_path"],
            },
        },
    },
]


def build_coding_agent_multiturn() -> List[Dict[str, Any]]:
    """Build 6 SWE-bench-style 3-turn Coding Agent trajectories (32K, 64K, 128K)."""
    specs = [
        {
            "id": "coding_agent_32k_outlier_filter",
            "target_tokens": 32768,
            "seed": 101,
            "issue_title": "Adaptive Spec Policy: 64K prefill TTFT spike and 10ms host-drain glitches corrupt step latency EMA",
            "target_file": "python/sglang/srt/speculative/hetero_adaptive_policy.py",
            "symbol": "observe_step_latency",
            "test_file": "test/ascend/speculative/test_hetero_adaptive_policy.py",
            "bug_snippet": (
                "    def observe_step_latency(self, batch_size, steps, step_ms, snap):\n"
                "        ms = float(step_ms)\n"
                "        if not math.isfinite(ms) or ms <= 0.0:\n"
                "            return\n"
                "        prior_ms = max(0.1, self.predict_prior_ms(bs, s, snap))\n"
                "        expected_ms = max(0.1, prior_ms * self._global_scale)\n"
                "        if self._global_obs_count >= 3 and ms > 250.0 and ms > 5.0 * expected_ms:\n"
                "            return\n"
            ),
            "fix_hint": "reject cold-start spikes > max(1500.0, 10*prior_ms) and async low drain glitches < 0.35*expected_ms",
            "expected_turn2_old": "if self._global_obs_count >= 3 and ms > 250.0 and ms > 5.0 * expected_ms:",
            "expected_turn2_new": "if not self.is_valid_step_latency(bs, s, ms, snap):",
        },
        {
            "id": "coding_agent_32k_cache_slot_table",
            "target_tokens": 32768,
            "seed": 102,
            "issue_title": "UnifiedG32ExpertPool: int16 overflow when global active cache slots exceed 32767",
            "target_file": "moe_ascend_npu/src/moe_ascend_npu/offload/expert_cache.py",
            "symbol": "UnifiedG32ExpertPool",
            "test_file": "moe_ascend_npu/tests/test_expert_cache.py",
            "bug_snippet": (
                "    def allocate_slot_table(self, num_layers: int, num_experts: int):\n"
                "        # BUG: int16 overflows above 32767 slots on 48L x 512E models\n"
                "        self.slot_table = torch.full((num_layers, num_experts), -1, dtype=torch.int16, device=self.device)\n"
            ),
            "fix_hint": "change slot_table dtype from torch.int16 to torch.int32 to support up to 65536 slots",
            "expected_turn2_old": "dtype=torch.int16",
            "expected_turn2_new": "dtype=torch.int32",
        },
        {
            "id": "coding_agent_64k_dspark_double_observe",
            "target_tokens": 65536,
            "seed": 201,
            "issue_title": "HeteroMoEDSparkCostModel.observe_step double-updates shared latency_model and lacks outlier guard on _token_buckets",
            "target_file": "python/sglang/srt/speculative/dspark_components/dspark_planner.py",
            "symbol": "observe_step",
            "test_file": "test/ascend/speculative/test_hetero_adaptive_policy.py",
            "bug_snippet": (
                "        if step_ms is not None and math.isfinite(step_ms) and step_ms > 0.0:\n"
                "            self.latency_model.observe_step_latency(bs, exec_steps, step_ms, snap)\n"
                "            offload_ms = self.latency_model.predict_offload_ms_for_tokens(m, snap)\n"
                "            self._token_buckets[(bs, m)] = (float(step_ms), offload_ms, 1)\n"
                "            self.policy.observe_step_latency(bs, exec_steps, float(step_ms))\n"
            ),
            "fix_hint": "call self.policy.observe_step_latency once and only update _token_buckets when accepted is True",
            "expected_turn2_old": "self.latency_model.observe_step_latency(bs, exec_steps, step_ms, snap)",
            "expected_turn2_new": "accepted = self.policy.observe_step_latency(bs, exec_steps, float(step_ms))",
        },
        {
            "id": "coding_agent_64k_quarot_non256_align",
            "target_tokens": 65536,
            "seed": 202,
            "issue_title": "QuaRot G32 CPU export rejects I=640 (Qwen3.8-Flash-Next) due to overly strict 256-alignment check",
            "target_file": "cpu_moe/src/core/quarot_export.cpp",
            "symbol": "copy_expert_packed_npu",
            "test_file": "cpu_moe/tests/test_quarot_g32.py",
            "bug_snippet": (
                "void copy_expert_packed_npu(const QuarotExpert& exp, uint8_t* dst, int width) {\n"
                "    // BUG: rejects Qwen3.8 intermediate size I=640 (divisible by 64, not 256)\n"
                "    TORCH_CHECK(width % 256 == 0, \"width must be multiple of 256\");\n"
                "    pack_blocks_h32(exp, dst, width);\n"
                "}\n"
            ),
            "fix_hint": "relax alignment check from width % 256 == 0 to width % 64 == 0 to match the QuaRot H32 contract",
            "expected_turn2_old": "TORCH_CHECK(width % 256 == 0, \"width must be multiple of 256\");",
            "expected_turn2_new": "TORCH_CHECK(width % 64 == 0, \"width must be multiple of 64\");",
        },
        {
            "id": "coding_agent_128k_prefill_superslot",
            "target_tokens": 131072,
            "seed": 301,
            "issue_title": "Streaming Prefill: per-expert single-launch dispatch stalls 512-expert Qwen3.8 at 32K chunks",
            "target_file": "moe_ascend_npu/src/moe_ascend_npu/offload/quarot_prefill.py",
            "symbol": "forward_streamed_prefill",
            "test_file": "moe_ascend_npu/tests/test_quarot_prefill.py",
            "bug_snippet": (
                "    def forward_streamed_prefill(self, hidden, topk_ids, topk_weights):\n"
                "        # BUG: launches 1 H2D + 1 GEMM per miss expert instead of grouped super-slots\n"
                "        for expert_id in miss_experts:\n"
                "            self._copy_single_expert_h2d(expert_id)\n"
                "            self._launch_single_expert_gemm(expert_id, hidden)\n"
            ),
            "fix_hint": "batch miss_experts into super_slot_size groups and call _copy_grouped_h2d + _launch_grouped_gemm",
            "expected_turn2_old": "for expert_id in miss_experts:",
            "expected_turn2_new": "for group in self._chunk_super_slots(miss_experts):",
        },
        {
            "id": "coding_agent_128k_overlap_epoch_timing",
            "target_tokens": 131072,
            "seed": 302,
            "issue_title": "EagleWorkerV2: overlap scheduler overwrites _last_decode_complete_ts after prefill, leaking 3.8s TTFT into step_ms",
            "target_file": "python/sglang/srt/speculative/eagle_worker_v2.py",
            "symbol": "on_verify_complete",
            "test_file": "test/ascend/speculative/test_hetero_adaptive_policy.py",
            "bug_snippet": (
                "        now = time.perf_counter()\n"
                "        if self._last_decode_complete_ts is not None and not captured_this_step:\n"
                "            step_ms = (now - self._last_decode_complete_ts) * 1000.0\n"
                "            if 0.05 <= step_ms <= 5000.0 and eff_bs > 0:\n"
                "                self.adaptive_controller.observe_step_latency(eff_bs, exec_steps, step_ms)\n"
                "        self._last_decode_complete_ts = now\n"
            ),
            "fix_hint": "gate latency observation on step_epoch == self._last_decode_complete_epoch and exec_steps == self._last_decode_complete_steps",
            "expected_turn2_old": "if self._last_decode_complete_ts is not None and not captured_this_step:",
            "expected_turn2_new": (
                "if (self._last_decode_complete_ts is not None and not captured_this_step "
                "and step_epoch == self._last_decode_complete_epoch and exec_steps == self._last_decode_complete_steps):"
            ),
        },
    ]

    records: List[Dict[str, Any]] = []
    for sp in specs:
        issue_inj = (
            f"### ISSUE TICKET [{sp['id']}]\n"
            f"Title: {sp['issue_title']}\n"
            f"Implicated file: `{sp['target_file']}` (symbol `{sp['symbol']}`)\n"
            f"Regression test: `{sp['test_file']}`\n"
            f"Observed snippet:\n```\n{sp['bug_snippet']}```\n"
        )
        records.append(
            {
                "id": sp["id"],
                "track": "coding_agent",
                "subtype": f"multiturn_{sp['target_tokens'] // 1024}k",
                "target_context_tokens": sp["target_tokens"],
                "radix_prefix_reuse": True,
                "max_tokens_per_turn": 768,
                "system_prompt": (
                    "You are an expert systems engineer debugging a heterogeneous Ascend 910B3 + "
                    "Kunpeng 920 MoE inference engine. Think carefully, inspect files with tools "
                    "before editing, and emit exact, valid tool calls."
                ),
                "tools": CODING_AGENT_TOOLS,
                "context_recipe": {
                    "target_tokens": sp["target_tokens"],
                    "seed": sp["seed"],
                    "source_files": CORPUS_SOURCE_FILES,
                    "header": (
                        f"# Repository Snapshot for Issue: {sp['issue_title']}\n"
                        "Below is the current workspace source snapshot relevant to this task.\n"
                    ),
                    "injections": [(0.72, issue_inj)],
                    "footer": (
                        f"\n## Task Instruction (Turn 1)\n"
                        f"Investigate issue `{sp['id']}` ({sp['issue_title']}). "
                        f"First, call `grep_search` or `read_file` to inspect `{sp['symbol']}` "
                        f"in `{sp['target_file']}` before making any edit."
                    ),
                },
                "turns": [
                    {
                        "turn_index": 1,
                        "role": "user",
                        "user_content": "{{HYDRATED_CONTEXT}}",
                        "expected": {
                            "allowed_tool_names": ["grep_search", "read_file"],
                            "required_substring_in_args": sp["target_file"].split("/")[-1],
                        },
                        "followup_tool_call": {
                            "id": f"call_{sp['id']}_t1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps(
                                    {"path": sp["target_file"], "start_line": 1, "end_line": 120}
                                ),
                            },
                        },
                        "followup_tool_response": (
                            f"File `{sp['target_file']}` around `{sp['symbol']}`:\n"
                            f"{sp['bug_snippet']}\n"
                            f"Engineering note: {sp['fix_hint']}."
                        ),
                    },
                    {
                        "turn_index": 2,
                        "role": "user",
                        "user_content": (
                            f"You now have the exact implementation of `{sp['symbol']}` from "
                            f"`{sp['target_file']}`. Diagnose the root cause and call `edit_file` "
                            f"to apply the targeted fix."
                        ),
                        "expected": {
                            "allowed_tool_names": ["edit_file"],
                            "required_args": ["path", "old_str", "new_str"],
                            "expected_arg_substrings": {"path": sp["target_file"].split("/")[-1]},
                        },
                        "followup_tool_call": {
                            "id": f"call_{sp['id']}_t2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": sp["target_file"],
                                        "old_str": sp["expected_turn2_old"],
                                        "new_str": sp["expected_turn2_new"],
                                    }
                                ),
                            },
                        },
                        "followup_tool_response": (
                            f"Successfully patched `{sp['target_file']}` (+1/-1 lines)."
                        ),
                    },
                    {
                        "turn_index": 3,
                        "role": "user",
                        "user_content": (
                            f"The patch to `{sp['target_file']}` succeeded. Now call `run_tests` "
                            f"on `{sp['test_file']}` to verify the fix."
                        ),
                        "expected": {
                            "allowed_tool_names": ["run_tests"],
                            "required_args": ["test_path"],
                            "expected_arg_substrings": {"test_path": sp["test_file"].split("/")[-1]},
                        },
                    },
                ],
            }
        )
    return records


# =============================================================================
# Track 2: BFCL-Style Multi-Tool Function Calling (30 samples)
# =============================================================================


def _fn(name: str, desc: str, props: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        },
    }


def build_bfcl_tool_calling() -> List[Dict[str, Any]]:
    """Build 30 deterministic multi-tool OpenAI Function Calling test cases."""
    t_weather = _fn(
        "get_weather",
        "Get current weather and forecast for a city.",
        {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "days": {"type": "integer"},
        },
        ["city", "unit"],
    )
    t_stock = _fn(
        "get_stock_price",
        "Fetch latest stock price and volume for a ticker symbol.",
        {
            "ticker": {"type": "string"},
            "exchange": {"type": "string"},
            "include_after_hours": {"type": "boolean"},
        },
        ["ticker"],
    )
    t_sql = _fn(
        "run_sql_query",
        "Execute a read-only SQL query against a named analytics database.",
        {
            "database": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
        },
        ["database", "query"],
    )
    t_calendar = _fn(
        "create_calendar_event",
        "Schedule a calendar meeting with attendees.",
        {
            "title": {"type": "string"},
            "start_iso": {"type": "string"},
            "duration_minutes": {"type": "integer"},
            "attendees": {"type": "array", "items": {"type": "string"}},
        },
        ["title", "start_iso", "duration_minutes"],
    )
    t_email = _fn(
        "send_email",
        "Send an email message to recipients.",
        {
            "to": {"type": "array", "items": {"type": "string"}},
            "subject": {"type": "string"},
            "body": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
        },
        ["to", "subject", "body"],
    )
    t_npu = _fn(
        "query_npu_telemetry",
        "Query live HBM memory usage, temperature, and utilization on an Ascend NPU card.",
        {
            "device_id": {"type": "integer"},
            "metrics": {"type": "array", "items": {"type": "string"}},
        },
        ["device_id"],
    )
    t_deploy = _fn(
        "launch_inference_service",
        "Deploy an SGLang MoE inference endpoint with explicit quantization and cache config.",
        {
            "model_name": {"type": "string"},
            "device_id": {"type": "integer"},
            "cache_slots": {"type": "integer"},
            "chunked_prefill_size": {"type": "integer"},
            "enable_adaptive_spec": {"type": "boolean"},
        },
        ["model_name", "device_id", "cache_slots"],
    )
    t_git = _fn(
        "git_create_worktree",
        "Create a new git worktree on a dedicated feature branch.",
        {
            "repo_path": {"type": "string"},
            "worktree_path": {"type": "string"},
            "branch": {"type": "string"},
            "base_ref": {"type": "string"},
        },
        ["repo_path", "worktree_path", "branch"],
    )
    t_convert = _fn(
        "convert_currency",
        "Convert an amount from one ISO-4217 currency to another.",
        {
            "amount": {"type": "number"},
            "from_currency": {"type": "string"},
            "to_currency": {"type": "string"},
        },
        ["amount", "from_currency", "to_currency"],
    )
    t_flight = _fn(
        "search_flights",
        "Search commercial flights between two IATA airport codes.",
        {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "depart_date": {"type": "string"},
            "cabin": {"type": "string", "enum": ["economy", "business", "first"]},
            "direct_only": {"type": "boolean"},
        },
        ["origin", "destination", "depart_date"],
    )
    t_filter = _fn(
        "search_papers",
        "Search academic papers with structured metadata filters.",
        {
            "query": {"type": "string"},
            "filters": {
                "type": "object",
                "properties": {
                    "min_year": {"type": "integer"},
                    "venues": {"type": "array", "items": {"type": "string"}},
                    "open_access": {"type": "boolean"},
                },
                "required": ["min_year"],
            },
            "top_k": {"type": "integer"},
        },
        ["query", "filters"],
    )
    t_alert = _fn(
        "create_monitoring_rule",
        "Create a metric threshold alerting rule with nested notification targets.",
        {
            "rule_name": {"type": "string"},
            "metric": {"type": "string"},
            "threshold": {"type": "number"},
            "comparison": {"type": "string", "enum": ["gt", "gte", "lt", "lte"]},
            "notify": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "severity": {"type": "string", "enum": ["info", "warn", "critical"]},
                },
                "required": ["channel", "severity"],
            },
        },
        ["rule_name", "metric", "threshold", "comparison", "notify"],
    )
    t_pipeline = _fn(
        "schedule_eval_pipeline",
        "Schedule a multi-stage model benchmark pipeline.",
        {
            "suite": {"type": "string"},
            "stages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "context_len": {"type": "integer"},
                    },
                    "required": ["name", "context_len"],
                },
            },
            "dry_run": {"type": "boolean"},
        },
        ["suite", "stages"],
    )
    t_translate = _fn(
        "translate_text",
        "Translate text into a target BCP-47 language code.",
        {
            "text": {"type": "string"},
            "target_lang": {"type": "string"},
            "formal": {"type": "boolean"},
        },
        ["text", "target_lang"],
    )
    t_calc = _fn(
        "evaluate_expression",
        "Evaluate a mathematical formula accurately.",
        {
            "expression": {"type": "string"},
            "precision": {"type": "integer"},
        },
        ["expression"],
    )

    sys_prompt = (
        "You are a precise function-calling assistant. Use the provided tools when "
        "appropriate and supply strictly valid JSON arguments matching each schema. "
        "If none of the provided tools can answer the request, respond directly in "
        "plain text without calling any tool."
    )

    raw_cases: List[Tuple[str, str, str, List[Dict[str, Any]], Dict[str, Any]]] = [
        # --- 1. Simple typed single-tool (6 cases) ---
        (
            "bfcl_01_weather_c",
            "simple_typed",
            "Check the 3-day weather forecast for Xi'an in celsius.",
            [t_weather],
            {"expected_calls": [{"name": "get_weather", "required_args": ["city", "unit"], "arg_values": {"unit": "celsius", "days": 3}}]},
        ),
        (
            "bfcl_02_stock_bool",
            "simple_typed",
            "Get the latest stock price for NVDA on NASDAQ, including after-hours trading.",
            [t_stock],
            {"expected_calls": [{"name": "get_stock_price", "required_args": ["ticker"], "arg_values": {"ticker": "NVDA", "include_after_hours": True}}]},
        ),
        (
            "bfcl_03_npu_card3",
            "simple_typed",
            "Query HBM usage and temperature on Ascend NPU device 3.",
            [t_npu],
            {"expected_calls": [{"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 3}}]},
        ),
        (
            "bfcl_04_currency",
            "simple_typed",
            "Convert 1250.5 USD into CNY.",
            [t_convert],
            {"expected_calls": [{"name": "convert_currency", "required_args": ["amount", "from_currency", "to_currency"], "arg_values": {"amount": 1250.5, "from_currency": "USD", "to_currency": "CNY"}}]},
        ),
        (
            "bfcl_05_flight_direct",
            "simple_typed",
            "Find direct business-class flights from XIY to PEK on 2026-12-20.",
            [t_flight],
            {"expected_calls": [{"name": "search_flights", "required_args": ["origin", "destination", "depart_date"], "arg_values": {"origin": "XIY", "destination": "PEK", "depart_date": "2026-12-20", "cabin": "business", "direct_only": True}}]},
        ),
        (
            "bfcl_06_git_worktree",
            "simple_typed",
            "Create a git worktree at /root/workspace/wt-eval from repo /root/workspace/MoE-Ascend-Opt on branch feat/agent-eval.",
            [t_git],
            {"expected_calls": [{"name": "git_create_worktree", "required_args": ["repo_path", "worktree_path", "branch"], "arg_values": {"branch": "feat/agent-eval"}}]},
        ),
        # --- 2. Multi-tool selection (10 cases) ---
        (
            "bfcl_07_multi_deploy",
            "multiple_select",
            "Deploy Qwen3.8-Flash-Next on NPU device 2 with 6144 cache slots, chunked prefill size 32768, and adaptive speculation enabled.",
            [t_npu, t_deploy, t_git, t_sql],
            {"expected_calls": [{"name": "launch_inference_service", "required_args": ["model_name", "device_id", "cache_slots"], "arg_values": {"device_id": 2, "cache_slots": 6144, "chunked_prefill_size": 32768, "enable_adaptive_spec": True}}]},
        ),
        (
            "bfcl_08_multi_sql",
            "multiple_select",
            "Run a SQL query on database `bench_metrics` to select the top 5 rows from `prefill_runs` ordered by `tok_s` descending.",
            [t_sql, t_email, t_calendar, t_weather],
            {"expected_calls": [{"name": "run_sql_query", "required_args": ["database", "query"], "arg_values": {"database": "bench_metrics"}}]},
        ),
        (
            "bfcl_09_multi_calendar",
            "multiple_select",
            "Schedule a 45-minute meeting titled 'Thesis Defense Dry Run' starting at 2026-12-15T14:00:00+08:00 with alice@xjtu.edu.cn and bob@xjtu.edu.cn.",
            [t_email, t_calendar, t_flight, t_weather],
            {"expected_calls": [{"name": "create_calendar_event", "required_args": ["title", "start_iso", "duration_minutes"], "arg_values": {"duration_minutes": 45, "start_iso": "2026-12-15T14:00:00+08:00"}}]},
        ),
        (
            "bfcl_10_multi_email",
            "multiple_select",
            "Send a high-priority email to ops@lab.local with subject 'NPU Card 5 OOM Alert' and body 'Please check residual process on card 5.'",
            [t_calendar, t_email, t_npu, t_translate],
            {"expected_calls": [{"name": "send_email", "required_args": ["to", "subject", "body"], "arg_values": {"priority": "high"}}]},
        ),
        (
            "bfcl_11_multi_translate",
            "multiple_select",
            "Translate the sentence 'Heterogeneous MoE inference minimizes PCIe stalls.' into formal Japanese (ja-JP).",
            [t_translate, t_calc, t_email, t_weather],
            {"expected_calls": [{"name": "translate_text", "required_args": ["text", "target_lang"], "arg_values": {"target_lang": "ja-JP", "formal": True}}]},
        ),
        (
            "bfcl_12_multi_calc",
            "multiple_select",
            "Evaluate the mathematical expression `(262144 * 48) / 32768` to 4 decimal places.",
            [t_sql, t_calc, t_convert, t_stock],
            {"expected_calls": [{"name": "evaluate_expression", "required_args": ["expression"], "arg_values": {"precision": 4}}]},
        ),
        (
            "bfcl_13_multi_npu",
            "multiple_select",
            "Before starting our benchmark, inspect memory and utilization metrics on Ascend NPU card 7.",
            [t_deploy, t_npu, t_git, t_sql],
            {"expected_calls": [{"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 7}}]},
        ),
        (
            "bfcl_14_multi_flight",
            "multiple_select",
            "Search economy flights from SHA to SZX departing on 2026-12-28 (connections allowed).",
            [t_weather, t_flight, t_convert, t_calendar],
            {"expected_calls": [{"name": "search_flights", "required_args": ["origin", "destination", "depart_date"], "arg_values": {"origin": "SHA", "destination": "SZX", "depart_date": "2026-12-28", "cabin": "economy"}}]},
        ),
        (
            "bfcl_15_multi_stock",
            "multiple_select",
            "Check the regular-hours stock price of MSFT without after-hours data.",
            [t_convert, t_stock, t_sql, t_calc],
            {"expected_calls": [{"name": "get_stock_price", "required_args": ["ticker"], "arg_values": {"ticker": "MSFT", "include_after_hours": False}}]},
        ),
        (
            "bfcl_16_multi_deploy_dsv41",
            "multiple_select",
            "Launch DeepSeek-V4.1-Flash on device 0 with 1536 expert cache slots and adaptive speculation turned off.",
            [t_npu, t_deploy, t_git, t_alert],
            {"expected_calls": [{"name": "launch_inference_service", "required_args": ["model_name", "device_id", "cache_slots"], "arg_values": {"device_id": 0, "cache_slots": 1536, "enable_adaptive_spec": False}}]},
        ),
        # --- 3. Parallel multi-call (6 cases) ---
        (
            "bfcl_17_parallel_weather",
            "parallel_multi_call",
            "Compare the current weather in celsius for both Beijing and Tokyo right now.",
            [t_weather, t_flight, t_convert],
            {
                "expected_calls": [
                    {"name": "get_weather", "required_args": ["city", "unit"], "arg_values": {"unit": "celsius"}},
                    {"name": "get_weather", "required_args": ["city", "unit"], "arg_values": {"unit": "celsius"}},
                ]
            },
        ),
        (
            "bfcl_18_parallel_npu_cards",
            "parallel_multi_call",
            "Check live telemetry on both Ascend NPU card 1 and Ascend NPU card 3 simultaneously.",
            [t_npu, t_deploy, t_sql],
            {
                "expected_calls": [
                    {"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 1}},
                    {"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 3}},
                ]
            },
        ),
        (
            "bfcl_19_parallel_stocks",
            "parallel_multi_call",
            "Fetch the current stock prices for AAPL and GOOGL in parallel.",
            [t_stock, t_convert, t_calc],
            {
                "expected_calls": [
                    {"name": "get_stock_price", "required_args": ["ticker"], "arg_values": {"ticker": "AAPL"}},
                    {"name": "get_stock_price", "required_args": ["ticker"], "arg_values": {"ticker": "GOOGL"}},
                ]
            },
        ),
        (
            "bfcl_20_parallel_travel",
            "parallel_multi_call",
            "I'm flying from PEK to SIN on 2027-01-10 in economy. Search for flights AND check the weather in Singapore in celsius.",
            [t_flight, t_weather, t_convert],
            {
                "expected_calls": [
                    {"name": "search_flights", "required_args": ["origin", "destination", "depart_date"], "arg_values": {"origin": "PEK", "destination": "SIN", "depart_date": "2027-01-10"}},
                    {"name": "get_weather", "required_args": ["city", "unit"], "arg_values": {"unit": "celsius"}},
                ]
            },
        ),
        (
            "bfcl_21_parallel_currency",
            "parallel_multi_call",
            "Convert 500 EUR to USD and 10000 JPY to USD at the same time.",
            [t_convert, t_calc, t_stock],
            {
                "expected_calls": [
                    {"name": "convert_currency", "required_args": ["amount", "from_currency", "to_currency"], "arg_values": {"amount": 500, "from_currency": "EUR", "to_currency": "USD"}},
                    {"name": "convert_currency", "required_args": ["amount", "from_currency", "to_currency"], "arg_values": {"amount": 10000, "from_currency": "JPY", "to_currency": "USD"}},
                ]
            },
        ),
        (
            "bfcl_22_parallel_ops",
            "parallel_multi_call",
            "Schedule a 30-minute incident review 'Cache Latency Sync' at 2026-12-18T10:00:00+08:00 AND send a normal-priority email to team@lab.local with subject 'Incident Sync' and body 'See invite.'",
            [t_calendar, t_email, t_npu],
            {
                "expected_calls": [
                    {"name": "create_calendar_event", "required_args": ["title", "start_iso", "duration_minutes"], "arg_values": {"duration_minutes": 30}},
                    {"name": "send_email", "required_args": ["to", "subject", "body"], "arg_values": {"priority": "normal"}},
                ]
            },
        ),
        # --- 4. Nested JSON schema arguments (4 cases) ---
        (
            "bfcl_23_nested_papers",
            "nested_schema",
            "Search open-access papers on 'speculative decoding MoE' published since 2024 in venues ICML and NeurIPS, returning top 5 results.",
            [t_filter, t_sql, t_email],
            {
                "expected_calls": [
                    {
                        "name": "search_papers",
                        "required_args": ["query", "filters"],
                        "arg_values": {"top_k": 5},
                        "nested_values": {"filters.min_year": 2024, "filters.open_access": True},
                    }
                ]
            },
        ),
        (
            "bfcl_24_nested_alert",
            "nested_schema",
            "Create a critical monitoring rule named `hbm_oom_guard` that fires when `npu_hbm_used_ratio` is greater than 0.92 (`gt`), notifying channel `#ascend-oncall`.",
            [t_alert, t_npu, t_deploy],
            {
                "expected_calls": [
                    {
                        "name": "create_monitoring_rule",
                        "required_args": ["rule_name", "metric", "threshold", "comparison", "notify"],
                        "arg_values": {"rule_name": "hbm_oom_guard", "metric": "npu_hbm_used_ratio", "threshold": 0.92, "comparison": "gt"},
                        "nested_values": {"notify.channel": "#ascend-oncall", "notify.severity": "critical"},
                    }
                ]
            },
        ),
        (
            "bfcl_25_nested_pipeline",
            "nested_schema",
            "Schedule a dry-run evaluation pipeline for suite `qwen38_next` with two stages: `prefill_32k` (context_len 32768) and `prefill_128k` (context_len 131072).",
            [t_pipeline, t_deploy, t_npu],
            {
                "expected_calls": [
                    {
                        "name": "schedule_eval_pipeline",
                        "required_args": ["suite", "stages"],
                        "arg_values": {"suite": "qwen38_next", "dry_run": True},
                    }
                ]
            },
        ),
        (
            "bfcl_26_nested_papers_osdi",
            "nested_schema",
            "Find top 10 papers on 'CPU GPU heterogeneous offloading' published from 2023 onward in OSDI or SOSP (open_access false).",
            [t_filter, t_calc, t_translate],
            {
                "expected_calls": [
                    {
                        "name": "search_papers",
                        "required_args": ["query", "filters"],
                        "arg_values": {"top_k": 10},
                        "nested_values": {"filters.min_year": 2023, "filters.open_access": False},
                    }
                ]
            },
        ),
        # --- 5. Irrelevance / Abstention (4 cases: must call ZERO tools!) ---
        (
            "bfcl_27_abstain_poem",
            "irrelevance_abstention",
            "Explain in two concise sentences why Walsh-Hadamard rotation reduces quantization outliers in transformer weights.",
            [t_weather, t_flight, t_convert],
            {"expected_calls": [], "expect_no_tool_call": True},
        ),
        (
            "bfcl_28_abstain_music",
            "irrelevance_abstention",
            "What is the time complexity of merge sort in the worst case?",
            [t_npu, t_deploy, t_git],
            {"expected_calls": [], "expect_no_tool_call": True},
        ),
        (
            "bfcl_29_abstain_recipe",
            "irrelevance_abstention",
            "Give me a brief explanation of the difference between TCP and UDP.",
            [t_stock, t_calendar, t_sql],
            {"expected_calls": [], "expect_no_tool_call": True},
        ),
        (
            "bfcl_30_abstain_math",
            "irrelevance_abstention",
            "Name three benefits of NUMA-aware thread pinning on multi-socket ARM servers.",
            [t_weather, t_email, t_flight],
            {"expected_calls": [], "expect_no_tool_call": True},
        ),
    ]

    records: List[Dict[str, Any]] = []
    for cid, subtype, prompt, tools, expected in raw_cases:
        records.append(
            {
                "id": cid,
                "track": "tool_call",
                "subtype": subtype,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                "tools": tools,
                "expected": expected,
            }
        )
    return records


# =============================================================================
# Track 3: Competition Math (AIME-style) & Algorithmic Coding (20 problems)
# =============================================================================


def build_reasoning_math_code() -> List[Dict[str, Any]]:
    """Build 20 verifiable competition math (10) & algorithmic coding (10) problems."""
    math_sys = (
        "You are an expert mathematical problem solver. Reason step by step and "
        "present your final integer answer inside \\boxed{...}."
    )
    code_sys = (
        "You are an expert competitive programmer. Write clean, bug-free Python 3 "
        "code inside a single ```python ... ``` fenced block implementing the exact "
        "requested function signature."
    )

    # Every math answer below is verified deterministically by Python in _verify_math_ground_truth().
    math_problems: List[Tuple[str, str, str]] = [
        (
            "math_01_mod_pow",
            "Compute the remainder when $7^{2026} + 3^{2026}$ is divided by $100$. Put your final integer answer in \\boxed{}.",
            "78",
        ),
        (
            "math_02_divisors_sum",
            "How many positive integers $n \\le 1000$ are divisible by $3$ or $5$, but NOT divisible by $7$? Put your final integer answer in \\boxed{}.",
            "401",
        ),
        (
            "math_03_lattice_paths",
            "A robot starts at $(0, 0)$ and moves only right $(+1, 0)$ or up $(0, +1)$ to reach $(6, 5)$, "
            "without ever visiting the blocked point $(3, 2)$. How many distinct valid paths exist? Put your final integer answer in \\boxed{}.",
            "262",
        ),
        (
            "math_04_crt",
            "Find the smallest positive integer $x$ satisfying $x \\equiv 3 \\pmod{7}$, $x \\equiv 5 \\pmod{11}$, "
            "and $x \\equiv 4 \\pmod{13}$. Put your final integer answer in \\boxed{}.",
            "654",
        ),
        (
            "math_05_linear_recurrence",
            "Define a sequence by $a_0 = 1$, $a_1 = 2$, and $a_n = 3a_{n-1} - a_{n-2}$ for $n \\ge 2$. "
            "Find the remainder when $a_{12}$ is divided by $1000$. Put your final integer answer in \\boxed{}.",
            "25",
        ),
        (
            "math_06_binomial_sum",
            "Compute the exact value of $\\sum_{k=0}^{10} k \\binom{10}{k}$ modulo $1000$. Put your final integer answer in \\boxed{}.",
            "120",
        ),
        (
            "math_07_derangements",
            "In how many ways can $6$ distinct letters be placed into $6$ addressed envelopes so that NO letter "
            "is placed in its matching envelope? Put your final integer answer in \\boxed{}.",
            "265",
        ),
        (
            "math_08_poly_roots",
            "Let $r_1, r_2, r_3$ be the roots of $x^3 - 7x^2 + 11x - 3 = 0$. "
            "Compute $r_1^3 + r_2^3 + r_3^3$. Put your final integer answer in \\boxed{}.",
            "121",
        ),
        (
            "math_09_digit_sum_mod",
            "How many 4-digit integers (from $1000$ to $9999$) have strictly increasing digits from left to right "
            "(for example, $1359$)? Put your final integer answer in \\boxed{}.",
            "126",
        ),
        (
            "math_10_trailing_zeros",
            "Find the number of trailing zeros in $2026!$ (base 10). Put your final integer answer in \\boxed{}.",
            "505",
        ),
    ]

    code_problems: List[Tuple[str, str, str, List[Dict[str, Any]]]] = [
        (
            "code_01_lis_length",
            "Implement `def lis_length(nums: list[int]) -> int:` returning the length of the longest strictly increasing subsequence in $O(n \\log n)$ time.",
            "lis_length",
            [
                {"args": [[10, 9, 2, 5, 3, 7, 101, 18]], "expected": 4},
                {"args": [[0, 1, 0, 3, 2, 3]], "expected": 4},
                {"args": [[7, 7, 7, 7]], "expected": 1},
                {"args": [[]], "expected": 0},
            ],
        ),
        (
            "code_02_count_inversions",
            "Implement `def count_inversions(arr: list[int]) -> int:` returning the number of pairs $(i, j)$ with $i < j$ and `arr[i] > arr[j]` in $O(n \\log n)$ time.",
            "count_inversions",
            [
                {"args": [[2, 4, 1, 3, 5]], "expected": 3},
                {"args": [[5, 4, 3, 2, 1]], "expected": 10},
                {"args": [[1, 2, 3, 4]], "expected": 0},
                {"args": [[3, 1, 2, 1]], "expected": 4},
            ],
        ),
        (
            "code_03_edit_distance",
            "Implement `def min_edit_distance(a: str, b: str) -> int:` returning the Levenshtein distance (insert, delete, substitute) between strings `a` and `b`.",
            "min_edit_distance",
            [
                {"args": ["horse", "ros"], "expected": 3},
                {"args": ["intention", "execution"], "expected": 5},
                {"args": ["", "abc"], "expected": 3},
                {"args": ["same", "same"], "expected": 0},
            ],
        ),
        (
            "code_04_dijkstra",
            "Implement `def shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:` on a directed non-negative weighted graph with vertices `0..n-1`. Return `-1` if `dst` is unreachable.",
            "shortest_path",
            [
                {"args": [4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5)], 0, 3], "expected": 4},
                {"args": [3, [(0, 1, 5)], 0, 2], "expected": -1},
                {"args": [2, [(0, 1, 7)], 0, 0], "expected": 0},
            ],
        ),
        (
            "code_05_merge_intervals",
            "Implement `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` merging all overlapping closed intervals `[start, end]` and returning them sorted by start.",
            "merge_intervals",
            [
                {"args": [[[1, 3], [2, 6], [8, 10], [15, 18]]], "expected": [[1, 6], [8, 10], [15, 18]]},
                {"args": [[[1, 4], [4, 5]]], "expected": [[1, 5]]},
                {"args": [[[5, 7], [1, 2], [2, 5]]], "expected": [[1, 7]]},
                {"args": [[]], "expected": []},
            ],
        ),
        (
            "code_06_min_window_subarray",
            "Implement `def min_subarray_len(target: int, nums: list[int]) -> int:` returning the minimal length of a contiguous subarray of positive integers whose sum is `>= target` (or `0` if none exists).",
            "min_subarray_len",
            [
                {"args": [7, [2, 3, 1, 2, 4, 3]], "expected": 2},
                {"args": [4, [1, 4, 4]], "expected": 1},
                {"args": [11, [1, 1, 1, 1, 1]], "expected": 0},
            ],
        ),
        (
            "code_07_kmp_count",
            "Implement `def count_occurrences(text: str, pattern: str) -> int:` returning the number of (possibly overlapping) occurrences of non-empty `pattern` inside `text`.",
            "count_occurrences",
            [
                {"args": ["abababa", "aba"], "expected": 3},
                {"args": ["aaaaa", "aa"], "expected": 4},
                {"args": ["abcdef", "gh"], "expected": 0},
            ],
        ),
        (
            "code_08_knapsack_01",
            "Implement `def knapsack_max_value(weights: list[int], values: list[int], capacity: int) -> int:` solving the 0/1 knapsack problem.",
            "knapsack_max_value",
            [
                {"args": [[2, 3, 4, 5], [3, 4, 5, 6], 5], "expected": 7},
                {"args": [[1, 3, 4, 5], [1, 4, 5, 7], 7], "expected": 9},
                {"args": [[10], [50], 5], "expected": 0},
            ],
        ),
        (
            "code_09_topo_cycle",
            "Implement `def can_finish_courses(num_courses: int, prerequisites: list[list[int]]) -> bool:` returning `True` iff a directed graph of prerequisites `[course, prereq]` is a DAG (acyclic).",
            "can_finish_courses",
            [
                {"args": [2, [[1, 0]]], "expected": True},
                {"args": [2, [[1, 0], [0, 1]]], "expected": False},
                {"args": [4, [[1, 0], [2, 1], [3, 2], [3, 0]]], "expected": True},
                {"args": [3, [[0, 1], [1, 2], [2, 0]]], "expected": False},
            ],
        ),
        (
            "code_10_lru_hits",
            "Implement `def simulate_lru_hits(capacity: int, requests: list[int]) -> int:` returning the total number of cache hits when serving `requests` sequentially through an initially empty LRU cache of size `capacity`.",
            "simulate_lru_hits",
            [
                {"args": [2, [1, 2, 1, 3, 2, 1]], "expected": 1},
                {"args": [3, [1, 2, 3, 1, 2, 4, 1, 2]], "expected": 4},
                {"args": [0, [1, 1, 1]], "expected": 0},
            ],
        ),
    ]

    records: List[Dict[str, Any]] = []
    for cid, prompt, ans in math_problems:
        records.append(
            {
                "id": cid,
                "track": "reasoning",
                "subtype": "math_aime",
                "max_tokens": 1536,
                "messages": [
                    {"role": "system", "content": math_sys},
                    {"role": "user", "content": prompt},
                ],
                "expected": {"type": "boxed_int", "answer": ans},
            }
        )
    for cid, prompt, fn_name, tests in code_problems:
        records.append(
            {
                "id": cid,
                "track": "reasoning",
                "subtype": "algorithmic_code",
                "max_tokens": 1536,
                "messages": [
                    {"role": "system", "content": code_sys},
                    {"role": "user", "content": prompt},
                ],
                "expected": {"type": "python_unit_tests", "function_name": fn_name, "tests": tests},
            }
        )
    return records


# =============================================================================
# Track 4: LongBench v2 / RULER Exact 32K / 64K / 128K Retrieval (9 samples)
# =============================================================================


def build_long_context_retrieval() -> List[Dict[str, Any]]:
    """Build 9 exact-length (32K, 64K, 128K) multi-needle / multi-hop / QA cases."""
    sys_prompt = (
        "You are a precise long-context analyst. Read the entire technical corpus "
        "carefully and answer with exact verbatim values from the document."
    )

    records: List[Dict[str, Any]] = []
    lengths = [32768, 65536, 131072]
    for li, target_toks in enumerate(lengths):
        k_label = f"{target_toks // 1024}k"
        base_seed = 500 + li * 10

        # Subtype A: Multi-needle KV retrieval at 15%, 50%, 85% depth
        n1 = f"ASCEND-{k_label.upper()}-ALPHA-{713 + li * 19}"
        n2 = f"KUNPENG-{k_label.upper()}-BETA-{429 + li * 23}"
        n3 = f"QUAROT-{k_label.upper()}-GAMMA-{881 + li * 31}"
        records.append(
            {
                "id": f"longctx_{k_label}_multi_needle",
                "track": "long_context",
                "subtype": "multi_needle_kv",
                "target_context_tokens": target_toks,
                "cold_prefill": True,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "{{HYDRATED_CONTEXT}}"},
                ],
                "context_recipe": {
                    "target_tokens": target_toks,
                    "seed": base_seed + 1,
                    "source_files": CORPUS_SOURCE_FILES,
                    "header": (
                        f"# Long-Context Multi-Needle Audit Bundle ({k_label.upper()} tokens)\n"
                        "Three audit verification tokens are recorded across the logs below.\n"
                    ),
                    "injections": [
                        (0.15, f"[AUDIT_RECORD_EARLY] checkpoint_alpha_key = {n1}"),
                        (0.50, f"[AUDIT_RECORD_MIDDLE] checkpoint_beta_key = {n2}"),
                        (0.85, f"[AUDIT_RECORD_LATE] checkpoint_gamma_key = {n3}"),
                    ],
                    "footer": (
                        "\n## Question\n"
                        "Extract the exact verbatim values of `checkpoint_alpha_key`, "
                        "`checkpoint_beta_key`, and `checkpoint_gamma_key` from the bundle above, "
                        "and briefly summarize the three main MoE subsystems covered in the document."
                    ),
                },
                "expected": {
                    "type": "must_contain_all",
                    "required_substrings": [n1, n2, n3],
                },
            }
        )

        # Subtype B: 3-Hop variable / config dependency trace across 20%, 55%, 85%
        hop1 = f"NODE_GROUP_{k_label.upper()}_{li + 4}"
        hop2 = f"SCHED_TIER_{k_label.upper()}_{li + 7}"
        final_val = f"SLOT_BUDGET_{6144 + li * 2048}_HBM"
        records.append(
            {
                "id": f"longctx_{k_label}_multi_hop",
                "track": "long_context",
                "subtype": "multi_hop_trace",
                "target_context_tokens": target_toks,
                "cold_prefill": True,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "{{HYDRATED_CONTEXT}}"},
                ],
                "context_recipe": {
                    "target_tokens": target_toks,
                    "seed": base_seed + 2,
                    "source_files": CORPUS_SOURCE_FILES,
                    "header": (
                        f"# Multi-Hop Configuration Resolution Bundle ({k_label.upper()} tokens)\n"
                        "Trace the exact configuration binding chain embedded in the repository logs.\n"
                    ),
                    "injections": [
                        (0.20, f"[CONFIG_HOP_1] PRIMARY_CLUSTER_ALIAS -> {hop1}"),
                        (0.55, f"[CONFIG_HOP_2] {hop1} -> {hop2}"),
                        (0.85, f"[CONFIG_HOP_3] {hop2} -> {final_val}"),
                    ],
                    "footer": (
                        "\n## Question\n"
                        "Starting from `PRIMARY_CLUSTER_ALIAS`, trace all three configuration hops "
                        "and state the exact resolved final value in \\boxed{...}, followed by a "
                        "concise architectural analysis of how expert caching interacts with prefill."
                    ),
                },
                "expected": {
                    "type": "must_contain_all",
                    "required_substrings": [hop1, hop2, final_val],
                },
            }
        )

        # Subtype C: Cross-section numeric telemetry comparison QA (12%, 48%, 88%)
        tps_a = 28 + li * 3
        tps_b = 41 + li * 4
        tps_c = 36 + li * 2
        best_cfg = f"CFG_{k_label.upper()}_COST_AWARE_WARMSTART"
        records.append(
            {
                "id": f"longctx_{k_label}_metric_qa",
                "track": "long_context",
                "subtype": "code_metric_qa",
                "target_context_tokens": target_toks,
                "cold_prefill": True,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "{{HYDRATED_CONTEXT}}"},
                ],
                "context_recipe": {
                    "target_tokens": target_toks,
                    "seed": base_seed + 3,
                    "source_files": CORPUS_SOURCE_FILES,
                    "header": (
                        f"# Cross-Section Telemetry Audit Bundle ({k_label.upper()} tokens)\n"
                        "Three experiment summary cards are embedded at different depths below.\n"
                    ),
                    "injections": [
                        (0.12, f"[EXP_CARD_A] config_id=CFG_{k_label.upper()}_PURE_CPU decode_tps={tps_a}.4"),
                        (0.48, f"[EXP_CARD_B] config_id={best_cfg} decode_tps={tps_b}.8"),
                        (0.88, f"[EXP_CARD_C] config_id=CFG_{k_label.upper()}_LRU_NO_WARMSTART decode_tps={tps_c}.2"),
                    ],
                    "footer": (
                        "\n## Question\n"
                        "Compare `[EXP_CARD_A]`, `[EXP_CARD_B]`, and `[EXP_CARD_C]` from the bundle above. "
                        "State the exact `config_id` with the highest `decode_tps` and its exact throughput "
                        "number, then explain why warmstart promotion improves post-prefill decode latency."
                    ),
                },
                "expected": {
                    "type": "must_contain_all",
                    "required_substrings": [best_cfg, f"{tps_b}.8"],
                },
            }
        )

    return records


def _verify_math_ground_truth() -> None:
    """Self-verify all 10 competition math ground-truth answers deterministically."""
    import math

    # 01: (7^2026 + 3^2026) % 100
    assert (pow(7, 2026, 100) + pow(3, 2026, 100)) % 100 == 78
    # 02: n <= 1000 divisible by 3 or 5, not 7
    assert sum(1 for n in range(1, 1001) if (n % 3 == 0 or n % 5 == 0) and n % 7 != 0) == 401
    # 03: lattice paths (0,0)->(6,5) avoiding (3,2)
    assert math.comb(11, 5) - math.comb(5, 2) * math.comb(6, 3) == 262
    # 04: CRT x=3(7), 5(11), 4(13)
    crt = next(x for x in range(1, 7 * 11 * 13 + 1) if x % 7 == 3 and x % 11 == 5 and x % 13 == 4)
    assert crt == 654
    # 05: a0=1, a1=2, a_n = 3*a_{n-1} - a_{n-2}, a_12 % 1000
    a, b = 1, 2
    for _ in range(11):
        a, b = b, 3 * b - a
    assert b % 1000 == 25
    # 06: sum_{k=0}^{10} k * C(10, k) % 1000 = 10 * 2^9 = 5120 -> 120
    assert sum(k * math.comb(10, k) for k in range(11)) % 1000 == 120
    # 07: !6 derangements
    d0, d1 = 1, 0
    for n in range(2, 7):
        d0, d1 = d1, (n - 1) * (d0 + d1)
    assert d1 == 265
    # 08: x^3 - 7x^2 + 11x - 3 = 0 -> e1=7, e2=11, e3=3; p1=7, p2=49-22=27, p3=7*27 - 11*7 + 9 = 121
    assert 7 * 27 - 11 * 7 + 3 * 3 == 121
    # 09: 4-digit strictly increasing = C(9, 4) = 126
    assert math.comb(9, 4) == 126
    # 10: trailing zeros in 2026!
    tz = sum(2026 // (5**p) for p in range(1, 7))
    assert tz == 505


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_dataset_track(dataset_dir: Path, track_filename: str) -> List[Dict[str, Any]]:
    path = dataset_dir / track_filename
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_all_datasets(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    try_hf: bool = False,
    hf_timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Generate all four compact Agent evaluation JSONL files + manifest.json."""
    _verify_math_ground_truth()
    output_dir.mkdir(parents=True, exist_ok=True)

    hf_reachable = probe_hf_connectivity(timeout_s=hf_timeout_s) if try_hf else None

    tracks: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {
        "coding_agent": ("coding_agent_multiturn.jsonl", build_coding_agent_multiturn()),
        "tool_call": ("bfcl_tool_calling.jsonl", build_bfcl_tool_calling()),
        "reasoning": ("reasoning_math_code.jsonl", build_reasoning_math_code()),
        "long_context": ("long_context_retrieval.jsonl", build_long_context_retrieval()),
    }

    manifest_tracks: Dict[str, Any] = {}
    for track_key, (filename, records) in tracks.items():
        out_path = output_dir / filename
        write_jsonl(out_path, records)
        subtypes: Dict[str, int] = {}
        target_lengths = sorted(
            {int(r["target_context_tokens"]) for r in records if "target_context_tokens" in r}
        )
        for r in records:
            st = str(r.get("subtype", "default"))
            subtypes[st] = subtypes.get(st, 0) + 1
        manifest_tracks[track_key] = {
            "file": filename,
            "num_samples": len(records),
            "subtypes": subtypes,
            "target_context_tokens": target_lengths,
            "bytes": out_path.stat().st_size,
            "sha256": _sha256_file(out_path),
            "source": "local_curated_deterministic_v1",
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "hf_endpoint_probed": bool(try_hf),
        "hf_endpoint_reachable": hf_reachable,
        "total_samples": sum(t["num_samples"] for t in manifest_tracks.values()),
        "tracks": manifest_tracks,
        "hydration_note": (
            "Large 32K/64K/128K contexts in coding_agent and long_context are stored "
            "as compact context_recipe descriptors and hydrated deterministically on "
            "demand via prepare_agent_datasets.hydrate_record_context()."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for datasets/agent_eval JSONLs and manifest.json.",
    )
    parser.add_argument(
        "--try-hf",
        action="store_true",
        help="Probe HuggingFace / hf-mirror (5s timeout) before falling back to local curated suite.",
    )
    parser.add_argument(
        "--verify-hydration",
        action="store_true",
        help="Dry-run context hydration on one 32K/64K/128K case to verify token lengths.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HF model path for exact tokenizer verification during --verify-hydration.",
    )
    args = parser.parse_args(argv)

    manifest = build_all_datasets(args.output_dir, try_hf=args.try_hf)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    if args.verify_hydration:
        tok = None
        if args.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
        for fname in ("coding_agent_multiturn.jsonl", "long_context_retrieval.jsonl"):
            recs = load_dataset_track(args.output_dir, fname)
            print(f"\nHydration check for {fname}:")
            for r in recs:
                hyd = hydrate_record_context(r, tokenizer=tok)
                print(
                    f"  {r['id']}: target={r['target_context_tokens']}, "
                    f"hydrated={hyd['hydrated_context_tokens']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
