"""End-to-end mock SSE & unit tests for eval_agent_unified.py and prepare_agent_datasets.py."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from scripts.benchmarks import eval_agent_unified as eav
from scripts.benchmarks import prepare_agent_datasets as pad


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible SSE server for end-to-end client verification
# ---------------------------------------------------------------------------


class _MockOpenAIServer:
    """In-process HTTP server implementing /v1/models, /flush_cache, and streaming /v1/chat/completions."""

    def __init__(self) -> None:
        self.requests_log: List[Dict[str, Any]] = []
        self.flush_count: int = 0
        self.server: socketserver.TCPServer | None = None
        self.thread: threading.Thread | None = None
        self.port: int = 0

    def _build_response_plan(self, body: Dict[str, Any]) -> Dict[str, Any]:
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        # Multi-turn coding_agent detection
        if tools and any(t["function"]["name"] == "edit_file" for t in tools):
            if "Turn 1" in last_user or "Investigate issue" in last_user:
                return {
                    "reasoning": ["Let me inspect ", "the target file ", "first."],
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_mock_t1",
                            "name": "read_file",
                            "args_chunks": ['{"path": "hetero_adaptive_policy.py", ', '"start_line": 1, "end_line": 120}'],
                        }
                    ],
                    "prompt_tokens": 32768,
                    "cached_tokens": 0,
                }
            if "call `edit_file`" in last_user:
                return {
                    "reasoning": ["I found the outlier filter bug. ", "Patching now."],
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_mock_t2",
                            "name": "edit_file",
                            "args_chunks": [
                                '{"path": "python/sglang/srt/speculative/hetero_adaptive_policy.py", ',
                                '"old_str": "old_line", "new_str": "new_line"}',
                            ],
                        }
                    ],
                    "prompt_tokens": 33050,
                    "cached_tokens": 32768,
                }
            return {
                "reasoning": ["Now running regression tests."],
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_mock_t3",
                        "name": "run_tests",
                        "args_chunks": ['{"test_path": "test/ascend/speculative/test_hetero_adaptive_policy.py"}'],
                    }
                ],
                "prompt_tokens": 33200,
                "cached_tokens": 33050,
            }

        # BFCL tool_call detection
        if tools:
            if "Xi'an" in last_user:
                return {
                    "reasoning": ["User asks for Xi'an weather in celsius for 3 days."],
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_weather_1",
                            "name": "get_weather",
                            "args_chunks": ['{"city": "Xi\'an", ', '"unit": "celsius", "days": 3}'],
                        }
                    ],
                    "prompt_tokens": 180,
                    "cached_tokens": 0,
                }
            return {
                "reasoning": ["No tool needed."],
                "content": ["Walsh-Hadamard rotation spreads outliers across dimensions."],
                "prompt_tokens": 160,
                "cached_tokens": 0,
            }

        # Long-context retrieval detection
        if "checkpoint_alpha_key" in last_user:
            return {
                "reasoning": [
                    "Scanning the 32K log bundle ",
                    "for early, middle, and late ",
                    "audit keys.",
                ],
                "content": [
                    "The extracted keys are: ",
                    "ASCEND-32K-ALPHA-713, ",
                    "KUNPENG-32K-BETA-429, and ",
                    "QUAROT-32K-GAMMA-881.",
                ],
                "prompt_tokens": 32768,
                "cached_tokens": 0,
            }

        # Math reasoning detection
        return {
            "reasoning": ["7^4 = 1 mod 100 so 7^2026 = 49. ", "3^20 = 1 mod 100 so 3^2026 = 29. ", "49 + 29 = 78."],
            "content": ["Therefore the remainder is \\boxed{78}."],
            "prompt_tokens": 120,
            "cached_tokens": 0,
        }

    def start(self) -> str:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    payload = json.dumps({"data": [{"id": "mock-qwen38-next"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if self.path.startswith("/flush_cache"):
                    parent.flush_count += 1
                    parent.requests_log.append({"path": self.path})
                    payload = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return

                body = json.loads(raw.decode("utf-8"))
                parent.requests_log.append(
                    {
                        "path": self.path,
                        "stream": body.get("stream"),
                        "has_tools": bool(body.get("tools")),
                        "num_messages": len(body.get("messages") or []),
                    }
                )
                assert body.get("stream") is True, "Harness must always stream SSE!"
                plan = parent._build_response_plan(body)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send_evt(obj: Dict[str, Any]) -> None:
                    line = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                # Simulate realistic prefill TTFT gap
                time.sleep(0.025)
                reasoning_chunks = plan.get("reasoning") or []
                for rc in reasoning_chunks:
                    send_evt(
                        {
                            "model": "mock-qwen38-next",
                            "choices": [{"index": 0, "delta": {"reasoning_content": rc}, "finish_reason": None}],
                        }
                    )
                    time.sleep(0.012)

                tool_calls = plan.get("tool_calls") or []
                for tc in tool_calls:
                    send_evt(
                        {
                            "model": "mock-qwen38-next",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": tc["index"],
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": {"name": tc["name"], "arguments": ""},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    time.sleep(0.006)
                    for arg_chunk in tc["args_chunks"]:
                        send_evt(
                            {
                                "model": "mock-qwen38-next",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": tc["index"],
                                                    "function": {"arguments": arg_chunk},
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                        time.sleep(0.006)

                content_chunks = plan.get("content") or []
                for ct in content_chunks:
                    send_evt(
                        {
                            "model": "mock-qwen38-next",
                            "choices": [{"index": 0, "delta": {"content": ct}, "finish_reason": None}],
                        }
                    )
                    time.sleep(0.006)

                r_toks = max(2, len(reasoning_chunks) * 4)
                a_toks = max(2, (len(content_chunks) + sum(len(t["args_chunks"]) + 1 for t in tool_calls)) * 4)
                send_evt(
                    {
                        "model": "mock-qwen38-next",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                        "usage": {
                            "prompt_tokens": plan["prompt_tokens"],
                            "completion_tokens": r_toks + a_toks,
                            "prompt_tokens_details": {"cached_tokens": plan["cached_tokens"]},
                            "completion_tokens_details": {"reasoning_tokens": r_toks},
                        },
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


# ---------------------------------------------------------------------------
# 1. Dataset Generation & Context Hydration Tests
# ---------------------------------------------------------------------------


def test_prepare_datasets_and_hydration(tmp_path: Path):
    manifest = pad.build_all_datasets(tmp_path, try_hf=False)
    assert manifest["total_samples"] == 65
    assert manifest["tracks"]["coding_agent"]["num_samples"] == 6
    assert manifest["tracks"]["tool_call"]["num_samples"] == 30
    assert manifest["tracks"]["reasoning"]["num_samples"] == 20
    assert manifest["tracks"]["long_context"]["num_samples"] == 9
    assert manifest["tracks"]["long_context"]["target_context_tokens"] == [32768, 65536, 131072]

    # Verify hydration injects every expected needle/fact and hits target length range
    lc_recs = pad.load_dataset_track(tmp_path, "long_context_retrieval.jsonl")
    hyd = pad.hydrate_record_context(lc_recs[0])
    assert 31000 <= hyd["hydrated_context_tokens"] <= 33500
    user_txt = hyd["messages"][-1]["content"]
    for sub in lc_recs[0]["expected"]["required_substrings"]:
        assert sub in user_txt


# ---------------------------------------------------------------------------
# 2. Suite Preset Contract Tests (AGENTS.md Section 3 & 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suite_id,exp_reason,exp_tool",
    [
        ("qwen4_35b", "qwen4", "qwen4"),
        ("qwen38_next", "qwen4", "qwen4"),
        ("dsv41", "deepseek-v41", "deepseekv41"),
    ],
)
def test_suite_presets_enforce_agent_parser_and_bs1_contracts(suite_id, exp_reason, exp_tool):
    cases = eav.build_suite_cases(suite_id)
    assert len(cases) >= 3
    for case in cases:
        args = case["args"]
        assert "--disable-radix-cache" not in args
        assert args[args.index("--reasoning-parser") + 1] == exp_reason
        assert args[args.index("--tool-call-parser") + 1] == exp_tool
        assert args[args.index("--chunked-prefill-size") + 1] == "32768"
        assert args[args.index("--max-running-requests") + 1] == "1"
        assert args[args.index("--cuda-graph-bs-decode") + 1] == "1"


# ---------------------------------------------------------------------------
# 3. Grader Unit Tests (Tool Call JSON, Parallel/Nested/Abstention, Math, Code)
# ---------------------------------------------------------------------------


def test_tool_call_grader_valid_invalid_parallel_nested_and_abstention():
    # Parallel 2-call match (order-insensitive)
    emitted = [
        {"function": {"name": "query_npu_telemetry", "arguments": '{"device_id": 3}'}},
        {"function": {"name": "query_npu_telemetry", "arguments": '{"device_id": 1}'}},
    ]
    exp_parallel = {
        "expected_calls": [
            {"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 1}},
            {"name": "query_npu_telemetry", "required_args": ["device_id"], "arg_values": {"device_id": 3}},
        ]
    }
    res = eav.grade_tool_calls(emitted, exp_parallel)
    assert res["exact_pass"] is True
    assert res["json_parse_valid_rate"] == 1.0

    # Malformed JSON must be detected cleanly
    bad = [{"function": {"name": "get_weather", "arguments": '{"city": "Xi\'an", '}}]
    res_bad = eav.grade_tool_calls(
        bad, {"expected_calls": [{"name": "get_weather", "required_args": ["city"]}]}
    )
    assert res_bad["json_parse_valid_rate"] == 0.0
    assert res_bad["tool_name_match"] is True
    assert res_bad["tool_arg_match"] is False
    assert res_bad["exact_pass"] is False

    # Nested schema values
    nested_call = [
        {
            "function": {
                "name": "create_monitoring_rule",
                "arguments": json.dumps(
                    {
                        "rule_name": "hbm_oom_guard",
                        "metric": "npu_hbm_used_ratio",
                        "threshold": 0.92,
                        "comparison": "gt",
                        "notify": {"channel": "#ascend-oncall", "severity": "critical"},
                    }
                ),
            }
        }
    ]
    exp_nested = {
        "expected_calls": [
            {
                "name": "create_monitoring_rule",
                "required_args": ["rule_name", "metric", "threshold", "comparison", "notify"],
                "arg_values": {"threshold": 0.92, "comparison": "gt"},
                "nested_values": {"notify.channel": "#ascend-oncall", "notify.severity": "critical"},
            }
        ]
    }
    assert eav.grade_tool_calls(nested_call, exp_nested)["exact_pass"] is True

    # Abstention (must emit 0 calls)
    assert eav.grade_tool_calls([], {"expected_calls": [], "expect_no_tool_call": True})["exact_pass"] is True
    assert eav.grade_tool_calls(emitted, {"expected_calls": [], "expect_no_tool_call": True})["exact_pass"] is False


def test_reasoning_grader_math_and_python_unit_tests():
    # Boxed int extraction
    g_ok = eav.grade_reasoning("Final answer: \\boxed{78}", "thinking...", {"type": "boxed_int", "answer": "78"})
    assert g_ok["exact_pass"] is True
    g_wrong = eav.grade_reasoning("Answer: \\boxed{58}", "", {"type": "boxed_int", "answer": "78"})
    assert g_wrong["exact_pass"] is False

    # Isolated Python unit test execution (pass & fail)
    code_ok = (
        "Here is the solution:\n```python\n"
        "import bisect\n"
        "def lis_length(nums):\n"
        "    tails = []\n"
        "    for x in nums:\n"
        "        i = bisect.bisect_left(tails, x)\n"
        "        if i == len(tails): tails.append(x)\n"
        "        else: tails[i] = x\n"
        "    return len(tails)\n"
        "```\n"
    )
    exp_code = {
        "type": "python_unit_tests",
        "function_name": "lis_length",
        "tests": [
            {"args": [[10, 9, 2, 5, 3, 7, 101, 18]], "expected": 4},
            {"args": [[]], "expected": 0},
        ],
    }
    assert eav.grade_reasoning(code_ok, "", exp_code)["exact_pass"] is True
    assert eav.grade_reasoning("```python\ndef lis_length(nums): return 1\n```", "", exp_code)["exact_pass"] is False


# ---------------------------------------------------------------------------
# 4. End-to-End Mock SSE Streaming + Trace Parsing + CLI --url Mode
# ---------------------------------------------------------------------------


def test_end_to_end_mock_sse_harness_all_four_tracks(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    pad.build_all_datasets(dataset_dir, try_hf=False)

    # Create a synthetic adaptive spec trace file to verify telemetry parsing
    trace_file = tmp_path / "mock.spec_trace.jsonl"
    trace_rows = [
        {"current_steps": 3, "next_steps": 3, "switched": False, "cache_hit_rate": 0.32, "batch_mean_accept": 2.0, "ema_alpha_geom": 0.78, "observed_step_ms": 62.5},
        {"current_steps": 3, "next_steps": 0, "switched": True, "cache_hit_rate": 0.35, "batch_mean_accept": 0.0, "ema_alpha_geom": 0.34, "observed_step_ms": 65.0},
        {"current_steps": 0, "next_steps": 0, "switched": False, "cache_hit_rate": 0.38, "batch_mean_accept": 0.0, "ema_alpha_geom": 0.34, "observed_step_ms": 36.5},
        {"current_steps": 0, "next_steps": 3, "switched": True, "cache_hit_rate": 0.41, "batch_mean_accept": 1.0, "ema_alpha_geom": 0.85, "observed_step_ms": 48.0},
    ]
    trace_file.write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")

    out_json = tmp_path / "eval_out.json"
    srv = _MockOpenAIServer()
    url = srv.start()
    try:
        rc = eav.main(
            [
                "--suite",
                "qwen38_next",
                "--url",
                url,
                "--dataset-dir",
                str(dataset_dir),
                "--trace-path",
                str(trace_file),
                "--tracks",
                "long_context",
                "coding_agent",
                "reasoning",
                "tool_call",
                "--max-samples-per-track",
                "1",
                "--no-tokenizer",
                "--output",
                str(out_json),
            ]
        )
        assert rc == 0
    finally:
        srv.stop()

    # Verify ONLY /v1/chat/completions and /flush_cache were hit (never /generate!)
    paths = [r["path"] for r in srv.requests_log]
    assert all(p == "/v1/chat/completions" or p.startswith("/flush_cache") for p in paths)
    # 1 flush for long_context + 1 flush before Turn 1 of coding_agent (NOT between turns 2 & 3!)
    assert srv.flush_count == 2

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(saved) == 1
    case = saved[0]
    assert case["status"] == "completed"
    assert case["model"] == "mock-qwen38-next"

    # Check adaptive trace summary
    tr = case["adaptive_trace_overall"]
    assert tr["records"] == 4
    assert tr["switches"] == 2
    assert tr["steps_seen"] == [0, 3]
    assert tr["cache_hit_rate_max"] == 0.41

    # Track 1: long_context (cold prefill + retrieval exact pass + separate reasoning/answer TPOT)
    lc = case["tracks"]["long_context"]
    assert lc["summary"]["exact_pass_rate"] == 1.0
    lc_m = lc["samples"][0]["metrics"]
    assert lc_m["ttft_s"] > 0.0
    assert lc_m["prefill_tok_s"] > 0.0
    assert lc_m["decode_tok_s"] > 0.0
    assert lc_m["reasoning_tpot_ms"] is not None and lc_m["reasoning_tpot_ms"] > 0.0
    assert lc_m["answer_tpot_ms"] is not None and lc_m["answer_tpot_ms"] > 0.0

    # Track 2: coding_agent (3 turns, Radix KV cached_tokens > 0 on turns 2 & 3, all 3 tool calls pass!)
    ca = case["tracks"]["coding_agent"]
    assert ca["summary"]["num_turns"] == 3
    assert ca["summary"]["tool_json_parse_valid_rate"] == 1.0
    assert ca["summary"]["tool_exact_pass_rate"] == 1.0
    assert ca["summary"]["radix_cached_tokens_mean"] > 30000.0

    # Track 3: reasoning (math \boxed{78} passes)
    rs = case["tracks"]["reasoning"]
    assert rs["summary"]["exact_pass_rate"] == 1.0

    # Track 4: tool_call (BFCL get_weather passes with 100% JSON valid + args match)
    tc = case["tracks"]["tool_call"]
    assert tc["summary"]["tool_json_parse_valid_rate"] == 1.0
    assert tc["summary"]["tool_name_accuracy"] == 1.0
    assert tc["summary"]["exact_pass_rate"] == 1.0
