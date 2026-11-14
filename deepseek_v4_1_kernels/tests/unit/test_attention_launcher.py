"""Exercise the real launcher argument construction without loading a device."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def launcher(tmp_path):
    environment = tmp_path / "cann.sh"
    environment.write_text("")
    library = tmp_path / "libdsv41_kernels.so"
    library.touch()
    recorder = tmp_path / "python"
    recorder.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "print(json.dumps(sys.argv[1:]))\n"
        "keys = ('MOE_DSV41_NPU_EXPERTS', 'MOE_DSV41_MOE_SP', 'MOE_DSV41_W8A16', 'TASK_QUEUE_ENABLE')\n"
        "print(json.dumps({k: os.getenv(k) for k in keys}), file=sys.stderr)\n"
    )
    recorder.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_")}
    env.update(
        DSV41_CANN_ENV=str(environment),
        DSV41_PYTHON=str(recorder),
        DSV41_NATIVE_DIR=str(tmp_path),
    )

    def launch(script, *arguments, **overrides):
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / script), *arguments],
            env={**env, **{k: str(v) for k, v in overrides.items()}},
            capture_output=True,
            text=True,
            check=True,
        )

    return launch


@pytest.mark.parametrize(
    "dp,ep,dspark", [(8, 1, 0), (4, 1, 0), (2, 1, 0), (8, 8, 1), (4, 8, 1)]
)
@pytest.mark.parametrize("requests", [64, 65, 512])
def test_attention_topology_graph_capacity(launcher, dp, ep, dspark, requests):
    result = launcher(
        "serve_dsv41_8npu.sh",
        DSV41_ATTN_DP_SIZE=dp,
        DSV41_MOE_EP_SIZE=ep,
        DSV41_ENABLE_DSPARK=dspark,
        DSV41_MAX_RUNNING_REQUESTS=requests,
    )
    command = json.loads(result.stdout.splitlines()[-1])
    assert command[:2] == ["-m", "sglang.launch_server"]
    for flag, value in (
        ("--tp-size", 8),
        ("--attn-dp-size", dp),
        ("--dp-size", 1),
        ("--ep-size", ep),
        (
            "--chunked-prefill-size",
            32768 if dspark and ep == 8 else 8192 * dp,
        ),
    ):
        assert command[command.index(flag) + 1] == str(value)
    start = command.index("--cuda-graph-bs-decode") + 1
    end = next(i for i in range(start, len(command)) if command[i].startswith("--"))
    buckets = [int(x) for x in command[start:end]]
    tp = 8 // dp
    step = 1 if dspark and dp == 4 and ep == 8 else tp
    assert buckets == list(range(step, max(buckets) + 1, step))
    assert max(buckets) >= (requests + dp - 1) // dp
    assert "--disable-cuda-graph" not in command
    if dp in (4, 8) and ep == 8:
        assert "--enable-decoder-swa-bounded-replay" in command
        assert "--enable-encoder-swa-bounded-replay" in command
    if dspark:
        assert command[command.index("--speculative-algorithm") + 1] == "DSPARK"
        assert "--enable-dp-lm-head" in command
    else:
        assert "--speculative-algorithm" not in command


def test_command_line_request_override_extends_graph(launcher):
    result = launcher("serve_dsv41_8npu.sh", "--max-running-requests", "128")
    command = json.loads(result.stdout.splitlines()[-1])
    start = command.index("--cuda-graph-bs-decode") + 1
    end = next(i for i in range(start, len(command)) if command[i].startswith("--"))
    assert int(command[end - 1]) == 16


def test_disabling_moe_sp_retains_aligned_graph_buckets(launcher):
    result = launcher("serve_dsv41_8npu.sh", DSV41_ATTN_DP_SIZE=4, MOE_DSV41_MOE_SP=0)
    command = json.loads(result.stdout.splitlines()[-1])
    start = command.index("--cuda-graph-bs-decode") + 1
    assert command[start : start + 8] == [str(n) for n in range(2, 17, 2)]


@pytest.mark.parametrize("dp", [4, 8])
def test_default_prefill_budget_keeps_both_bounded_modes_and_graph(launcher, dp):
    result = launcher("serve_dsv41_8npu.sh", DSV41_ATTN_DP_SIZE=dp)
    command = json.loads(result.stdout.splitlines()[-1])
    assert command[command.index("--attn-dp-size") + 1] == str(dp)
    assert command[command.index("--ep-size") + 1] == "8"
    assert "--enable-decoder-swa-bounded-replay" in command
    assert "--enable-encoder-swa-bounded-replay" in command
    assert "--disable-cuda-graph" not in command
    assert "--max-total-tokens" not in command
    assert command[command.index("--chunked-prefill-size") + 1] == "32768"
    assert command[command.index("--mem-fraction-static") + 1] == "0.88"


@pytest.mark.parametrize("dp", [4, 8])
def test_explicit_global_prefill_budget_overrides_topology_default(launcher, dp):
    result = launcher(
        "serve_dsv41_8npu.sh",
        DSV41_ATTN_DP_SIZE=dp,
        DSV41_PREFILL_CHUNK_SIZE=16384,
    )
    command = json.loads(result.stdout.splitlines()[-1])
    assert command[command.index("--chunked-prefill-size") + 1] == "16384"


def test_single_card_profile(launcher):
    result = launcher(
        "serve_dsv41_cpu_offload.sh",
        "--max-running-requests=12",
        "--port",
        "31090",
        MOE_DSV41_NPU_EXPERTS=1,
        MOE_DSV41_MOE_SP=1,
    )
    command = json.loads(result.stdout.splitlines()[-1])
    start = command.index("--cuda-graph-bs-decode") + 1
    assert command[start : start + 12] == [str(n) for n in range(1, 13)]
    assert "--enable-moe-offload" in command
    assert command[command.index("--moe-offload-quant-type") + 1] == "mxfp4"
    assert command[command.index("--tp-size") + 1] == "1"
    assert "--enable-decoder-swa-bounded-replay" in command
    assert "--enable-encoder-swa-bounded-replay" in command
    assert command[-2:] == ["--port", "31090"]
    environment = json.loads(result.stderr.splitlines()[-1])
    assert environment["MOE_DSV41_NPU_EXPERTS"] == "0"
    assert environment["MOE_DSV41_MOE_SP"] == "0"
    assert environment["MOE_DSV41_W8A16"] == "1"
    assert environment["TASK_QUEUE_ENABLE"] == "0"


@pytest.mark.parametrize(
    "script", ["serve_dsv41_cpu_offload.sh", "serve_dsv41_8npu.sh"]
)
def test_check_only_after_override_does_not_launch(launcher, script):
    result = launcher(script, "--port", "31090", "--check-only")
    commands = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(commands) == 1
    assert commands[0][0] == "scripts/check_dsv41.py"
