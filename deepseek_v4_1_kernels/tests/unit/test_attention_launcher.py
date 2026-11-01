"""Exercise the real launcher argument construction without loading a device."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("dp,ep,dspark", [(8, 1, 0), (4, 1, 0), (2, 1, 0), (8, 8, 1), (4, 8, 1)])
@pytest.mark.parametrize("requests", [64, 65, 512])
def test_attention_topology_graph_capacity(tmp_path, dp, ep, dspark, requests):
    environment = tmp_path / "cann.sh"
    environment.write_text("")
    library = tmp_path / "libdsv41_kernels.so"
    library.touch()
    recorder = tmp_path / "python"
    recorder.write_text(
        "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    recorder.chmod(0o755)
    env = dict(
        os.environ,
        DSV41_CANN_ENV=str(environment),
        DSV41_PYTHON=str(recorder),
        DSV41_NATIVE_DIR=str(tmp_path),
        DSV41_ATTN_DP_SIZE=str(dp),
        DSV41_MOE_EP_SIZE=str(ep),
        DSV41_ENABLE_DSPARK=str(dspark),
        DSV41_MAX_RUNNING_REQUESTS=str(requests),
    )
    # Do not inherit a manual tuning override into this default-policy test.
    env.pop("DSV41_PREFILL_CHUNK_SIZE", None)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/serve_dsv41_dp8_tp8.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    command = json.loads(result.stdout.splitlines()[-1])
    assert command[:2] == ["-m", "sglang.launch_server"]
    for flag, value in (
        ("--tp-size", 8),
        ("--attn-dp-size", dp),
        ("--dp-size", 1),
        ("--ep-size", ep),
        ("--chunked-prefill-size", 8192 * dp),
    ):
        assert command[command.index(flag) + 1] == str(value)
    start = command.index("--cuda-graph-bs-decode") + 1
    end = next(i for i in range(start, len(command)) if command[i].startswith("--"))
    buckets = [int(x) for x in command[start:end]]
    tp = 8 // dp
    assert min(buckets) == tp and all(x % tp == 0 for x in buckets)
    assert max(buckets) >= (requests + dp - 1) // dp
    assert "--disable-cuda-graph" not in command
    if dspark:
        assert command[command.index("--speculative-algorithm") + 1] == "DSPARK"
        assert "--enable-dp-lm-head" in command
    else:
        assert "--speculative-algorithm" not in command
