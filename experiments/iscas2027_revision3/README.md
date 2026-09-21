# AKMoE: ISCAS experiment code

The tested implementation is in [`overlay/moe_ascend_npu`](overlay/moe_ascend_npu); it extends SGLang without editing its source. This is the MiniMax-M2.5 configuration with four NUMA nodes and concurrency 1/4/8.

| Material | Location |
|---|---|
| Controller and graph integration | [`overlay/moe_ascend_npu/revision_policy.py`](overlay/moe_ascend_npu/revision_policy.py), [`patches/`](overlay/moe_ascend_npu/patches/) |
| Trial results | [`results/formal_cells.csv`](results/formal_cells.csv), [`results/formal_summary.json`](results/formal_summary.json) |
| Parameters and runtime identities | [`formal_protocol/manifest.json`](formal_protocol/manifest.json), [`runtime_identity/identity.json`](runtime_identity/identity.json) |
| Full raw records, profiler traces and tested extensions | [Release assets](https://github.com/Qeeweew/MoE-Ascend-Opt/releases/tag/iscas2027-v3) |

Download and extract `akmoe-iscas2027-evidence.zip` at the repository root. On an already configured Ascend–Kunpeng installation, use `PYTHONPATH=experiments/iscas2027_revision3/overlay` to select the tested package; the service entry point is [`serve.sh`](serve.sh). Requirements: CANN 9.0.0, PyTorch/torch_npu 2.10.0, SGLang and the MiniMax INT4 checkpoint. Model weights are not redistributed.

To audit the supplied results without an NPU (Python + NumPy):

```bash
python experiments/iscas2027_revision3/verify_evidence.py --experiment experiments/iscas2027_revision3
python experiments/iscas2027_revision3/analyze_formal.py
```

The frozen runners preserve the original measurement paths; create a fresh run directory and manifest for new measurements. The release retains all 27 formal cells, including the updates-disabled control, and separates development, timing, quality and profiler runs. Historical microbenchmarks are under `experiments/iscas2027`.

The SGLang installation snapshot was collected after measurement, and the checkpoint has no recorded immutable weight revision. The supplied CPU extension is the measured binary; rebuilding the historical CPU source is not claimed to reproduce that binary. Kernel sources remain in the repository's `Int8-gemm/` and `moe_ascend_npu/` directories.
