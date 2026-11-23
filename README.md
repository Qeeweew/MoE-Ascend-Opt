# MoE-Ascend-Opt

DeepSeek V4.1 / Ascend 910B + Kunpeng 的 **CPU MoE offload** 工程。
专家权重以 MXFP4 或 QuaRot INT4 G32 压缩保存在 CPU，decode/verify 由 NUMA CPU 引擎计算，
大 eager prefill 可将活跃压缩专家流式送入 NPU。

NPU 模型适配统一使用 `../dsv4.1-npu-opt/sglang/`：attention、Engram、KV、
CED、DSpark、Router 和 W8A16 dense/shared 不再在本仓库维护副本。
旧 Qwen/Minimax、Q4_0/Q8_0、动态专家缓存与 W4A16 MoE 已移除，可从 Git 历史恢复。

```bash
# 在当前 NPU 环境替换 SGLang，不改动配套 Torch/CANN wheel。
python -m pip install -e ../dsv4.1-npu-opt/sglang/python --no-deps --no-build-isolation
python -m pip install -e moe_ascend_npu --no-deps --no-build-isolation
python -m pip install blake3 deepseek-recipe==0.2.0
python -m pip install --no-deps openai==2.8.0

# 分别构建 CPU 引擎、SGLang NPU 后端、offload prefill 补充组件。
python cpu_moe/build.py
python -m sglang.srt.hardware_backend.npu.dsv41.kernels.build \
  --output ../dsv4.1-npu-opt/sglang/build/dsv41 --jobs 2
python -m moe_ascend_npu.build

ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh
```

通过 SGLang 原生插件 entry point 显式接入，不安装自动补丁 `.pth` 或 import hook。
NPU Graph、Radix、CED、encoder replay 和 DSpark 默认开启。模型 TP/EP/attention DP=1；
CPU 内部 NUMA TP 默认4，各节点20个计算 worker，与模型 TP 独立。

| 目录 | 职责 |
|---|---|
| `cpu_moe/src/core/` | 压缩权重/repack、NEON GEMM、完整 CPU MoE 与 NUMA 线程池 |
| `cpu_moe/src/bindings/`、`src/bridge/` | Torch 绑定与 NPU callback；构建入口见 [CPU 工程](cpu_moe/README.md) |
| `cpu_moe/tests/`、`benchmarks/` | CPU 独立参考、桥接验收与微基准 |
| `moe_ascend_npu/src/moe_ascend_npu/integrations/` | SGLang 插件、checkpoint 接入、shared/routed 调度 |
| `moe_ascend_npu/src/moe_ascend_npu/offload/` | Graph/eager context、streaming prefill、pinned NUMA memory |
| `moe_ascend_npu/native/mxfp4_prefill/` | 唯一保留的 NPU 补充组件，使用独立 `moe_offload` namespace |
| `scripts/` | 单卡启动、检查与 HTTP 冒烟；[工具入口](scripts/README.md) |
| `scripts/benchmarks/`、`profiling/` | 性能客户端、profile 采集与离线分析 |
| `docs/` | 用法、数值合同、验收边界 |

部署见 [docs/deepseek_v41.md](docs/deepseek_v41.md)，
重构边界与验证状态见 [重构记录](docs/design/cpu_offload_refactor.md)。
算子/Graph 正确性不能代替完整任务质量、跨 batch 一致性或长上下文验收。
