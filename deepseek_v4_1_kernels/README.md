# DeepSeek V4.1 / Ascend 910B kernels

面向 `/mnt/models/DeepSeek-V4.1-Flash-1017` 的独立算子库，验证平台为 910B3。
源码在本目录；不并入 `moe_ascend_npu/`，不修改 SGLang / sgl-kernel-npu。
独立算子及SGLang补丁已接通，完整范围与逐项验收状态见
[算子清单](OPERATOR_STATUS.md)。

| 接口 | 实现与用途 |
|---|---|
| `ops.WindowAttention / SparseAttention` | AscendFlow，BF16 C0/SWA、C1/C2 联合 sink softmax |
| `ops.DraftWindow / DraftAttention` | AscendFlow，BF16分页gather与DSpark整块非因果窗口 |
| `ops.RMSNorm / ClippedSwiGLU` | AscendFlow，FP32 统计/中间计算、BF16 handoff |
| `ops.projection.DenseProjection / WoAProjection / SharedMLP` | AscendFlow，BF16 dense、分组 wo_a、shared MLP |
| `ops.mhc.MHC` | AscendFlow projection/combine/post + Ascend C Sinkhorn，V4.1 delayed pre |
| `ops.qli.QLIPlan` | Ascend C，INT8 QK / TopK512 / candidate source-consumer |
| `ops.position_quant.PositionQuant` | Ascend C，尾64维 RoPE、Q/K INT8量化、稳定地址 cache scatter |
| `ops.compressor.ProjectedCompressor` | Ascend C，C1/C2 norm/pool、even RoPE anchor、accepted-prefix commit |
| `ops.engram.EngramTable / HostBuffer` | Ascend C，实际注册 host 读取、FP8/E8M0 命中行解码 |
| `ops.engram_ops.EngramOps` | Ascend C，精确整数 hash、history commit、original-basis gate |
| `ops.fp8_weight.FP8Weight` | Ascend C，checkpoint 32×32 E8M0 block scale → BF16、有界加载 |
| `ops.router.Router / ced.CED` | Ascend C，sqrtsoftplus router、CED metadata / typed row movement |
| `ops.dspark_schedule.DSparkSchedule` | Ascend C，FP32 survival与verify预算排序，替代AiCPU链 |
| `ops.MXFP4GroupedGemm / MXFP4LocalExperts` | AscendFlow FP16 routed GMM/融合FP32 SwiGLU；router直接metadata，up/down共用；[合同](docs/mxfp4_grouped_gemm.md) |

CMake通过CANN原生ASC目标增量构建，并统一发布Torch-NPU扩展
`build/native/libdsv41_kernels.so`。Python调用`torch.ops.dsv41`；AscendFlow
按入口/shape保留专门化产物，由同一个扩展管理加载、stream和workspace。模型尺寸集中在
`config.py`，由host或builder传入kernel；设备tile与压缩存储常量留在算法内。

构建显式离线执行，import/forward 不编译、不安装、不注入补丁：

```bash
python -m deepseek_v4_1_kernels.build --jobs 2
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build --backend ascendflow --jobs 2
```

[代码结构](docs/code_layout.md)和[测试入口](tests/README.md)说明模块边界与分组验收。
[构建说明](docs/build.md)说明独立环境、增量缓存、shape 特化、300秒构建限制和不可覆盖产物。
各算子的接口、参考语义、数值资格和性能记录分别位于 `docs/`；不能从单算子通过推断模型可用。

attention DSL 均在 `ascendflow_ops/`：`sparse_attention.py` 与 `attention_gather.py`
包含从 AscendFlow 复制的 C1/C2 实现及其 helper；普通 C0 与 draft SWA 合并在 `swa.py`，
共用 sink softmax 和输出归一化。构建不依赖编译器的 examples 目录。

主 attention KV 为 BF16，Indexer K 为 INT8；Engram 保留主机 FP8 压缩表，命中行解码 BF16；
shared experts 为 NPU BF16；其他 FP8 计算以 BF16 替代，必要 FP32 统计与状态保留。
CPU routed MoE 保持原有压缩 MXFP4×INT8 / NUMA TP 合同。

Engram 实际 2.06 GiB host 表已读通；6 token / 144 随机行的 device task 约12.6µs，
HBM 对照约5.5µs。完整188.8 GiB注册容量、与 CPU MoE 的组合竞争仍待最终部署验证。
mHC已统一使用FP32 Cube/AIV投影；其FP32搬运、Sinkhorn/post，以及大M dense/wo_a
和大请求数verify预算排名仍需进一步性能调优。

SGLang BF16 loader/cache owner、CED eager prefill、DSpark与target/draft Graph已接通，
并通过短请求、Radix及CED对照。任务质量、跨batch数值一致性和encoder replay仍待完成。
当前部署见[部署指南](../docs/deepseek_v41.md)，执行安排见[实施方案](IMPLEMENTATION_PLAN.md)，模型与参考身份见
固定 checkpoint 的 safetensors header 审计（原始快照在本地 `runs/`）。

验证结论见[算子状态](OPERATOR_STATUS.md)；原始实验数据保存在本地`runs/`。
