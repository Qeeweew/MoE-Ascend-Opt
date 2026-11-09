# DeepSeek V4.1 / Ascend 910B kernels

面向 `/mnt/models/DeepSeek-V4.1-Flash-1017` 的独立算子库，目标设备为910B3。
AICore统一使用DeepJIT、裸Ascend C API、静态资源与显式事件；AICPU metadata暂留AOT。
通过 `moe_ascend_npu/patches/` 接入官方SGLang，不修改SGLang或sgl-kernel-npu源码。

| 接口 / 组件 | 用途 |
|---|---|
| WindowAttention / SparseAttention / DraftAttention | BF16 SWA、C1/C2联合sink softmax、分页draft非因果attention |
| RMSNorm / ClippedSwiGLU / PackedClippedSwiGLU | FP32统计/中间计算，BF16或FP16 handoff |
| DenseProjection / WoAProjection / MHC | BF16投影、分组wo_a、mHC pre/post/head |
| W8A8Group | target/draft dense及shared，G256 INT8 Cube、BF16输入/输出 |
| QLIPlan / PositionQuant | INT8 QK、TopK512、candidate复用、RoPE与cache量化/搬运 |
| ProjectedCompressor / CompressorState | C1/C2 pool/norm、even RoPE anchor、accepted-prefix状态提交 |
| EngramTable / HostBuffer / EngramOps | 注册host压缩表读取、FP8/E8M0解码、hash/history/gate |
| NativeGroupedGemm / MXFP4LocalExperts | 压缩MXFP4/INT4 grouped GEMM、紧凑metadata、双GMM与SwiGLU组合 |
| MXFP4WeightPacker / FP8Weight | 启动期压缩权重repack与有界FP8→BF16解码 |
| Router / MoERoutes / CED / DraftPageMetadata / DSparkSchedule | 路由、请求尾窗、页表与verify预算 |

CMake仅构建host扩展和AICPU。导入包不编译；构造或bind/prepare按实际几何准备device入口，
Graph捕获前预热，热路径和replay不编译。发布库与device源快照均不可覆盖。
生产包已移除旧AscendFlow DSL、构建缓存和弃用单专家/AF grouped GEMM接口；
历史性能基线保存在任务产物中，独立编译器worktree不属于本包。

从仓库根目录执行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --output deepseek_v4_1_kernels/build/native --jobs 2
bash scripts/serve_dsv41_8npu.sh --check-only
bash scripts/serve_dsv41_8npu.sh
```

主attention/KV为BF16，Indexer K为INT8，Engram主机表保留压缩存储；
shared在NPU，默认W8A8 G256。CPU routed MoE保留压缩MXFP4×INT8/NUMA TP合同。

[代码标准](native/CONVENTIONS.md)、[构建与缓存](docs/build.md)、
[代码结构](docs/code_layout.md)、[测试入口](tests/README.md)。
本轮逐kernel性能见[完整汇总](docs/native_performance_summary.md)，产物与验证范围见
[重构验收](docs/native_refactor_validation.md)及[算子状态](OPERATOR_STATUS.md)。
框架部署见[部署指南](../docs/deepseek_v41.md)。独立算子通过不能推断完整模型质量、
跨batch一致性或完整推理性能通过；原始日志和实验数据放忽略的 `runs/`。
