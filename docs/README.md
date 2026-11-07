# 文档

文档只保存当前用法、接口合同、设计与可复核的验收结论。原始 JSON、JSONL、CSV、
profiler trace、调试转储、优化过程记录和逐次实验日志放在本地忽略的 `runs/`，不提交到文档区。

| 内容 | 入口 |
|---|---|
| DeepSeek V4.1 / 910B 部署、CED 开关和性能口径 | [部署指南](deepseek_v41.md) |
| Attention DP8/TP1（兼容DP4/TP2）+ MoE EP8、DSpark、共享 Engram | [八卡部署与验收](deepseek_v41_dp8_tp8.md) |
| 相同八卡/EP8下DP4与DP8的decode、并发prefill和kernel profile | [拓扑性能对照](deepseek_v41_dp4_dp8_performance.md) |
| 16K输入、batch1–64的target/draft延迟、算子瓶颈与准入边界 | [八卡decode profiling](deepseek_v41_decode16k_profile.md) |
| 框架与纯Ascend C算子优化、累计收益、roofline/PMU及单算子prefill验收 | [Decode优化实施](deepseek_v41_decode_optimization.md) |
| DP8/EP8 grouped GEMM 阶段复用、本地路由缩容、CUDA/DeepEP 对照与显存实测 | [MoE 显存优化](design/deepseek_v41_ep8_moe_memory.md) |
| DSpark开关、decode延迟与CPU MoE带宽实测 | [Decode对照](deepseek_v41_decode_performance.md) |
| CED 与 encoder replay 合同 | [Prefill 设计](design/deepseek_v41_prefill_optimizations.md) |
| DP4/TP2 + EP8 bounded replay 实施与验收 | [多卡方案](design/deepseek_v41_dp4_bounded_replay.md) |
| SGLang 补丁包架构与参数 | [包架构](../moe_ascend_npu/docs/architecture.md) |
| MXFP4 CPU 专家计算与 NUMA TP | [CPU MoE](mxfp4_cpu_moe.md) |
| MXFP4 NPU 流式 prefill、内存和性能 | [NPU prefill](../deepseek_v4_1_kernels/docs/mxfp4_prefill.md) |
| AscendFlow MXFP4×FP16 grouped GEMM、EP/TP与局部SGLang接口 | [Grouped GEMM](../deepseek_v4_1_kernels/docs/mxfp4_grouped_gemm.md) |
| AscendFlow INT4 group32×FP16 独立 GEMM 与 msprof 对照 | [INT4 GEMM](../deepseek_v4_1_kernels/docs/int4_gemm.md) |
| INT4/MXFP4 grouped GEMM 权重读取带宽、TP8本地尺寸与PMU | [Grouped权重带宽](../deepseek_v4_1_kernels/docs/int4_grouped_gemm.md) |
| Ascend C MXFP4/INT4 group32 grouped GEMM、设备调度与Graph | [原生 Grouped GEMM](../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md) |
| MXFP4 × INT8 GEMM 数值语义 | [CPU GEMM](mxfp4_cpu_gemm.md) |
| Kunpeng NUMA 读取带宽 | [带宽测量](numa_read_bandwidth.md) |
| Qwen3 动态专家缓存 | [缓存设计](design/dynamic_offload.md) |
| V4.1 独立算子状态与合同 | [算子状态](../deepseek_v4_1_kernels/OPERATOR_STATUS.md) |
| 独立算子构建与测试入口 | [构建](../deepseek_v4_1_kernels/docs/build.md)、[测试](../deepseek_v4_1_kernels/tests/README.md) |

本机历史实验已归档到 `deepseek_v4_1_kernels/runs/documentation_archive/20261027/`。
后续原始验证输出统一放在该组件的 `runs/`，构建产物放在 `build/`；两者均由 Git 忽略。
