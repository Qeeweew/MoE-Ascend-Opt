# 文档入口

当前重点为 DeepSeek V4.1 CPU offload。原始实验输出放忽略的 `runs/`。

| 内容 | 入口 |
|---|---|
| 安装、构建、启动与配置 | [部署](deepseek_v41.md) |
| CPU 源码布局、独立构建和测试 | [CPU 工程](../cpu_moe/README.md) |
| HTTP 冒烟、基准、profile 与离线测试入口 | [脚本](../scripts/README.md) |
| 重构边界与当前验证 | [CPU offload 重构](design/cpu_offload_refactor.md) |
| MXFP4 完整 CPU MoE / NUMA TP / Graph | [CPU MoE](mxfp4_cpu_moe.md) |
| QuaRot G32 的 ARM 内核、INT8 prefill 与实测 | [G32 CPU MoE](quarot_cpu_moe.md) |
| MXFP4 GEMM 数值合同 | [CPU GEMM](mxfp4_cpu_gemm.md) |
| streaming prefill 数值、内存与历史性能 | [NPU prefill](mxfp4_prefill.md) |
| NUMA 读取带宽 | [带宽](numa_read_bandwidth.md) |
| 旧构建下的 CPU decode / DSpark 对照 | [历史性能](deepseek_v41_decode_performance.md) |

通用NPU后端的部署、算子资格和八卡测量由SGLang分支文档维护。
历史性能不能直接作为重构后W8A16服务的性能承诺。
