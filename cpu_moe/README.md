# 压缩 CPU MoE

DeepSeek V4.1 的 MXFP4 和 QuaRot H32 INT4 G32 CPU 专家引擎。G32 的调用、存储及基准见[ARM 实现](../docs/quarot_cpu_moe.md)。Python 扩展名保留 `nanovllm_ext`；
SGLang 接入与 streaming prefill 位于相邻的 `moe_ascend_npu/`。

| 目录 | 职责 |
|---|---|
| `src/core/` | 无 Torch/NPU 依赖的 NEON GEMM、压缩权重 repack、完整 MoE 与 NUMA worker |
| `src/bindings/` | Torch 自定义类、tensor 检查与导出接口 |
| `src/bridge/` | NPU stream callback、固定地址输入输出与异步任务协调 |
| `tests/` | 独立数值参考、真实 checkpoint、SGLang 与 NPU Graph 验收 |
| `benchmarks/` | GEMM、MoE、repack 和 NUMA 读取微基准 |
| `build/` | 本地忽略的 workspace、不可覆盖的 `versions/` 和 `current` 指针 |

以下命令从仓库根目录运行：

```bash
python cpu_moe/build.py --jobs 2
python cpu_moe/build.py --cpu-only --output cpu_moe/build/cpu-only --jobs 2
bash cpu_moe/tests/run_mxfp4.sh
bash cpu_moe/tests/run_mxfp4.sh --benchmark 0

LIBRARY=$(readlink -e cpu_moe/build/cpu/current/nanovllm_ext*.so)
NANOVLLM_TP_THREADS_PER_NODE=2 \
  python cpu_moe/tests/test_mxfp4_moe.py --library "$LIBRARY"
python -m cpu_moe.benchmarks.benchmark_mxfp4_repack \
  --library "$LIBRARY" --experts 16 --workers 20 \
  --report runs/repack/report.json
```

`NANOVLLM_BUILD_NPU=0` 也可用于 `setup.py`/pip 构建。CPU-only 扩展没有 NPU callback，
不能用作服务桥接。构建目录与测试输出分开，不覆盖已发布或已加载的库。

完整服务与联合验收见[部署](../docs/deepseek_v41.md)和
[CPU MoE 合同](../docs/mxfp4_cpu_moe.md)。性能报告须说明 NUMA、worker、CPU TP、
路由复用和计时范围；不将有效权重带宽称为物理 DRAM 流量。
