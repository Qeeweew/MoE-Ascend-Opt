# 运行工具

所有命令从仓库根目录运行。Python 客户端使用 `python -m`，使跨目录共享模块的
导入路径固定；原始结果写入本地忽略的 `runs/`。

| 目录 | 用途 |
|---|---|
| 当前目录 | 单 NPU 启动、启动前检查和 HTTP 冒烟 |
| `benchmarks/` | decode、prefill、两轮对话基准及共享客户端工具 |
| `profiling/` | DSpark profile 采集、trace/事件分析和历史报告 |
| `tests/` | profile 分析器的离线单元测试 |

HTTP 冒烟覆盖原生生成、前缀 replay、Chat Completions，以及 `/v1/responses` 的
非流式和 SSE 流式输出。启动前检查会验证 Responses handler 的依赖能否导入。

```bash
# 检查或启动：显式选择物理 NPU；默认保留 Graph、DSpark、CED 和 Radix。
ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh

# 对已经运行的服务发请求。
python -m scripts.smoke_cpu_offload --help
python -m scripts.benchmarks.benchmark_dsv41_decode --help
python -m scripts.benchmarks.benchmark_dsv41_prefill --help
# 真实专家 A/B，支持 910B streaming、CPU callback 和均匀或偏斜路由
python -m scripts.benchmarks.benchmark_streamed_experts --help
python -m scripts.benchmarks.benchmark_dsv41_mtbench --help

# Profile 采集与离线分析；采集的性能不能用作吞吐基准。
python -m scripts.profiling.profile_dsv41_decode --help
python -m scripts.profiling.analyze_dsv41_decode_profile --help
python -m scripts.profiling.report_dsv41_decode_profile --help
python -m unittest scripts.tests.test_decode_profile_analysis
```

`report_dsv41_decode_profile` 用于历史八卡测量汇总，仍要求八个 rank；
单卡 CPU offload 的 trace/事件使用 `analyze_dsv41_decode_profile` 分析。
CPU 微基准放在 [`cpu_moe/benchmarks/`](../cpu_moe/benchmarks/)，
当前服务配置见[部署](../docs/deepseek_v41.md)。
