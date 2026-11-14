# DeepSeek V4.1：16K 输入、DP8/EP8 decode profiling（2026-11-14 最新采集）

本页保留原文件名，全部测量更新为统一 INT32 routing 接入后的新采样。物理 NPU0–7，8×Ascend 910B3、Kunpeng CPU；CANN 9.1.0、Torch 2.10.0 / torch-npu 2.10.0.post6、SGLang 0.5.22。主指标为一次 draft forward + 一次 target forward 的设备延迟，不按接受率折算 TPS。

本轮报告 forward 延迟和算子 task 占比；具体算子的性能问题及独立 roofline 分析继续暂缓。

## 条件与计时合同

- 模型代码提交 `a10b665`，native ABI21，不可变版本 `cc774e362bb9001d946221cf5aff2701bfa5280f8347b4b8335e78beca529d1c`，库 SHA256 `8d575e0e2102d7f243c4637be6e66b6fdd3d831e14ba43099429b01eaabe0ffb`。未修改 SGLang 或 sgl-kernel-npu 源码。
- Attention DP8/TP1、MoE EP8/TP1，resident MXFP4 routed experts。target/draft dense 和独立 shared experts 均为 W8A16 G256，BF16 激活/输出；INT8 权重和 raw FP16 scale 在加载时做 N16 repack。主 KV BF16、Indexer K INT8。
- 全局/EP 路由统一为 TopK + 一个融合 bucket；TopK 使用 `asc_bitsort` + `asc_mrgsort4`，K≤64，每行选中值占256B，支持多行并行。路由浮点计算全部使用 Vector。IDs、counts、offsets、order、metadata、inverse 和消费端 live-row count 均为 INT32；GM 地址和较大字节偏移保留64位，外部 DP counts 按原 dtype 读取。
- NPU Graph、DSpark、CED、encoder bounded replay、Radix、MoE-SP 开启。本地 target/draft Graph batch 1–8；全局容量64、context capacity 1M、全局 prefill chunk32768（本地4096）、自动 KV、`mem_fraction_static=0.88`、`min_free_slots_delay=1`。
- 显式绑定物理卡0–7，每 rank OMP=4、OpenBLAS=1、`TASK_QUEUE_ENABLE=0`，seed171164994。全局 batch 1/2/4/8/16/32/64，DSpark block=5；每请求每轮 draft 查询5行、target 验证6行。
- 使用官方 chat 编码的固定合成输入，每条16,384 token，各请求首128-token页互异，greedy、`ignore_eos=true`。各阶段先装载64条完整前缀；测量请求命中16,128 token，完整上下文保留在 KV，前缀装载不计入 decode。
- 主延迟轮不运行硬件 profiler：每档1轮预热、3轮测量，输出512 token。仅保留本地真实 batch 完整、每请求 prefix 在16,448–16,704之间、活动 DP 具有共同 `forward_ct` 的 step。先在 rank 内相加 draft+target，再逐 step 取活动 rank 最大值；每轮取均值，主表取三轮均值的中位数。
- 算子 trace 独立采集：每档八卡各8个完整 DSpark step，核对每步 target/draft 为80/6次 routed GEMM；占比丢弃前2步，使用后6步。
- task 占比分母为 target+draft 内各 device task 的累计时长。多 stream 可重叠，HCCL 含等待；task 累计时间不能作为无 profiler forward 延迟的可加分解。

## 一次 target + draft 延迟

单位 ms。target、draft 分别统计逐 step 的 rank 最大值；合计先在 rank 内相加再取最大值，两列不要求严格相加。范围保留全部三轮均值。

| 全局 batch | target | draft | target+draft | 三轮合计范围 | 有效 step 数/轮 |
|---:|---:|---:|---:|---:|---|
| 1 | 37.14 | 4.38 | 41.52 | 41.44–41.58 | 71 / 79 / 98 |
| 2 | 40.78 | 4.53 | 45.30 | 45.17–45.62 | 75 / 82 / 80 |
| 4 | 44.26 | 4.67 | 48.90 | 48.83–50.36 | 76 / 72 / 70 |
| 8 | 49.52 | 4.85 | 54.34 | 53.77–54.57 | 72 / 71 / 71 |
| 16 | 57.40 | 5.25 | 62.63 | 61.49–62.66 | 68 / 72 / 74 |
| 32 | 64.32 | 5.72 | 70.01 | 69.86–70.84 | 68 / 70 / 69 |
| 64 | 76.95 | 6.48 | 83.40 | 83.00–84.34 | 66 / 61 / 65 |

![单轮延迟与算子 task 占比](assets/decode16k-20261114.png)

## 算子占比

每格为 **ms/step/rank（task 累计时间占比）**，八卡均值，target+draft 合计。投影计入 dense；attention/Engram 专用 kernel 不代表完整模块。

| 类别 | B1 | B2 | B4 | B8 | B16 | B32 | B64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Routed MXFP4 GEMM | 5.10 (12.4%) | 7.79 (17.4%) | 9.89 (20.8%) | 14.32 (27.5%) | 21.39 (34.1%) | 27.59 (37.9%) | 33.19 (38.5%) |
| Dense/shared W8A16 GEMM | 13.17 (31.9%) | 13.16 (29.4%) | 13.15 (27.7%) | 13.15 (25.3%) | 13.20 (21.0%) | 13.30 (18.3%) | 13.57 (15.7%) |
| 其他 dense matmul | 3.26 (7.9%) | 3.26 (7.3%) | 3.26 (6.9%) | 3.25 (6.2%) | 3.33 (5.3%) | 3.54 (4.9%) | 3.94 (4.6%) |
| HCCL | 7.60 (18.4%) | 8.28 (18.5%) | 8.81 (18.6%) | 8.71 (16.7%) | 10.10 (16.1%) | 11.04 (15.2%) | 13.49 (15.6%) |
| MoE 路由与激活 | 2.39 (5.8%) | 2.42 (5.4%) | 2.46 (5.2%) | 2.52 (4.8%) | 2.90 (4.6%) | 3.00 (4.1%) | 3.54 (4.1%) |
| mHC | 2.41 (5.8%) | 2.41 (5.4%) | 2.41 (5.1%) | 2.41 (4.6%) | 2.93 (4.7%) | 2.90 (4.0%) | 4.35 (5.0%) |
| Attention/Indexer 核心 | 1.22 (3.0%) | 1.26 (2.8%) | 1.34 (2.8%) | 1.50 (2.9%) | 1.80 (2.9%) | 3.10 (4.3%) | 4.11 (4.8%) |
| KV/RoPE/compressor | 2.17 (5.3%) | 2.18 (4.9%) | 2.19 (4.6%) | 2.21 (4.3%) | 2.57 (4.1%) | 3.35 (4.6%) | 4.44 (5.1%) |
| 其他 Torch、采样与页元数据 | 3.89 (9.4%) | 3.89 (8.7%) | 3.88 (8.2%) | 3.88 (7.5%) | 4.40 (7.0%) | 4.84 (6.6%) | 5.46 (6.3%) |
| Engram 专用 kernel | 0.05 (0.1%) | 0.06 (0.1%) | 0.06 (0.1%) | 0.06 (0.1%) | 0.09 (0.1%) | 0.14 (0.2%) | 0.22 (0.3%) |

56份 rank trace 中，TopK 与 bucket 各43次/step/rank，一次 routing 始终为两个 kernel；未出现旧 fragments、compact、partition 或单独 plan kernel。MoE 路由/激活与 mHC 单列，逐 kernel task time 和 PMU 原始字段保留在本地 summary，本页不展开具体算子瓶颈分析。

## 复现与验证

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
SGLANG_DSPARK_DEBUG_DUMP=all bash scripts/serve_dsv41_8npu.sh --random-seed 171164994

# 另一终端：OUTPUT 指向新目录。
export OUTPUT="$PWD/runs/decode16k-new-run"
deepseek_v4_1_kernels/.venv/bin/python scripts/profile_dsv41_decode.py \
  --input-tokens 16384 --tokens 512 --concurrency 1 2 4 8 16 32 64 \
  --rounds 4 --reuse-primed-cache --events-only --output "$OUTPUT/events"

deepseek_v4_1_kernels/.venv/bin/python scripts/profile_dsv41_decode.py \
  --input-tokens 16384 --tokens 1024 --start-after-tokens 192 \
  --concurrency 1 2 4 8 16 32 64 --num-profile-steps 8 \
  --reuse-primed-cache --output "$OUTPUT/pipe"

python scripts/analyze_dsv41_decode_profile.py "$OUTPUT/events" \
  --skip-tokens 64 --max-context-growth 320 --output "$OUTPUT/event-summary.json"
python scripts/analyze_dsv41_decode_profile.py "$OUTPUT/pipe" \
  --skip-tokens 64 --max-context-growth 320 --skip-profile-steps 2 \
  --output "$OUTPUT/pipe-summary.json"
deepseek_v4_1_kernels/.venv/bin/python scripts/report_dsv41_decode_profile.py \
  --events "$OUTPUT/event-summary.json" --profiles "$OUTPUT/pipe-summary.json" \
  --output "$OUTPUT/report"
python scripts/test_decode_profile_analysis.py
```

原始数据位于本地忽略目录 `runs/decode16k-routing-int32-20261114/`，前后构建及源码身份均有记录。主延迟508条请求，算子 trace 127条请求；输入均16,384 token、缓存命中16,128，输出分别512/1024 token。56份 rank trace 核对完整 step 及 routed GEMM 归属；稳态占比使用后6步，共28,896次 routed GEMM。

CPU 统计脚本6项通过。延迟与 trace 采集期间，模型/native源码及库身份一致。测试服务已关闭，NPU0–7已释放。

测量使用固定合成背景，未进行任务质量、跨 batch 数值一致性或更长上下文验收。
