# DeepSeek V4.1：16K 输入、DP8/EP8 decode profiling（2026-11-14 重测）

本页保留原文件名，测量结果更新为 W8A16 接入后的新采样。物理 NPU0–7，8×Ascend 910B3、Kunpeng CPU；CANN 9.1.0、Torch 2.10.0 / torch-npu 2.10.0.post6、SGLang 0.5.22。主指标为一次 draft forward + 一次 target forward 的设备延迟，不按接受率折算 TPS。

本轮报告 forward 延迟、各类算子 task 占比和整机物理 HBM；具体算子的性能问题与独立 roofline 分析暂缓，不沿用旧报告的单算子测量表。

## 条件与计时合同

- 模型代码提交 `ce0eedb`，采集/统计工具 `833dd8d`；native 不可变版本 `95d9db0d25ff702b721cae5f2ce80931aa3441c0b92ba0b6cf59c4838abdf1e4`，库 SHA256 `481f2ef09c6332de4e1b6e14f0f428fe50f2d34b6ba96c746335c3d869b950a3`。本轮未修改 SGLang 或 sgl-kernel-npu 源码。
- Attention DP8/TP1、MoE EP8/TP1，resident MXFP4 routed experts。target/draft dense 和独立 shared experts 均为 W8A16 G256，BF16 激活/输出；INT8 权重与 raw FP16 scale 在加载时做 N16 repack，forward 不量化激活。主 KV BF16、Indexer K INT8。
- NPU Graph、DSpark、CED、encoder bounded replay、Radix、MoE-SP 开启。本地 target/draft Graph batch 1–8；全局容量64、context capacity 1M、全局 prefill chunk32768（本地4096）、自动 KV、`mem_fraction_static=0.88`、`min_free_slots_delay=1`。
- 显式绑定物理卡0–7，每 rank OMP=4、OpenBLAS=1、`TASK_QUEUE_ENABLE=0`，seed171164994。全局 batch 1/2/4/8/16/32/64，DSpark block=5；每请求每轮 draft 查询5行、target 验证6行。
- 使用官方 chat 编码的固定合成输入，每条16,384 token，各请求首128-token页互异，greedy、`ignore_eos=true`。各阶段先装载64条完整前缀；测量请求命中16,128 token，完整上下文保留在 KV，前缀装载不计入 decode。
- 主延迟轮不运行硬件 profiler：每档1轮预热、3轮测量，输出512 token。仅保留本地真实 batch 完整、每请求 prefix 在16,448–16,704之间、活动 DP 具有共同 `forward_ct` 的 step。先在 rank 内相加 draft+target，再逐 step 取活动 rank 最大值；每轮取均值，主表取三轮均值的中位数。
- 算子 trace 与主延迟独立采集：每档八卡各8个完整 DSpark step，核对每步 target/draft 为80/6次 routed GEMM；占比统一丢弃前2步，使用后6步。
- task 占比分母为 target+draft 内各 device task 的累计时长。多 stream 可重叠，HCCL 含等待；task 累计时间不能作为无 profiler forward 延迟的可加分解。

## 一次 target + draft 延迟

单位 ms。target、draft分别统计逐 step 的 rank 最大值；合计先在 rank 内相加再取最大值，两列不要求严格相加。范围保留全部三轮均值。

| 全局 batch | target | draft | target+draft | 三轮合计范围 | 有效 step 数/轮 | 较11月13日合计变化 |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 38.29 | 4.42 | 42.72 | 42.61–42.75 | 80 / 72 / 94 | -7.7% |
| 2 | 41.63 | 4.59 | 46.23 | 46.09–46.29 | 85 / 72 / 84 | -7.2% |
| 4 | 46.35 | 4.75 | 51.08 | 48.70–51.31 | 77 / 76 / 70 | -3.9% |
| 8 | 49.78 | 4.88 | 54.62 | 52.73–55.10 | 76 / 73 / 68 | -4.9% |
| 16 | 56.43 | 5.27 | 61.66 | 60.27–62.17 | 75 / 74 / 74 | -6.7% |
| 32 | 66.02 | 5.80 | 71.78 | 71.04–72.81 | 71 / 71 / 68 | -6.5% |
| 64 | 79.40 | 6.55 | 85.93 | 85.24–86.31 | 67 / 70 / 66 | -4.8% |

历史参照为11月13日 `5280912` / W8A8 构建，七档合计依次为46.27、49.79、53.17、57.46、66.06、76.80、90.26 ms。当前构建还包含 persistent blockDim 调整，且真实路由/生成结果未锁定；以上是同口径历史差值，不能将全部变化归因于 W8A16，也不作为 matched A/B 或质量结论。

![单轮延迟与算子 task 占比](assets/decode16k-20261114.png)

## 算子占比

每格为 **ms/step/rank（task 累计时间占比）**，八卡均值，target+draft 合计。投影计入 dense，attention/Engram 专用 kernel 不代表完整模块。其他项含采样与页元数据。

| 类别 | B1 | B2 | B4 | B8 | B16 | B32 | B64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Routed MXFP4 GEMM | 5.18 (12.1%) | 8.20 (17.6%) | 11.74 (23.2%) | 15.36 (28.3%) | 22.02 (33.9%) | 27.24 (36.8%) | 32.11 (36.6%) |
| Dense/shared W8A16 GEMM | 13.18 (30.8%) | 13.16 (28.2%) | 13.14 (26.0%) | 13.13 (24.2%) | 13.18 (20.3%) | 13.21 (17.8%) | 13.47 (15.4%) |
| Dense 激活量化 | 0.00 (0.0%) | 0.00 (0.0%) | 0.00 (0.0%) | 0.00 (0.0%) | 0.00 (0.0%) | 0.00 (0.0%) | 0.00 (0.0%) |
| 其他 dense matmul | 3.27 (7.6%) | 3.26 (7.0%) | 3.25 (6.4%) | 3.25 (6.0%) | 3.33 (5.1%) | 3.54 (4.8%) | 3.92 (4.5%) |
| HCCL | 7.91 (18.5%) | 8.61 (18.5%) | 8.92 (17.6%) | 8.77 (16.1%) | 10.29 (15.8%) | 11.17 (15.1%) | 13.87 (15.8%) |
| MoE 路由与激活 | 3.51 (8.2%) | 3.55 (7.6%) | 3.62 (7.1%) | 3.74 (6.9%) | 4.36 (6.7%) | 4.69 (6.3%) | 5.72 (6.5%) |
| mHC | 2.46 (5.7%) | 2.45 (5.3%) | 2.45 (4.8%) | 2.45 (4.5%) | 2.90 (4.5%) | 2.89 (3.9%) | 4.34 (4.9%) |
| Attention/Indexer 核心 | 1.22 (2.9%) | 1.26 (2.7%) | 1.34 (2.6%) | 1.49 (2.7%) | 1.79 (2.8%) | 3.09 (4.2%) | 4.12 (4.7%) |
| KV/RoPE/compressor | 2.16 (5.1%) | 2.17 (4.7%) | 2.19 (4.3%) | 2.21 (4.1%) | 2.55 (3.9%) | 3.36 (4.5%) | 4.53 (5.2%) |
| 其他 Torch、采样与页元数据 | 3.89 (9.1%) | 3.89 (8.4%) | 3.89 (7.7%) | 3.89 (7.2%) | 4.39 (6.8%) | 4.79 (6.5%) | 5.41 (6.2%) |
| Engram 专用 kernel | 0.05 (0.1%) | 0.05 (0.1%) | 0.06 (0.1%) | 0.06 (0.1%) | 0.09 (0.1%) | 0.14 (0.2%) | 0.23 (0.3%) |

全部56份 trace 中，旧 W8A8 GEMM 和 dense 激活量化任务均为零；保留的量化入口仅在加载权重时使用。路由/激活和 mHC 已单列，逐 kernel 的任务耗时与 PMU 原始字段保留在本地 trace/summary，本页暂不展开具体性能问题。

## 整机物理 HBM

另行使用普通 msprof、100 Hz 硬件采样。每档采5秒，按所有请求均在 decode 的 SSE 窗口与八卡实际硬件时间戳取交集，首尾各剔除200 ms；逐卡相加4个 HBM 通道的 read/write。CANN 9.1 的 `HBMbwData` 虽标 MB/s，实际按1024²换算，以下统一为十进制 GB/s。仅 parse 数据库，不导出全系统 timeline。

| 全局 batch | 读 GB/s/卡 | 写 GB/s/卡 | 合计 GB/s/卡 | 共同有效窗口 s |
|---:|---:|---:|---:|---:|
| 1 | 308.2 | 20.5 | 328.7 | 4.40 |
| 2 | 317.6 | 21.2 | 338.8 | 4.45 |
| 4 | 336.7 | 21.4 | 358.1 | 4.42 |
| 8 | 354.1 | 21.4 | 375.5 | 4.41 |
| 16 | 360.4 | 26.6 | 387.0 | 4.39 |
| 32 | 365.9 | 36.3 | 402.2 | 4.38 |
| 64 | 358.5 | 51.2 | 409.7 | 4.43 |

本表是整个 decode 周期的物理 HBM 平均值，没有逐 kernel 归属。GM 前端 PMU 含 L2 命中，不能与物理 HBM 混用。本次未重测独立带宽/计算屋顶，因此不据此判断具体算子是否受 HBM 或计算限制。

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

deepseek_v4_1_kernels/.venv/bin/python scripts/profile_dsv41_decode.py \
  --input-tokens 16384 --tokens 1536 --start-after-tokens 192 \
  --concurrency 1 2 4 8 16 32 64 --events-only --system-memory-seconds 5 \
  --reuse-primed-cache --output "$OUTPUT/hbm"

python scripts/analyze_dsv41_decode_profile.py "$OUTPUT/events" \
  --skip-tokens 64 --max-context-growth 320 --output "$OUTPUT/event-summary.json"
python scripts/analyze_dsv41_decode_profile.py "$OUTPUT/pipe" \
  --skip-tokens 64 --max-context-growth 320 --skip-profile-steps 2 \
  --output "$OUTPUT/pipe-summary.json"
deepseek_v4_1_kernels/.venv/bin/python scripts/report_dsv41_decode_profile.py \
  --events "$OUTPUT/event-summary.json" --profiles "$OUTPUT/pipe-summary.json" \
  --system-memory "$OUTPUT/hbm" --output "$OUTPUT/report"
python scripts/test_decode_profile_analysis.py
```

原始数据位于本地忽略目录 `runs/decode16k-w8a16-20261114/`。主延迟508条请求，算子 trace 和 HBM 各127条请求；输入均16,384 token、缓存命中16,128，输出分别512/1024/1536 token。56份 rank trace 的8个完整step内38,528次 routed GEMM 归属通过，采集起始另有2次在途任务已排除；稳态占比使用28,896次；硬件 HBM 每卡每档均保留完整4通道读写。

相关代码测试75项通过、6项需显式设备/检查点条件而跳过；CPU 统计测试7项通过，并复算旧数据得到与旧报告一致的七档延迟和 task 总时长。W8A16 接入的12项 NPU 数值/改变输入 Graph replay 验证使用同一库 SHA。生产补丁、算子接口、native 源码及库的采集前后身份已核对。测试服务已关闭，NPU0–7已释放。

测量使用固定合成背景，未进行任务质量、跨 batch 数值一致性或更长上下文验收。
