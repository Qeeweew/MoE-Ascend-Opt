# DeepSeek V4.1：DP4 与 DP8 性能对照

当前构建、两组全局chunk32768、MoE-SP开启的完整重测见
[2026-11-11报告](deepseek_v41_dp4_dp8_retest.md)。以下为旧构建和不同预算的历史结果。

2026-11-05，在同一组八张 Ascend 910B3 上比较 Attention DP4/TP2 与 DP8/TP1，
MoE 均为 EP8。DP8 的 decode 吞吐在本组固定负载下提升 3.0%–14.0%；
64 并发提升 13.8%。高并发 prefill 的代表结果为 4K×64 提升 22.7%、
8K×32 提升 15.3%、32K×8 提升 26.7%。部分低并发 prefill 回退，不能表述为全部场景加速。

## 对照条件与计时

- 物理 NPU 显式绑定 `0,1,2,3,4,5,6,7`；模型为
  `/mnt/models/DeepSeek-V4.1-Flash-1017`，SGLang 0.5.22，随机种子 `171164994`。
- 两组均使用同一份最终 8-bit scale native 库（ABI 8，版本 `13ab9c64e9c0071…`）。
  这是拓扑对照；FP16 scale 与 8-bit scale 的独立对照见
  [grouped GEMM](../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md)。
- CED、decoder/encoder SWA bounded replay、Radix、DSpark、target/draft NPU Graph
  全部开启；DSpark 为五个 draft token 加一个 anchor。主模型/draft dense 与
  shared experts 均为 W8A8 G256。prefill 沿现有 eager 路径运行。
- 全局请求预算 64，KV 容量 1048832、context 1048576，全局 prefill chunk 16384。
  DP4 本地 chunk4096、Graph 桶2/4/…/16；DP8 本地 chunk2048、Graph 桶1/2/…/8。
  本次未单独增加 DP8 的全局 prefill 预算。
- prefill：4096/8192/32768-token 输入，批总输入不超过262144；不同请求的首128-token页
  均不同，每轮清空 Radix 后确认 `cached_tokens=0`，输出1 token且必须为42。
  一个 HTTP batch 一次提交，检查实际 DP 请求数均衡；每组1轮预热、5轮计时。
  表中秒数是**整批请求全部完成首 token**的墙钟时间，吞吐变化为 `DP4秒数/DP8秒数−1`。
- decode：64条带不同请求编号的固定自然语言 prompt，官方 chat 编码，两组输入完全相同；
  greedy、`ignore_eos=True`、每请求256个输出 token，并发1/4/8/16/32/64。
  每组1轮预热、3轮计时，显式均匀绑定 DP。稳定区间从所有请求均收到首 token开始，
  到第一个请求完成为止，排除 prefill 和不满 batch 尾段。表中为三轮聚合吞吐中位数；
  TPOT=`1000×并发/聚合token/s`，DSpark 一个 SSE event 的多个 token按真实数量计数。
- 计时包括在线 NPU 推理、路由/量化/规约/HCCL 和 HTTP/SSE；不包含加载、repack、
  编译和 Graph 捕获。profile 在正式计时完成后独立采集，不混入吞吐样本。

本组prefill每轮主动清缓存；decode实际输入仅31–41 token，所有请求的
`cached_tokens`也均为0。当前CED/encoder replay保留140-token尾窗，缓存以128-token页
匹配，这些短输入无法命中前缀。**Radix开启不等于本组请求发生缓存命中**；
以下性能对照没有测量热缓存或共享前缀的收益。

## Decode

| 并发 | DP4 token/s | DP8 token/s | 吞吐变化 | DP4 TPOT ms | DP8 TPOT ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 49.53 | 56.44 | +14.0% | 20.19 | 17.72 |
| 4 | 182.24 | 192.67 | +5.7% | 21.95 | 20.76 |
| 8 | 328.22 | 338.17 | +3.0% | 24.37 | 23.66 |
| 16 | 542.60 | 574.03 | +5.8% | 29.49 | 27.87 |
| 32 | 921.67 | 992.79 | +7.7% | 34.72 | 32.23 |
| 64 | 1466.12 | 1668.71 | +13.8% | 43.65 | 38.35 |

各组实测吞吐范围如下，未删除慢样本。

| 并发 | DP4 token/s 范围 | DP8 token/s 范围 |
|---:|---:|---:|
| 1 | 44.07–51.44 | 54.86–56.56 |
| 4 | 174.66–189.38 | 185.05–203.74 |
| 8 | 323.66–328.59 | 334.43–340.48 |
| 16 | 539.98–546.37 | 563.94–575.81 |
| 32 | 913.40–924.69 | 992.44–1006.92 |
| 64 | 1458.37–1467.04 | 1644.66–1679.14 |

## Prefill

| 输入 token/请求 | 并发 | DP4 秒 | DP8 秒 | 吞吐变化 |
|---:|---:|---:|---:|---:|
| 4096 | 1 | 0.7357 | 0.8916 | -17.5% |
| 4096 | 4 | 1.2237 | 0.9543 | +28.2% |
| 4096 | 8 | 1.4380 | 1.5257 | -5.7% |
| 4096 | 16 | 2.7552 | 2.6867 | +2.5% |
| 4096 | 32 | 5.3942 | 5.0477 | +6.9% |
| 4096 | 64 | 10.7066 | 8.7282 | +22.7% |
| 8192 | 1 | 1.0566 | 1.4983 | -29.5% |
| 8192 | 4 | 1.9116 | 1.6355 | +16.9% |
| 8192 | 8 | 2.7814 | 2.5770 | +7.9% |
| 8192 | 16 | 5.3270 | 4.7594 | +11.9% |
| 8192 | 32 | 10.4755 | 9.0886 | +15.3% |
| 32768 | 1 | 3.3826 | 5.2633 | -35.7% |
| 32768 | 4 | 5.6251 | 6.2627 | -10.2% |
| 32768 | 8 | 10.6641 | 8.4145 | +26.7% |

DP8 单请求 prefill 耗时分别增加21.2%/41.8%/55.6%。单请求时 TP1 的 dense 投影失去
TP2 分片并行，并且本地 chunk 减半、forward 数增加；高并发时八个 attention rank
可同时处理独立请求，才有更多机会抵消这些成本。DP 数翻倍不会使 EP8 专家算力翻倍。

部分 prefill 存在明显调度波动，不能只取最快轮次：4K×8 的 DP8 五轮为
1.114/1.123/1.526/1.541/1.526秒，DP4为1.436–1.446秒；
4K×16 的 DP8 为2.160–2.784秒，DP4为2.751–3.216秒。
4K×4 的 DP4 为0.795–1.249秒，8K×4为1.419–3.741秒，
对应中位数收益不代表每一轮均更快。更改 DP8 chunk预算或请求到达方式属于新的实验条件。

## MoE 与通信 profile

独立八并发、每请求512个输出 token，在所有请求已收到首 token后采集六个 DSpark step；
每张卡均有516次 routed GEMM，即 `6×(40 target层+3 draft层)×上下投影`。
下表为八张卡的平均值，每列是同一类 device task 耗时之和除以六；
包含不同 stream/等待效应，不能把各行相加当成端到端关键路径或单层 MoE 延迟。
两组使用相同 prompt，实际生成路由可能不同。

| device task | DP4 ms/step/rank | DP8 ms/step/rank |
|---|---:|---:|
| Routed MXFP4 GEMM | 17.848 | 17.682 |
| MoE 路由与激活 | 4.877 | 4.797 |
| Dense/shared W8A8 GEMM | 10.030 | 12.002 |
| W8A8 激活量化 | 2.412 | 2.392 |
| HCCL 合计 | 13.244 | 11.083 |

DP8 的 routed GEMM 总耗时与 DP4 基本持平（−0.93%）。HCCL 合计减少约16.3%，
每rank六步的 all-reduce 从258次降到0、all-gather从558次降到264次。
与此同时，attention TP1 的权重不再按 TP2 分片，dense/shared W8A8 GEMM 总耗时增加19.7%，
抵消部分通信收益。profile device timeline 的 Stage 均值由70.80降至67.29 ms/step。
这些结果解释八并发 decode 收益较小，不能直接外推64并发的算子占比。

## 接受率、输出与显存边界

下表为三轮请求的 DSpark 总正确 draft 数/总 proposed draft 数，以及按 verify 次数
加权的平均接受长度（包含 anchor）。未强行调整接受率来放大拓扑收益。

| 并发 | DP4 draft接受率 | DP8 draft接受率 | DP4 token/verify | DP8 token/verify | 逐字一致输出/比较数 |
|---:|---:|---:|---:|---:|---:|
| 1 | 29.94% | 34.89% | 2.494 | 2.723 | 0/3 |
| 4 | 35.40% | 36.98% | 2.763 | 2.842 | 0/12 |
| 8 | 37.75% | 36.60% | 2.876 | 2.827 | 0/24 |
| 16 | 36.39% | 36.72% | 2.817 | 2.831 | 1/48 |
| 32 | 37.03% | 36.73% | 2.846 | 2.831 | 2/96 |
| 64 | 36.71% | 36.54% | 2.828 | 2.820 | 1/192 |

单并发 DP8 接受长度提高约9.2%，所以其14.0%的 token/s提升不能全归因于设备执行加速。
8/32/64并发 DP8 接受长度略低，仍有吞吐提升。两种拓扑的长文本输出大多不逐字一致，
部分固定 prompt 还出现拒答；本实验仅验收执行及固定负载吞吐，不代表任务质量或跨拓扑
数值一致性通过，不能外推生产请求分布或完整1M输入性能。

SGLang启动内存统计：DP4每rank权重41.902–42.229 GiB、KV2.999 GiB、
Graph合计约1.966–1.967 GiB；DP8权重44.552–44.880 GiB、KV2.917 GiB、
Graph合计约1.147–1.149 GiB。两组均已压缩scale，
因此这里的差值反映拓扑/本地预算变化，不能再次计作8-bit scale节省。
8-bit scale相对FP16每卡节省2.026978 GiB常驻scale，进程峰值内存须单独测量。

## 复现与产物

启动见[八卡部署](deepseek_v41_dp8_tp8.md)，分别设置 `DSV41_ATTN_DP_SIZE=4` 和 `8`；
两次均显式绑定物理卡并使用 `--random-seed 171164994`。顺序为先DP4后DP8，
没有跨拓扑交替重复启动；这是本轮固定负载对照的限制。
复现本报告须显式设 `DSV41_PREFILL_CHUNK_SIZE=16384`、
`MOE_DSV41_MOE_SCRATCH_REUSE=0` 与 `MOE_DSV41_MOE_COMPACT_PREFILL=0`；
当前默认已启用激活复用/本地路由缩容，并调整了DP8 chunk，不能直接混用两轮结果。

```bash
# 两种拓扑分别启动、预热后运行；OUTPUT_DIR指向各自独立结果目录。
python scripts/benchmark_dsv41_prefill.py \
  --input-tokens 4096 8192 32768 --concurrency 1 4 8 16 32 64 \
  --max-total-input-tokens 262144 --rounds 5 --batch-submit \
  --output "$OUTPUT_DIR/prefill.json"

# 使用两组完全相同的64条prompt JSON列表；本轮原始文件随结果保留。
python scripts/benchmark_dsv41_decode.py --url http://127.0.0.1:31088 \
  --chat --balance-dp --prompt-file runs/dp4-vs-dp8/dp4/decode-prompts.json \
  --concurrency 1 4 8 16 32 64 --tokens 256 --rounds 3 \
  --output "$OUTPUT_DIR/decode.json"
```

原始JSON、完整输入/输出、服务日志及八rank profile CSV均在本地忽略的
`runs/dp4-vs-dp8/`；`comparison.json`保留所有原始计时样本与配置核对，
`profile-comparison.json`保留各卡分类汇总。每种拓扑的14组prefill、6组decode和
独立profile均完成；对应1194个prefill请求、500个decode请求及8个profile请求。
两个测试服务均在完成后关闭。
