# DeepSeek V4.1：DP4/TP2 与 DP8/TP1 重新测试

2026-11-11，在同一组八张 Ascend 910B3 上重新启动、预热并完整测量两种拓扑。
两组全局 prefill chunk 都为 **32768**，MoE EP8、MoE-SP、DSpark、CED、encoder bounded replay、Radix 和 NPU Graph 保持开启。
本报告采用当前构建的新测结果；[2026-11-05 对照](deepseek_v41_dp4_dp8_performance.md)属于不同构建和 chunk 配置。

64 并发下，三种上下文的 DP4/DP8 单轮 forward 延迟比为 **1.085–1.095**。
显存需要分别看注册模型存储、Graph、自动 KV 和物理 HBM：DP4 的模型存储较少，自动 KV 会使用腾出的空间；TP2 还保留 KV 副本。

完整矩阵采用当时的DP4最小batch2配置：本组decode没有可确认的延迟优势，高并发prefill更慢；
相同自动KV策略下，实测HBM占用也更高。
随后已修正MoE-SP奇数行与Graph桶，单请求改为真实batch1；同进程专项对照的forward延迟
下降5.46%–6.32%，见下文“单并发归因与奇数行修正”。完整矩阵及显存表保留修正前身份，
不将其混用于修正后的全并发选型。

## 对照条件

- 模型 `/mnt/models/DeepSeek-V4.1-Flash-1017`，物理 NPU 显式绑定 `0,1,2,3,4,5,6,7`；同一 Kunpeng 主机。
- SGLang 0.5.22、Torch 2.10.0+cpu / torch-npu 2.10.0.post6，CANN 9.1.0；随机种子 `171164994`。
- 源码基线 `d3ec1ef`；本次修改启动默认 chunk 和采样脚本，未修改 SGLang/sgl-kernel-npu 或 native 算子实现。
  两组使用同一不可变 native 库 `4b0bdf0eab520c1d4238d6e96d7dc41c91a68d9daa19751ace8dd5c8cfd2e7a5`，SHA256 `57edfab82628c625bbe8226c1c567a6c3c1abbedc3bf6dcdb52eeb81b5783f8c`。
- 模型 `TP=8, EP=8`；attention 分别 `DP4/TP2` 和 `DP8/TP1`。resident MXFP4 routed experts、G256 W8A8 dense/shared、BF16 主 attention/KV、INT8 Indexer K、压缩共享 host Engram 保持一致。
- DSpark block=5，每请求 draft 查询5行、target 验证6行，沿用 static verify 与 greedy draft 配置。
- `MOE_DSV41_MOE_SP=1`。DP4 的 MAX_LEN MoE 使用本地 token 分片、EP8 gather/reduce-scatter、TP2 all-gather；SUM_LEN prefill 保留紧凑通信。DP8/TP1 没有 attention TP 副本，沿原有 DP 通信路径运行。
- 全局请求预算64、context上限1048576、自动 KV、`mem_fraction_static=0.88`、`TASK_QUEUE_ENABLE=0`、每 rank `OMP_NUM_THREADS=4`。
- 全局 chunk32768 对应 DP4 本地8192、DP8 本地4096。target/draft Graph 桶分别为本地请求数2/4/…/16和1/2/…/8；没有关闭 Graph。
- 按 DP4→DP8 顺序单服务驻留；没有交替多次启动。这是本次对照的时间顺序边界。

## Prefill

4096/8192/32768-token 官方 chat 编码输入，输出1 token、greedy，检查输出为42。
每轮清空 Radix，逐请求确认 `cached_tokens=0`；首128-token页互异，实际 DP 请求数均衡。
一批通过一次 HTTP batch 提交，计时为整批请求全部完成首 token 的墙钟时间；含调度、通信与 HTTP，不含加载、编译和 Graph 捕获。
每档1轮预热、5轮测量取中位数；全局输入上限262144，共14档、84轮、1194个请求/拓扑。

“DP4耗时变化”统一为 `DP4/DP8−1`；正值表示 DP4 更慢。小于约1%的差异不作加速结论。

| 输入 token/请求 | 并发 | DP4 秒 | DP8 秒 | DP4 输入 token/s | DP8 输入 token/s | DP4 耗时变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 0.6261 | 0.6110 | 6,542 | 6,704 | +2.5% |
| 4,096 | 4 | 0.9195 | 0.9134 | 17,819 | 17,938 | +0.7% |
| 4,096 | 8 | 2.0054 | 1.7344 | 16,340 | 18,893 | +15.6% |
| 4,096 | 16 | 3.5545 | 2.8330 | 18,438 | 23,133 | +25.5% |
| 4,096 | 32 | 6.4966 | 4.5617 | 20,176 | 28,733 | +42.4% |
| 4,096 | 64 | 12.7983 | 9.5881 | 20,483 | 27,341 | +33.5% |
| 8,192 | 1 | 0.9791 | 0.9756 | 8,367 | 8,397 | +0.4% |
| 8,192 | 4 | 1.5810 | 2.1037 | 20,726 | 15,576 | -24.8% |
| 8,192 | 8 | 3.3048 | 2.6803 | 19,830 | 24,451 | +23.3% |
| 8,192 | 16 | 6.5072 | 4.9875 | 20,143 | 26,280 | +30.5% |
| 8,192 | 32 | 11.5555 | 9.5689 | 22,686 | 27,395 | +20.8% |
| 32,768 | 1 | 3.0995 | 3.2387 | 10,572 | 10,117 | -4.3% |
| 32,768 | 4 | 6.4160 | 5.9242 | 20,429 | 22,125 | +8.3% |
| 32,768 | 8 | 12.1972 | 8.1480 | 21,492 | 32,173 | +49.7% |

所有五轮均保留。部分低并发有调度波动：4K×4 的 DP4/DP8 范围分别为0.9092–1.4520 / 0.9083–1.4669秒；
8K×4 为1.5554–2.2757 / 1.5576–2.1159秒，该档中位数差异不能表述为每轮均加速。
32K单请求的 DP4/DP8 范围为3.0974–3.1149 / 3.2329–3.2572秒。

这些是固定合成输入的整批结果，不能外推为真实请求分布的通用吞吐。
低并发时 TP2 可让同一请求使用更多 attention 设备，并改变实际分块次数；高并发时 DP8 有更多独立 attention 组。
MoE EP8 的设备数在两组中相同。

## Decode：draft + target 一次 forward

输入上下文为4096/16384/32768 token，并发1/2/4/8/16/32/64，使用完全相同的输入 ID。
每个上下文先一次性装载64个请求的固定前缀，再保留缓存运行重复轮；每轮请求均从同一输入长度开始，输出512 token、greedy、`ignore_eos=true`，显式均衡绑定 DP。
两组各轮实际缓存命中分别固定为3840/16128/32512 token；前缀装载不计入 decode 延迟。

每档第1轮预热、第2–4轮测量。采集上游 `draft_gpu_ms` 与 `target_verify_gpu_ms` 设备分段：
先对每个 rank 的同一步相加，再对活动 DP 取最大值。
只保留本地真实 batch 完整、所有请求 prefix≥输入长度+64、全部活动 DP 都存在相同 `forward_ct` 的 step，排除 prefill 交错和不满 batch 尾段。
每轮先计算这些 step 的均值，表中主值取三轮均值的中位数，括号保留三轮均值的最小/最大值。
不按接受率折算，不以输出 token/s 排名。

正式采样使用 `--events-only`，期间没有硬件 profiler；服务状态只在该轮请求全部完成后读取。
两组都开启相同的 DSpark 分段诊断。编译、加载、前缀装载、Graph 捕获及独立 profiler 样本不计入表中延迟。

| 输入 token | 并发 | DP4 draft+target ms（三轮范围） | DP8 draft+target ms（三轮范围） | DP4 延迟变化 |
|---:|---:|---:|---:|---:|
| 4,096 | 1 | 46.55 (46.43–46.56) | 46.15 (45.98–46.17) | +0.9% |
| 4,096 | 2 | 50.47 (50.17–50.55) | 49.93 (49.16–50.08) | +1.1% |
| 4,096 | 4 | 55.14 (55.07–55.43) | 54.17 (54.01–54.31) | +1.8% |
| 4,096 | 8 | 62.48 (60.81–69.73) | 59.94 (59.41–60.65) | +4.2% |
| 4,096 | 16 | 70.32 (70.05–70.42) | 68.73 (68.14–68.84) | +2.3% |
| 4,096 | 32 | 83.07 (83.06–83.12) | 79.26 (79.16–79.58) | +4.8% |
| 4,096 | 64 | 100.86 (100.45–101.18) | 92.93 (92.04–93.07) | +8.5% |
| 16,384 | 1 | 47.20 (47.08–47.24) | 46.17 (46.10–46.20) | +2.2% |
| 16,384 | 2 | 50.86 (50.05–50.87) | 49.89 (48.91–50.25) | +1.9% |
| 16,384 | 4 | 55.39 (54.87–55.92) | 54.72 (53.78–54.81) | +1.2% |
| 16,384 | 8 | 61.07 (60.66–61.52) | 60.88 (57.72–60.95) | +0.3% |
| 16,384 | 16 | 72.16 (71.44–72.30) | 67.88 (67.87–68.39) | +6.3% |
| 16,384 | 32 | 84.42 (83.56–84.60) | 78.52 (78.19–78.67) | +7.5% |
| 16,384 | 64 | 101.42 (100.24–101.85) | 92.66 (92.27–93.57) | +9.5% |
| 32,768 | 1 | 47.16 (47.05–47.19) | 46.28 (46.15–46.30) | +1.9% |
| 32,768 | 2 | 51.23 (50.84–51.34) | 50.17 (50.13–50.39) | +2.1% |
| 32,768 | 4 | 55.80 (55.62–56.23) | 55.16 (54.11–55.44) | +1.2% |
| 32,768 | 8 | 62.04 (61.06–62.37) | 60.92 (60.61–61.04) | +1.8% |
| 32,768 | 16 | 72.61 (72.41–72.80) | 70.02 (69.99–70.40) | +3.7% |
| 32,768 | 32 | 86.06 (85.05–86.26) | 81.13 (81.00–81.17) | +6.1% |
| 32,768 | 64 | 103.36 (102.60–103.81) | 95.30 (94.95–95.62) | +8.5% |

DP4 的4K/8并发确有一轮较慢，三轮均值62.482/69.725/60.810 ms，均已保留。
所有逐 rank 分段、step 数、prefix 分布、接受长度和 Graph nominal key 统计均随原始结果保存。
正式 decode 采样区间内，两组没有新编译 `kernel.o`。
逐轮核对正式 prefill 计时窗口，也没有发现新编译的 `kernel.o`。

## 单并发归因与奇数行修正

上述性能表是修正前的完整对照。单请求的 draft 分段约增加0.15–0.23 ms，target 分段
约增加0.25–0.81 ms；各分段独立取中位数，不能保证其差值严格相加等于总延迟中位数之差。

核对真实 trace shape 后确认：DP4 的单请求 draft/target 分别执行10/12行，DP8为5/6行。
原因是启动脚本按 attention TP 大小生成请求桶，DP4 只有2/4/…/16；draft 的5行又被上游
Graph token 对齐规则过滤。target 的6行已经对齐，但同样被脚本排除了batch1。
这使 attention heads 减半的同时，Graph 行数翻倍；W8A8 的5/6/10/12行又都落在BM16计划，
不能按有效 FLOP 比例推算延迟。TP2 并非没有投影收益，但收益没有覆盖全部额外成本。

以4K单请求物理rank0为例，排除首个采集step后，余下3步的设备任务耗时均值如下。
这是各类任务的 duration 之和，含HCCL等待，并非端到端延迟的可加分解；
DP4还须核对同组rank1，不能使用八卡均值代替活动请求关键路径。

| 阶段/任务 | DP4 ms | DP8 ms |
|---|---:|---:|
| draft W8A8 GEMM | 0.611 | 0.841 |
| draft 其他 MatMul | 0.692 | 1.286 |
| draft 通信 | 0.794 | 0.388 |
| draft 其他 Torch/索引任务 | 1.627 | 1.102 |
| target W8A8 GEMM | 7.884 | 11.164 |
| target attention/indexer | 1.172 | 1.339 |
| target 通信 | 9.961 | 6.850 |
| target mHC | 3.582 | 2.855 |
| target routed GEMM | 4.681 | 4.995 |

每轮 target/draft 各增加40/3次 attention AllReduce 和40/3次 MoE-SP 结果 AllGather。
draft另有词表收集和5次采样同步Broadcast；这些跨卡同步在单请求时也保留。
trace中 target任务数从2337增至2488，draft从422增至499；小算子和固定提交成本也有影响。

**routed MoE没有因dummy请求而将有效专家计算翻倍。** Router根据独立保存的DP真实行数
将无效行的expert ID设为-1、权重设为0，counts与有效GEMM行不包含这些路由。
但Gate投影、top-k前处理、shared experts和固定尺寸通信仍有padding成本。
两组MoE均使用EP8，attention TP2也不会使这一部分工作量再减半。
本次分析修正了profiler汇总器对当前C++ mangled W8A8、attention和mHC名称的分类；
未把漏分到other的任务误判成模型算子消失。

已修正MoE-SP：N行按ceil/floor分片，仅在HCCL payload补齐；gather后在进入MoE前
去掉每个DP的通信补齐行，reduce-scatter前按相反布局补零，最终返回N行。
shared experts只计算分片拥有的行。MoE真实行数、路由计数和input ID顺序不变。
Graph捕获的对齐豁免仅用于resident V4.1、DSpark、DP4/TP2、EP8、MoE-SP且无TBO的配置，
其他配置保留上游规则；启动默认桶由2/4/…/16改为1..16。

随后在同一服务进程、同一组已捕获Graph中切换最小请求桶1/2，draft和target一起切换；
没有重新捕获或切换DSpark、CED、MoE-SP、Radix等特性，全局chunk保持32768。
两档共用同一段本地诊断selector，读取控制文件有对称的host开销；不将绝对值当作无诊断的部署性能。
每上下文/档位1轮预热、3轮测量、每请求输出512 token；沿用完整batch、prefix≥输入+64的筛选，
逐轮均值再取三轮中位数。每次只预装载这一个请求的前缀，命中3840/16128/32512 token，
两档及前轮对照的首个请求输入ID完全相同。4K和32K先2后1，16K先1后2。

| 输入token | batch2补齐 draft+target ms（三轮范围） | batch1 draft+target ms（三轮范围） | 延迟变化 |
|---:|---:|---:|---:|
| 4,096 | 46.845 (46.794–46.930) | 44.287 (44.246–44.308) | -5.46% |
| 16,384 | 47.149 (47.084–47.205) | 44.414 (44.387–44.532) | -5.80% |
| 32,768 | 47.509 (47.328–47.522) | 44.505 (44.487–44.583) | -6.32% |

4K的draft从4.909降至4.301 ms、target从41.934降至39.978 ms。
新batch1结果也低于前轮DP8的46.15/46.17/46.28 ms，但DP8没有在本次修正后重新启动，
因此正式因果对照是同进程的DP4 batch1/2；不将历史DP8列混入这次配对实验。
本次没有重跑完整高并发性能矩阵，旧矩阵不能当作修正后的高并发性能结论。

八卡独立数值/Graph覆盖1/3/5/7/33/129/8193行，含空peer、NaN padding和变更真实计数，
测试输出与独立参考一致。完整模型batch1通过37项文本和18项图像缓存/replay检查，
响应中的72个output logprob均为有限值。启动参数24项及trace分析5项检查通过。
4/8/12/64并发各192-token冒烟通过，12并发覆盖每DP三请求、draft15行的新Graph桶；
这些样本不用于高并发性能排名。新4K单并发trace在全部八卡各捕获4个完整step，
实际RmsNorm shape核对为draft5行、target6行；每卡344次routed GEMM完整，未退回eager。
Graph桶增至1..16后，启动统计的target+draft Graph约2.15 GiB/卡，较此前约1.88 GiB
增加约0.27 GiB；没有重新采样完整矩阵下的HBM峰值。
专项原始分析、真实shape、selector源码与配对结果放在 `runs/dp4_single_latency_20261111/`。

## 显存与逻辑容量

下表的加载增量来自 SGLang 启动统计，注册存储来自 post-load 对 named parameters/buffers 的 storage 去重统计。
二者口径不同；加载增量不等于完整模型驻留字节。
Graph 和 KV 是独立统计项；HBM 是正式 prefill 与 decode（含其固定前缀装载）的 `npu-smi` 周期采样最大值，排除诊断旧样本及 profiler。
实际采样间隔中位数约4.13秒，不能将其称为瞬时峰值。

| 项目 | DP4/TP2 | DP8/TP1 |
|---|---:|---:|
| 主模型去重注册参数/缓冲区存储 GiB | 43.166 | 45.987 |
| 主模型加载增量 GiB | 41.902–42.362 | 44.552–45.012 |
| draft 加载增量 GiB | 1.290 | 1.450 |
| target + draft Graph GiB | 1.879–1.880 | 1.025–1.030 |
| KV buffer GiB/卡 | 8.810 | 6.086 |
| 每 DP 逻辑 KV token 容量 | 3,210,112 | 2,227,712 |
| 全局逻辑 KV token 容量 | 12,840,448 | 17,821,696 |
| 正式负载 HBM 采样最大值 GiB/卡 | 63.336 | 62.271 |

主模型注册存储43.166→45.987 GiB，DP4 少2.821 GiB/卡；主模型加载增量的差值为2.650 GiB/卡。
自动 KV 策略使 DP4 每卡 KV buffer 更大，且 TP2 对同一 DP 保留副本。
按 DP 数折叠副本后，当前全局逻辑 KV 容量的 DP4/DP8 变化为-28.0%，不能用每 DP 容量较大推断全局容量较大。
这些结果针对当前自动 KV 与64请求预算；固定 KV 预算下的物理 HBM 对照未另行测量。

## 算子与执行兼容性

全部重新执行，没有沿用旧的“通过”状态：

- Attention：722项独立参考、canary、更新输入 Graph 检查，覆盖heads16/32/64、SWA/C1/C2、1/6/33/257行、空工作/重复/无效索引和不同stream；包含本次TP2/TP1所需的32/64 heads。
- QLI：44项独立数值合同和动态元数据 Graph 检查通过。
- W8A8：实际 `wo_a` 对应的4/8 batches、K4096/N1024、6行，独立量化/数值参考、更新输入/scale的 Graph、canary通过。
- MoE-SP：两种拓扑的八卡独立参考通过，包含不等长/空rank prefill、6行和大块输入、改变有效计数与NaN padding后的稳定地址 Graph；DP4的SP和原通信结果一致。
- 完整模型：DP4文本缓存/replay37项、图像replay18项；DP8分别57项、26项通过。包括单DP/空peer、冷热缓存、同DP六请求、长输入分块、SWA ring wrap、prefill与verify混跑及含图像行的replay。
- 对上述响应中实际返回的184个 output logprob 另行检查，均为有限值。
- 正式 prefill 两组各84轮、decode各84个完整请求批次均完成。decode 前缀装载另覆盖32K×64冷 prefill 执行；该单次装载时间不混入五轮 prefill 表。
- 独立 trace：两组在1/64并发、全部八卡均捕获4个完整 draft/target Graph step；每卡344次 routed GEMM，即 `4×(40+3)×2`。已按设备时间核对 native任务归属，剔除采集边界带入的上一轮target尾部；未将Graph关闭或eager fallback当作通过。
- 启动参数、DSpark placement和跨rank计时分析29项检查通过。

在上述实际调用范围中未发现新增的910B算子、dtype、layout或Graph replay不兼容。
这是执行、有限数值和固定负载性能验收；长文本跨拓扑/跨batch数值一致性与完整任务质量不在本次结论内，也未验证1M上下文的完整decode链路。

## 复现

两个服务依次启动、测试、关闭；将 `DSV41_ATTN_DP_SIZE=4` 改为8重跑另一组。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
DSV41_ATTN_DP_SIZE=4 DSV41_PREFILL_CHUNK_SIZE=32768 \
MOE_DSV41_MOE_SP=1 SGLANG_DSPARK_DEBUG_DUMP=all \
bash scripts/serve_dsv41_8npu.sh --random-seed 171164994

# OUTPUT_DIR 为各拓扑独立目录。
deepseek_v4_1_kernels/.venv/bin/python scripts/benchmark_dsv41_prefill.py \
  --input-tokens 4096 8192 32768 --concurrency 1 4 8 16 32 64 \
  --max-total-input-tokens 262144 --rounds 5 --batch-submit \
  --output "$OUTPUT_DIR/prefill.json"

# 三个上下文各运行一次，分别设置INPUT_TOKENS=4096/16384/32768。
deepseek_v4_1_kernels/.venv/bin/python scripts/profile_dsv41_decode.py \
  --events-only --reuse-primed-cache --input-tokens "$INPUT_TOKENS" \
  --tokens 512 --start-after-tokens 64 --concurrency 1 2 4 8 16 32 64 \
  --rounds 4 --output "$OUTPUT_DIR/decode_$INPUT_TOKENS"
```

所有原始输入、响应、逐step事件、profiler CSV/trace、完整启动配置、native身份和HBM采样位于本地忽略目录
`runs/dp4_tp2_retest_20261111/`。`comparison.json`、`memory_comparison.json`和各拓扑的`trace_summary.json`保存汇总；
`diagnostic_decode_*`为采样脚本修正前的诊断记录，全部排除在最终对照之外。
两个测试服务均已关闭，八张NPU已确认释放。
