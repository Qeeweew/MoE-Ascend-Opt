# DeepSeek V4.1：16K 上下文、八卡 decode profiling

当前构建的完整新采样见[2026-11-14 W8A16 DP8/EP8重测报告](deepseek_v41_decode16k_profile_20261113.md)。本页保留2026-11-06的构建身份与历史结果，不用于当前性能结论。

2026-11-06，`scripts/serve_dsv41_8npu.sh`，物理 NPU0–7、8×910B3、
Kunpeng CPU，CANN 9.1、Torch 2.10 / torch-npu 2.10.0.post6、SGLang 0.5.22。
仓库基线 `34673cb`，native 不可变版本 `e38703ce8f4e3472b5e5e9ca922247e3d1e475a5004df61057adecc3df6ddb1d`。

**主要结论：target 约占 forward 合计的90%；小 batch 的 dense/W8A8 固定成本突出，
大 batch 的 routed GEMM 成本上升。页表元数据存在可直接定位的浪费；默认64请求容量
会受自动开启的 refill batching 策略阻挡，必须与真正的满 batch forward 成本分开。**

## 测量条件与边界

- Attention DP8/TP1、MoE EP8/TP1；resident MXFP4 专家；target/draft/shared
  dense 使用 W8A8 G256、BF16 输入输出；主 KV BF16、Indexer K INT8。
- 保留 NPU Graph、CED、encoder bounded replay、Radix、默认32K全局 prefill chunk、
  1M context capacity 和 `TASK_QUEUE_ENABLE=0`。每 rank `OMP_NUM_THREADS=4`。
- 使用实际16,384-token输入，官方 chat 编码；64个请求首128 token均不同。主体是
  重复的计算机背景文本，末尾要求详细解释 cache、NUMA 与矩阵乘法。它是合成负载，
  专家路由重合度和接受率不能外推到真实请求分布。
- Greedy、`ignore_eos=true`，均衡绑定 DP rank。普通基准每档一轮预热、三轮测量，
  输出512 token；profiling工作负载输出1,024 token。
- 普通基准的共同稳定区间从所有请求收到首 token开始，到首个请求完成为止。
  整请求 TPOT 可能包含其他请求 prefill，不能替代这个稳定区间。
- 分段 event 在启动硬件 profiler **之前**读取。仅保留本地真实 batch 满载、
  所有请求 prefix≥16,400、同一 `forward_ct` 在全部活动 rank均存在的 step。
  `internal_states` 是响应到达顺序，必须用请求 ID 关联 HTTP 返回的 DP rank。
- 每档另采八个完整 DSpark step、全部八卡的 Level1/PipeUtilization trace。
  Native ACL task 即使在 Graph 内也可能没有有效 Model ID；按设备时间归属，
  每卡每档核对 `8×(40 target层+3 draft层)×2=688` 次 routed GEMM。
  batch64部分卡带入上一轮 target 尾部，已单独记账并排除，未将它算作第九步。

这里的“batch”是全局请求数。满载时 target 每 rank 为 `6×batch/8` 行，
draft 为 `5×batch/8` 行。DSpark 每轮各做**一次** target、draft forward，
并非串行调用五次 draft。DP8/static 未启用单卡路径的 folded verify epilogue：
accept、target状态提交和 draft KV 注入须在两次 forward 之外核算。

## 单轮 target / draft 延迟

下面是采集前设备 event 的均值，单位 ms。各阶段列取同一步活动 rank 的最大值；
合计列先在每个 rank 内相加，再取最大值，因此不必严格等于前两列相加。
整轮 event 还包含 accept、提交和其他设备工作，不包含整段 prefill。

| 全局 batch | 本地请求数上限 | 共同稳定 step 数 | draft | target | forward合计 | 整轮DSpark |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 41 | 5.16 | 45.54 | 50.70 | 51.49 |
| 2 | 1 | 50 | 5.34 | 49.42 | 54.76 | 55.49 |
| 4 | 1 | 46 | 5.46 | 52.55 | 58.00 | 58.73 |
| 8 | 1 | 56 | 5.58 | 56.54 | 62.10 | 62.83 |
| 16 | 2 | 52 | 6.38 | 64.45 | 70.80 | 71.61 |
| 32 | 4 | 57 | 7.54 | 73.08 | 80.57 | 81.48 |
| 64 | 8 | 55 | 9.68 | 85.93 | 95.56 | 96.58 |

这些样本的实际 prefix 为16,400–16,580 token。全部分段诊断使用
`--max-running-requests 72`，即每 rank预留9个请求槽，仍只提交至多64个真实请求，
batch64使用本地 batch8 Graph。batch1–32为冷输入；batch64先装载相同16K前缀，
命中16,128 token，再通过默认 bounded replay 补算256-token尾部。
这是受控满 batch 测量，不能称作默认64槽配置的冷输入 batch64吞吐。

draft约占 forward合计10%。假设接受率和其余执行完全不变，即使将 draft耗时减半，
合计也只降低约5%；优先级应落在 target 的主要成本。

## 算子成本：固定开销与随 batch 增长的成本

下表为八卡平均的 **device task 时长之和 / 8 step**，单位 ms/step/rank。
它用于定位资源成本，包含 HCCL 等待；不同 stream可能重叠，不能逐行相加作为
端到端关键路径。短 trace的首轮也可能受 profiler启动同步影响；模型分段延迟以上表
采集前 event 为准。

| 类别 | B1 | B8 | B16 | B32 | B64 |
|---|---:|---:|---:|---:|---:|
| Routed MXFP4 GEMM | 5.06 | 16.13 | 19.85 | 25.45 | 31.51 |
| Dense/shared W8A8 GEMM | 12.38 | 12.57 | 12.79 | 13.45 | 14.40 |
| W8A8激活量化 | 2.34 | 2.38 | 2.40 | 2.43 | 2.67 |
| 其他 dense matmul | 3.22 | 3.21 | 3.31 | 3.51 | 3.91 |
| HCCL | 11.06 | 10.56 | 12.08 | 12.74 | 16.22 |
| MoE路由与激活 | 5.01 | 5.24 | 5.61 | 6.08 | 6.92 |
| mHC专用kernel | 3.14 | 3.14 | 4.68 | 4.40 | 5.64 |
| Attention核心与Indexer | 1.76 | 4.40 | 4.47 | 5.28 | 5.95 |
| KV/RoPE/compressor操作 | 2.59 | 2.74 | 3.24 | 3.98 | 5.33 |
| 其他Torch操作 | 4.84 | 5.25 | 6.43 | 8.00 | 10.84 |
| Engram专用kernel | 0.06 | 0.07 | 0.10 | 0.15 | 0.24 |

Attention、Engram和router的矩阵投影计在 dense类别，专用kernel列不是完整模块耗时。
B1仅一个 rank承载真实请求，attention/indexer八卡平均值被闲置 rank稀释；真实活动
rank0约4.42 ms，其中8次QLI合计2.94 ms。B64的QLI仍约2.93 ms，38次
`sparse_mla`约2.92 ms。16K下 attention核心不是最大的增长项。

### 小 batch：dense/W8A8与大量固定任务

B1活动 rank0的 W8A8 GEMM、激活量化、其他 matmul分别为12.27、2.34、3.20 ms；
routed GEMM为4.93 ms。每 step有232次`w8a8_group`和43次`w8a8_batched`，
另有对应量化任务。B1到B8，这些 dense成本基本固定。

Graph按 DP最大本地 batch补齐输入，B1–8的各卡仍执行近似相同的 dense任务。
路由专家使用真实 DP计数排除 padding，不能把 dense的 padding浪费解释成专家
也计算了全部假 token；也不能将移除闲置卡的工作直接外推为活动 rank的等比例加速。

rank0每 step约3,074个设备任务，其中273次Cast、92次RmsNorm、80次Slice。
Graph减少 host逐算子提交，但不会消除这些设备任务及其依赖成本。

### 大 batch：routed GEMM与元数据

B64 routed GEMM八卡平均31.51 ms，rank范围30.68–32.03 ms；本轮没有发现足以
单独解释总延迟的严重 EP rank不均。B1为4.82–5.33 ms。应继续检查权重读取、
MXFP4解码、向量流水和小行数复用，而不是只调整专家分配。

rank0的PipeUtilization中，`w8a8_group`的AIC MAC ratio从B1的5.5%升至B64的11.2%；
routed GEMM为15.5%→23.9%，B64 AIV vector ratio约88.7%。标量、搬运与解码
仍有明显活动。各 pipeline计数可重叠；工具的`cube_utilization(%)`不能直接解释为
MAC算术利用率。本轮未采集完整 GM字节流量，不能据此宣布已经达到纯 HBM带宽上限。

### 可明确定位的页表热点

B64 rank0的`Index`合计4.26 ms/step。主导任务在 target与draft Graph各一次，
单次约2.08 ms；输入为约232万项的 full→SWA映射，输出`[8,8194]`，
40个AIV，MTE2占比约93.8%。这里按1M context capacity处理页表，实际输入仅16K。

- target来源：`patches/dsv41_verify.py::_metadata_in_graph`。
  生成`swa_pages`后，默认启用的`request_window.prepare`又覆盖`meta.table`；
  可首先验证跳过这次冗余映射。
- draft来源：`patches/dsv41_draft.py::init_forward_metadata_in_graph`。
  draft仍需正确页表，应检查按真实有效页/窗口构建，以及替换通用二维高级索引。
  优化应保留1M容量与稳定地址，不能通过缩小部署context参数掩盖成本。
- `ced_copy_kernel`每 step约81次、rank0合计3.03 ms，主要服务请求窗口行移动。
  后续可检查批量连续DMA和环形窗口访问，不能因为名字含CED就当作纯 prefill成本。

### 通信与图外工作

每 step每卡44次 all-gather、43次 reduce-scatter；B64 rank0分别约7.73、9.67 ms。
本轮各卡`step_trace_time.csv`的compute/communication overlap字段均为0。
HCCL时间含等待，不能全部视为网络传输时间；需要先区分启动、rank到达差异与数据搬运，
再考虑overlap或dispatch布局。现有WAR依赖和Graph合同必须保留。

DP8下 accept/commit未整体折叠进 target Graph，但其余设备工作只有约0.7–1.0 ms/轮
的量级，另一个小型commit/inject Graph约0.14–0.16 ms。当前不是第一优先级。
CPU trace中的event synchronize包含等待设备的时间，不能再加到GPU forward耗时上。

## 默认服务的吞吐与 batch64准入问题

默认64槽、关闭DSpark dump与硬件profiler，B1–32每档三轮：

| Batch | 总decode token/s均值 | 稳定TPOT均值 ms | 稳定SSE轮间隔中位数 ms |
|---:|---:|---:|---:|
| 1 | 57.55 | 17.59 | 51.33 |
| 2 | 114.80 | 17.48 | 55.24 |
| 4 | 201.70 | 19.84 | 59.92 |
| 8 | 373.51 | 21.44 | 65.39 |
| 16 | 634.77 | 25.22 | 76.31 |
| 32 | 1116.64 | 28.67 | 86.87 |

B1三轮吞吐为66.88 / 52.95 / 52.83 token/s，而轮间隔均值均为51.2–51.3 ms；
请求的平均接受长度约3.44 / 2.72 / 2.71。相同greedy输入的生成文本也有变化。
这说明不能只用token/s判断单轮计算优化；本报告不验收数值一致性或任务质量。

默认容量64的冷输入 B64首 token到达范围约5.13–70.97秒，部分请求先完成，
没有共同稳定区间。预装载前缀后也观察到DP6长期维持7个运行请求、1个排队请求，
直至其他请求完成才补入第八个；该轮全部命中16,128 token、回撤数为0。
将输出增至1,024 token仍可复现，不能只归因于输出过短。

将容量设为72、每 rank预留一个槽后，受控 B64采集前八卡各有60条本地 batch8记录，
筛选得到55个共同稳定step。随后保持该容量与DSpark event诊断、关闭硬件profiler，
额外两轮512-token输出均通过：总吞吐1877.24 / 1846.73 token/s，
SSE轮间隔中位数102.24 / 103.89 ms，平均TPOT约34.37 ms；均命中16,128 token。
这些条件与上表不同，不能将差值宣称为默认脚本的性能提升。
额外槽是诊断绕行，未改变默认启动脚本。

后续代码排查与实际安装版本的 CPU 最小复现确认了对应的准入阻挡条件：
`SpeculativeAlgorithm.DSPARK.is_dflash_family()` 返回 true；scheduler 使用这个
结果初始化 `MinFreeSlotsDelayer`。`min_free_slots_delay=None` 并不代表关闭，
本地容量8或9时均自动解析为阈值2。每轮新 prefill 准入前，只要已有运行请求且
`num_allocatable_reqs < 2`，就直接推迟准入；该策略没有等待超时或单请求兜底。

因此，默认全局64 / DP8 = 本地8槽，若请求分批到达并形成7个运行、1个排队，
剩余1槽始终不满足阈值，直到已有请求结束。容量72对应本地9槽，在7个运行请求时
还有2个空槽，恰好允许第八个请求准入。这也解释了问题取决于请求到达时序：一次
选入8个请求时可以正常满载。停滞期间日志中的 full / SWA token 占用约5% / 12%。

实际代码位置为 SGLang 的 `srt/speculative/spec_info.py:is_dflash_family`、
`srt/managers/scheduler.py:init_model_worker` 中的 delayer 初始化与
`_get_new_batch_prefill_raw` 中的准入检查，以及
`srt/managers/min_free_slots_delayer.py`。属于默认 refill 合批策略在本负载下
造成的准入饥饿。显式传 `--min-free-slots-delay 1` 可以关闭这项等待策略，仍保持
64容量与 NPU Graph。CPU 最小复现覆盖本地8槽/7运行被挡、本地9槽/7运行放行，
以及显式设置1后放行；原始结果在 `admission_policy_repro.json`。
该参数的八卡16K B64端到端回归尚未执行，不能把策略复现当成修复后的吞吐验收。

## 后续优化顺序

1. **关闭 refill 等待后验收默认容量的 B64。** 保持64容量，显式传
   `--min-free-slots-delay 1`，复测分批到达、冷/热16K输入与真实满 batch稳态。
2. **小 batch优先dense/W8A8。** 检查激活量化与投影融合、权重读取和小M流水，
   保持G256、BF16边界和数学语义。仅优化draft的总收益有限。
3. **先做页表元数据的明确冗余消除与有效范围优化。** 目标是上述两次2.08 ms映射，
   同时审查窗口copy；保持地址、长上下文、dummy request和replay语义。
4. **大 batch优先target routed GEMM，并拆解HCCL等待。** 用独立权重带宽/解码流水
   对照确定限制，再做kernel或通信调度修改；不能从本轮PMU比例直接断言单一瓶颈。
5. **随后收敛路由、mHC和简单Torch任务。** Engram专用kernel本轮不足0.3 ms，
   不列为首要目标；其投影成本仍计在dense类别。

本轮交付是profiling、测试工具和瓶颈定位，未修改运行时kernel或默认启动参数。

## 复现与验收

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONPATH="$PWD:$PWD/moe_ascend_npu:${PYTHONPATH:-}"

# 默认配置的冷输入基准；B64可暴露本文记录的准入问题。
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/serve_dsv41_8npu.sh --random-seed 171164994

deepseek_v4_1_kernels/.venv/bin/python scripts/benchmark_dsv41_decode.py \
  --url http://127.0.0.1:31088 --input-tokens 16384 --balance-dp \
  --concurrency 1 2 4 8 16 32 --tokens 512 --rounds 3 \
  --prompt-task 'Explain in detail how CPU caches, memory bandwidth, matrix multiplication, and NUMA placement interact during language model inference. Give concrete examples and calculations. Write at least 2000 words.' \
  --output runs/decode16k/baseline.json

# 单独启动诊断服务，前一个服务须先退出。
SGLANG_DSPARK_DEBUG_DUMP=all ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/serve_dsv41_8npu.sh --max-running-requests 72 --random-seed 171164994

deepseek_v4_1_kernels/.venv/bin/python scripts/profile_dsv41_decode.py \
  --input-tokens 16384 --tokens 1024 --concurrency 1 2 4 8 16 32 64 \
  --num-profile-steps 8 --prime-cache-min-concurrency 64 --output runs/decode16k/profiles

python scripts/analyze_dsv41_decode_profile.py runs/decode16k/profiles \
  --output runs/decode16k/profile-summary.json
python scripts/test_decode_profile_analysis.py
```

完成56份rank trace、每份八个完整step，以及七档采集前event分析；CPU测试覆盖
跨rank同一步配对、响应乱序映射、重叠任务去重和采集开头不完整target的排除。
原始输入/输出、CSV、JSON、trace、环境manifest和日志保留在本地忽略目录
`runs/decode16k-20261106/`。测试服务已关闭，八卡已释放。
