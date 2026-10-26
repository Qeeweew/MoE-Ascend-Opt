# DSpark verify-budget 调度：910B3 独立算子

实现：`native/dspark_schedule.asc`、`ops.dspark_schedule.py`。
这是单个 verify-length 算子的替换，尚未接入 SGLang planner、accepted-count 或
完整 DSpark 生成链路。没有修改 SGLang、reference 或 AscendFlow 编译器。

## 为什么需要独立实现

当前 SGLang 的 `ScheduleVerifyLensTopk.execute` 对 NPU 走 Torch 分支。
910B3 的 FP64 conversion 会提示不支持并返回 FP32，但输入 survival 本来已经
是 FP32，省略提升不会丢失排序信息。本机 official eager 与更新 confidence 的
Graph 路径都能正确执行：4185 项数值检查、80 项 Graph 检查通过。
这属于可用性结论；实际代价过高。

M6、gamma6、budget18 的独立 msprof 显示，每次 official 调用产生 39 个任务，
其中 Cumprod、两次 INT64 Sort 和 ScatterElements 共 4 个 AiCPU 任务。
去掉前 3 次 Graph，后 6 次调用的 AiCPU task 时间之和中位数 193.602 us，
全部 task 时间之和中位数 329.852 us。各组中位数：

| 任务组 | 时间 us/调用 |
|---|---:|
| Cumprod / AiCPU | 41.492 |
| 两次 Sort / AiCPU | 67.742 |
| ScatterElements / AiCPU | 84.900 |
| Index / AIV | 51.386 |
| IndexCheck / AIV | 43.954 |

该 profile 是另一轮采集，不能与未 profile 的 event 结果混算 speedup。
原始 task CSV 与聚合见 `benchmarks/results/dspark_schedule_torch_m6_msprof_tasks.csv`
和 `dspark_schedule_torch_msprof_910b3_20261026.json`。

## 两个 Ascend C kernel

1. **prepare**：每组拥有 8 个请求，按 32 列 tile 将 confidence 行读入 UB，
   逐项进行 FP32 连乘。将无效 survival（比较不满足 `>=survival_eps`，包括 NaN）
   置为 -Inf；workspace 是 position-major `[columns, ceil(B/8)*8]`，padding 为 -Inf。
2. **rank / count / clamp**：每组拥有 8 个连续输出。每个有效候选将全体 survival
   按 256 值 DMA 到 UB，做向量比较与精确计数，不逐元素读取全体 GM。
   概率较大的候选先排；概率相同时依次按 position、request 升序。position-major
   线性下标正好给出这个次序，避免 FP64 或把大下标近似转换成 FP32。
   `rank<budget` 的有效候选计入所属请求，最后输出
   `clamp(min_verify_len+selected, max(min_verify_len,1), max_verify_len)` INT32。

`columns=min(gamma,resolved_max_verify_len)`，max 参数为 0 时使用 gamma+1。
budget<=0 跳过 prepare、直接写基础长度。输入 confidence 为连续 FP32 `[B,gamma]`；
gamma>=1，配置满足 `0<=min<=max<=gamma+1`。B 没有接口上限，计数/下标使用 INT64；
输出长度必须能够由 INT32 表示。

每个 block 完整拥有 32B 的请求组；最后一组用 DataCopyPad 只写真实输出字节。
prepare 每次完整写一组 survival 的 32B，避免不同 core 共享尾部写块。
rank 尾 tile 的填充与 DMA 之间显式执行 V→MTE2 退休；复用输入/输出 UB 时也有
相应生命周期同步。代码使用本地 asc-devkit-public-v9.1.0 的 DataCopyPad、CompareScalar、
Select、ReduceSum 等接口，未引入全局 barrier 或 compiler 特性。

prepare 复杂度 O(B*columns)，rank 是 O((B*columns)^2) 的向量扫描基线，
达到 budget 后提前停止当前候选扫描。它优先解决默认少请求数的固定开销；
大请求数仍需要后续更好的并行选择算法，不能把当前实现当作大 batch 的 MFU 最优解。

## API 和 Graph

```python
from deepseek_v4_1_kernels.ops.dspark_schedule import DSparkSchedule

op = DSparkSchedule(library="path/to/libdsv41_dspark_schedule.so")
survival = torch.empty(op.workspace_shape(B, gamma), dtype=torch.float32, device="npu:0")
out = torch.empty(B, dtype=torch.int32, device="npu:0")
op(confidence, budget, min_verify_len=1, max_verify_len=0,
   survival_eps=1e-6, survival=survival, out=out)
```

图内使用时在 capture 前分配并传入 workspace/output，整个 Graph 生命周期保持
输入、输出、workspace 和 op 存活。调用直接使用当前 stream，无 host sync 或
device `.item()`。Graph 内可原地更新 confidence；budget 与配置是 Python 标量，
每个捕获实例固定，不能宣称支持无 recapture 的动态 budget/config。
所有输入、workspace、输出必须互不重叠。

## 精确资格验证

`tests/operators/test_dspark_schedule.py` 的 5469 项记录通过，其中 75 项为更新输入
的 Graph replay。覆盖 B=0..8、33，gamma=1/6/17；B257/1024 的 gamma6、B2049 的
gamma1、B2 的 gamma65/257。包括 6 种配置、预算边界、概率 ties、nextafter、
NaN/Inf、负值、零、eps0 下的次正规数、首尾 canary、32B 输出组与最后 256 值 tile。
gamma>32 验证了 prepare 的 carry，B>320 验证了 40 核以上的循环分工。
主 agent 在物理卡6用中央库独立复验全部 5469 项通过，并额外通过 B1/B6、gamma5
的 30 项 Graph 检查，覆盖真实 checkpoint 的 confidence 列数。

独立 Python 排序不用 argsort/topk/scatter_add，按实际 FP32 survival 精确排序；
INT32 结果完全相同。native masked survival 与官方 **NPU** Cumprod 逐 bit 一致，
包含 -0、Inf 和 NaN 比较的有效性。NPU Cumprod 使用逐步 FP32 连乘，不能误用 CPU
更高精度的 cumprod 中间值作逐 bit 标准：257×17 随机数据中，NPU 与逐步 FP32
全部一致，CPU cumprod 有 2009 元素末位不同，最大差 5.96e-8。

紧凑报告 `dspark_schedule_native_validation_910b3.json` 绑定原生源码、wrapper、库和
测试 hash。official 的独立可用性报告保留于 `dspark_schedule_validation_910b3.json`。

## 同指标性能

物理 910B3 卡2，gamma6、budget=3B、固定 uniform confidence；7 轮、每轮 10 次调用，
取 event 区间除以调用数后的中位数。native 预分配 workspace/output；official 保持
原实现的分配/框架调用。均不含 confidence producer、传输、host budget planner 或模型。
event 区间含发射间隙/Graph 管理，**不是单 task duration**。

| B | official eager us | native eager us | official Graph us | native Graph us |
|---:|---:|---:|---:|---:|
| 1 | 1227.900 | 165.974 | 244.608 | 21.350 |
| 6 | 1277.910 | 166.150 | 319.088 | 23.672 |
| 33 | 1223.538 | 165.086 | 382.766 | 35.226 |
| 257 | 1226.004 | 175.774 | 595.406 | 100.808 |
| 1024 | 1494.044 | 1003.770 | 1456.308 | 995.534 |

B6 Graph 相同区间指标提升约 13.48 倍；B1024 仅约 1.46 倍，反映了平方 rank 扫描。
B6 native Graph host wall 为 30.711 us/次；eager 的 Python 校验/发射间隙仍明显。
原始样本在 `benchmarks/results/dspark_schedule_{torch,native}_910b3_20261026.json`。

这里 B6 指 **6 个请求 × 每请求 6 个 confidence**，最长可验证 gamma+1=7，
不能等同于单请求一次验证 6 个 target token。实际 checkpoint 的 DSpark
block_size=5 对应 gamma5、最长 verify6，需要单独记录该配置的模型性能。

native M6 的另一轮 msprof（后 6 次 Graph、排除最初 3 次）只包含每调用 2 个
AIV task，没有 AiCPU：prepare / finish task 中位数分别为 3.090 / 17.992 us，
两任务时间之和中位数 21.252 us。实际 task 时间及原始 task CSV 见
`benchmarks/results/dspark_schedule_native_msprof_910b3_20261026.json` 与
`dspark_schedule_native_m6_msprof_tasks.csv`。这是单独采集，不与上表混算 speedup。

复现：

```bash
ASCEND_RT_VISIBLE_DEVICES=2 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.upstream.test_dspark_schedule_native --library path/to/library.so
ASCEND_RT_VISIBLE_DEVICES=2 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.benchmarks.dspark_schedule_native --library path/to/library.so
```
