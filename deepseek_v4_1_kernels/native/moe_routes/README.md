# MoE route boundaries

## Persistent blockDim 合同

gather 按输出路由行容量×ceil(hidden/转换容量)，combine 按输出 token 行数×列tile；输入 token 行数不能代替 gather 路由容量。partition 为 metadata actor 加 ceil(slots/route_chunk)。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

本轮按真实调用保留 gather/combine/EP partition，删除仅供已弃用 AF GMM 使用的
`RouteTilePlans` host/device 接口及 descriptor 头；native GMM 直接消费 grouped metadata。
不迁移或重新接回 AF 路径。

BF16 gather 经 FP32 转 FP16，输出 expert-major rows，并用精确 8-byte DMA 写 inverse。
Combine 按原 top-k slot 顺序在 FP32 加权相加，最后 RNE 写 BF16；负 expert ID 跳过，
全部有效路由必须有有效 inverse。gather 的 live 总行数来自 metadata[1]，不读回 host。
EP partition 按连续 expert 范围平移 ID、offset/order，并发布本地 counts/grouped metadata。
路由内容、空专家、无效 ID 在 Graph replay 中变化，全部缓冲地址由调用者保持稳定。

| 字段 | 分类 | 原因 |
|---|---|---|
| hidden,topk,worker budget,capacity计划（conversion） | JIT 输入 | 实际绑定物理 shape、stride 和 worker 计划 |
| experts,worker budget（partition） | JIT 输入 | 固定 EP 范围与容量 |
| tiling,row/column step,layout offsets | 编译期派生 | 保留原 rows>=4*workers 的 2048/8192 容量选择；不单独形成轴 |
| rows/slots/first、gather output_rows、GM 地址、order/inverse/ids/weights/metadata 内容 | runtime 输入 | 地址稳定、内容可变 |
| live total、路由位置、实际 tile tail | runtime 派生 | 有效 metadata 与循环坐标决定 |

令 E=align16(capacity)。下表保留原 UB 布局，均 32B 对齐，无 L1/L0 或 GM workspace。

| span | offset bytes | capacity bytes | 所有权/别名 |
|---|---|---|---|
| raw | 0 | 2E | MTE2→V |
| fp | 2E | 4E | V conversion |
| combine accumulator / gather output | 6E | 4E / 2E | 入口互斥 |
| gather inverse packet | 8E | 32 | S→MTE3，与 output 同时存活 |
| combine output | 10E | 2E | V→MTE3 |
| partition IDs / order | 0 / 1024 | 1024 / 2048 | 不同入口；两个顺序阶段 |

Gather 首次 Load→Cast→Store，退休 MTE3→MTE2 后复用输入；inverse packet 当场退休。
Combine 每 tile 清 FP32 sum，逐 slot Load→Cast→Scale/Add，然后 BF16 Store；保持原提前
输入回收，最后无后续覆盖时不发布多余 credit，末 slot 无效仍退休此前 MTE2 等待。
Partition 的 Scalar metadata 和两段 chunk copy 由 kernel 边界向后续消费者发布。

| actor / pipe 对 | ID | 生命周期 |
|---|---|---|
| gather AIV MTE2→V / V→MTE3 / MTE3→MTE2 | 0 | 每 tile 当场交接；退出 MTE2→S 退休最终消费者 |
| gather AIV S→MTE3 / MTE3→S | 0 | inverse 8B packet，每次发布/消费 |
| combine AIV MTE2→V / V→MTE2 | 0 | 每有效 slot load 与输入复用；首次无 seed |
| combine AIV V→MTE3 / MTE3→V | 0 | 输出发布与回收；退出 V→S；有 pending 输入时 MTE2→S |
| partition block 0 MTE2→S / S→MTE3 / MTE3→S | 0 | offsets import、UB 内生成三张表、export 退休后返回 |
| partition route AIV MTE2→V / V→MTE3 | 0 | IDs import 后整数 Vector 平移/范围判断再 export |
| partition route AIV MTE2→MTE3 / MTE3→MTE2 | 0 | order copy、槽复用；最后 MTE2→S 退休 |

迁移使用裸 C API、直接地址与实际配置的 DeepJIT，删除无参数六入口预展开、Tensor view
和共享算术对象；保留容量策略、累加顺序和事件次序。独立参考、changed-route Graph、
空路由与数值边界/尾块按新产物验收，性能只用普通 msprof 任务耗时。

## EP partition

实际入口为 resident MoE 的 `EP>1` 分支；当前八卡启动脚本默认 EP8，384 个专家，
每 rank 48 个专家，top-k=6。IDs 为连续 INT32 `[tokens,6]`，无效路由为 -1；
全局 INT64 offsets 单调且以 0 开始，order 为有效路由的稳定 expert-major slot 序列。
partition 保留 weights 别名，将非本 rank ID 写为 -1；输出 metadata 只定义
`4*(active+1)` 个 INT64 word，order 只定义本地有效前缀，未使用后缀不能被写入。
空请求仍发布零 counts/offsets 和合法空 metadata。地址、live 路由与 first 可在 replay 中复用/变化。

原版的两个标量瓶颈为 block 0 的逐专家 GM 读写，以及 IDs 的逐 slot 循环。
partition 保留既有 256-element chunk 和单核紧凑扫描，将 offsets 一次 DMA 至 UB，
在 UB 生成 counts/offsets/metadata 后批量导出；IDs 用整数 Vector 平移、截断与符号掩码
实现相同范围判断。不增加 kernel、跨核同步或 GM workspace，不改变 gather/combine。
block 0 只生成 metadata，其余 `workers-1` 个 actor 并行处理
IDs/order；block 0 与路由核无依赖，在 kernel 边界一起发布。最大 worker 预算不变，实际按 metadata actor 加 route chunk 数裁剪，
prepare/bind 拒绝少于两个 worker 的 partition 计划。

device 入口只负责初始化和按 block ID 分工。同一 `.asc` 内的两个私有完整阶段
`write_partition_metadata`、`partition_routes` 分别拥有 metadata 和路由 actor 的 UB、
DMA、静态事件及退出退休；布局、chunk、指令顺序和事件生命周期保持不变。

参数分类沿用上表：本地专家数与查询所得 worker 预算编译固定；`route_workers=workers-1`
由预算编译期派生，路由核以 `block_idx-1` 为起点、route_workers 为步长；tokens/slots、first、
地址和所有路由内容保留运行时；256-element chunk 是既有分工，非 batch 限制。
令 `A(x)=align_up(x,32)`，`E=local_experts`，partition UB 计划如下：

| span | offset bytes | capacity bytes | 生命周期/别名 |
|---|---|---|---|
| IDs | 0 | 1024 | MTE2→V→MTE3，每 chunk 退休后覆盖 |
| ID mask / order | 1024 | 1024 / 2048 | IDs 阶段与 order 阶段互斥；沿用 order 地址 |
| global offsets | 3072 | A(8(E+1)) | block 0 的 MTE2→S，扫描期间只读 |
| local counts | 前一 span 末尾 | A(4E) | S→MTE3 |
| local offsets | 前一 span 末尾 | A(8(E+1)) | S→MTE3 |
| compact metadata | 前一 span 末尾 | 32(E+1) | S→MTE3，只导出 header 与 active entries |

以上 span 均 32B 对齐，总量编译检查不超过 arch2201 UB 合同，无 L1/L0。
新增/变更事件均使用各自 pipe 对的静态 ID 0，无首次预发 token：

| actor / pipe 对 | 保护对象与发布/消费 | 退出 |
|---|---|---|
| block 0 MTE2→S | offsets DMA 后，Scalar 扫描前 | 当场消费 |
| block 0 S→MTE3 / MTE3→S | 三张输出表就绪后导出，导出完成后退休 | 当场消费后返回，无跨调用状态 |
| IDs MTE2→V / V→MTE3 | 输入导入→整数向量变换→输出 | 每 chunk 交接 |
| IDs/order MTE3→MTE2 | 导出后允许覆盖复用 span | 最后 MTE2→S 退休 |

整数范围判断保留精确 INT32 语义，不经 FP16/FP32；有效 ID 为 0..383，first 为
实际本地连续专家区间起点，因此减法不会溢出。去掉 GM 逐元素输出和 IDs 标量循环；
紧凑 metadata 扫描在 UB 内由 block 0 执行。
指令依据为 CANN 9.1 `include/c_api/vector_compute/vector_compute.h` 和对应
`impl/c_api/instr_impl/npu_arch_2201/vector_compute_impl/`：INT32 add/max/算术右移、
16-bit not/or。先将低于区间的 ID clamp 到 -1，再用 `(id-local_experts)>>31` 的
补码掩码将上界外 ID 写成 -1；counter mask 在完整整数阶段保持，bitwise 阶段按
两倍 16-bit lane 数设置，完成后恢复 NORMAL。每次 Vector 读后写依赖显式 PIPE_V barrier。

验收范围：独立 CPU prefix/稳定分桶参考、6-token decode、DP 汇总 decode、较大 prefill、
chunk 尾部、全部/零本地路由、首尾 rank、输出 canary/未使用后缀以及 changed-route Graph。
性能使用固定旧/新发布产物、同物理卡/seed/预热/输入顺序的普通 msprof Task Duration；
必要时附 PipeUtilization。

### 2026-11-13 验收结论

物理 NPU7 / 910B3，固定 40 个 AIV：block 0 生成 metadata，39 个路由 actor。
新 host 发布 `ff37bb89510d18b4…`，库 SHA256 `593d5946a158243d…`，device 源
SHA256 `abb43b6d851399d9…`；原版发布 `9a01cda1ace80c6c…`，device 源
SHA256 `018f7ce59690f79e…`。完整 manifest、源码快照、各入口 ELF/编译选项与原始
JSON/CSV 保存在仓库根 `runs/moe-routes-ep-20261113/`，不作为运行依赖。

本次 host 增量构建 21.53s。partition 只准备 E=48/96/192、workers=40 三个入口，
0..32768 token 及不同 first 复用这些入口，无请求 M 特化。全新 JIT cache、已建立
NPU context 的首次 bind：E48 为 8.691s（含首次 SDK PCH），后续 E96/E192 分别
0.848/0.841s；相同入口的 warm bind 为 0.062..0.161ms。这些是准备时间，不是 kernel 时间。

代码检查通过，相关 benchmark CPU 单测 16 项通过；独立 partition 的 480 项
eager/changed-route Graph 检查通过，H5120 的现有 EP partition→gather→combine
48 项联合 Graph 回归通过。包含零请求、全空路由、重复 expert slot、首尾 rank、
DP 空洞和输出 canary/未使用后缀；weights 保持别名，所有有效 slot 均保留。

普通 `msprof --task-time=on --aic-metrics=PipeUtilization`，seed=6241，预热 16 次，
每阶段 32 个样本。固定同一 11 用例面板，按原版→新版→新版→原版采集；下面分别列出
两组配对的设备任务中位数（µs），未跨轮次平均。每次 partition 只有一个设备任务。

| 用例 | 原版 A3 | 新版 C1 | 原版 A4 | 新版 C2 |
|---|---:|---:|---:|---:|
| EP8 / 1 token | 5.190 | 3.940 | 4.260 | 3.860 |
| EP8 / 6 token | 5.980 | 3.990 | 5.150 | 3.860 |
| EP8 / 48 token | 11.850 | 3.980 | 10.778 | 3.872 |
| EP8 / 384 token | 13.020 | 4.300 | 12.480 | 4.100 |
| EP8 / 4096 token | 24.070 | 5.320 | 23.370 | 5.140 |
| EP8 / 32768 token | 116.412 | 11.690 | 115.412 | 11.500 |
| EP8 / 6 token / 空路由 | 6.110 | 3.982 | 4.672 | 3.880 |
| EP8 / 6 token / 全本地 | 6.638 | 3.990 | 5.520 | 3.880 |
| EP8 / 4096 token / 全本地 | 21.940 | 5.730 | 21.158 | 5.680 |
| EP4 / 6 token | 8.440 | 4.010 | 7.212 | 3.880 |
| EP2 / 6 token | 11.890 | 4.280 | 11.070 | 4.240 |

两组逐用例/逐任务比较均无超过 1% 的回退，32768-token partition 约 10 倍加速。
原版 32768-token 的 PMU `aiv_scalar_time` 中位数为 100.46/100.51µs、Scalar ratio
94.6%/94.7%；新版为 1.94/1.90µs、21.7%/21.2%，MTE2 ratio 29.5%/29.7%、
MTE3 ratio 32.3%/32.4%。这与去掉 IDs 标量循环一致，剩余大请求开销更多在 DMA
及 chunk 同步；PMU 是跨核聚合，不能把平均 Scalar time 当作 block 0 的单核时间。
逻辑最小 payload 写入 fixture ledger；本次未采集物理 HBM 字节，不将 GM/DMA 流量称为
HBM 带宽，也不构造 FLOP roofline。

EP8 极小请求仍约 4µs，受入口初始化、metadata 与短 DMA 的固定路径影响；与第一版
UB metadata + Vector IDs 的同核实现接近，不能将上述全部收益归因于独占 metadata 核。
保留 UB 内单核紧凑扫描；本次没有重启八卡整模型服务或重新验收全模型质量/TTFT。

### 代码整理复核

当前清理版发布 `88045c4860ba56ef…`，device 源 SHA256 `e553f2404b5cd700…`；
host 库 SHA256 与上述优化版相同。入口缩至 18 行，只做初始化、metadata actor 的
提前返回和路由阶段调用。两个私有阶段的缓冲地址、chunk、核分工与事件次序不变。
三个实际配置的参数/栈元数据相同，设备 `.text` 各减少 8 bytes，编译后仅保留 kernel
函数符号，没有新增 device 调用栈。清理与复核产物在根目录
`runs/moe-routes-cleanup-20261113/`。

新发布的增量构建 12.66s；独立数值/changed-route Graph 480 项与相关 CPU 16 项通过，
修改范围内的 Python 格式/lint、`git diff --check` 通过。E48/96/192 仍各一个入口，
全新 cache 的首次 bind 分别为 8.595s（含 SDK PCH）/0.865s/0.852s，warm bind
0.136..0.154ms。最终入口保留原提前返回形式，其三份完整 device ELF 与实际采集的
清理候选逐字节相同；等价性记录与 SHA256 保留在上述产物目录。

沿用同一卡、seed、11 用例顺序、16 次预热和每阶段 32 样本，普通 msprof 对整理前后
做 AB/BA。第一组有六项配对变化超过 1%，反向采集时相应项全部低于 1%；下面保留
这些待审点的两组配对中位变化，不跨组平均，也不抹除解析器的首组标记：

| 用例 | 第一组配对变化 | 反向采集配对变化 |
|---|---:|---:|
| EP8 / 6 token | +5.51% | -8.72% |
| EP8 / 48 token | +1.02% | -8.45% |
| EP8 / 4096 token | +1.33% | -0.95% |
| EP8 / 32768 token | +1.36% | +0.17% |
| EP4 / 6 token | +6.24% | -18.07% |
| EP2 / 6 token | +12.01% | -31.97% |

其余五项未被标为回退。EP2 的任务中位数为 4.320→5.020µs、6.260→4.222µs；
32K 为 11.550→11.720µs、11.592→11.632µs。结合跨组波动、绝对差异及相同流水，
本次未观察到跨上下文复现的超过 1% 回退；不把这些短任务描述为逐样本严格持平。
本次未重跑全模型。
