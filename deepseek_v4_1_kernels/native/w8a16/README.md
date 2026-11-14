# INT8 G256 × BF16 / FP16 GEMM，910B

独立算子入口 `ops/w8a16.py`；模型接入见
`moe_ascend_npu/patches/dsv41_w8a16.py`，加载完成后将INT8权重与raw scale做N16 repack，
forward保持BF16激活与输出，不做激活量化。原独立实验目标是比较 decode 的
W8A16 与现有 W8A8 **激活量化 + GEMM**；800 GB/s 压缩权重有效带宽和大 M
90% MFU 是目标，不能从实现结构推断已经达到。

## 调用、数值与参数

实际调用见 `dsv41_w8a16.py` 和 decode16k profile：K/N 为 5120/1280、1280/32768、
5120/512、4096/1024（8 个独立 weight batch）、8192/5120、5120/4608、2304/5120。
输入为连续 ND `[M,K]` 或 `[M,B,K]`，输出 `[M,N]` 或 `[M,B,N]`，dtype 相同，
GM 基址32B对齐。BF16 为生产对照边界，FP16 为独立实验。M 可为零、无固定上限；B*K ≤65535
（GM→L1 ND2NZ stride）。K 为256倍数，N 为128倍数。

权重启动 repack 为 ND INT8 `[B*N/16,K,16]`；原 `[B*N,K]` 只重排、不解压。
scale 为未折叠 FP16 `[B*N/16,K/256,16]`，非负、有限，且 `128*scale` 可表示为 FP16。
旧 W8A8 的 `G/2` 修正不得传入本入口。每个元素严格执行
`half(int8) * half(scale)`，结果先舍入 FP16；BF16 路径再做 FP16→FP32→BF16 RNE。
Cube whole-K FP32 累加，FIX 一次转回输出 dtype。无激活量化、无组间部分积 workspace。
不保证与 W8A8 逐位一致；独立参考验证的是本入口的反量化和 dot 语义。

| 字段 | 分类 | 原因 |
|---|---|---|
| K/N、B、dtype、BM/BN/BK、workers | JIT 输入 | 模型几何、真正不同的有限资源计划、prepare 查询的最大 AIC 预算 |
| G=256、C0=16、双槽、DotK、各容量/offset、panel 数 | 编译期派生 | 格式/指令约束与资源公式 |
| input/weight/scales/output/workspace 地址、M | runtime | Graph 地址稳定，内容可变；M 不进入 key |
| row/column/batch、有效行数、任务数、实际 blockDim | runtime 派生 | 请求范围和 persistent 循环覆盖 |

默认策略统一为 `M≤16 → BM16`、`16<M≤64 → BM64`、`M>64 → BM256`，BK256。
规则只依赖行数分档、资源预算与任务槽数，没有投影名或具体 K/N 组合特判；
不同 shape 的最终性能面板均不指定 tile，也不进行逐 shape 搜索。
BN 按有限资源计划从256/128/64中选择可填满首波的最大值；不足一波使用64。
BM256 的 L0C、BK512 的双 L1 预算将 BN 限于128。独立数值检查可显式指定合法 BM/BN/BK，以覆盖资源合同。
可选 BN64/128/256，BK128/256/512（整除 K）；BK128 时复用相同 G256 scale，
BK512 含两个 G256。host 拒绝超出预算的组合，不预编译这些组合。
DotK 由双槽 L0A/B 预算取不超过128的16倍数。Cube 有效 M 向16取整，尾行
只初始化实际会读的 padding；FP16/BF16 输入同一布局。不按精确 M 编译。

torch_npu对照使用`npu_weight_quant_batchmatmul`的BF16/G256、ND转置weight与同步转置
scale、`inner_precise=0`，全部shape采用同一布局。该接口要求BF16 scale，因此从
相同原始FP16 scale先转BF16，反量化产品按BF16舍入，与本入口的FP16产品边界不同。
两条路径分别使用独立FP64参考，不将其称为同舍入语义对照。公开Torch接口没有out重载；
benchmark使用同源ACLNN V2 repeatable executor，提前分配固定输出/workspace，
逐shape与真实Torch调用检查结果，并在普通msprof中保留两者的任务边界供核对。
其二维合同不覆盖B8 grouped wo_a；不将其当作直接支持的单调用对照。

## 内存表（byte）

令 `L=BK*BN/2`，`S=ceil(BK/256)*(BN/2)`，`C=L/2`，`F=8192`；AIV 每人拥有连续
BN/2 列，输出就是 `[owned_N16,BK,16]` NZ，无在线转置。所有 offset 为32B倍数。

| buffer | offset / capacity | 生命周期 |
|---|---|---|
| AIV raw INT8 ×2 | `slot*L` / L | MTE2→V，cast 后可覆盖 |
| AIV FP16 scales ×2 | `2L+slot*2S` / 2S | MTE2→V，最后 mul 后可覆盖 |
| AIV decoded chunk ×2 | `2L+4S+slot*2C` / 2C | V→MTE3，store 完成前不可覆盖；FP16/BF16 原地别名只在 cast 消费后 |
| AIV FP32 cast scratch | `2L+4S+4C` / 4F（仅 BF16） | 一个 conversion microchunk；下一次 half2float 前退休 |
| AIC A1 ×2 | `slot*BM*BK*2` / BM*BK*2 | MTE2→MTE1 |
| AIC B1 ×2 | `2*BM*BK*2+slot*BN*BK*2` / BN*BK*2 | workspace→MTE2→MTE1 |
| AIC A0/B0 ×2 | `slot*BM/BN*DotK*2` | MTE1→M；双槽各≤64KiB |
| AIC FP32 C0 | 0 / BM*BN*4 | whole-K MMAD/FIX unit flag保护；M footprint改变时显式退休 |
| GM bridge ×2/worker | `(core*2+slot)*BN*BK*2` / BN*BK*2 | 两 AIV 各写连续一半；Cube 读完才返还 credit |

UB/L1/L0 预算来自 `common/arch2201.h`，host/device 使用同一资源公式；不查询 UB。
workspace 是 GM allocation，期望由 L2 服务，不声明强制驻留，也不把前端字节当作 HBM。

## 事件表与主流水

A1/B1 的 ready/reuse 独立：A1 copy 后即可导入 A0，不必等待 B1。
MMAD 中间使用 unit flag2、tile 最后使用 flag3，FIX 消费 flag3；仅 M footprint
变化时用 FIX→MTE1 event5 退休。UB、GM bridge、L1 和 L0 operands 均为双槽，
每个输出 tile 使用一个 whole-K FP32 accumulator。没有额外 kernel 或整矩阵反量化。

B 个权重矩阵共用任务空间 `jobs=B*ceil(M/BM)*(N/BN)`，persistent worker 领取
`job=core+t*workers`；`batch=job%B`，其余编号映射到 M/N tile，大 M 使用
8×8 locality swizzle。AIC 和两路 AIV 使用相同映射和连续 panel generation，
不逐 batch 发射或等待。B8/M4096/BM256/BN128 共 1024 个 tile，分给 prepare
查询到的全部 20 个 AIC（每个 51 或 52 个）；B8/M6/BM16/BN256 共 32 个 tile。

本地事件 ID 在不同 pipe 对独立。`InitSocState` 是初始化唯一所有者；所有同步显式。

| actor / pipe pair | ID | 首次、发布/消费、复用与退出 |
|---|---|---|
| AIV MTE2→V / V→MTE2 | 0/1 | raw ready/reuse，首轮不等，只有确有后续覆盖才返还 credit |
| AIV MTE2→V / V→MTE2 | 2/3 | scale ready/reuse，最后 mul 后返还 |
| AIV V→MTE3 / MTE3→V | 0/1 | decoded ready/reuse；末轮不发无消费者 credit |
| mixed mode2 | ready0/1、free2/3 | 两 AIV 最后 store 后发布 ready；Cube GM→L1 完成返还 free；已知总任务只发需要的 credit |
| AIC MTE2→MTE1 / MTE1→MTE2 | 0/1 | A1 ready/reuse；copy后发布，最后A0 import后返还 |
| AIC MTE2→MTE1 / MTE1→MTE2 | 2/3 | B1 ready/reuse；首个B0 import前消费，最后B0 import后返还 |
| AIC MTE1→M / M→MTE1 | 0/1、3/4 | 双 L0 operand ready/reuse；末轮显式收回 |
| AIC MMAD/FIX unit flag | 2/3 | whole-K继续/发布/FIX消费；FIX→MTE1 event5只在M footprint变化时等待 |
| AIC S→MTE1、S→FIX | 6、0 | 非默认矩阵寄存器与 FIX 设置可见性 |
| engine→S | 7 | 退出退休实际使用的 MTE/V/M/FIX |

AIV 每个输入 panel 划为两个输出 chunk；按 chunk 发射 Decode(s−1)、Store(s−2)，
每两个 step 发射一次 Load(panel)。输入 panel 和输出 chunk 有独立代次。
一般先发布已完成 chunk，再发下一次 decode；只有 GM free 等待可能阻塞 Scalar 时，
先排入另一槽的 vector 工作，避免卡住本可重叠的计算。Cube 双 L1 / 双 L0，
发射 Compute(s−1) 再 Load(s)，保持已有 grouped GEMM 的一 panel lookahead。
host 按已知非空 tile 裁剪完整 mixed 组；device persistent 步长仍是最大 worker 预算。
末轮依照已知每核 panel 数退休事件，不留下跨 invocation token。

## 删除项与验证范围

已删除固定二进制对照 fixture、benchmark 的额外 tile/plan 入口与历史实验流水账。
拆分 kernel、整矩阵反量化和额外缓冲方案不保留；device 保持单个 mixed kernel。

本入口没有 TPipe/TQue、event pool、动态资源分配、激活量化、FIX scale 修正、
按组导出的部分积或任意 stride/layout fallback；不复制原 kernel 作为另一条兼容路径。
公共层仅在 `native/components.json` 注册新组件，复用已有构建、DeepJIT、发布和采集。

验证：独立 CPU FP64 dot（含 FP16 反量化/BF16 舍入）、全 INT8 值和 FP16 scale 边界、
实际 decode/prefill/尾行/零 M、非默认 stream、改变输入/权重/scale 的 Graph replay、
output/workspace canary、同计划不同 M 复用。普通 msprof 记录匹配 A/B 的逐任务时间；
压缩 payload GB/s、GM 前端与可观测 HBM 分开，大 M 同时报有效/issued FLOP 与峰值来源。
## 使用

从仓库根目录构建 `--components w8a16 w8a8` 到独立输出目录；W8A8 的 quantizer 仍用于启动时生成 INT8 权重，也可用于独立对照。
固定不可覆盖 `versions/<release>`，设置 `DSV41_NATIVE_DIR` 和独立 `DSV41_JIT_CACHE_DIR`。

```python
from deepseek_v4_1_kernels.ops.w8a16 import W8A16, repack_weight

# 原 INT8 [N,K]、未折叠 FP16 [K/256,N]；只在启动时调用。
packed, factors = repack_weight(weight, raw_scales)
call = W8A16().bind(activation_bf16, packed, factors)
call()  # 捕获前准备/预热；捕获和 replay 复用 call 持有的地址。
```

`tests.operators.test_w8a16 --physical 7 --output NEW_DIR` 做数值/Graph，
`--exhaustive` 单独枚举全部允许 scale/code 组合。普通 msprof 使用
`benchmarks.cases.w8a16:create`，配置 `{"rows":6,"k":8192,"n":5120}`；
`:suite` 接受显式 `cases` 列表，组合相同的配对 fixture，不另建采集器。

固定面板为 `benchmarks/configs/w8a16_v41.json`：7种真实投影各覆盖M1/M6/M16/M48/M4096，
wo_b再覆盖M256，共36项。W8A8权重全部启动时repack为NZ，包含B8；独立kernel对照
不受当前模型ND view限制。case只声明几何，不指定tile；M≤64全行独立参考，大M检查
首/中/尾行与完整输出finite。预热和计时中改变激活内容，Graph保持地址稳定。

```bash
python -m deepseek_v4_1_kernels.benchmarks run \
  --physical 7 --library /abs/path/to/versions/RELEASE/libdsv41_kernels.so \
  --factory deepseek_v4_1_kernels.benchmarks.cases.w8a16:suite \
  --case deepseek_v4_1_kernels/benchmarks/configs/w8a16_v41.json \
  --output runs/NEW_CAPTURE --warmup 16 --samples 12 \
  --aic-metrics PipeUtilization
```


## 当前验收（2026-11-14）

**本次21项二维shape两轮均快于torch_npu；尚未做到所有shape超过90% MFU。**
B8 wo_a 共用任务池，未按 batch 串行；新 W8A8 配对面板的 M4096 MFU 为60.9–61.7%。
该 Torch 二维接口不覆盖 B8，因此不能宣称包含 B8、任意 shape 或相同舍入边界的全面超越。
当前版本已完成下文36项 W8A8 NZ配对；小M有收益也有回退，大M只有wkv稳定更快。模型按用户要求统一接入W8A16以移除激活量化；这不表示全shape性能更快。

### 固定产物、清理与数值资格

交付采用单 mixed kernel、双 bridge panel、独立 A1/B1 事件、MMAD/FIX unit flag2/3
和 8×8 swizzle 的统一版本。已撤回未交付的资源/调度实验；七个 native 可执行
源码文件与下述发布产物的快照逐字节一致，Python workspace 恢复相同双槽公式。
删去 workspace helper 中无用的 BM/K 参数和 README 中废弃实验的待验证方案。
没有具体 K/N 特判或逐 case tile 覆盖，M 不进入 JIT key。

固定产物为仓库根目录
`runs/w8a16_cube_busy_20261114/build/versions/9ba861da4354e7abc8f107c5127f4c83ea8337d030e45c9947d8fd89a6d8a9f1/libdsv41_kernels.so`，
SHA256 `0336d4fd2322cd7989ca3035ad5b2b29a591855eab5d99e9c2a60d723f25b32d`。
本次复核没有重建，复用一个 host 组件 w8a16；原构建耗时12.85秒。
21项性能面板使用18个不同 JIT 入口、7种资源计划，只准备实际配置。
原始 swizzle 资格的空 cache 首次 bind 为9.76秒；本轮已有 cache 的新进程首个
bind 为1.229秒。prepare 时间不计入 kernel time。

- 相关 CPU 单测6项通过；当前固定版本44项独立检查通过，其中42项覆盖完整 FP64 dot、
  非默认 stream、改变输入/权重/scale 后三次 Graph replay、地址稳定和 output/workspace
  canary，另2项为 FP16/BF16 one-hot 逐位反量化检查。包含 B8、小 M、多 tile 和真实尾行。
- 21项配对用例的 eager、三次变更激活 Graph replay、固定地址和独立参考通过。
  M≤64全行参考，大M为首/中/尾行参考及完整输出 finite；不称为大矩阵全量逐元素验证。
- 没有重跑629万 scale/code exhaustive，不把旧版本记录算作当前版本的新验收。
  未接入模型，未验收全模型质量或端到端性能。

### 测量口径与 Torch 身份

物理 NPU7/910B3，20 AIC/40 AIV；普通
`msprof --task-time=on --aic-metrics=PipeUtilization` 的 `Task Duration(us)`。
Torch `2.10.0+cpu`、torch_npu `2.10.0.post6`、CANN9.1。两轮独立进程采用相同
固定产物、CPU affinity、seed6241、resident 面板、预热16次和每变体12样本；
AB/BA交替，激活原地变化。表中每格为第一轮/第二轮各自中位数，不合并或挑轮次。
配对加速比为逐样本 `Torch/native` 的中位数，不由两个中位数相除。

Torch 统一使用 ND 转置 NK weight 和匹配转置的 BF16 scale、G256、inner_precise=0。
公开接口没有 out，计时使用同源 ACLNN V2 repeatable executor 的固定输出/workspace。
每个 shape 全输出 BF16 与真实公开调用逐位核对；两轮共42项 device/stream/task
边界内的 operator/type/block 数、输入输出 shape/dtype/format 身份核对通过。
双方每次计时均只有一个 MIX_AIC 任务。计时排除启动 repack、scale 转换、prepare、
H2D、host 发射及任务间隙。

native 保持 **FP16 scale、FP16乘积舍入后转 BF16**；Torch 使用由同一原始
FP16 值转换的 **BF16 scale、BF16乘积**。双方各有独立参考，性能对照不意味着
精度或舍入边界相同。激活/Cube/输出均为 BF16，没有将激活改成 FP16。

MFU 使用有效 `2*M*B*K*N` FLOP 和 BF16 峰值
`20*4096*2*1.8GHz=294.912TFLOP/s`；M4096各项无行列 padding，有效/issued FLOP相同。
小 M 表中仍按有效 FLOP，不能把16行补齐计算算成有效利用率。
压缩权重读取率为一份 INT8 payload `B*K*N/kernel_time`，scale 字节另计；
没有物理 HBM 字节测量，不将 L2 命中的 GM/workspace 流量称为 HBM 带宽。

### 当前版本的 M4096 七种真实几何

下表来自同一默认版本的7项 native-only resident 面板，包含 B8。它与后续 Torch
配对面板的驻留权重/输出/workspace工作集不同；不跨面板计算 Torch 加速比。

| 投影 | B | K | N | W8A16 µs | BF16 MFU% |
|---|---:|---:|---:|---:|---:|
| wo_b | 1 | 8192 | 5120 | 1280.594 | 90.98 |
| shared_up | 1 | 5120 | 4608 | 728.546 | 89.95 |
| wq_a | 1 | 5120 | 1280 | 235.224 | 77.39 |
| wq_b | 1 | 1280 | 32768 | 1582.812 | 73.61 |
| wkv | 1 | 5120 | 512 | 132.742 | 54.86 |
| wo_a | 8 | 4096 | 1024 | 1599.832 | 58.26 |
| shared_down | 1 | 2304 | 5120 | 370.036 | 88.55 |

### 两轮 Torch 配对：全部21项

B均为1；K/N与上表对应。耗时单位µs，MFU单位%。以下各项全部使用统一默认策略。

| case | torch_npu µs | native µs | native MFU% | 配对加速比 |
|---|---:|---:|---:|---:|
| wq_a_m6 | 38.96 / 40.18 | 30.43 / 31.12 | 0.88 / 0.86 | 1.25× / 1.29× |
| wq_b_m6 | 127.74 / 129.88 | 75.52 / 77.13 | 2.26 / 2.21 | 1.68× / 1.67× |
| wkv_m6 | 21.36 / 22.63 | 16.70 / 17.12 | 0.64 / 0.62 | 1.28× / 1.31× |
| wo_b_m6 | 134.66 / 135.82 | 67.61 / 69.50 | 2.52 / 2.46 | 1.99× / 1.96× |
| shared_up_m6 | 91.71 / 92.21 | 55.05 / 54.23 | 1.74 / 1.77 | 1.68× / 1.70× |
| shared_down_m6 | 48.72 / 52.03 | 33.27 / 29.52 | 1.44 / 1.63 | 1.45× / 1.74× |
| wq_a_m48 | 40.80 / 42.09 | 33.42 / 33.53 | 6.38 / 6.36 | 1.22× / 1.25× |
| wq_b_m48 | 135.96 / 135.13 | 69.03 / 69.67 | 19.78 / 19.60 | 1.96× / 1.94× |
| wkv_m48 | 29.98 / 30.56 | 17.42 / 17.65 | 4.90 / 4.83 | 1.74× / 1.73× |
| wo_b_m48 | 137.57 / 139.57 | 58.95 / 61.03 | 23.16 / 22.37 | 2.32× / 2.29× |
| shared_up_m48 | 93.21 / 97.35 | 54.98 / 52.85 | 13.97 / 14.53 | 1.71× / 1.85× |
| shared_down_m48 | 52.13 / 54.83 | 23.89 / 26.20 | 16.07 / 14.66 | 2.16× / 2.11× |
| wo_b_m256 | 183.37 / 181.65 | 133.89 / 132.01 | 54.39 / 55.16 | 1.37× / 1.37× |
| wo_b_m4096 | 1342.85 / 1341.53 | 1268.25 / 1278.44 | 91.87 / 91.13 | 1.06× / 1.05× |
| shared_up_m4096 | 870.55 / 872.52 | 716.28 / 717.27 | 91.49 / 91.37 | 1.22× / 1.22× |
| wq_a_m4096 | 249.85 / 252.46 | 228.30 / 227.54 | 79.74 / 80.00 | 1.09× / 1.11× |
| wq_b_m4096 | 2013.73 / 2042.04 | 1550.60 / 1570.37 | 75.14 / 74.19 | 1.30× / 1.30× |
| wkv_m4096 | 155.62 / 157.37 | 133.22 / 133.51 | 54.66 / 54.54 | 1.17× / 1.18× |
| shared_down_m4096 | 412.01 / 413.42 | 387.16 / 388.50 | 84.64 / 84.35 | 1.06× / 1.06× |
| wo_b_m1 | 137.49 / 137.98 | 86.99 / 87.64 | 0.33 / 0.32 | 1.58× / 1.57× |
| wo_b_m16 | 147.36 / 149.11 | 77.64 / 78.82 | 5.86 / 5.77 | 1.91× / 1.89× |

本面板 M6 加速1.25–1.99倍，M48加速1.22–2.32倍，M4096加速1.05–1.30倍；
wo_b M1/M16/M256分别约1.57–1.58/1.89–1.91/1.37倍。所有已测二维项两轮均快，
但不外推到未测 shape。M4096只有 wo_b/shared_up 稳定达到90% MFU；
其余二维项约54.5–84.6%，B8仍为58.3%。wo_b M6 的 INT8 payload 读取率为
约603–620GB/s，本面板小 M 尚未达到800GB/s。两个全 shape 性能目标仍未完成。

原始数据均在仓库根 `runs/w8a16_cube_busy_20261114/`：
`checks/retained` 为44项资格，`profile/swizzle` 为7项M4096，
`profile/torch_a` / `profile/torch_b` 为当前两轮配对，
`torch_current_performance.json` / `torch_current_identity_checks.json` 为逐样本与身份汇总。

## W8A8 NZ重新配对（2026-11-14）

**当前 W8A16 不能全面超过 W8A8，即使把激活量化计入 W8A8。**
两轮 M6 均更快的是 wkv、wo_b、shared_down；wq_a、B8 wo_a、shared_up 均更慢。
M4096只有wkv两轮更快，其他六种投影均更慢。比较的是单算子设备任务时间，未接入模型。

### 范围、布局与资格

- 固定36项：七种真实几何各覆盖M1/M6/M16/M48/M4096，另wo_b M256；
  配置为 `benchmarks/configs/w8a16_v41.json`，case不指定tile，双方沿用默认策略。
- **W8A8所有权重包含B8统一在启动时转成NZ**；这次独立kernel比较不受模型ND view约束。
  NZ repack不计入稳态时间。B8仍是一个 batched GEMM 调用，所有batch一起分配任务；
  不将8次独立调用的耗时冒充本结果。
- 同一BF16激活、原始INT8 NK code和FP16 scale；W8A8 scale按合同乘128，在FIX用1/128
  补偿，并包含G256激活量化。W8A16保留原FP16产品→BF16反量化、whole-K FP32累加。
  两算法按各自独立参考验证，不宣称输出逐位等价或相同舍入边界。
- 新固定双组件产物为仓库根
  `runs/w8a16_w8a8_recompare_20261114/build/versions/bfeebddbab4d877c72badbb5c8173eefd30e374d22188dfff1551f7d11b882aa/libdsv41_kernels.so`，
  SHA256 `33d9d3f0e1a7b1787b5e182bb8ad785095a7c415290554b1711c680536bd0935`。
  W8A16七个可执行源码与前述9ba产物逐字节一致，W8A8十四个可执行源码与既有基线一致；
  没有修改任一kernel、数值、tile或调度。host构建81.91秒，源身份记录见本任务`source_identity.json`。
  面板实际使用21个W8A16逻辑入口、21个W8A8 GEMM入口和15个量化入口；不预展开组合，M不进入key。
  本轮未单独测完整空cache准备时间，不将构建时间或中断后缓存命中时间称为空cache bind时间。
- 新产物36项eager及三次改变激活后的Graph replay、地址稳定检查均通过。
  W8A8独立INT64分组参考并逐位检查完整Q/scale；W8A16独立FP64 dot。
  M≤64检查全部行，M256/M4096检查首/中/尾行且完整输出finite；没有新增全矩阵或全模型资格声明。

物理NPU7/910B3，20 AIC/40 AIV，CANN9.1；两轮独立进程，相同固定产物、CPU affinity、
seed6241、resident面板、预热16次和每变体12样本，AB/BA交替并原地改变激活。
普通 `msprof --task-time=on --aic-metrics=PipeUtilization`，逐个device/stream/task边界
核对归属：每次W8A8为1个量化AIV任务加1个MIX_AIC GEMM，W8A16为1个MIX_AIC任务。
下表每格为第一轮/第二轮各自中位数，单位µs；两轮不合并，不挑轮次。
W8A8“和”为每次调用两个任务之和的中位数，排除间隙；分项中位数之和不必等于“和”。
配对加速比为逐样本 `W8A8任务和/W8A16任务时间` 的中位数；大于1为W8A16更快，1%以内视为相当。
计时排除repack、prepare、H2D、host发射与任务间隙；不使用Event或Graph区间代替kernel time。

### 全部36项设备时间

| case | W8A8量化 | W8A8 GEMM | W8A8和 | W8A16 | 配对加速比 |
|---|---:|---:|---:|---:|---:|
| wq_a_m1 | 5.59 / 5.57 | 17.41 / 17.68 | 23.05 / 23.38 | 32.93 / 33.72 | 0.69× / 0.69× |
| wq_b_m1 | 2.95 / 2.97 | 72.46 / 68.73 | 75.38 / 71.68 | 73.49 / 72.87 | 1.03× / 0.99× |
| wkv_m1 | 2.88 / 2.83 | 15.12 / 15.21 | 17.98 / 18.05 | 17.64 / 17.17 | 1.02× / 1.06× |
| wo_a_m1 | 13.52 / 12.87 | 58.80 / 53.45 | 72.69 / 66.31 | 63.67 / 62.70 | 1.14× / 1.06× |
| wo_b_m1 | 7.90 / 7.96 | 74.84 / 66.72 | 82.87 / 74.68 | 70.81 / 69.97 | 1.17× / 1.06× |
| shared_up_m1 | 3.88 / 3.89 | 44.01 / 45.38 | 47.92 / 49.21 | 53.99 / 53.87 | 0.89× / 0.92× |
| shared_down_m1 | 3.67 / 3.66 | 27.57 / 29.47 | 31.31 / 33.13 | 26.68 / 31.93 | 1.17× / 1.02× |
| wq_a_m6 | 3.23 / 3.27 | 17.88 / 17.85 | 21.10 / 21.15 | 30.02 / 30.81 | 0.70× / 0.69× |
| wq_b_m6 | 2.75 / 2.77 | 64.65 / 70.43 | 67.39 / 73.24 | 66.43 / 63.94 | 1.01× / 1.14× |
| wkv_m6 | 2.84 / 2.87 | 15.48 / 15.36 | 18.43 / 18.31 | 17.39 / 16.82 | 1.05× / 1.08× |
| wo_a_m6 | 9.00 / 8.99 | 33.51 / 31.25 | 42.50 / 40.28 | 57.76 / 54.88 | 0.74× / 0.74× |
| wo_b_m6 | 6.71 / 6.78 | 68.03 / 62.99 | 74.79 / 69.79 | 57.67 / 58.72 | 1.30× / 1.18× |
| shared_up_m6 | 3.69 / 3.77 | 35.82 / 35.26 | 39.43 / 39.07 | 49.63 / 49.92 | 0.80× / 0.78× |
| shared_down_m6 | 2.98 / 2.87 | 26.21 / 26.93 | 29.21 / 29.83 | 25.46 / 26.04 | 1.16× / 1.14× |
| wq_a_m16 | 5.69 / 5.64 | 15.46 / 15.47 | 21.19 / 21.42 | 30.70 / 30.58 | 0.70× / 0.69× |
| wq_b_m16 | 3.16 / 3.27 | 66.62 / 65.96 | 69.78 / 69.22 | 63.73 / 64.60 | 1.11× / 1.06× |
| wkv_m16 | 3.06 / 3.12 | 14.10 / 14.15 | 17.19 / 17.31 | 16.90 / 16.59 | 1.02× / 1.04× |
| wo_a_m16 | 9.89 / 10.43 | 37.45 / 37.04 | 47.26 / 47.37 | 57.26 / 55.74 | 0.83× / 0.85× |
| wo_b_m16 | 7.20 / 7.57 | 62.42 / 58.90 | 69.71 / 66.51 | 57.07 / 55.24 | 1.23× / 1.20× |
| shared_up_m16 | 4.19 / 4.16 | 39.44 / 31.94 | 43.60 / 36.25 | 50.24 / 49.64 | 0.87× / 0.73× |
| shared_down_m16 | 3.91 / 4.02 | 26.73 / 26.21 | 30.64 / 30.22 | 25.11 / 24.25 | 1.22× / 1.25× |
| wq_a_m48 | 9.01 / 8.91 | 18.29 / 17.99 | 28.37 / 26.95 | 33.59 / 34.32 | 0.82× / 0.79× |
| wq_b_m48 | 4.25 / 4.73 | 80.34 / 92.19 | 84.63 / 96.98 | 65.06 / 62.56 | 1.30× / 1.55× |
| wkv_m48 | 3.96 / 4.07 | 16.83 / 16.70 | 20.79 / 20.86 | 17.60 / 17.10 | 1.18× / 1.22× |
| wo_a_m48 | 13.69 / 15.79 | 45.32 / 44.38 | 59.48 / 60.15 | 59.44 / 59.95 | 1.00× / 1.01× |
| wo_b_m48 | 8.97 / 10.33 | 71.31 / 67.74 | 80.19 / 78.24 | 57.86 / 59.22 | 1.39× / 1.32× |
| shared_up_m48 | 6.14 / 6.11 | 45.67 / 42.77 | 51.70 / 49.17 | 54.15 / 54.79 | 0.96× / 0.89× |
| shared_down_m48 | 5.22 / 5.95 | 27.93 / 32.03 | 33.14 / 37.99 | 26.44 / 25.47 | 1.24× / 1.49× |
| wq_a_m4096 | 60.52 / 59.57 | 157.04 / 150.59 | 216.71 / 210.51 | 227.16 / 227.45 | 0.95× / 0.92× |
| wq_b_m4096 | 20.80 / 22.59 | 1006.11 / 1030.63 | 1027.08 / 1053.22 | 1520.56 / 1499.86 | 0.68× / 0.70× |
| wkv_m4096 | 99.03 / 97.83 | 84.23 / 84.73 | 181.75 / 182.41 | 134.50 / 135.72 | 1.36× / 1.34× |
| wo_a_m4096 | 497.04 / 498.90 | 819.18 / 810.48 | 1316.65 / 1309.55 | 1530.27 / 1511.50 | 0.86× / 0.87× |
| wo_b_m4096 | 121.88 / 124.80 | 763.64 / 751.26 | 885.22 / 874.19 | 1276.34 / 1264.17 | 0.69× / 0.69× |
| shared_up_m4096 | 81.31 / 81.17 | 455.29 / 450.03 | 536.58 / 531.25 | 731.86 / 726.11 | 0.74× / 0.73× |
| shared_down_m4096 | 35.53 / 36.53 | 252.59 / 244.37 | 288.20 / 280.90 | 376.68 / 374.93 | 0.77× / 0.75× |
| wo_b_m256 | 13.30 / 15.06 | 73.92 / 71.45 | 87.11 / 86.51 | 133.33 / 136.04 | 0.65× / 0.63× |

### M4096的当前MFU与结论

MFU只对W8A16按BF16峰值294.912TFLOP/s计算，有效/issued FLOP相同；
不将INT8 W8A8吞吐除以BF16峰值。该36项面板与上文7项native-only、21项Torch面板的
驻留权重/输出/workspace不同，以下是本次重新配对所得值，不跨面板计算收益。

| 投影 | W8A16有效TFLOP/s | W8A16 BF16 MFU% | 相对W8A8耗时变化% |
|---|---:|---:|---:|
| wq_a | 236.3 / 236.0 | 80.1 / 80.0 | +4.9 / +8.3 |
| wq_b | 226.0 / 229.1 | 76.6 / 77.7 | +47.7 / +43.3 |
| wkv | 159.7 / 158.2 | 54.1 / 53.7 | -26.4 / -25.4 |
| wo_a | 179.6 / 181.9 | 60.9 / 61.7 | +16.3 / +15.5 |
| wo_b | 269.2 / 271.8 | 91.3 / 92.2 | +44.0 / +44.5 |
| shared_up | 264.1 / 266.2 | 89.5 / 90.3 | +36.0 / +36.8 |
| shared_down | 256.6 / 257.7 | 87.0 / 87.4 | +30.6 / +33.3 |

- M1：wkv、wo_a、wo_b、shared_down两轮更快；wq_a/shared_up更慢；wq_b配对变化跨轮变号。
- M6：wkv、wo_b、shared_down两轮更快；wq_a、wo_a、shared_up更慢；wq_b一轮相当、一轮更快。
- M16：wq_b、wkv、wo_b、shared_down两轮更快；其他三项更慢。
- M48：wq_b、wkv、wo_b、shared_down两轮更快；wq_a/shared_up更慢；B8 wo_a两轮差异均小于1%。
- M256：wo_b的W8A16慢53.5/57.7%。M4096仅wkv快25.4–26.4%；
  其他项慢4.9–47.7%，其中wo_b即使MFU达到91.3/92.2%，仍比包含量化的W8A8慢44.0/44.5%。

小M仅按一份压缩INT8 payload计算读取率，不称为物理HBM带宽；
wo_b M6约714–727GB/s，M16约735–759GB/s，仍未达到800GB/s。
大M只有wo_b两轮超过90% MFU；shared_up为89.5/90.3%，其余低于90%。
当前不满足全shape 90% MFU和小batch 800GB/s目标。
部分基线有明显跨轮波动（例如shared_up M16的GEMM为39.44/31.94µs），两轮均保留；
不按跨轮平均或较快单轮宣称稳定收益。

原始数据在仓库根 `runs/w8a16_w8a8_recompare_20261114/`，正式两轮为
`profile/nz_a`与`profile/nz_b`，数值/Graph资格为`profile/nz_a/checks.json`，
逐样本与分项汇总为`performance.json`。先启动的ND资格作业已在性能采集前按用户最新
要求中断，未纳入任何性能结论；其取消记录单独保留，未覆盖旧数据。

## FP16 / BF16配对方案（2026-11-14）

固定当前实现，仅比较已存在的dtype分支。FP16激活/Cube/输出直接使用FP16反量化产品；
BF16分支仍执行FP16→FP32→BF16 RNE。两者默认tile、panel、worker、INT8权重与FP16
scale相同，不因FP16空出的UB容量换tile。GM元素均为2B；共享输入、权重、scale和
workspace地址，输出分别持有稳定地址，顺序调用不同时使用共享缓冲。

fixture为`benchmarks.cases.w8a16_dtype:suite`，沿用36项几何。输入先取两种dtype
都能精确表示的值，两组输入在测量边界之外原地切换；Graph中不做额外输入/输出cast。
分别用对应dtype的独立FP64 dot检查输出；M≤64全行，大M检查首/中/尾行及完整finite，
三次改变输入Graph replay检查地址稳定。不能把两种dtype输出称为相同精度或逐位等价。
先数值/Graph，再在物理NPU7做两轮普通msprof，seed6241、预热16次、每变体12样本，
AB/BA交替，使用Task Duration(us)和PipeUtilization；报告完整dtype分支差异，不把
全部时间差直接归因于两条cast。未更改host/device实现；当前尚未形成性能结论。
