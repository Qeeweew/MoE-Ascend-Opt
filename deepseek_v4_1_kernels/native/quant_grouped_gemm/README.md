# MXFP4 / INT4 × FP16 grouped GEMM，910B

## Persistent blockDim 合同

实际任务来自设备路由 metadata，保留完整 worker 预算；不按 activation 容量猜有效核数。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

FP16 activation/output、whole-K FP32 accumulation。原生 FP16 NZ 布局只含硬件
C0=16（32字节），不含 Width、PACK_N 或 packed-panel-K。压缩权重保持4bit；
新旧 flat Tensor 的形状相同、顺序不同，**旧权重必须在启动时重新 repack**。

## 数值与接口

- A/C 为连续 ND FP16 `[M,K]` / `[M,N]`。K 为32的正倍数且≤65535，N为64倍数。
- P 为 INT32 `[E,K*N/8]`，对应 UINT8 `[E,N/16,K,8]`。低位 nibble 在前；
  MXFP4 为 signed rank，INT4 为原二补码 −8..7。
- S 对应 `[E,N/16,K/32,16]`。MXFP4 默认 UINT8，按自然 N16 顺序保存 FP16
  S/2 高字节；E104..143，负 normal 标记 `-S/2*2^10`，由 `LeakyReLU(-2^-10)` 精确恢复。
  INT4 为非负有限 FP16 scale；MXFP4 FP16 scale 只在显式 reference build 开启。
- MXFP4 解码顺序为 `int42half → abs → INT16 sub_relu → INT16 add → mul`。
  中间得到精确2×FP4，乘 S/2 后得到原来的 FP16 权重。INT4 跳过中间三步。
- Cube 继续按有效 M 向16对齐，whole-K FP32 accumulation，经 F322F16 写回；
  量化算法、舍入和 tagged-subnormal 语义未改变。
- 路由为 INT64 compact metadata：头 `[active,valid_rows,0,1]`，条目
  `[expert,begin,rows,0]`。专家及区间合法、非空、互不重叠；未路由输出不写。
  M 无固定上限。Graph 固定地址，允许原地改变输入、权重、scale 和路由。

调用链：`ops/quant_grouped_gemm.py → binding.cpp → launch.cpp → grouped_gemm.asc`。
`MXFP4WeightPacker(k,n)` 自动选择启动时 UB chunk；显式 panel_k 仅控制启动时工作量，与上述
最终格式无关；不再接收 block_n。CPU 独立参考和 NPU startup packer 使用同一字节合同。

Resident checkpoint loader 先按 TP 切出压缩 shard，再逐专家调用
`MXFP4WeightPacker.load_cpu`，直接写入常驻 P/S。启动 repack 与 GEMM 的 BM/BN、
StepK 无关，decode/prefill 共用同一份4bit权重；推理和 Graph replay 不重复 repack。
已分配 P/S 可以在图外原地重新加载，Graph 持有的地址保持稳定。
独立验收入口 `tests/operators/test_mxfp4_grouped_gemm.py` 使用这条实际 NPU repack 链路，
同时逐字节对照 NumPy 布局参考、用原始 checkpoint 解码的 FP64 dot 验证 GEMM。

## 布局、向量与资源计划

两个 AIV 各拥有连续一半 N16 blocks，局部流为 `[owned_N16,StepK,16]`。
解码始终使用完整128-lane、NORMAL mask 和显式 repeat；UB 输出 chunk 由字节容量
决定，可跨越 N16/K32 block。MTE3 将每个 chunk 连续写入 GM panel
`[BN/16,StepK,16]`，两位生产者发布完整 panel 后 Cube 才读取。
GM→L1 为一次普通 copy；activation 仍用 ND2NZ，MTE1 保留既有右操作数转置。

一个 N16 FP16 scale 行恰好32字节。主 `asc_mul` 的 src1 block stride和repeat stride
均为0，直接广播该行到完整128-lane，无需在 UB 先展开成128个 scale。
compact byte 行只有16字节，不能直接作为这组向量指令的未对齐地址：先
UINT8→FP16 数值、FP16→INT16、左移8位，再恢复 sign tag。已消费的 raw scale 槽
用于原地保存对齐 FP16 行，先原地恢复 sign tag，再通过 INT16 加0复制到独立 scale span。
这个 span 的前缀还兼任 byte conversion 临时区，使用前后有明确 V RAW barrier。
scale 为奇数 K32 行时，MTE2 的 UB 行尾补齐仅影响暂存；转换按有效行数读取。

BM 仍为16/128/256；BN 从64到256按两个硬件 C0（32元素）递增，选择整除 N 且
满足 L0C 的最大值，不再排除 decode BN192。只编译实际绑定配置，不预展开容量表。
自动 BM 选择策略保留。
输入容量按 UB 预算取二次幂；whole K 能满足预算时取其精确容量。
StepK 是 UB/L1 可容纳的最大 K32 整除块；输出与 micro 容量分别推导。一个 panel
按 K32×C0 原子平分两份，使两个输出槽交错解码/写回，有效数据可放进一个槽时也保留这段重叠。
不受 N stripe 限制。不使用模型尺寸表、精确 M 特化或运行时重新编译。

| 参数 | 分类 | 用途 |
|---|---|---|
| K/N、BM/BN、encoding、experts、workers | bind-stable JIT | 实际模型、有限资源计划与查询确定的 persistent grid |
| StepK、dot K、input/output/micro 元素容量、arena offsets | 编译期派生 | UB/L1/L0 资源与 K32 整除合同 |
| 六个 GM 地址 | runtime | Graph 地址固定，内容可原地改变 |
| active expert、row ranges、panel generations、Cube tail M | runtime 派生 | live compact route；不按精确 M 编译 |

## 内存与生命周期

`P=Layout`，`S=PanelShape`；offset 均为字节。没有 TPipe/queue/event pool 或
SDK scratch 服务，沿用该算子完整192KiB手工 UB 合同；L1/L0 采用 arch2201 预算。
所有槽位与间距在编译期固定，静态断言检查总容量、对齐及资源边界。

| 缓冲区 | offset / capacity | 所有权与复用 |
|---|---|---|
| code UB ×2 | `slot*CodeCapacity`；每槽 `Memory.local_elements/2` | MTE2→V；最后 int42half 后归还 raw credit |
| raw scale UB ×2 | `ScaleOffset+slot*ScaleSlotBytes`；每槽 `Memory.local_elements/16` | MTE2→V；byte 原地转 FP16；复制到 scale span 后归还 |
| decoded scale UB | `ScaleOutputOffset`；`FactorBytes=Memory.local_elements/16` | 临时 byte conversion → aligned N16 FP16 scales；下一 panel unpack 前退休 V |
| threshold UB | `ThresholdOffset`；256B | 常驻 FP16 bits(4) |
| absolute UB | `AbsoluteOffset`；`MicroElements*2` | 一个 arithmetic microtile；bank-phase gap 与 decoded 分离 |
| decoded UB ×2 | `DecodedOffset+slot*DecodeCapacity`；每槽 `OutputElements*2` | rank→权重原地计算；V/MTE3 独立 chunk credits |
| A1/B1 L1 ×2 | `slot*A1Bytes` / `2*A1Bytes+slot*B1Bytes` | MTE2/MTE1；容量 `Rows*StepK*2` / `BN*StepK*2` |
| A0/B0 ×2 | `slot*A0Bytes/B0Bytes` | MTE1/MMAD；`Rows*DotK*2` / `BN*DotK*2` |
| L0C FP32 | 0；`Rows*BN*4` | whole-K accumulation；MMAD/FIX unit flags |
| GM workspace ×2/worker | `(core*2+slot)*S::workspace_panel_bytes` | `StepK*BN*2`；两 AIV 写连续半段，Cube 读完才回收 |

## 事件与流水

任务游标、循环核分配和 prefill swizzle 保留。AIV 发射 Load(s)、Store(s−2)、
Decode(s−1)，但 Store 遇到 GM credit 等待时，先排入另一输出槽的 V 工作。
路由推进必须先确认末尾，Store 才能正确决定是否发布下一次输出复用 credit。
输入 panel 与输出 byte chunk 有独立代次，不混用其槽位生命周期。
AIC 先发射前一 panel 的 MTE1/MMAD，再等待下一 panel 的 ready，保留单 panel lookahead。
910B cross-core wait 会阻塞 Scalar，不能把 pipe 参数理解成异步等待。

| actor / pipe pair | ID | 首次、发布与收尾 |
|---|---|---|
| AIV MTE2→V / V→MTE2 | 0/1 | code ready / reuse；首次无复用等待，未知尾长时收回最后 credits |
| AIV MTE2→V / V→MTE2 | 2/3 | scale ready / reuse；span 复制后 raw 槽可重用 |
| AIV V→MTE3 / MTE3→V | 0/1 | output chunk ready / reuse；覆盖前等 MTE3 |
| cross-core mode2 | ready0/1、free2/3 | 两 AIV 在最终 MTE3 后共同发布；Cube MTE2 读完归还；未知尾长时收回末槽 |
| AIC MTE2→MTE1 / MTE1→MTE2 | 0/1、2/3 | A1/B1 的 ready / reuse；双槽独立 |
| AIC MTE1→M / M→MTE1 | 0/1、3/4 | L0 operand ready / reuse；MMAD 完成后复用 |
| AIC FIX→MTE1 | 5 | M footprint 改变时退休前一 FIX |
| AIC Scalar↔MTE1 | 6 | 非默认矩阵寄存器的可见性 |
| AIC Scalar→FIX | 0 | 初始化 FIX 配置 |
| actor 各 engine→Scalar | 7 | 退出前退休实际仍在用的 engine |

MMAD 中间 unit flag2、最后 MMAD/FIX flag3；短 accumulator 小于10个16×16 fractal
时保留 PIPE_M barrier。Graph 和 eager 使用相同入口，不增加修正 kernel 或 fallback。

## 本轮验收

2026-11-11 最终产物为 `a8155ad4cf5d103f831453791e06161b9bddb5adb6f854dcaeaa990633eab7c6`，
库 SHA256 为 `b1388dda7791fe5ddf87db79905c427f45a775e1615d730f9e7a46536c4c1df2`。
[完整身份、数值检查、逐样本耗时、PMU与逻辑流量](../../../runs/mxfp4_fp16_nz_20261111/final_nz_fp16.json)
保存在本地 runs；当前 `.asc/.h/.cpp` 与该不可覆盖 manifest 逐文件一致。

- CPU 67项通过；48组配置、768项 eager/变更 Graph 通过，含 INT4/MXFP4、
  新 BN、非默认 stream、空工作、输出和 workspace canary。
- 全部40个合法 scale 指数的18项逐位/异步 Graph 检查通过；K65504 的48项边界检查通过。
- 启动 repack 的 compact/FP16 各14例通过，覆盖所有 nibble、40个指数、真实 checkpoint
  和两次变更 Graph。该组件可执行源码与此前已验收产物完全相同，复用其格式检查。
- 六个性能 fixture 各自在采集前完成独立数值/Graph 检查；真实权重使用采样 FP64 dot。

性能统一使用普通 `msprof --task-time=on --aic-metrics=PipeUtilization`，
预热16次、20个样本的 GEMM device task 中位数。排除 repack、激活量化、路由、通信和
host 准备；不使用 Event 或 Graph 时间。旧库为 `74b7e022469cc0db…`，使用匹配的冻结
Python 和旧布局；同 case/seed/预热/CPU affinity。下表变化为新/旧−1，1%内按持平处理。

| K×N / routed rows | 旧版 µs | NZ µs | 变化 |
|---|---:|---:|---:|
| 5120×576 / 6专家各6行 | 26.590 | 26.660 | +0.26%，持平 |
| 288×5120 / 6专家各6行 | 22.742 | 18.572 | −18.34% |
| 5120×2304，真实 gate/up / 6专家各6行 | 83.390 | 80.142 | −3.89% |
| 2304×5120，真实 down / 6专家各6行 | 73.634 | 70.912 | −3.70% |
| 5120×576 / 3专家各129行 | 27.504 | 25.630 | −6.81% |
| 5120×2304，真实 gate/up / 3专家各129行 | 70.022 | 69.710 | −0.45%，持平 |

四项更快、两项持平。FP16 自动 BM 选择保留：小 N prefill 从 BM128/BN192 改选
BM256/BN96，减少权重重复解码；不是固定 M256 的比较。decode 小 N 允许 BN192，
其他真实 decode 仍为 BN256。配置变化来自通用整除、片上容量与既有代价选择，无模型尺寸表。

PMU 中真实 gate/up 的 AIC MAC 仍为12.840µs，AIV Vector 为59.210→61.049µs，
总任务83.390→80.142µs；小 N prefill 的 Vector 为16.180→8.672µs。
收益包含普通 NZ 搬运、分块与 C/V 重叠，不能归为所有向量指令时间都减少。
各 pipe 时间重叠，不相加；记录的 GM/DMA payload 不代表物理 HBM 流量，未采集 HBM 屋顶。

独立空 JIT cache 的 K5120/N2304/E1/BM16 冷 bind 为7.512秒，只准备一个实际入口；
后续五次 bind 中位数0.202毫秒。这是 host 准备时间，不是 GEMM 时间。

启动 repack 接入补验仅构建 `mxfp4_weight` / `quant_grouped_gemm`，产物为
`91dda6d1cc16bbd6d3e0467770bd99dd37b5e0e8c4e711faeef653b58350041b`。
99项 CPU 检查、110项 MXFP4 repack→GEMM eager/变更 Graph、28项 INT4 回归及
14组 compact repack 逐字节检查通过，含真实 gate/up、down checkpoint。
Resident loader 的 TP2 两个分片、EP 全局专家编号和四个投影检查通过。
14个可执行源码文件与上述性能产物一致，沿用其性能结果；
[接入验收记录](../../../runs/mxfp4_fp16_repack_commit_20261111/validation.json)保存在本地 runs。
没有重新验收整模型 HTTP、任务质量或多卡 MoE。旧权重需要重新 repack。
