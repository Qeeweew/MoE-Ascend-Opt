# AscendFlow MXFP4 × FP16 grouped GEMM

这是独立、显式选择的 NPU routed-expert 路径：两次 grouped GEMM 与融合 FP32
SwiGLU，FP16 中间存储，BF16 仅在整个专家 MLP 的输入/输出边界转换。
Resident 服务入口显式启用该路径；CPU offload 和 BF16 shared expert 保持独立。
本地算子验收不能替代真实多 NPU 通信和完整模型质量验收。

## 数值与压缩格式

每个本地专家计算 `FP16(accumulate_FP32(A @ FP16(E2M1(W)*S).T))`。
激活、输出和 scale 为 FP16，累加器为 FP32。沿 K 每32个元素一个 scale，
启动时精确保存 **S/2**。权重始终为4 bit，不创建持久 FP16/INT8 权重。

原始 E2M1 幅值为 `0,.5,1,1.5,2,3,4,6`，带独立符号位。启动转换器把 nibble
改为有符号 rank `0,±1,...,±7`，负零规范为0，rank −8禁用。设备先做
INT4→FP16 Cast，再修正 FP16 位模式，不能按普通整数反量化：

```text
b = bitcast_i16(FP16(rank))
twice_fp4 = bitcast_fp16(b + max((b & 0x7fff) - 0x4400, 0))
decoded = twice_fp4 * FP16(S/2)
```

P 为 int32，每 word 打包八个相邻 N nibble。使用 version-2 N-inner 布局，
block_n为64或128；原生K panel不补齐，plain/grouped、small/large共用同一份P/S2。
每专家P恰有`K*N/8`个int32，S2恰有`K*N/32`个FP16。
启动 converter 在压缩字节中转换、分片和重排，不产生持久展开权重。
转换器只接收可精确表示有限非零 FP16 S/2 的 E8M0=104..143，范围外明确拒绝；
调用方保证权重和计算不溢出。原 checkpoint 字节不能直接传给设备 Cast。

设备入口及全部专用 helper 在 `ascendflow_ops/mxfp4.py`，启动转换器在
`builders/mxfp4_grouped.py`，均不读取或导入 AscendFlow examples。

## 张量与路由接口

`ops.MXFP4GroupedGemm(runtime, logical_k=K, logical_n=N, experts=E, metadata=True)`：

| 参数 | 合同 |
|---|---|
| x | 连续 FP16 `[capacity,K]`，已经按本地专家排列 |
| P / S2 | 连续 `[E,packed_stride]`，分别为 int32 / FP16 |
| routing（metadata入口） | 连续 device int64 `[4*(E+1)]`，与其他张量不重叠 |
| out | 可选连续 FP16 `[capacity,N]`，与输入不重叠 |

metadata header 为 `[active,total_rows,status,1]`，随后 `active` 条记录为
`[expert,begin,rows,0]`；未使用记录无定义，消费者只读取活跃前缀。
表只依赖实际路由，与 K/N、BM/BN无关，gate/up 和 down 共用一表。
`out[total_rows:capacity]` 保持原值，消费者不得读取未使用尾部。
LocalExperts 的 SwiGLU 直接读取设备上的 total_rows，只访问有效前缀。
M动态、无固定 batch 上限，不做 host 路由读回，也不为未使用尾部提交 Cube 清零。

`MoERoutes.gather(x, routing, out=..., inverse=...)` 可绑定调用方的完整容量
FP16 `[M*topk,H]` 与 INT64 `[M*topk]` 缓冲；输出与输入/metadata必须不重叠。
Resident SGLang 入口按设备、执行流和本地 H/J 复用 gather、两次GEMM与激活
的内部暂存，各层在同一流上串行使用。combine的模型输出仍单独分配。
扩容发生在Graph捕获外；只保留已被Graph引用的旧代际，避免eager大shape历史
累计占用显存。八卡回归覆盖扩容后的旧Graph replay，不能复用到跨流并发写同一暂存。

```python
routing = router.grouped(logits_fp32, correction_bias, valid_rows=live)
# 由现有dispatch/gather提供按routing.order排列的FP16行。
y = local_experts(sorted_fp16, routing.metadata)
```

`Router.grouped` 直接生成表，不启动 AICPU。M≤8用一个AIV任务完成top-k、计数、
稳定分桶及metadata；更大M在原三个路由kernel的计数规约阶段写表，无额外准备任务。
稳定地址输出、数值合同和CUDA实现参考见[router](router.md)。

`metadata=False`入口接收device int64 `[E]` GroupList：type=0累积exclusive ends，
无前导零，满足 `0 <= ends[0] <= ... <= ends[E-1] <= capacity`。空专家跳过。
`metadata=True`入口只接收上游直接生成的表；两种入口均把路由作为第四个位置参数，
`bind(...,out=...)`提前绑定。LocalExperts共用同一个routing，固定提交两次GEMM和一次激活。

独立的Ascend C AICPU metadata生成器仍可单独实验，调用方显式安排生成任务；
GEMM包装不再分配或生成metadata。该生成器未达到路由融合路径的性能，服务默认使用
Router.grouped的直接输出。

## TP 分片、分块与激活

DSv4.1 为 H5120、I2304。每rank本地宽度 J=I/TP：
GMM1 `[R,H]→[R,2J]`，GMM2 `[R,J]→[R,H]`。
`shard_expert(...,tp_rank=r,tp_size=t)` 在 checkpoint 压缩字节中分片：
W13 拼接对应的 `[gate_local,up_local]`，W2 沿 K 取同一区间。
不能连续切开整个2I轴；J须为32倍数。TP reduction由调用方完成，
这里的 NPU TP 与 CPU offload 的 NUMA TP独立。

| NPU TP | gate/up K×N | down K×N |
|---:|---:|---:|
| 1 | 5120×4608 | 2304×5120 |
| 2 | 5120×2304 | 1152×5120 |
| 4 | 5120×1152 | 576×5120 |
| 8 | 5120×576 | 288×5120 |

K为32倍数、N为64倍数。权重、激活、中间结果和输出全部采用真实尺寸，
不补齐K/N，不裁剪输出，不创建额外GM转换副本；旧padding产物会被接口拒绝。
物理 PANEL_K 与 BM 无关：K≤320 时使用整 K；否则 block_n=64 时使用
`gcd(K,512)`，block_n=128 时使用 `gcd(K,256)`。N 不能被128整除时使用
64列 N-inner block，其他使用128。权重加载须使用算子的 PANEL_K 和 block_n。

每次 GEMM 选择一个 BM：取不超过 mean_expert_rows 的最大2的幂，限制在
16、32、64、128、256。默认 mean 为容量/本地专家数，共享全局容量的 EP
调用方须显式提供估计。Resident 当前使用全局路由容量/全局专家总数，包含
未激活专家，并非活跃专家的实际平均行数。该估计不截断实际专家行数。

每个 GEMM 仅提交一个 `mxfp4_grouped_gemm` 计算入口，完整块和尾块在同次调用内
处理。小 BM 和单 K panel 使用持久任务流，其余使用专家遍历及完整块/尾块流水。
任务流所需 tile plan 由独立 native 准备任务生成；不能将其描述为已融合。
核组数从设备查询，不设置 batch 上限。

TP8 gate/up 物理 PANEL_K=512；BM256 使用 STEP_K=256，其余 BM 使用512。
BM256 双缓冲 L1 占用从 `4*512*(256+64)=640 KiB` 降为320 KiB，满足512 KiB
限制，且不改变权重布局。L0/UB 子块也按容量选择，不使用编译失败后回退。
plain/grouped 共用解码、buffer、gemm_rows 与 gemm_panel；完整块使用 unitflag
流水，尾块保留行掩码及普通同步。

`ops.PackedClippedSwiGLU(dtype="f16")` 读取 `[gate,up]`，仅在UB内转FP32：gate先上限clamp10，
up对称clamp±10，再做SiLU和乘法，直接写FP16；没有 `up+1`。
统一FP32计算`sigmoid=1/(1+exp(-gate))`，再乘gate和up；BF16使用同一计算流程。
没有额外gate下限或倒数Newton修正，CLAMP要求为正值；默认仍为V4.1的10。
极大负gate的exp可为+inf，910B默认div对其倒数返回0。D 为正32倍数，
内部补齐64 lane，只保存逻辑列；没有 FP32 显存中间张量。

TP8激活严格读取`[M,576]`、输出`[M,288]`。可选`gate_up=`和`activation=`
直接作为算子输出，不增加中间副本；两次GMM与激活为三个计算任务，另有准备任务。

## 离线构建与 SGLang 接入

环境见[构建说明](build.md)，AscendFlow至少需要提交`4695081`的共享metadata支持。
构建产物保留不可覆盖路径，通过原子symlink发布；
服务接口使用工具链 JIT；选定 BM 和激活行块须在 Graph 捕获前 eager 预热，
Graph 中不编译新变体。离线构建只用于独立验收。先准备 native 扩展：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.native \
  --components router moe_routes mxfp4_weight --output deepseek_v4_1_kernels/build/native
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --experts 384 --k 5120 --n 576 --policy small \
  --output deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-up
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --experts 384 --k 288 --n 5120 --policy small \
  --output deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-down
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --activation-dim 288 \
  --output deepseek_v4_1_kernels/build/af/clipped_swiglu_packed/f16/288
```

激活只传 `--activation-dim D`，标准目录为 `build/af/clipped_swiglu_packed/f16/D/`。
独立GroupList→AICPU生成器另构建native组件
`grouped_gemm_metadata`。新扩展在新进程生效，旧Graph继续持有原库与runtime。

启动时用 `pack_experts(experts,count=E,k=K,n=N,panel_k=PK,block_n=block_n)`
逐专家repack并上传P/S2，随后构造 `MXFP4LocalExperts`。SGLang只需显式选择runner：

```python
from deepseek_v4_1_kernels.ops import MXFP4GroupedGemm, MXFP4LocalExperts
from moe_ascend_npu.patches.mxfp4_grouped_method import AscendFlowMXFP4RunnerCore

up = MXFP4GroupedGemm(runtime, logical_k=5120, logical_n=576, metadata=True)
down = MXFP4GroupedGemm(runtime, logical_k=288, logical_n=5120, metadata=True)
local = MXFP4LocalExperts(up, down, (P13, S13), (P2, S2))
layer.quant_method.runner.runner_core = AscendFlowMXFP4RunnerCore(local)
# 已有runner input；metadata必须描述这些expert-major输入行。
result = layer.quant_method.runner.runner_core.run(runner_input, metadata=routing.metadata)
```

该适配器保持官方pre/post permutation、EP dispatch/combine及TP reduction，
不改官方 SGLang 源码。Resident checkpoint loader 和服务启用逻辑另在
`moe_ascend_npu/patches/dsv41_npu_moe.py`，支持 MoE TP×EP=8 的连续专家分片，
采用 token all-gather 和 partial-sum 规约；不使用 A2A。
要求浮点dispatcher、`hidden_states_scale=None`，LoRA hooks明确拒绝。
GroupList入口调用支持type0 ends和type1 counts。保持NPU Graph和稳定地址。

EP只改变本地专家子集/顺序；通信后的metadata必须按实际接收行和local expert编号生成，
发送端top-k计数不能直接复用。单卡TP/EP分片数值检查不证明真实通信已验收。

## 验证与性能

单算子参考从原始E2M1 nibble独立计算，覆盖全nibble、空专家/零容量、6行、较大M、
非对齐专家起点、输出canary、非默认stream和更新输入/权重/scale/路由的Graph。
真实大shape使用明确标注的抽样FP64参考，grouped/plain另做全输出逐位比较。
局部串联覆盖TP1/2/4/8、非连续本地专家、两种GroupList及实际SGLang runner。
入口与参数见[测试说明](../tests/README.md)：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m pytest deepseek_v4_1_kernels/tests/unit -q
ASCEND_RT_VISIBLE_DEVICES=1 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_swiglu \
  --physical 1 --dims 288 --output runs/mxfp4_grouped/new-native-activation-check
```

性能入口为 `benchmarks.mxfp4_decode_sweep`。通过 `msprof op --replay-mode=kernel`
采集每点一次 eager 调用，由 profiler 自行 replay，不额外包 NPU Graph。
采集入口在 launch 前等待 producer stream，避免默认流快照与输入生产竞争；
等待位于设备计时外，不修改服务运行时。

去重参数带宽只计本地活跃专家的一份 FP4 参数和 FP16 scales，不是实际 DRAM 流量。
MBU 分母为1600 GB/s，MFU 分母为 FP16 294.912 TFLOPS，仅计算有用 FLOPs。
报告须说明是否计入 tile plan、路由、激活、边界转换及 HCCL；算子数据不能外推
为整模型 TTFT 或 TPOT。原始数据、profile 和调试记录统一留在忽略的 `runs/`。
