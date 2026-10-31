# AscendFlow MXFP4 × FP16 grouped GEMM

这是独立、显式选择的 NPU routed-expert 路径：两次 grouped GEMM 与融合 FP32
SwiGLU，FP16 中间存储，BF16 仅在整个专家 MLP 的输入/输出边界转换。
不自动替换当前服务的 CPU MXFP4×INT8、流式 BF16 prefill 或 BF16 shared expert。
真实多 NPU 通信和完整模型尚未验收；持续大 GEMM 的90% MFU目标仍有缺口。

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
启动converter直接转置两行压缩byte，分别写偶/奇K行，替代原64条nibble循环；
临时张量仍每byte保存两个rank。真实checkpoint专家0/383、TP rank0/7的上下投影
共8组P/S2与旧converter逐字节一致；单线程热数据三轮中位数，up约147→31–32ms、
down约42→10.5–10.9ms。该计时仅为单专家repack，不含模型I/O、NPU上传和多rank竞争。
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

`MXFP4Routes.gather(x, routing, out=..., inverse=...)` 可绑定调用方的完整容量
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
默认K≤320时使用整K panel，否则使用gcd(K,256)，上限依据910B的UB/L1/L0容量。
N不能被128整除时使用64列N-inner block，其他使用128；这使TP8 gate/up
直接支持N576。SGLang loader应读取`operator.json`的`PANEL_K`和
`block_n=min(BN,128)`，显式传给packer；不能复用不同布局的旧权重缓存。

TP8 up的small/large为BM32/256、BN64、PK256、CK64；down为
BM32/256、BN256/128、原生PK288、CK32。AIV在BN≤128时按K分工，
其他按N分工。半group32起点正确复用同一scale；超过256行的B panel
在同一kernel内拆成真实256+剩余行导入L1，不新增GM存储或任务。
政策按本地K/N离线选择，gate/up和down分别构建，不读取host路由来切库。

plain/grouped共用解码、buffer分配、`gemm_rows`和`gemm_panel`。
输出tile与K Dataflow构成两层计算循环；small且活跃专家不超过核组数时，
先分配专家的核组子集再连续运行输出tile，其余使用逐专家、固定K长度的流水。
workspace按物理核组索引。完整tile的展开MAD和末次FIX共用一个compute stage，
中间MAD使用flag2，最后MAD/FIX使用flag3；部分行、短K动态流水保留普通同步。
公共只读metadata的共享标量能力属于独立AscendFlow仓库，不在本项目另建编译路径。

`ops.MXFP4SwiGLU` 读取 `[gate,up]`，仅在UB内转FP32：gate先上限clamp10，
up对称clamp±10，再做SiLU和乘法，直接写FP16；没有 `up+1`。
使用 `exp(-abs(gate))` 稳定分支和一次FP32倒数Newton修正。
D为正32倍数，内部predicate补齐64 lane，只保存逻辑列；没有FP32显存中间张量。
自定义clamp需显式传匹配的离线激活产物。

TP8激活严格读取`[M,576]`、输出`[M,288]`。可选`gate_up=`和`activation=`
直接作为算子输出，不增加中间副本；两次GMM与激活总共三个设备任务。

## 离线构建与 SGLang 接入

环境见[构建说明](build.md)，AscendFlow至少需要提交`4695081`的共享metadata支持。
构建产物保留不可覆盖路径，通过原子symlink发布；
import、forward和Graph replay均不编译。先准备native路由/AF运行扩展，再分别构建投影：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.native \
  --components router --output deepseek_v4_1_kernels/build/native
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --experts 384 --k 5120 --n 576 --policy small --metadata \
  --output deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-up
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --experts 384 --k 288 --n 5120 --policy small --metadata \
  --output deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-down
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.mxfp4_grouped \
  --activation-dim 288 \
  --output deepseek_v4_1_kernels/build/af/mxfp4_swiglu/288
```

激活只传 `--activation-dim D`，标准目录为 `build/af/mxfp4_swiglu/D/`。
独立GroupList→AICPU生成器另构建native组件
`mxfp4_metadata`。新扩展在新进程生效，旧Graph继续持有原库与runtime。

启动时用 `pack_experts(experts,count=E,k=K,n=N,panel_k=PK,block_n=block_n)`
逐专家repack并上传P/S2，随后构造 `MXFP4LocalExperts`。SGLang只需显式选择runner：

```python
from deepseek_v4_1_kernels.ops import MXFP4GroupedGemm, MXFP4LocalExperts
from moe_ascend_npu.patches.mxfp4_grouped_method import AscendFlowMXFP4RunnerCore

up = MXFP4GroupedGemm(runtime, "deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-up/mxfp4_grouped_gemm_metadata.so",
                      logical_k=5120, logical_n=576, metadata=True)
down = MXFP4GroupedGemm(runtime, "deepseek_v4_1_kernels/build/mxfp4-gmm/tp8-down/mxfp4_grouped_gemm_metadata.so",
                        logical_k=288, logical_n=5120, metadata=True)
local = MXFP4LocalExperts(up, down, (P13, S13), (P2, S2))
layer.quant_method.runner.runner_core = AscendFlowMXFP4RunnerCore(local)
# 已有runner input；metadata必须描述这些expert-major输入行。
result = layer.quant_method.runner.runner_core.run(runner_input, metadata=routing.metadata)
```

该适配器保持官方pre/post permutation、EP dispatch/combine及TP reduction，
不改官方SGLang源码、不自动注册或注入当前服务，也不代替完整checkpoint loader。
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
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_mxfp4_swiglu \
  --physical 1 --dims 288 --output runs/mxfp4_grouped/new-native-activation-check
```

直接metadata路由新增68项、融合激活73项、router→GMM→激活→GMM→SGLang边界36项、
旧本地EP/TP串联23项通过。普通路由130项及top-k60项与原Graph/视觉bias回归通过。
这些历史结果不替代本轮原生K/N产物的重新验收。

### 历史 TP8 原生形状验收

以下计时早于本次无效容量清理。当前版本已通过数值与Graph检查，但尚未重新
计时；删除尾部清零和改用prefix激活后，不能直接沿用这些性能资格。

旧640/512存储宽度链路及其17.3%结果已撤回：两侧共同padding的逐专家基线
不满足原生shape要求，不能作为本实现的性能资格。原始实验数据仅保留在忽略目录。

本轮以384专家池、6活跃专家，比较相同原生shape、相同P/S2、相同FP16输入输出的
plain与grouped；完整本地MoE链路另计router及BF16边界转换。
基准使用Graph device-event跨度、三轮交替后端顺序，真实8卡HCCL不在此计时范围内。
`benchmarks.mxfp4_native_tp8`包含上下投影独立E2M1/FP64参考、全输出与plain逐位比较、
1/6/33与512/2048/8192行/专家及稳定地址Graph更新counts和零行检查。

```bash
ASCEND_RT_VISIBLE_DEVICES=1 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.mxfp4_native_tp8 \
  --physical 1 --artifact deepseek_v4_1_kernels/build/tests/mxfp4_native_tp8/v2 \
  --require-performance --output runs/mxfp4_grouped/new-native-tp8
```

910B3物理NPU1、三轮各20次，12组配置共36轮均快于匹配plain；
24项独立FP64抽样/全输出plain逐位/Graph换counts检查通过：

| 投影/政策 | 行/专家 | grouped µs | 同shape plain µs |
|---|---:|---:|---:|
| up small | 1 | 83.270 | 129.760 |
| up small | 6 | 84.720 | 134.750 |
| up small | 33 | 144.080 | 210.170 |
| down small | 1 | 70.580 | 81.570 |
| down small | 6 | 66.580 | 83.760 |
| down small | 33 | 65.940 | 104.300 |
| up large | 512 | 157.490 | 182.210 |
| up large | 2048 | 542.260 | 583.510 |
| up large | 8192 | 2013.230 | 2239.290 |
| down large | 512 | 102.100 | 198.970 |
| down large | 2048 | 345.460 | 476.940 |
| down large | 8192 | 1312.000 | 1513.090 |

本轮单panel按专家分核连续流水，避开了编译器对嵌套专家循环内动态Dataflow的
`event-parameter-cases`证明缺陷；未修改编译器。原生TP8 narrow形状的绝对MFU
仍不足90%：8192行/专家时up约48.8%、down约37.5%（固定294.912 TFLOPS峰值）。
本次满足匹配逐专家对照要求，不能表述为全部性能目标已达成。

融合激活D288另8项独立FP32参考/canary/Graph通过；通用K96/N192及K320/N256
各13项数值、canary和更新权重/scale/路由的Graph检查通过。Python unit共35项通过。

完整本地链路包含router/top-k/稳定分桶/metadata、两次BF16边界转换、两次GMM及融合激活。
输入已按专家排列，不含permutation、combine、HCCL或加载；三轮各20次：

| token/活跃专家 | 原生grouped µs | 原生逐专家 µs |
|---|---:|---:|
| 1/6 | 136.360 | 222.950 |
| 6/6 | 144.560 | 238.530 |
| 6/36 | 663.910 | 1126.950 |
| 33/6 | 284.990 | 400.370 |
| 512/6 | 468.360 | 579.370 |
| 2048/6 | 1555.010 | 1749.900 |

六组配置×三轮全部更快，11项eager/Graph/变更路由及可选中间输出检查通过。
profiler确认6-token链路共6个设备任务：router一个、边界Cast两个、GMM两个、激活一个。
当前资格与产物哈希见本地忽略的`runs/mxfp4_grouped/native-tp8-qualification.json`。


### 其他已验收区间与限制

融合激活D2304、FP16进出、Graph完整event跨度，三轮交替后端顺序：

| 行数 | 原Torch FP32链 µs | 融合激活 µs |
|---:|---:|---:|
| 6 | 18.681 | 3.302 |
| 36 | 38.668 | 4.363 |
| 2048 | 246.001 | 86.626 |
| 8192 | 1063.260 | 344.620 |
| 32768 | 5299.330 | 1343.750 |

独立FP32参考允许约1个FP16 ULP，非逐位保证；所有18轮均更快。
E384/M6的完整路由加分桶及metadata为82.337→16.371µs，不是裸top-k耗时。

TP1直接GroupList GMM在同卡20个mixed group、三轮各30次测得：

| 投影/政策 | 专家池/活跃数 | 行/专家 | grouped µs | plain µs | 有效带宽或固定峰值MFU |
|---|---:|---:|---:|---:|---:|
| gate/up small | 384/6 | 6 | 218.184 | 226.672 | 364.95 GB/s |
| gate/up small | 384/36 | 6 | 1226.186 | 1441.662 | 389.63 GB/s |
| gate/up large | 4/4 | 2048 | 1367.328 | 1446.892 | 95.86% |
| gate/up large | 4/4 | 8192 | 6656.014 | 6817.524 | 78.77% |
| down large | 4/4 | 512 | 188.402 | 204.232 | 86.96% |
| down large | 4/4 | 2048 | 719.586 | 744.996 | 91.07% |
| down large | 4/4 | 8192 | 2882.580 | 3306.476 | 90.94% |

原12组配置的三轮均快于逐专家；持续gate/up8192行未达90% MFU，down512行也未达90%。
只读频率采样曾观测到8192行持续运行降至1500–1550MHz，原因尚未确定，
不据此改变固定峰值或宣称缺口已解决。独立AICPU生成每次约18–23µs，
计入准备后down512行曾比逐专家慢1.4%–1.7%，down2048行MFU为88.91%；
它仍未通过全部性能要求，不以忽略准备开销替代验收。

`benchmarks.mxfp4_grouped_gemm --metadata` 包含AICPU+GMM，直接表消费者由TP链路计时；
eager profiler报告任务耗时，Graph报告完整event跨度，两种口径分别使用。
权重带宽是每活跃专家一次P+S2 payload/time，不是实测HBM流量；
MFU以910B3 FP16固定峰值294.912 TFLOPS计算，不能外推全模型TTFT或TPOT。
`--require-performance`保留每轮不慢于逐专家、大batch固定峰值MFU≥90%的严格门槛。

原始样本、trace和调试过程留在本地忽略的`runs/mxfp4_grouped/`。
本轮原生TP8报告以`native-tp8-*`为准，旧`tp8-padding-qualification.json`已撤回资格。
