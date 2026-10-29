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

P 为 int32，每 word 打包八个相邻 N nibble。使用 version-2、PK256、128列
N-inner 布局；plain/grouped、small/large 共用同一份 P/S2。
转换器只接收可精确表示有限非零 FP16 S/2 的 E8M0=104..143，范围外明确拒绝；
调用方保证权重和计算不溢出。原 checkpoint 字节不能直接传给设备 Cast。

设备入口及全部专用 helper 在 `ascendflow_ops/mxfp4.py`，启动转换器在
`builders/mxfp4_grouped.py`，均不读取或导入 AscendFlow examples。

## 张量与路由接口

`ops.MXFP4GroupedGemm(runtime, library, logical_k=K, logical_n=N, metadata=True)`：

| 参数 | 合同 |
|---|---|
| x | 连续 FP16 `[capacity,K]`，已经按本地专家排列 |
| P / S2 | 连续 `[E,packed_stride]`，分别为 int32 / FP16 |
| metadata | 连续 device int64 `[4*(E+1)]`，与其他张量不重叠 |
| out | 可选连续 FP16 `[capacity,N]`，与输入不重叠 |

metadata header 为 `[active,total_rows,status,1]`，随后 `active` 条记录为
`[expert,begin,rows,0]`；未使用记录无定义，消费者只读取活跃前缀。
表只依赖实际路由，与 K/N、BM/BN无关，gate/up 和 down 共用一表。
`out[total_rows:capacity]` 清零。M动态、无固定 batch 上限，不做 host 路由读回。

```python
routing = router.grouped(logits_fp32, correction_bias, valid_rows=live)
# 由现有dispatch/gather提供按routing.order排列的FP16行。
y = local_experts(sorted_fp16, metadata=routing.metadata)
```

`Router.grouped` 直接生成表，不启动 AICPU。M≤8用一个AIV任务完成top-k、计数、
稳定分桶及metadata；更大M在原三个路由kernel的计数规约阶段写表，无额外准备任务。
稳定地址输出、数值合同和CUDA实现参考见[router](router.md)。

兼容的 GroupList 为 device int64 `[E]`、type=0 累积 exclusive ends，无前导零，
满足 `0 <= ends[0] <= ... <= ends[E-1] <= capacity`。空专家跳过。
默认直接入口读取 GroupList，只提交一个 GMM task；以 `--metadata` 构建的入口
也可传 GroupList，此时先用独立 Ascend C AICPU 生成表，LocalExperts只生成一次。
不能同时传 GroupList 和 metadata。对齐张量可用 `bind(...,out=...)` 提前绑定。

AICPU 实现位于 `native/mxfp4_metadata.*`、`extension/mxfp4_metadata.cpp`，
使用 CANN fast-launch，无全局 OPP 注册；非法 ends 写 status=1、active=0。
公开接口仍要求合法边界，不为检查设备值引入同步。参考固定 vllm-ascend
`2581a69bcc16ee6af56e72985a15799bb5f61808` 的 QLI metadata 组织，未复制其算法。
该兼容路径通过 eager/Graph 数值验收，但未通过全部性能门槛，不自动启用。

## TP 分片、分块与激活

DSv4.1 为 H5120、I2304。每rank本地宽度 J=I/TP：
GMM1 `[R,H]→[R,2J]`，GMM2 `[R,J]→[R,H]`。
`shard_expert(...,tp_rank=r,tp_size=t)` 在 checkpoint 压缩字节中分片：
W13 拼接对应的 `[gate_local,up_local]`，W2 沿 K 取同一区间。
不能连续切开整个2I轴；J须为32倍数。TP reduction由调用方完成，
这里的 NPU TP 与 CPU offload 的 NUMA TP独立。

| NPU TP | gate/up 逻辑 K×N | gate/up 存储 K×N | down 逻辑 K×N | down 存储 K×N |
|---:|---:|---:|---:|---:|
| 1 | 5120×4608 | 5120×4608 | 2304×5120 | 2304×5120 |
| 2 | 5120×2304 | 5120×2304 | 1152×5120 | 1280×5120 |
| 4 | 5120×1152 | 5120×1152 | 576×5120 | 768×5120 |
| 8 | 5120×576 | 5120×640 | 288×5120 | 512×5120 |

逻辑 K为32倍数、N为16倍数；存储 K补齐256，N补齐128，单K panel投影的N补齐256。
启动时只补压缩权重；普通单次GMM接口按需补激活、裁输出。
small 默认 BM32/BN256/MICRO_K64，存储N不能被256整除时用BN128；
large 默认 BM256/BN128/MICRO_K128、8×8输出tile窗口及输出cache bypass。
单K panel使用BN256，large的BM为128；CK64、PK256、decode slots1。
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

TP8默认使用存储宽度直连：输入 `[M,640]` 的前576列仍为 `[gate288,up288]`，
激活直接写 `[M,512]`，末224列写零，省去Slice、MemSet、PadV3三个设备kernel。
TP1/2/4默认路径保持原样；TP4的`576-in1152-out768`、TP2的
`1152-in2304-out1280`可显式选择。独立加载带padding的激活须传
`MXFP4SwiGLU(runtime,library,logical_d=D)`。
调用方的可选 `gate_up=`、`activation=` 缓冲区仍用逻辑宽度，观测中间值时增加副本。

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
  --activation-dim 288 --activation-input-width 640 --activation-output-width 512 \
  --output deepseek_v4_1_kernels/build/af/mxfp4_swiglu/288-in640-out512
```

紧凑激活只传 `--activation-dim D`，标准目录为 `build/af/mxfp4_swiglu/D/`。
LocalExperts在外边界K/N无需padding且gate/up需裁剪时加载带存储宽度的标准目录；
显式传旧紧凑激活仍走原调用链。GroupList→AICPU兼容入口另构建native组件
`mxfp4_metadata`。新扩展在新进程生效，旧Graph继续持有原库与runtime。

启动时用 `pack_experts(experts,count=E,k=K,n=N,storage_n=op.storage_n)`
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
GroupList兼容调用支持type0 ends和type1 counts。保持NPU Graph和稳定地址。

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
  --physical 1 --padded --output runs/mxfp4_grouped/new-padded-check
```

直接metadata路由新增68项、融合激活73项、router→GMM→激活→GMM→SGLang边界36项、
旧本地EP/TP串联23项通过。TP存储宽度激活另24项独立参考/canary/Graph及
新紧凑D288产物8项通过。普通路由130项及top-k60项与原Graph/视觉bias回归通过。

### TP8 本地链路

910B3物理NPU1，专家池384、每token top6，除标注外token共用相同6个专家；
使用真实TP8形状和生成的压缩权重。三轮各30次，逐次反转三个后端的执行顺序，
下表为轮次中位数的中位数。前四项用small，后两项用large，单位µs。

| token数 / 活跃专家 | 原grouped | 存储宽度直连 | 逐专家 | 相对原链路耗时降低 |
|---|---:|---:|---:|---:|
| 1 / 6 | 140.310 | 123.740 | 277.530 | 11.81% |
| 6 / 6 | 158.760 | 131.360 | 298.270 | 17.26% |
| 6 / 36，专家不重叠 | 579.430 | 560.180 | 1397.740 | 3.32% |
| 33 / 6 | 283.920 | 257.470 | 511.420 | 9.32% |
| 512 / 6 | 488.830 | 428.440 | 567.280 | 12.35% |
| 2048 / 6 | 1380.370 | 1307.460 | 1446.790 | 5.28% |

全部18轮均快于原grouped和逐专家链路。Graph event计入完整router/top-k/分桶/metadata、
BF16边界、两次GEMM、FP32融合激活和中间搬运；输入已按专家排列，不含permutation、
combine、HCCL或权重加载。逐专家基线执行相同router及一次公共融合激活。
6-token计算kernel从9个降到6个。两条路径eager/Graph输出逐位一致；
独立E2M1/FP64参考每组检查首个专家的一行，不能称为全量独立参考。
同一Graph更新输入、专家路由、零有效行及逻辑中间缓冲区检查通过。

复现前先构建紧凑D288及上述带padding激活。`--build`显式增量构建两种政策的
plain/grouped；native目录须包含最新router和AF运行入口：

```bash
ASCEND_RT_VISIBLE_DEVICES=1 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  DSV41_NATIVE_DIR=deepseek_v4_1_kernels/build/native \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.mxfp4_tp \
  --physical 1 --tp 8 --build --artifact deepseek_v4_1_kernels/build/tests/mxfp4_tp8 \
  --output runs/mxfp4_grouped/new-tp8-perf
```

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
不据此改变固定峰值或宣称缺口已解决。AICPU兼容路径每次约18–23µs，
计入准备后down512行曾比逐专家慢1.4%–1.7%，down2048行MFU为88.91%；
它仍未通过全部性能要求，不以忽略准备开销替代验收。

`benchmarks.mxfp4_grouped_gemm --metadata` 包含AICPU+GMM，直接表消费者由TP链路计时；
eager profiler报告任务耗时，Graph报告完整event跨度，两种口径分别使用。
权重带宽是每活跃专家一次P+S2 payload/time，不是实测HBM流量；
MFU以910B3 FP16固定峰值294.912 TFLOPS计算，不能外推全模型TTFT或TPOT。
`--require-performance`保留每轮不慢于逐专家、大batch固定峰值MFU≥90%的严格门槛。

当前资格对应本地忽略的 `runs/mxfp4_grouped/` 中
`router-swiglu-qualification.json`、`tp8-padding-qualification.json`、
`local-final-qualification.json`、`aicpu-qualification.json`；原始样本、trace和调试过程
留在实验目录。TP8优化只改本项目激活存储与Python衔接，没有继续改GEMM算法或编译器。
