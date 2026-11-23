# Kunpeng 上的 QuaRot H32 INT4 G32 routed MoE

CPU 入口为 `torch.classes.nanovllm.QuaRotG32MoE`。权重来自
`DeepSeek-V4.1-Flash-1017-quarot-int4-g32` 的 target routed experts，格式标记位于
`text_config.dsv41_target_moe_format=quarot_h32_int4_g32_v1`。DSpark draft 沿用源格式。
SGLang 插件根据当前层的 quant config 自动选择 CPU handle。G32 target 与 MXFP4 draft 可以在同一服务进程中分别走 CPU callback 或 streaming prefill。

## 两次 H32 与整数点积

每个投影的 checkpoint 包含 `weight[N,K/2]` 与 `scale[N,K/64+4]`。相邻两个 K 的有符号补码 INT4 共用一个字节，偶数 K 在低半字节。每 32 个 K 有一个因子 `t ∈ [1,16]`，两个因子以有符号半字节 `t-9` 存放。每行末尾四字节为小端 FP32 通道 unit。导出器将符号、归一化系数及 router 所需的变换折入参数，CPU 收到的是导出模型在路由处的激活。[SGLang 导出合同](../../dsv4.1-npu-opt/sglang/examples/ascend/deepseek_v41/quarot-g32.md)

1. 输入 token 的连续 32 个通道做五级非归一化 FP32 Hadamard 蝶形，整行共用 `absmax/127`，全零行取 1，最近偶数舍入到 INT8。每个 token 做一次，所有被选专家的 gate/up 复用量化结果。
2. Repack 将 gate/up 输出行从 checkpoint 的交错顺序读回自然顺序。自然通道 `r` 对应文件行 `256*(r/256) + 8*(r%32) + (r%256)/32`，除法取整。权重、因子和 unit 一同换行。gate/up 写回 BF16 精度，FP32 中执行 gate 上限、up 对称限幅与 SwiGLU，结果舍入 BF16 后就地按连续通道做第二次 H32。每个有效路由使用整个 intermediate 的 absmax。
3. 三个投影复用同一组 NEON 内核。八个输出通道为一个 panel，权重半字节配对 `k` 和 `k+16`，scale 保持 4 bit，每个因子在 repack 时转为 `t-1`。1–4 行时，寄存器移位和掩码得到 `16*q` 后执行 SDOT。一组点积除以 16 后满足 `|dot32| ≤ 32×8×127 = 32512`，可精确收窄至 INT16。SMLAL 乘上整数因子并累加到 INT32，走完 K 后按 `float(dot) * unit * token_scale` 做一次输出修正。8 或 16 行时，将激活按四个 token 的 K4 字重排，gate/up 复用同一份激活。内核在寄存器中将有符号 INT4 乘整数因子还原为 INT8，多行 SDOT 直接累加整段 K。8 行同时算 8 个输出通道，16 行同时算 4 个通道，两者都使用 16 个 INT32 向量累加器。两条路径的权重解码都只占用寄存器。[ARM 内核](../cpu_moe/src/core/quarot_g32.cpp)
4. NUMA 按输出通道分片。gate/up 在自然 intermediate 上分片，各节点完成后才按整行量化。down 在 hidden 输出通道上分片，每个通道持有完整 K 和唯一一份 unit，计算完整 INT32 点积后舍入 BF16。输出列的 owner 负责 FP32 路由加权累加。相同 token 的重复专家 slot 逐项贡献，`-1` 屏蔽。默认 CPU TP=4、每节点 20 worker，每个专家优先使用 16 行或 8 行块，剩余部分由 1–4 行内核处理。gate/up 的一个 worker 可在同一组输出通道上连续计算多个行块，复用 L2 中的压缩 panel。[MoE 调度](../cpu_moe/src/core/quarot_moe.cpp)

单个矩阵驻留的参数字节数严格等于 `N*K/2 + N*K/64 + 4*N`。对实际 H=5120、I=2304 的一个完整专家，INT4 权重占 17,694,720 字节，4-bit 因子占 552,960 字节，FP32 unit 占 38,912 字节，共 **18,286,592 字节**。原 MXFP4 为 18,800,640 字节。两个数均为参数有效字节，进程 RSS 另包含页对齐、线程和激活工作区。repack 按专家提交，复用 NUMA worker first-touch，全部分片成功后统一发布。

## 构建、调用和复现

从仓库根目录构建 CPU-only 扩展，再将六个原始矩阵按 w1、w3、w2 的顺序提交。测试与 benchmark 均有直接读取 safetensors 的示例。

```bash
python cpu_moe/build.py --cpu-only --output cpu_moe/build/cpu-only
LIBRARY=$(readlink -e cpu_moe/build/cpu-only/current/nanovllm_ext*.so)
SOURCE=/mnt/models/DeepSeek-V4.1-Flash-1017
G32=${SOURCE}-quarot-int4-g32
NANOVLLM_TP_THREADS_PER_NODE=2 python cpu_moe/tests/test_quarot_moe.py \
  --library "$LIBRARY" --model "$G32"
python -m cpu_moe.benchmarks.benchmark_quarot_moe "$SOURCE" "$G32" \
  --library "$LIBRARY" --rounds 9 --calls 36
```

```python
torch.ops.load_library(library)
moe = torch.classes.nanovllm.QuaRotG32MoE(384, 5120, 2304, 4, [], 20, 10.)
moe.load_expert(expert_id, w1, s1, w3, s3, w2, s2)
output_fp32 = moe.forward(x_cpu, ids_int32_cpu, routing_fp32_cpu)
```

独立 GEMM 测试覆盖所有权重码和整数因子、最大正负组点积、1–4、8 和 16 行、非零输出列偏移以及最近偶数舍入。整专家测试使用显式 Sylvester 矩阵、有符号半字节解码和 FP64 点积参考。设备对照通过 SGLang 原生 H32、G32 GEMM 和 BF16 SwiGLU 执行同一真实专家。下面的设备命令使用物理卡 7。

```bash
TEST_DIR=$(mktemp -d)
g++ -O3 -std=c++17 -march=armv8.2-a+dotprod -Icpu_moe/src/core \
  cpu_moe/src/core/quarot_g32.cpp cpu_moe/tests/test_quarot_g32.cpp \
  -o "$TEST_DIR/test_quarot_g32"
"$TEST_DIR/test_quarot_g32"
ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 \
  DSV41_NATIVE_DIR="$(realpath ../dsv4.1-npu-opt/sglang/build/dsv41)" \
  NANOVLLM_TP_THREADS_PER_NODE=2 python cpu_moe/tests/test_quarot_moe.py \
  --library "$LIBRARY" --model "$G32" --npu-reference
```

## 两种格式共用的 prefill 接口

`StreamedMoE(engine, hidden, intermediate, experts)` 从 handle 的 `weight_format()`、
`packed_npu_abi()` 和 `packed_layout()` 构造共享 workspace，按设备、格式、几何和 ring 参数复用。
两种格式都用 `start(x, ids, weights, routing_plan=...)` 提交和 `finish(ticket)` 回收。
每个活跃专家只触发一次 CPU 导出。G32 的 gate、up、down 在同一轮 NUMA worker 调度中转换，NEON 在寄存器中重排两个半字节。worker 将最多四个相邻 K64 的 4-bit 权重和因子重排到局部压缩 tile，再连续拷入 pinned slot。两种格式共享 pinned 页、device ring、H2D 流和调度线程，每次只传当前格式的有效前缀。活跃专家足够装满两轮 ring 时，不同 slot 交替在两条 H2D 流上提交，其余请求使用一条流。host slot 在 H2D 完成后可覆盖，device slot 在其最后一个读者完成后归还。MXFP4 的最后一个读者是 BF16 权重解码器，G32 的最后一个读者是 down GEMM。[CPU 导出](../cpu_moe/src/core/quarot_export.cpp) · [传输调度](../moe_ascend_npu/src/moe_ascend_npu/offload/prefill.py)

G32 slot 顺序是合并 gate/up 的三个张量和 down 的三个张量，每组分别为 codes、4-bit 因子和 FP32 channel units，字节顺序与 SGLang `pack_g32` 相同。路由计数回到 host 后提交第一次 H32，同一份量化结果供 shared 与 routed 使用。每个专家只从 Python 提交一次，C++ 在固定大小的工作区内按 tile 执行 INT8 输入 gather、gate/up GEMM、BF16 SwiGLU、第二次 H32、down GEMM 和加权 scatter。每个 K32 块的 `q4 × t` 精确落入 INT8 范围 `[-128,112]`。两次投影都调用 SGLang 的 `int4_g32_a8`，Cube 做 A8 × W8 和 INT32 累加，最后依次乘通道和 token scale，舍入 BF16。scatter 逐项使用 FP32 累加，接口返回 BF16。[专家提交](../moe_ascend_npu/native/mxfp4_prefill/g32_expert.cpp)

调用线程没有绑定要求。模型参数由各 NUMA worker first-touch，worker 使用所属 NUMA 的 CPU 集合。
设备近端 pinned 页的落点由分配器控制。历史 CPU 23 实验只用于观察 benchmark 对调用线程位置的敏感度，主比较使用默认亲和性。

## 验收结果

G32 的 gate/up 输出、SwiGLU 输出和 down 输出统一舍入 BF16。CPU 和 NPU 在同一精度合同下验证。共用传输 ring 的三个 G32/MXFP4 交错请求反序回收通过，缺失专家导致导出中断后，两种格式仍能安全复用 slot。整数点积后先乘 FP32 通道 unit、再乘 FP32 token scale。[SGLang 的 G32 格式说明](../../dsv4.1-npu-opt/sglang/examples/ascend/deepseek_v41/quarot-g32.md)

- Kunpeng 上加载第 0 层的两个真实专家，与显式 H32、独立解码及 FP64 点积参考比较，M=1、7 的相对 L2 误差分别为 `3.93e-8`、`4.70e-8`，两次 CPU TP=1 与 TP=4 的结果均逐位一致。
- 910B3 物理卡 6 上，G32 压缩导出与 SGLang 的 `pack_g32` 逐字节一致。使用同一个真实专家，对照显式展开的 INT8 权重与两次 `npu_quant_matmul`，33 行最终 BF16 输出相对 L2 误差为 `2.60e-4`。1025 行按 1024 + 1 跨 tile 执行，最终 BF16 输出逐位一致。展开的 INT8 权重仅存在于该独立测试参考。多个真实专家、重复 slot、padding 和跨 tile 的 19 行 streaming 输出与独立参考的相对 L2 误差为 `9.07e-6`。
- SGLang 单层测试同时创建 G32 target 和 MXFP4 draft method，验证 shared/routed 两个 BF16 输出，阈值 32 下 1 行走 callback、33 行走 streaming，并在更换输入后重放 Graph。完整专家 CPU 与 910B 原生 BF16 路径还单独对照了 M=1、7、33，前两组逐位一致，33 行相对 L2 误差为 `4.55e-4`。

独立比较可在同一进程加载两个 checkpoint。调用线程使用默认亲和性。下面的命令从仓库根目录运行，设备和 CPU 扩展均固定到本次选择的产物。

```bash
export ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0
export DSV41_NATIVE_DIR=$(dirname "$(readlink -e ../dsv4.1-npu-opt/sglang/build/dsv41/libdsv41_kernels.so)")
export MOE_OFFLOAD_NATIVE_DIR=$(dirname "$(readlink -e moe_ascend_npu/build/prefill/libmoe_offload_kernels.so)")
NPU_LIBRARY=$(readlink -e cpu_moe/build/cpu/current/nanovllm_ext*.so)
python -m scripts.benchmarks.benchmark_streamed_experts "$SOURCE" "$G32" \
  --library "$NPU_LIBRARY" --experts 12 --warmup 5 --rounds 20
python -m scripts.benchmarks.benchmark_streamed_experts "$SOURCE" "$G32" \
  --library "$NPU_LIBRARY" --experts 96 --routing skewed --warmup 5 --rounds 20
python -m scripts.benchmarks.benchmark_streamed_experts "$SOURCE" "$G32" \
  --library "$NPU_LIBRARY" --experts 384 --rows 8192 32768 --warmup 5 --rounds 20
python -m scripts.benchmarks.benchmark_streamed_experts "$SOURCE" "$G32" \
  --library "$NPU_LIBRARY" --backend callback --experts 96 --rows 128 1024 \
  --routing skewed --warmup 5 --rounds 20
```

### 同构建 A/B

两种格式共用 expert-major 路由分桶、重复 slot 处理、NUMA worker、Graph callback 和 streaming 传输调度。每个基准进程同时加载两种格式，交替计时，另起进程颠倒加载顺序。表中范围是两次运行各自的中位数。CPU TP=4，NUMA 0–3 各 20 worker，top-6，取各自 checkpoint 第 0 层的真实专家，输入为合成 BF16。两种格式的 gate/up 和 SwiGLU handoff 均为 BF16。MXFP4 CPU down 按已有合同进行 FP32 分片规约，G32 完整 INT32 点积按 unit 和 token scale 转 BF16 后再加权。

| CPU forward token 数 | 活跃专家与每专家行数 | MXFP4 ms | G32 ms |
|---:|---|---:|---:|
| 1 | 6 个，各 1 行 | 0.730–0.749 | 0.718–0.748 |
| 4 | 24 个，各 1 行 | 2.307–2.331 | 2.109–2.150 |
| 4 | 15 个，6 个 1 行、9 个 2 行 | 1.712–1.739 | 1.558–1.563 |
| 4 | 6 个，各 4 行 | 1.137–1.153 | 1.058–1.075 |
| 32 | 24 个，各 8 行 | 5.352–5.450 | 4.639–5.473 |

CPU 每轮 36 次，预热后 9 轮，路由在 24 个专家间轮换。计时覆盖 Torch CPU forward，包括路由分组、激活量化、专家投影和 FP32 加权输出。

下表使用两个 checkpoint 第 0 层的真实专家，设备为 910B3 物理卡 7。每个后端预热 5 次，交替测 20 对，反转两个 checkpoint 的加载顺序再测 20 对。延迟栏是两次进程内各自的中位数范围。配对降幅是每轮计算 `100 × (MXFP4 − G32) / MXFP4` 后取中位数，再给出两个进程的范围。计时从 NPU 上的 BF16 输入、INT32 ID 和 FP32 系数开始，到 BF16 输出完成并同步为止。两种格式使用同一组输入与路由。

**CPU callback** 使用默认阈值以下的实际路径，包括激活和路由 D2H、Kunpeng MoE、结果 H2D。96 专家池按专家排名的倒数加权采样，每个 token 选 6 个不同专家。

| Token | 活跃专家 | 每专家行数 | MXFP4 ms | G32 ms | 配对降幅 |
|---:|---:|---:|---:|---:|---:|
| 128 | 90 | 1–95 | 17.92–18.24 | 17.49–18.38 | -0.6–2.2% |
| 1024 | 96 | 11–778 | 111.23–114.87 | 107.06–110.77 | 3.9–4.0% |

**NPU streaming** 使用 8 个传输 slot、1024 行 tile，计时包括分桶、计数回读、CPU 压缩导出、H2D、设备 GEMM、激活和 scatter。12/384 专家池使用均匀轮转，96 专家池使用与 callback 相同的偏斜路由。128/1024 行的测试显式走 streaming，服务默认从 8192 行起选择这条路径。

| Token | 活跃专家 | 每专家行数 | MXFP4 ms | G32 ms | 配对降幅 |
|---:|---:|---:|---:|---:|---:|
| 128 | 12 | 64 | 14.67–14.76 | 14.56–14.65 | 1.7–1.8% |
| 1024 | 12 | 512 | 14.49–16.42 | 14.43–16.89 | -0.7–2.0% |
| 8192 | 12 | 4096 | 24.42–24.67 | 20.26–20.40 | 17.1% |
| 128 | 90 | 1–95 | 84.28–105.10 | 83.11–100.63 | 0.7–1.8% |
| 1024 | 96 | 11–778 | 89.20–111.51 | 89.93–108.39 | -0.7–2.5% |
| 8192 | 96 | 104–6213 | 89.72–112.70 | 89.01–109.82 | 0.9–2.3% |
| 8192 | 384 | 128 | 391.30–474.30 | 360.11–467.48 | 1.7–4.8% |
| 32768 | 384 | 512 | 408.54–481.62 | 373.21–461.97 | 4.3–6.3% |

单独重复 12 个真实专家时，MXFP4 / G32 的 CPU 导出为 7.76 / 8.29 ms，纯 H2D 为 10.23 / 9.88 ms。两段在 streaming 主路径中重叠。每个专家传输 18,800,640 / 18,286,592 有效字节，G32 减少 2.73%。

在卡 7 上给旧单流路径的 384 次 H2D 逐次加事件，8192 行 G32 的一次快样本为整层 344.6 ms、H2D 合计 341.5 ms，慢样本分别为 489.9 和 486.0 ms。相邻 DMA 的空档合计均小于 0.1 ms。预先填好 host slot 的隔离实验中，384 次 H2D 加整数计算为 311.3 ms。在线 CPU 导出与 DMA 同时工作时才观察到两档时延。隔离实验使用预填 slot，整层 A/B 每轮都实际导出、传输全部活跃专家。

同一 ring 上交替测试 1、2、4 条 H2D 流，384 专家、8192 行从单流到双流的整层均值为 MXFP4 402 → 376 ms、G32 412 → 364 ms。32768 行分别为 441 → 389 ms、439 → 373 ms。4 条流在两种格式上均更慢。上表长列表使用双流，两种加载顺序下默认 streaming 范围内的工况均测到配对延迟下降。128 行的偏斜 CPU callback，以及强制走 streaming 的 1024 行，均有差异落在波动范围内。

物理卡 3 的近端 pinned 页位于 NUMA4，CPU 权重和 worker 仍在 NUMA0–3。另用 384 个活跃专家、相同均匀路由、5 次预热和 15 对交替测量复核双流，按 MXFP4 / G32 顺序，8192 行分别为 503.5 / 453.8 ms，配对降幅 5.8%。32768 行分别为 499.1 / 474.4 ms，配对降幅 5.0%。此项只测了 MXFP4 先加载的顺序。

两种格式共存时，H5120/I2304 的 8 个 slot 总共使用 150,405,120 字节 pinned 内存，以及同样大小的共享 device ring。含 ring 的固定设备工作区各为 MXFP4 327,090,176、G32 193,189,920 字节，两个后端同时初始化时合计 369,874,976 字节，共享部分只计一次。这些数字排除请求激活与 allocator 开销。独立计时均为 eager 单层 routed MoE，省略 shared、整模型和 DSpark，接受率不适用。DDRC 和物理 HBM 流量未采集。

此前的整模型接入冒烟使用物理卡 3，模型 TP/EP=1，实际加载 40 层 G32 target 和 3 层 MXFP4 DSpark draft。日志确认 64-token 请求在 40 个 target 层均走 G32 streaming，每层活跃 37–162 个专家。测试将 streaming 阈值设为 32，target verify 和 draft Graph 均完成 batch 1、2 的捕获。4-token 和 64-token 请求分别生成 8 个 token，输出 logprob 有限，日志记录的 DSpark 接受率分别为 12% 和 8%。这是两次功能请求，不用于判断模型质量、长上下文或接受率水平。

另在物理卡 6 上测单个真实专家的驻留权重投影，A8 codes 和 scale 已在设备上，BF16 输出，每次记录 12 次同一投影的 NPU event 间隔，交替 7 轮取中位数。1024 行时，gate/up 的 G32 与显式 INT8 `npu_quant_matmul` 分别为 0.130 和 0.125 ms，down 分别为 0.097 和 0.090 ms。该对照排除了 CPU 导出、H2D、H32 与路由，不能与整层 streaming 墙钟直接互换。
