# Ascend C MXFP4 / INT4 group32 grouped GEMM

`native/quant_grouped_gemm/grouped_gemm.asc` 单文件实现 MXFP4 与 signed INT4 group32，
覆盖 decode、medium 和 prefill。`ops/quant_grouped_gemm.py` 提供薄 Tensor 接口，模板实例直接链接进统一 Torch 扩展。
原 `native/mxfp4_moe/` 的另一套权重格式、GEMV、构建器和实验入口已删除。

## 数值与权重合同

`C[begin:end] = A[begin:end] @ half(W_e).T`。A/C 为连续 ND FP16，Cube 使用 FP32 累加。
复刻 `ascendflow_ops/mxfp4.py` 的 N-inner v2 压缩布局与逐 group32 解码算法。

- MXFP4：P 保存 E2M1 signed rank，S 统一保存 UINT8 预处理 FP16 高字节（主模型与 draft 共用）；FP16 scale/2 对照默认禁用，须显式构建启用；解码依次为 int4→half、
  And/SubRelu/Add 修正 half bits、group32 乘 scale。
- INT4：P 保存二补码 −8…7，S 是实际 FP16 group32 scale，无 zero point。
- P 为 INT32 `[E,K*N/8]`，S 为 UINT8（MXFP4）或 FP16 `[E,K*N/32]`，通过 `pack_experts(..., compact_scales=True)` 生成统一单字节 scale；保留原 FP16 默认值供 AscendFlow 对照，兼容
  `pack_int4_group32`。同一 K/N 的全部计算块共享存储 panel 与 block64/128。
- `metadata=True`：INT64 头 `[active,valid_rows,0,1]`，后接 `[expert,begin,rows,0]`。
  条目非空，专家合法且不重复，区间合法、不重叠。
- `metadata=False`：INT64 `[E]` 单调累计结束行，不含开头的零。
- 未使用输出容量保持原值；没有总行数或每专家行数上限。启动不读回设备路由，
  不转换输入 dtype。调用方负责以上合法路由合同。

MXFP4 checkpoint E=104..143 的既有精确有限非零 S/2 合同不变：

原始 checkpoint 的 UE8M0 指数只在加载时解码。内部只保留一种 UINT8 布局：

- E≥114 的正规 S/2 保存其 FP16 高字节 `4*(E-113)`。
- E<114 的次正规 S/2 先乘2^10、取负，再保存高字节 `4*(E-113)+168`。
  放大后的值均为精确正规 FP16，符号仅作为内部缩放标记。
- 每32列按 `(c,c+16)` 交错成16对；kernel 用 UINT16 左移与 AND 带 stride 展开，
  再执行一条 `LeakyReLU(-2^-10)`：非负值不变，负值乘负斜率，恢复原次正规值。
  全部40个指数均精确；没有 FP32 中转、转换查表或按 lane 分支。
- CPU 与 NPU startup packer 使用同一公开 byte 合同，NPU 转换为向量比较/算术，
  Gather 只用于转置布局，不查 scale 表。loader 仍逐 shard 验证 E=104..143。
- 主模型指数117..127，draft指数111..127，不再按模型选择 scale 格式或 dtype。

UB 保留两个 compact DMA 槽加一个共享 FP16 scale 槽，
总字节与原两个 FP16 scale 槽相同。转换不改变 panel workspace 或 Graph 地址。
INT4 的任意 FP16 scale 不进行此压缩。EP8每rank减少主模型1.977539 GiB、
draft0.049438 GiB，合计2.026978 GiB常驻 scale；不等于进程峰值显存降低同样数值。

## 流水与负载分配

两个 AIV 双缓冲读取压缩码与 scale，在 UB 按 microtile 解码，发布到每核两个有界
FP16 panel 槽；Cube 双缓冲导入 L1，交替装载 L0A/L0B。不会展开整个权重矩阵。
存储与计算 panel 分离，资源允许时合并相邻 K panel，或在 N 方向组合完整存储块。
tiling 只依赖整除与 L0C/L0A/L0B/L1/UB 资源，无模型尺寸表。

每个 actor 持有单调专家游标，M/N 任务连续分配到所有核。专家之间延续循环任务编号，
不为每个专家重新分配第一核；热点、空专家和尾块随实际设备路由变化。GroupList
以 galloping/binary search 跳过长空段，到达最终有效行后跳过空后缀。
metadata 与 GroupList 分别编译，循环内不判断路由格式。游标已到最后一个非空专家时，
直接确定该核的任务范围，省略最后两个不再复用的流水 credit，无额外路由读取。
没有 `compact_routes.h`、额外路由压缩任务或设备端全局 BM 成本扫描。

调用方已知每专家上界不超过16行时固定 BM16，不选择 BM。全部 BM 的实际计算行数
统一为有效行向16对齐；较宽 N 的 BM128，以及平均行数达到32的窄 N，也沿用此方式，
避免热点被拆成大量 BM32/64 块，同时让冷专家只计算少量行。
自动策略从不返回 BM32/64；这两个手动几何已删除。接口只接受 BM0（自动）/16/128/256，
自动选型与原策略相同。

Prefill 比较 BM128/256 的核波数、Cube 与操作数装载工作量，低专家占用时优先
增加单次权重解码的行复用。选择在 `bind` 时使用调用方已知的平均行数和上界，
不下载专家直方图。Graph 几何保持固定，实际有效 M、专家及任务数随 replay 的路由变化。
全部 BM、单 panel 与尾块统一使用 unit flag：中间 MAD 为2，最后 MAD 与 FIX 为3；
不保留普通 MAD/FIX 事件路径、启用阈值或两种路径间的切换状态。
FIX→MTE1 仅在实际 M 变化时保护下一次操作数装载。主 Cube/AIV 函数强制内联，关闭额外自动同步；
单段 DMA 使用连续搬运接口。MXFP4 常量按 microtile 展开并错开 UB bank 相位，INT4
不保留 MXFP4 的修正 scratch。L1 只在首次扩展需要初始化的尾行范围时清零。
实际 L0C fractal 数 `(matrix_m/16)*(BN/16)<10` 时，每次 MMAD 后按 CANN/CATLASS
合同添加 `PIPE_M` barrier，防止短 M 的 L0C 读写冲突；unit flag 不能替代此约束。
两种 Vector 流水共用压缩地址计算、DMA、UB 布局、MXFP4 修正和 scale 乘法；
流水发射顺序及缓冲区就绪/复用信号在同一源文件中显式保留。

## 显式构建与调用

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
# 一次离线构建支持所有满足布局的运行时 K/N，不初始化 NPU。
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.build --components quant_grouped_gemm

# 仅对照实验需要；独立目录不会替换默认库。
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.build --components quant_grouped_gemm \
  --output runs/quant-gmm/reference-native --enable-mxfp4-fp16-scales
```

K、N、专家数和路由都是运行时数据。BM/BN、解码块和 K 计算步长等有限资源配置，
以及权重/scale 组合格式和路由布局作为模板参数；C++ host 根据整除与资源预算选择实例。
权重与 scale 使用一个 `WeightEncoding` 枚举，不作为两个独立模板维度。
绑定时由权重格式与 scale dtype 确定：默认只编译 INT4+FP16、MXFP4+UINT8 两种合法组合。INT4 的 byte scale 在绑定时拒绝。
MXFP4+FP16 在默认构建中拒绝，`--enable-mxfp4-fp16-scales` 才额外编译这一参考路径；
`mxfp4_fp16_scales_enabled()` 可查询当前库的能力，默认构建也会重置先前的 CMake ON 缓存。
设备不接收运行时 `scale_mode`，DMA 字节步长和转换指令在编译期确定。
两条 Vector 流水共用 scale 解码入口，保留原有 UB 布局与同步协议。
`tiling.h` 共用资源计算，
不从 Python 序列化编译参数。K/N 不进入模板、构建参数、shape 清单或库路径。
每种 tile 默认编译两种合法格式组合×两种路由。长短 K 保留区分，因为它们
选择的解码 microtile、双缓冲和 streaming 流水可能不同。
`reachable_variant` 在编译期调用同一 tiling：单段 K 检查 K=SK；小 K 穷举有限存储区间，
大 K 利用 power-of-two gcd 的等价类构造 witness。每个 Width/BN 都以 N=BN 为 witness。
只编译 host 真正能选到的实例，不限制运行时 K/N 或使用模型 shape 白名单。
独立检查覆盖旧 tiling、全部 N 余数类和 INT32 边界。构建超时按三种 BM 的
并行编译波数分配，每波最多300秒。统一扩展仍保持不可覆盖发布。

设备代码只有 `grouped_gemm.asc`；CMake 按三种 BM 并行编译同一源文件，所有实例
静态链接到统一 `libdsv41_kernels.so`。没有逐几何动态库、family manifest、
运行时 `dlopen`、函数指针注册表或 JIT。新增合法 K/N、改变 MoE TP 均无需重新构建。
整个扩展仍以不可覆盖路径原子发布；`DSV41_NATIVE_DIR` 选择扩展。

单调 panel 游标递增计算/存储块位置，避免每个 panel 做运行时除法。单 M tile
直接使用局部任务索引；多个 M tile 才用 host 准备的倒数计算 N tile 商余数，
超出32位任务索引自动使用64位除法，不限制 batch 或任务数。

参考 [CANN MatMulV3](../../reference/cann-source/ops-nn-public-v9.1.0/matmul/mat_mul_v3/op_kernel/mat_mul_v3.cpp)
和 [CATLASS grouped matmul](../../reference/catlass/examples/02_grouped_matmul_slice_m/grouped_matmul_slice_m.cpp)
的运行时问题维度、静态 tile 和 host launch。

```python
from deepseek_v4_1_kernels.ops import NativeGroupedGemm

op = NativeGroupedGemm(K, N, experts=E, weight_format="int4", metadata=True)
invoke = op.bind(x, packed, scales, metadata, out=out,
                 max_expert_rows=known_bound, mean_expert_rows=known_mean)
invoke()  # 在捕获使用的 stream 上预热
with torch.npu.graph(graph, stream=stream):
    invoke()
```

`NativeGroupedGemm(..., block_m=128)` 可固定计算块，默认 `block_m=0` 使用 C++ 策略。
每个计算块按执行 stream 复用稳定 workspace；在执行调用的 stream 上绑定并预热，
再进行 Graph 捕获。预绑定调用持有 Tensor，热循环启动一次 mixed kernel。
Graph 中可原地修改 A/P/S/路由。

## DS V4.1 接入

`patches/dsv41_npu_moe.py` 的 resident experts 两层投影均使用统一扩展的 native 模板实例，
checkpoint loader 直接写最终 v2 压缩权重，无二次格式转换。BF16 模型边界、FP32
clipped SiLU（limit=10）、独立 BF16 shared experts 和 TP/EP 通信合同不变。

中间激活沿用串行层共享 arena，gather 输入与 down 输出复用存储。每层只缓存最新
预绑定调用，避免 eager Router 新分配的 metadata 累积；Graph 绑定随 arena generation
保留，eager prefill 增长/缩小时释放旧 eager generation。CPU MoE 卸载路径不使用本实现。

## 验收与性能口径

```bash
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=4 \
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.tests.operators.test_mxfp4_grouped_gemm \
  --physical 5 --native --k 5120 --n 4608 --experts 6 \
  --metadata --weight-format mxfp4 --output runs/quant-gmm/qualification
```

省略 `--metadata` 检查 GroupList；`--weight-format int4` 检查 signed INT4；
`--gemv` 检查每专家 M≤16 的完整输出。完整组覆盖空容量、空专家、M1/6/16/17/32/33/
64/65/128/129/256/513/1537、稀疏/密集/热点/混合分布、canary、非默认 stream 及
更新 A/P/scale/路由的七次 Graph replay。大问题用独立 FP64 参考抽查17行，小问题
检查完整输出，canary 始终完整检查。

性能入口 `benchmarks.quant_grouped_gemm --shapes KxN ...` 使用统一扩展，与 AscendFlow
使用相同 P/S 地址、输入、路由及调用方已知的平均行数。每次调用前清写512 MiB
驱逐缓冲，两后端顺序交替，并核对独立 FP64 参考。

- msprof `OpBasicInfo`：主 GEMM device task，包含权重/scale读取、解码、panel
  workspace、A/C、Cube，排除构建、repack、传输、驱逐、路由准备、激活和通信。
- `--graph`：NPU events 测完整预绑定 Graph replay，包含 AscendFlow 的 tile-plan。
  默认一次 replay 内串行调用8次，events 计时除以8。每次 replay 前驱逐512 MiB，
  但同一 replay 内可以复用 L2，因此此项带宽不能称为物理冷 HBM 带宽。events 和
  replay 排在驱逐任务之后，避免 CPU 提交间隙进入短 kernel 计时。
- FP16 对照的唯一权重量为 `active*K*N*9/16`，包括压缩码和 FP16 scale；
  单字节 MXFP4 为 `active*K*N*17/32`，排除重复 M tile
  读取、workspace 与 A/C。另列实际 M tile 重读量，不能将其称为唯一权重带宽。
- MFU 使用有效行 FLOPs / device task / 910B3 峰值294.912 TFLOPS。
  小问题的启动、尾块及并行度限制单独报告，不以低 MFU 推断带宽不合格。

此前固定 K/N 的 unit flag 版本中，六组尺寸（四个实际投影及两个通用问题）×两种格式×两种路由的672项
数值/canary/Graph通过；BM32/64另完成224项固定几何检查。53项CPU检查通过。实际 resident
入口的六个 checkpoint 专家通过 EP8/TP1 与 EP1/TP8 八卡测试，覆盖6/2048/8192/16384
token、all-reduce/reduce-scatter、动态 DP Graph，以及 arena 增长/缩小后旧 Graph replay。
两种格式另通过384专家的44项长空段、独立专家权重和动态 Graph 检查。

SGLang 的 EPLB 初始映射使用 INT64 `PadV3`。物理 NPU7 曾因设备侧
`libcpu_kernels.so` 缺失而报507018，同时TSD按包校验值跳过加载；主机原始签名包完整。
刷新包缓存并重新下发原包后，默认环境下八卡32项padding/计数检查通过。
具体导致设备库缺失的操作尚未确认。原生两层投影接入的八卡服务已通过target/draft
Graph捕获、内置预热、`/health`与单请求`/generate` HTTP冒烟（8个输出token）；
此短请求不代表任务质量、跨batch一致性或完整性能验收。

此前固定 K/N 版本在910B3、相同权重、路由与调用方提示下的96个完整 Graph 对照点
相对AscendFlow约0.998–2.003倍；最小差异约0.2%，其余持平或更快。36个尾部热点
对照点约快1.516–2.753倍，覆盖GroupList、全局平均提示、容量上界及90%单专家热点。
与上一版native在同一进程交替计时：多数点接近或更快，原先低并行度约1 µs差距显著
缩小；部分INT4中等batch点仍约慢5%，未为此增加unit flag开关或按shape分支。

上述固定 K/N 版本的主kernel中，宽投影唯一权重吞吐约583–590 GB/s；K5120/N4608、每专家512行、384专家
时，MXFP4/INT4 MFU分别约92.50%/92.58%，相对AscendFlow约快1.008/1.009倍。
这些是对应问题的实测值，不能外推到所有尺寸；**全范围性能不退化仍未验收通过**。

资格状态见 `OPERATOR_STATUS.md`。原始 JSON/CSV/trace位于忽略的 `runs/quant-gmm/`。
单算子或六个 checkpoint 专家的结果不代表完整模型任务质量验收。

原生 Torch 扩展 ABI 为 8；旧库需要重新构建。C++ binding 负责 BM 策略、
ND/别名校验、workspace、L2 bypass 和直接 launch，Python 不读取 GEMM manifest。
Graph 必须在将要捕获的 stream 上预热 workspace，并保留绑定对象至 Graph 释放。

本次运行时维度改造：526项CPU / resident arena检查通过，包含32位任务边界及
64位除法回退的独立算术检查。120个组合（六组K/N、两种格式、两种路由、五种BM）
完成1920项数值、canary和动态Graph检查，包含新增K224/N320、K736/N704，
以及原来失败的K96/N192、BM256、实际M16。后者在原版源码也复现，根因是缺少
CANN规定的MMAD `PIPE_M` barrier，现已修复，无按shape的规避分支。
另有四个实际投影及两个通用问题、两种格式/路由共696项独立FP64参考、canary和Graph用例通过。

最终运行时版本的32个旧 native Graph对照点输出逐位一致，耗时比中位0.9994；
宽投影384专家、每专家M1时，MXFP4/INT4唯一权重吞吐约600.4/599.7 GB/s；
每专家M512时MFU约92.15%/91.85%，与旧native的耗时差异低于0.1%。
这是完整Graph调用计时；唯一字节仅包含各专家一次压缩权重和scale，不计M tile重读。
短K的部分点相对固定K/N旧native仍慢约3–6%，没有按shape恢复特化。
原先四个投影32点的7次采样统计存在执行顺序偏置：先执行的一方更慢，奇数次
交替使两种顺序占4/3次，分别取中位数会误报回退。原0.935–1.947速度比及
“部分点慢2–6.5%”的结论撤回，不能作为kernel回退证据。

在物理NPU5用12次均衡采样复测K5120/N4608、K2304/N5120，48专家、
每专家M1/16/64、两种格式的12个完整Graph点，相对AF为0.99982–1.03542倍。
原先5个慢点均未复现回退；最大耗时增加仅0.018%，不足以认定性能回退。
每次20个Graph节点，使用相同权重/输入/GroupList和行数提示，独立参考均通过。
脚本默认6次采样，要求正偶数，汇总拒绝两种顺序样本数不相等的数据；
库身份/哈希检查在采样前完成。奇数采样的原始记录仍保留供核查，
复测记录为 `runs/gmm-runtime/af-balanced-recheck/`。**全范围不退化验收仍未完成**。
默认扩展离线构建及八卡启动`--check-only`通过。原始记录保存在忽略的 `runs/gmm-runtime/`。
原先 `runs/gmm-template/` 的812项检查与性能是静态 K/N 的过渡版本，不能作为
当前运行时实现的性能结论。本次未重跑完整模型 HTTP。

单字节 scale 的同输入 FP16 对照入口为 `benchmarks.mxfp4_scales`，包含全40个合法指数、
全部 BM、输出逐位比较和均衡交替 Graph 计时。数据位于本地 `runs/mxfp4-scale-dp8/`；
独立 GEMM 结果不能代替整模型验收。
该脚本及 `benchmarks.quant_grouped_gemm` 的匹配 FP16 字节对照需要显式启用上述
参考路径，并通过 `DSV41_NATIVE_DIR` 选择参考库；默认生产库不编译该格式。

2026-11-04 新增8-bit资格：两个布局的NPU repack均与独立CPU参考逐字节一致；
全部40个合法指数与全部BM检查通过，高字节另覆盖全部30个normal指数；
五组140项原始权重独立FP64参考/canary/更新A-P-scale-routing的Graph检查通过，
含实际上下投影、K160/N192/BM128的多part布局、UINT8通用路径和INT4回归。
真实layer0六个checkpoint专家的EP8/HCCL、6/2048/8192/16384行、arena增长缩小后
旧Graph检查通过。538项CPU合同及31项CED/输入/NPU/缓存策略检查通过。

物理NPU5、48专家、每专家M1/6/16/64/512、四组实际投影、同输入和权重、12轮
均衡交替采样、每Graph10个串行节点：20点相对FP16的速度比中位1.000624、
范围0.974148–1.024274。EP8/TP1的两组投影10点中位1.003015、
范围0.984868–1.024274；小shape仍有约1.5%回退。包含预绑定GEMM和Graph调度，
每次replay前驱逐512MiB，不计路由/激活/通信/repack，不能称为完整模型无回退。

2026-11-05 scale 编码模板化后，97项CPU合同和4项增量构建/发布检查通过。
112组、3136项独立参考/canary/动态Graph检查通过：四种合法格式、两种路由、
五种BM覆盖K160/N192与K1280/N64，另覆盖实际TP8/EP8四组投影的自动tiling。
物理NPU7的全部40个E8M0指数与30个高字节normal指数、全部BM检查通过，
两个字节编码各20个投影/行数点与FP16对照逐位相等。

物理NPU5，新旧库分别在独立进程重测TP8与EP8各22个单算子点，保留原生产
行数提示、路由容量及512MiB驱逐方式。12次单节点Graph采样的速度比中位分别为
1.00294/1.00364，最慢点耗时增加1.71%/1.63%。msprof纯device task另完成首轮
每点3次、12个待复查点每点12次采样；短K热点的kernel replay计时与Graph不一致。
该点再用实际eager执行trace各24次复核，纯kernel中位旧26.630、新26.282微秒，
未复现回退。上述结果支持本轮总体性能接近；全范围不退化仍未完成验收。
只计GEMM，排除路由、激活、通信及repack；EP8为路由数最多的代表分片，
没有测量八卡最慢rank。新旧统一扩展分别76.63/38.64MiB，模板化增加了编译及库大小成本。
本轮没有重跑整模型HTTP；原始数据位于忽略的 `runs/gmm-scale-template/`。

2026-11-05 实例裁剪后，仅保留自动策略使用的 BM16/128/256，原 BM32/64 手动入口删除。
自动 BM 决策与原五种 BM 策略逐项对照通过；编译期 reachability 与原 host tiling 对照，
覆盖 K32..8192、完整 N 余数类、随机大 K 和 INT32 边界。合法 K/N 的覆盖不变。
实例由2544降至1072，统一扩展由76.63降至33.24MiB，减少56.62%。
相对原库，保留的2144个AIC/AIV函数代码段逐字节一致；相对只做可达性裁剪的
五BM版本，三个保留BM的完整设备代码段也逐字节一致。
最终版103项CPU/构建、1560项独立参考/canary/动态Graph、1152项短L0C eager/Graph
检查通过；40个E8M0指数和30个高字节指数覆盖三种BM，20个实际投影/行数点与FP16逐位相等。

BM同时改变BN、K步长和解码缓冲方案。每专家行数较多时，大BM减少权重读取和
解码次数；小batch还受任务并行度和流水步长影响。实际M仍向16对齐，不能把BM128
处理单行理解为计算满128行。物理NPU5的最终版纯device task测量如下：同输入、
压缩权重和路由，每次调用前驱逐512MiB，三种BM均衡轮转，每点12次实际eager trace中位数。
均为gate/up投影，单位毫秒；TP8为384专家/K5120/N576，EP8为48专家/K5120/N4608。

| 全局token / 均衡路由 | BM16 | BM128 | BM256 |
|---|---:|---:|---:|
| TP8 / 6 | 0.12516 | 0.13644 | 0.38779 |
| TP8 / 32768 | 38.14544 | 5.55605 | 7.97322 |
| EP8 / 32768 | 34.30832 | 4.49868 | 4.25630 |

两种路由共用运行时分支的实验虽把库进一步降至18.88MiB，但在K288/N5120、
48专家、每专家16行时，metadata纯kernel实测FP16/E8M0由约94/98增至117/116微秒，
因此未采用。最终仍按路由编译，长短K也保留不同解码资源和流水配置。
上述表格只包含GEMM，不含路由、激活、通信、repack；EP8取路由数最多的代表分片，
没有测量八卡关键路径。全部性能输入为合成数据，未重跑整模型HTTP。
原始记录位于忽略的 `runs/gmm-simplify/`；不可达实例验证记录位于 `runs/gmm-reachable/`。


2026-11-05 默认禁用 MXFP4+FP16 scale 参考路径；INT4+FP16 保留。
权重与 scale 合并成单一格式枚举，默认三种合法组合共804实例，统一扩展25.28MiB，
相对1072实例/33.24MiB减少23.94%。保留的1608个AIC/AIV函数指令逐字节一致。
106项CPU/构建检查通过，覆盖构建开关OFF→ON→默认OFF及不可覆盖发布。
物理NPU6上44组1224项独立参考/canary/动态Graph、72组1152项短L0C检查通过，
包含INT4 byte scale与默认MXFP4 FP16 scale在绑定时拒绝。
独立目录的显式参考构建包含1072实例，2144个设备函数指令与此前版本相同；
全40个通用指数、30个高字节指数覆盖三种BM，20个实际投影/行数点与FP16逐位相同。
该参考复测只作为数值验收，2次采样不用于性能结论；未重跑整模型HTTP。
原始记录位于忽略的 `runs/gmm-disable-fp16/`。


统一单字节格式的当前验收：默认536实例/17.53MiB（此前804/25.28MiB），
INT4与Cube的804个设备函数指令逐字节相同。105项CPU/构建检查、1632项最终版
独立参考/canary/eager/Graph检查、12组CPU/NPU repack逐字节对照通过；
repack包含真实checkpoint专家0/383及TP rank0/7。全部40个指数覆盖三种BM、
两种路由及更新scale/输入符号的Graph；显式FP16参考库的20个投影/行数点逐位相同。
当前原生ABI为10，旧版单字节布局不兼容，须重启并从原checkpoint重新repack。

物理NPU5，相同合成权重/输入/metadata、48专家，四组实际投影尺寸，
每专家M1/6/16/64/512，两组正规/混合次正规scale。新旧各两进程、每点共24次
Graph采样，每Graph10个串行GEMM节点、replay前驱逐512MiB。
40点速度比中位1.00053，正规scale组0.99903，混合次正规组1.01571；
最慢点耗时增加0.74%。计时包含预绑定GEMM与Graph调度，排除路由/激活/通信/repack，
不能作为整模型或八卡关键路径性能结论。本轮未重跑整模型HTTP。
原始记录位于忽略的 `runs/scale-unified/`。
