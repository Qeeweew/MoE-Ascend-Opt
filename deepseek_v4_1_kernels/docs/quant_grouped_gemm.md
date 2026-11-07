# Ascend C MXFP4 / INT4 group32 grouped GEMM

`native/quant_grouped_gemm/grouped_gemm.asc` 单文件实现 MXFP4 与 signed INT4 group32，
覆盖 decode、medium 和 prefill。`ops/quant_grouped_gemm.py` 提供薄 Tensor 接口，设备代码直接链接进统一 Torch 扩展。
原 `native/mxfp4_moe/` 的另一套权重格式、GEMV、构建器和实验入口已删除。

## 数值与权重合同

`C[begin:end] = A[begin:end] @ half(W_e).T`。A/C 为连续 ND FP16，Cube 使用 FP32 累加。
复刻 `ascendflow_ops/mxfp4.py` 的 N-inner v2 压缩布局与逐 group32 解码算法。

- MXFP4：P 保存 E2M1 signed rank，S 统一保存 UINT8 预处理 FP16 高字节（主模型与 draft 共用）；FP16 scale/2 对照默认禁用，须显式构建启用；解码依次为 int4→half、
  Abs/SubRelu/Add 修正 half bits、group32 乘 scale。
- INT4：P 保存二补码 −8…7，S 是实际 FP16 group32 scale，无 zero point。
- P 为 INT32 `[E,K*N/8]`，S 为 UINT8（MXFP4）或 FP16 `[E,K*N/32]`，通过 `pack_experts(..., compact_scales=True)` 生成统一单字节 scale；保留原 FP16 默认值供 AscendFlow 对照，兼容
  `pack_int4_group32`。同一 K/N 的全部计算块共享存储 panel 与 block64/128。
- 路由统一为紧凑 metadata：INT64 头 `[active,valid_rows,0,1]`，后接 `[expert,begin,rows,0]`。
  条目非空，专家合法且不重复，区间合法、不重叠。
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

UB 为 scale 固定预留两个输入槽和一个 FP16 输出区，输入槽按 FP16 最大容量分配，
byte 格式只搬运有效字节。格式和 shape 均不改变这些基址或 panel workspace 地址。
INT4 的任意 FP16 scale 不进行此压缩。EP8每rank减少主模型1.977539 GiB、
draft0.049438 GiB，合计2.026978 GiB常驻 scale；不等于进程峰值显存降低同样数值。

## 流水与负载分配

两个 AIV 双缓冲读取压缩码与 scale；UB 始终保留两个编译期固定的解码输出槽。
能容纳的 panel 整块输出，更大的 panel 按固定块输出；若干 microtile 合并一次 DMA，
再发布到每核两个有界 GM FP16 panel 槽。所有形状共用一条 load/publish/decode 流水，
没有运行时单槽回退。Cube 双缓冲导入 L1，交替装载 L0A/L0B，不展开整个权重矩阵。
存储与计算 panel 分离，资源允许时合并相邻 K panel，或在 N 方向组合完整存储块。
tiling 只依赖整除与 L0C/L0A/L0B/L1/UB 资源，无模型尺寸表。

每个 actor 持有单调专家游标，M/N 任务连续分配到所有核。专家之间延续循环任务编号，
不为每个专家重新分配第一核；热点、空专家和尾块随实际设备路由变化。
只遍历紧凑表中的非空专家，不支持 GroupList，也没有路由格式开关。
按输出块顺序执行 load/publish/decode，使用32位普通除法和取余计算 panel 与块内位置。
已知最后一个非空专家的任务范围时，末尾不再发出无需复用的流水信号；
其余情况在退出前收回最后两个槽的信号。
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
单段 DMA 使用连续搬运接口。INT4 与 MXFP4 共用同一个 micro-K 和 UB 地址图，
INT4 跳过 MXFP4 的修正指令。L1 只在首次扩展需要初始化的尾行范围时清零。
实际 L0C fractal 数 `(matrix_m/16)*(BN/16)<10` 时，每次 MMAD 后按 CANN/CATLASS
合同添加 `PIPE_M` barrier，防止短 M 的 L0C 读写冲突；unit flag 不能替代此约束。
Vector 只有一套 load/publish/decode 流水；完整与尾部 M 块共用同一个 Cube 计算函数，
流水发射顺序及缓冲区就绪/复用信号在源文件中显式保留。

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

BM/BN 均由 CMake 宏固定，共9个编译单元。设备模板只保留一个
`WeightEncoding` 参数，每个单元默认实例化 INT4+FP16 scale 和 MXFP4+UINT8 scale，
共18个 mixed kernel。K/N、PK/SK 使用运行时标量；CK、解码 microtile 容量及片上
地址由 BM/BN 在编译期推导。没有 `tile_geometry`、长短K或路由格式模板。

- PK：checkpoint 压缩权重的存储 K panel，所有 BM 共用，避免运行时 repack。
- SK：AIV 每次向 Cube 发布的 K panel。
- CK：资源允许的最大二次幂 Cube K 块；完整块用固定指令范围，末尾 K 单独处理。
- MK：唯一的向量解码块容量，由 BM/BN 的 UB 预算编译期推导，INT4/MXFP4 共用。
  完整块与最后不足一块的行数分别执行，不搜索 K 的约数。

UB/L1/L0 缓冲区的基址、槽位容量与槽位间距只由 BM/BN 推导，在编译期固定。
`Storage` 明确给出这些容量，静态断言检查192 KiB UB、512 KiB L1和各级L0预算。
运行时 K 只控制有效搬运量、块内偏移和循环次数；host 提前计算 K panel 数。
UB 包含两个压缩码输入槽、两个 scale 输入槽、一个 FP16 scale 输出区、
两个固定解码输出槽与 MXFP4 修正区。超出输出槽的 panel 分块搬运，
不合并槽位；删除 `DecodeSlots`、`SingleMK`、`JoinDecode` 状态及运行时地址/输入 pitch 切换。
MXFP4 rank 转成的 FP16 只在 −7…7，`Abs` 精确清除其符号位，省去 AND mask 数组；
threshold 保留一个向量并广播。INT4 将解码数据放在未使用的 FP4 修正区域内，
输入与输出的槽位间距固定，避免 cast 的 UB bank 冲突。
所有基址和 pitch 都是编译期常量，不随运行时 K 或 panel 大小切换。
例如 BM16/BN256：两个输出槽各48 KiB，压缩码共40 KiB，scale 共7.5 KiB，
修正临时区48 KiB，mask/threshold 0.5 KiB，总计192 KiB。
BM128/BN256 的两个输出槽各64 KiB，修正临时区16 KiB，总计仍为192 KiB；
前者优先较大的解码 microtile，后者优先减少输出 DMA，均为编译期固定分配。
K288 的每个 AIV 需输出72 KiB，分两块写入 GM panel，仍使用两个 UB 输出槽。
BM16/BN64 则保留两个64 KiB 输出槽，总占用190.5 KiB。
只有 BN192 的多 N-part 情况检查 group32 对齐：对齐时连续解码，跨半组边界时
逐 part 处理；不增加布局参数、缓冲模式或模板实例。

权重与 scale 使用一个 `WeightEncoding` 模板参数，不拆成独立开关。host 按
weight format / scale dtype 选择实例，设备入口不接收 encoding；解码格式分支均由
`if constexpr` 裁剪。INT4 byte scale 和默认禁用的 MXFP4+FP16 在绑定时拒绝。
`--enable-mxfp4-fp16-scales` 仅为对照实验增加第三种实例，默认完全不编译。
所有 byte-scale 解码仍为 UINT16 移位/AND 和精确符号修正，无 scale 查表。

C++ 通过普通 `torch.ops.dsv41.quant_gmm` 校验 Tensor 并 launch，不注册
`QuantGemm` 或 `BoundQuantGemm` 类。Python 选择 BM、保留按 stream/BM 复用的
workspace，并提供保存固定实参的普通函数。PyTorch 负责 Graph 捕获和 replay。

设备代码只有 `grouped_gemm.asc`；CMake 按9个合法 BM/BN 组合并行编译同一源文件，所有实例
静态链接到统一 `libdsv41_kernels.so`。没有逐几何动态库、family manifest、
运行时 `dlopen`、函数指针注册表或 JIT。新增合法 K/N、改变 MoE TP 均无需重新构建。
整个扩展仍以不可覆盖路径原子发布；`DSV41_NATIVE_DIR` 选择扩展。

`step`、任务计数、panel/块索引和行列坐标均使用32位整数，直接用普通除法与取余
计算位置；单 M tile 直接使用局部任务索引。没有 panel/block 游标类、快速除法
描述符或移位除法替代。仅路由张量按 INT64 合同读取，GM 地址乘积显式扩宽至64位。

参考 [CANN MatMulV3](../../reference/cann-source/ops-nn-public-v9.1.0/matmul/mat_mul_v3/op_kernel/mat_mul_v3.cpp)
和 [CATLASS grouped matmul](../../reference/catlass/examples/02_grouped_matmul_slice_m/grouped_matmul_slice_m.cpp)
的运行时问题维度、静态 tile 和 host launch。

```python
from deepseek_v4_1_kernels.ops import NativeGroupedGemm

op = NativeGroupedGemm(K, N, experts=E, weight_format="int4")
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
`bind(..., tiling_rows=global_route_slots)` 可让紧凑 EP 缓冲沿用调用方原有的选块预算；
该提示须不小于实际激活容量，只影响 host tiling，输入/输出 shape 与设备访问范围仍按
实际容量和路由 metadata 校验。`max_expert_rows` 仍不得超过实际分配行数。

## DS V4.1 接入

`patches/dsv41_npu_moe.py` 的 resident experts 两层投影均使用统一扩展的 native kernel，
checkpoint loader 直接写最终 v2 压缩权重，无二次格式转换。BF16 模型边界、FP32
clipped SiLU（limit=10）、独立 BF16 shared experts 和 TP/EP 通信合同不变。

中间激活使用串行层共享的 flat arena：激活覆盖已读完的 gather 输入，down 输出覆盖
已消费的 gate/up 及旧输入区间；每个 kernel 自身的读写区间保持不重叠。
容量为 `R*(max(H,I)+2I)` 个 FP16 元素，inverse 独立保存完整 `B*topk` 槽。
eager EP prefill 在需要时读取准确本地路由行数 L，按 L 准备大激活；idle/decode EP peer 若参与
全局 prefill，也使用同一策略。全局token数不超过`MOE_DSV41_MOE_NO_SYNC_TOKENS`
（默认4096），或现有arena已能覆盖最坏`kB`时，直接使用保守容量，跳过计数读回。
预算设0恢复逐层准确计数；该预算不是kernel的batch上限。decode/verify Graph 的预热和捕获继续采用保守容量，
不在捕获或 replay 中读取主机计数。

`MOE_DSV41_MOE_SCRATCH_REUSE=0` 与 `MOE_DSV41_MOE_COMPACT_PREFILL=0` 可分别
关闭以上两项作独立对照，默认均开启；关闭缩容时仍按全局 route-slot 容量分配。
gather/combine 接受较小的连续 FP16 激活，但调用方须保证 metadata 有效前缀和所有
非负专家 slot 的 inverse 均落在实际容量内，不以截断方式处理溢出。
实现与显存验收见[DP8/EP8 显存方案](../../docs/design/deepseek_v41_ep8_moe_memory.md)。

每层只缓存最新预绑定调用，避免 eager Router 新分配的 metadata 累积；Graph 绑定随 arena generation
保留，eager prefill 增长/缩小时释放旧 eager generation。CPU MoE 卸载路径不使用本实现。

`MOE_DSV41_MOE_STABLE_ARENA=1`按全局route-slot预算缩小四倍决定eager释放；同一预算内
保留本地路由高水位，避免不同层的`L`变化反复缩容/扩容。设0恢复按本地行数缩容作消融。
gather、两次GEMM、SwiGLU和combine统一由Python提交，SwiGLU直接使用工具链JIT的
预绑定接口；在执行stream上预热，再捕获Graph。C++主机编排的取舍见显存方案报告。

## 验收与性能口径

当前版本为9个编译单元、18个 mixed kernel，统一库ABI15、2.689 MiB；设备GEMM未改变。
当前569项CPU/arena通过；此前768项小矩阵、40个scale指数的18项逐位/Graph，
以及四个真实投影尺寸×两种格式的224项独立参考/canary/Graph检查通过。
数值验收使用独立参考、完整 canary、非默认 stream 及原地更新输入/权重/路由的
Graph replay；小矩阵检查完整输出，真实大矩阵抽查17行。

当前ABI15的Python resident EP8/TP1入口通过八卡六个checkpoint专家检查，覆盖
6/2048/8192/16384/32768 token、零本地路由rank、all-reduce/reduce-scatter、动态DP
Graph及arena增长/缩小后旧Graph replay。EP1/TP8资格为此前版本记录；当前Python
安全容量组合未重新验收整模型HTTP性能或任务质量，单卡GEMM性能不代表完整模型吞吐。

性能采用物理 NPU5 的 `msprof op` / `OpBasicInfo` 主 kernel device task 中位数。
对照修改前提交的模板版本及前一已验证版本，四个实际投影尺寸、两种格式、
balanced/shared-six路由共80点。两侧保持相同输入、caller row bounds、压缩布局、
每个 BM 的 workspace 分配方式与512 MiB前置写入，并核对独立 FP64 参考。
计时包含权重/scale读取、向量解码、panel workspace、A/C和Cube；
排除路由准备、量化、SwiGLU、通信、repack和驱逐。

每点取3次 device task 的中位数；下表再汇总每组20个点的延迟变化中位数，
正值表示增加。两个基线分别比较，不将各自最快的单次采样拼接成基线。

| 格式 | 形状 | 相对修改前提交版 | 相对前一已验证版 |
|---|---|---:|---:|
| MXFP4 | TP8 | +0.08% | +0.27% |
| MXFP4 | EP8 | -0.39% | +2.00% |
| INT4 | TP8 | -0.36% | +0.15% |
| INT4 | EP8 | -0.92% | -0.50% |

两个不可变基线分别为 `dbbe1392`（原模板版）与 `0f713442`（前一验证版），
保留的32位直接调度库为 `a1076bec`。原始数值与 profiler 记录保存在
忽略的 `runs/gmm-div32-simplify/`。
EP8 INT4 down K2304/N5120、4096 token另有同卡各20次采样：前一验证版
664.27 µs，保留版664.72 µs，中位延迟增加0.07%。

原生 ABI 为15；新接口需要重建扩展并重启进程，UINT8 scale 存储合同保持一致。

### 2026-11-06：16K decode 后续算子分析

在物理 NPU7 上，以不可变 `e38703ce` 库为基线补采 `msprof op --aic-metrics=Roofline`，
并实现 `benchmarks.routed_gemm_roofline` 和 `benchmarks.analyze_routed_roofline`。
前者使用独立 FP64 参考、完整输出 canary、Graph replay 和逐次512 MiB驱逐，记录压缩权重、
重复 M tile、A/C、GM panel 的字节账，以及有效/16行对齐的 Cube FLOPs。
耗时包括解码、panel交接与Cube，排除路由、SwiGLU、通信和加载期repack。
原始 CSV、二进制 PMU、候选库和测量数据均保存在忽略的 `runs/decode-opt-20261106/routed/`。

checkpoint 主模型384个专家，EP8每rank48个。基线覆盖真实 gate/up K5120/N4608、
down K2304/N5120；本地路由行/活跃专家分别为6/6、36/26、288/48、288/6、
288/48热点、3072/48、12288/48，后两点分别平均64/256行/专家。
每点15次独立Graph replay；不能把这些均衡/热点合成路由当成实际模型路由分布。
`--capacity-factor 8`模拟EP8 Graph保守global route容量，此时小M通常选择BM128/BN256；
精确每专家上界的默认factor1可能选择BM16。两者分开报告，不能用BM16结果代替真实调用路径。

gate/up的两项完整PMU如下。利用率/冲突为全部20个AIC或40个AIV的均值；
PMU device task和独立Graph events分别计时，不拼接成一个指标。

| 本地行/专家分布 | 288/48 balanced（decode） | 3072/48 balanced（prefill） |
|---|---:|---:|
| BM/BN | 128/256 | 128/256 |
| device task | 1149.30 µs | 1099.66 µs |
| 有效 / padded Cube FLOPs | 13.590 / 36.239 GFLOPs | 144.955 / 144.955 GFLOPs |
| 有效 / padded TFLOPS | 11.82 / 31.53 | 131.82 / 131.82 |
| 294.912 TFLOPS compute roof下限（padded） | 122.88 µs | 491.52 µs |
| AIV vector / AIC Cube活跃占比 | 87.63% / 17.88% | 91.16% / 48.93% |
| AIV bank + bankgroup冲突占比 | 18.87% | 19.75% |

decode每专家6行仍执行16行Cube，只有37.5%的Cube FLOPs对应有效行。
其唯一压缩权重为601.620 MB（包含byte scales），issued GM总量5.187 GB，
其中4.530 GB是每核有界FP16 panel的写入和读取。PMU GM数据总量与字节账相差0.132%。
但是AIC的L2读命中99.872%、AIV panel写命中99.768%，AIV压缩输入读命中0.0237%。
因此约4.52 TB/s是**L2前端GM流量**，不能称为HBM带宽，也不能把5.187 GB除以HBM规格
得到roofline下限。此导出没有直接HBM读/写回字节，HBM带宽roof暂不作数值断言。
arch22的`ArithmeticUtilization.aiv_vec_fops`在本次导出为UINT64_MAX，不能用于FLOPs或MFU。
有效FLOPs来自合法路由，padded FLOPs来自真实16行Cube范围，均与PMU计数区分。

另在无模型进程的物理NPU7上，用两个各1 GiB、超过L2容量的ND缓冲区测得Graph
连续copy的payload读写吞吐1268.62 GB/s，逐元素加标量1251.03 GB/s；预热2轮、
计时5轮、每Graph连续8次。以1.25 TB/s作实测流式参考，601.620 MB唯一压缩权重
的理想读取预算约481 µs；decode的padded计算预算约123 µs，实际1149 µs。
prefill的计算预算约492 µs，与相同唯一权重的481 µs相近，且尚需A/C及其他流量。
这只是weight-only近似参考，不是本算子的直接HBM计数或硬件严格下界；不能将含L2
命中的5.187 GB issued GM流量代入该HBM参考。原始记录见本地
`runs/decode-opt-20261106/streaming-bandwidth.json`。

这些数据支持优先缩短向量解码与panel交接的关键路径；它们不足以断言纯HBM瓶颈。
裸Ascend C也不能直接将GM panel改成AIV→L1：asc-devkit的
`impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h::DataCopyUB2L1Impl`
明确将910B AIV→L1实现为经GM的软件模拟，不能由公开接口存在就推断硬件支持。

本轮已实现并测试四个候选，均未保留到runtime：交换broadcast threshold/mask地址使
exact-count B64延迟基本不变、AIV冲突20.62%升至24.59%；BM16的均衡128行输出packet
使balanced点回退约3–6%；BM128增大decode microtile至192行虽然小路由改善约5–7%，
但production-capacity B64 balanced从1144.14增至1155.68 µs、prefill3072从1176.56增至
1185.40 µs；强制BM256/BN128在小M也回退约39–81%。
这些是顺序单卡候选筛选，未通过稳定收益门槛，不用单次profiler加速比替代泛化验收。
`native/quant_grouped_gemm/`最终恢复原实现，prefill和INT4路径均未引入这些试验变更。

```bash
# 输入容量与合法路由行数分开；保守EP8容量仍只计算288条合法本地路由。
ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=4 \
DSV41_NATIVE_DIR=/absolute/path/to/immutable/native/version \
msprof op --aic-metrics=Roofline --kernel-name='*quant_grouped_gemm*' \
  --launch-count=1 --warm-up=1 --output=runs/example/pmu \
  --application='deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.routed_gemm_roofline --physical 7 --capacity-factor 8 --cases 288:48:balanced --samples 3 --output runs/example/workload'

python -m deepseek_v4_1_kernels.benchmarks.analyze_routed_roofline \
  --profile runs/example/pmu/OPPROF_TIMESTAMP \
  --workload runs/example/workload/workload.json --output runs/example/roofline.json
```

```bash
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=4 \
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.tests.operators.test_mxfp4_grouped_gemm \
  --physical 5 --native --k 5120 --n 4608 --experts 6 \
  --weight-format mxfp4 --output runs/quant-gmm/qualification
```

native 始终使用紧凑 metadata；`--weight-format int4` 检查 signed INT4；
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
