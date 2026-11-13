# RoPE、Indexer quant、cache I/O / arch2201

## Persistent blockDim 合同

RoPE 按原 rope plan jobs，量化按 scale row group，gather 按 gather row group；scatter 按目的 cache 容量推导 owner 上界，不能按输入 rows 裁剪。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

本轮性能修复：HEAD `d65d613` 的每个旋转 tile 写回后，以 8 row staging 交错复制
该 tile 的未旋转 prefix；恢复该顺序和原向下取幂次 tile 公式，删除独立 prefix pass
及其 worker 计划。保留裸 API、静态地址、双槽 rotation 与事件 0/1/2/6。
独立数值/canary（M6/M2048、原地、inverse）和五种几何三代 changed-input Graph
通过，含最大 width2048/rotary16 prefix。原完整面板的 M2048 RoPE 两组普通 msprof
配对变化为 −1.178%/−1.788%，M6 约快39%；此前明显回退已消除，编译选项不变。
记录见 `runs/perf_fix_20261109/perf/r4_npu7/`，完整身份见
[验收说明](../../docs/native_refactor_validation.md)。

当前 RoPE 在 host 按实际 tile 数裁剪 blockDim，预取前不再需要空闲 worker 的 return 判断。
2026-11-09 重置物理 NPU4 后，HEAD 与候选使用相同既有产物完成 16000 次 eager/Graph
检查；候选 rotary16/64 另完成 12000 次 eager/Graph/原地检查、32 次改输入 Graph，
以及五种几何的15次改输入 Graph，均通过。此前间歇错误在重置后未再复现，尚未确认
源码根因；排查用额外 barrier、快照写回和试验入口不进入生产源码。

RoPE、INT8 quant、trig gather、BF16 scatter、INT8 scatter 使用独立 DeepJIT 数据流。
每个 artifact 只有一个入口；Q/K scale 类型、可选 trig、inverse、原地写和可选 scale/slot
均按实际调用形成有限编译选项。heads、width、rotary span、固定 cache 容量/布局与实际
worker预算和有限RoPE tile进入key；物理rows保持runtime；位置、slot和tensor内容保持runtime。仅编译
实际绑定的配置，不预枚举组合。裸Ascend C API，每入口显式关闭 auto-sync。
`PositionQuant.prepare(*实际参数, operation=...)` 复用 checked host tiling，只准备真实
布局与所选 grid，不发射 device 工作。`precompile(**实际计划)` 供显式离线准备。

width 为 16 正倍数、容量 2048；rotary span 为 16/32/48/64，来自 cos/sin 与显式
rotary_dim。尾部 adjacent pair RoPE 支持 BF16 输入/输出及原地写；FP32 trig 与算术，
保留 BF16 舍入。RoPE 固定分配容量
64 row × 64 rotary，实际 tile 由绑定几何在编译期推导；prefix staging 与 rotation scratch
总计 179968 B，经 arch2201 usable UB 检查。prefix 容量按最大 width2048/rotary16 的
8 row 计算，每个旋转 tile 按 8 row 复制。width==rotary_dim 不访问 prefix。

INT8 使用 [-127,127]，query scale 先舍入 FP16、下限 2^-24，key scale 保留 FP32；
可先做同一 RoPE。量化 width16 尾部通过 DataCopyPad 写回，避免 32B DMA 丢尾。
BF16 scatter width 以 16 元素对齐，INT8 scatter 以 32 元素对齐；这属于 DMA 格式合同。
重复 slot 依原有顺序写入，非法 slot 不写 cache。gather 对非法 position 写 identity trig、
valid=0、safe slot=-1。每个 actor 独占完整 output cache line 的 row group。

流水：RoPE 使用具名typed-pointer UB arena 的双槽 input/output，无 TPipe 或队列框架。
MTE2→V 发布 raw/trig，V→MTE2 允许 input 复用，V→MTE3 发布 BF16 output，
MTE3→V 保护 output 复用；LUT 与补零有独立即时事件。每个旋转 tile 写回后交错执行该 tile 的
prefix DMA，MTE2→MTE3 / MTE3→MTE2 管理单槽，prefix 与旋转 span 不共享 output
cache line。所有活跃槽与 pipe 在返回前排空。空闲 worker 在任何 LUT/input DMA 前退出。
Host 沿用 HEAD 向下取幂次选择有界 tile；幂次 head-group 用预计算 shift，其他分组保留整除路径。
quant、scatter 与 gather 也使用具名、固定容量的 private UB arena，不构造 TPipe。
quant 用 ReduceDataBlock + ReduceRepeat 的纯 Vector max 树，避免 ReduceMax(false)
隐式分配 Scalar 事件；临时 FP16 scale 借用 width-sized output scratch，独立的
16-scale staging 只服务最终 scale group。query/key 的 group scale 与 gather mask/slot
均由 Scalar 写入：S→MTE3 发布（query 的 FP16 cast 经 S→V→MTE3），MTE3→S 保护
下一组 Scalar 覆写，不能用 MTE3→V 代替。单槽 Load→Compute→Store 后显式排空
最后 V/MTE2/MTE3 consumer；BF16 scatter 无 Vector 消费者，仅排空 MTE2/MTE3。
所有入口按 prepare 查询预算 persistent 发射，行任务使用相同 constexpr worker stride。
Scatter 按目的 slot 对固定 worker 预算取模分配 writer；不再传递 active-worker 参数。
相邻 scale 的32B归属与重复
目的按源行顺序处理的合同保持不变。
设备容量与预算仍由实际设备查询，保留原 host tile/worker 选择策略。
Scale scatter 的 Scalar FP32 staging 在 Cast 的 Vector reader 结束后通过 V→S 事件
才能覆盖，MTE3→V 只保护 cast 输出的复用，不能代替前者。所有事件最终消费/排空，
Graph 输入、输出、state/cache 地址稳定，可在非默认 stream 上更新并重放。

验收：`test_position_quant` 有独立参考、精确 scale/code edge、重复/越界 slot、邻域
canary、nondefault-stream Graph 与 cache lifetime；`test_attention_family_geometry
--components position_quant` 覆盖 width80/144/768/2048、rotary16/32/48/64、heads3/7/48/5、
6/33/257 rows 与三代 Graph 更新；额外覆盖 width2048/rotary16 的最大 prefix 合同。最终 source/binary 的性能与 PMU 需独立记录。

## 参数、内存与事件

physical rows 为 runtime；prepare 查询的 worker budget 与有限 RoPE tile/head 计划进入 JIT。live positions、
slot、cache 和输入内容保留 GM，device ABI 传 runtime rows，不重复传固定 tile 计划。
保留原 UB 地址和双槽事件顺序，逐条换成裸 Copy/Cast/Gather/Vector/reduction。

| 参数 | 分类 | 说明 |
|---|---|---|
| operation,dtype,heads,dim,rotary_dim,mode,inverse,inplace,trig/scales/slots,bound,worker_budget,tile_heads/tokens | JIT 输入 | 每操作只使用实际相关字段，未使用字段固定零 |
| RoPE head_groups/shift、UB offsets | 编译期派生 | 使用原 host 策略与共享 constexpr 公式 |
| rows、GM 地址、position/slot/cache/输入内容 | runtime 输入 | Graph 固定地址、原地更新内容 |
| tile tail、有效 slot/position、scale/code、最大值 | runtime 派生 | 设备数据及循环坐标决定 |

UB 表以 `arena.h` / `RopeArena` 的唯一 offset 公式为准；以下明确存活范围与复用。
RoPE input[2] 各 64*64*6B，output[2] 各 64*64*2B，随后 floats/swapped/trig/
swap_ids/trig_ids 各 64*64*4B。prefix staging 紧接整个 RoPE arena，独立存活；
input 内 BF16 和 compact FP32 trig 共存。QuantArena 中 input/output 各 4096B、
float/work/absolute/reduction 各 8192B，随后 rawtrig/trig/swapped/offsets/signs 与
16-row FP32/FP16 scale/codes/rounded 各按 `arena.h` 公式累计；output 在 Q 统计阶段
暂借作 FP16 scale。GatherArena 的 trig/mask/slot 为 256/32/64B；scatter payload 为
2048*sizeof(T)，随后 64B FP32+FP16 scale staging。全部 32B 对齐，无 L1/L0/GM workspace。

| actor / pipe 对 | ID | 生命周期 |
|---|---|---|
| RoPE AIV MTE2→V / V→MTE2 | slot 0/1 | input 双槽预取、最后 Vector 读取后回收；仅消费实际存活槽 |
| RoPE AIV V→MTE3 / MTE3→V | slot 0/1 | output 双槽发布与复用；末轮逐槽退休 |
| RoPE AIV MTE2→V / V→MTE2 | 2 | LUT import / 部分 head 补零；当场消费 |
| prefix AIV MTE2→MTE3 / MTE3→MTE2 | 6 | 单 staging，每 tile 交错 copy 发布与复用；最终随 MTE3→S 排空 |
| quant AIV MTE2→V / V→MTE2 / V→MTE3 / MTE3→V | 0 | 单行 load/compute/store/reuse；每次交接消费 |
| quant/scatter AIV V→S / S→V / MTE3→S | 0 | Scalar scale 写入与 cast/输出读取退休 |
| gather AIV MTE2→MTE3 / MTE3→MTE2 / V→MTE3 / MTE3→V | 0 | 有效 trig DMA / 无效 identity fill / staging 回收 |
| gather AIV S→MTE3 / MTE3→S | 0 | mask/slot group 发布与 Scalar 覆写保护 |
| quant/scatter/gather AIV V/MTE2/MTE3→S | 7 | 主循环已消费所有 credit 后尾部 drain；BF16 scatter 无 V drain |

真实 tail、重复 slot、subnormal K 和无效位置语义保留。上述数值/Graph与原完整面板
性能已实际检查；资格限于独立算子，不包含全模型验收。

Q/K quant与trig gather的空actor在初始化/公共LUT读取和尾部同步之前退出；使用runtime行group数，固定persistent预算不变。RoPE保留既有预取前退出。对应数值/Graph和性能已复验，原始正差及范围见[最终验收](../../docs/native_refactor_validation.md)。
