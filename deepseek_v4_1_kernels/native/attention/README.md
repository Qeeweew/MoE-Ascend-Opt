# BF16 paged attention / arch2201

## Persistent blockDim 合同

按 tokens 发射完整 AIC+2AIV 组，保留 constexpr worker 步长和最大预算 workspace。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

Window、sparse C1/C2、draft 共用项目自有 DeepJIT 流水，采用裸 C API 和显式地址。
Q 是连续 BF16 `[T,H,D]`，KV 是 BF16 `[P,page_rows,1,D]`，sink 是 FP32 `[H]`；
page table、CU、长度、selected IDs 和窗口是 INT32。H 是16的倍数且不超过64，D 是16
的倍数且不超过512，page_rows 是至少16的16倍数。这些限制来自片上资源和矩阵指令。
T/request 数没有固定 batch 上限；空 T 经相同 host 合同检查后不发射。

SWA capacity 为 window_rows 向上取整到128，最大4096。Sparse 直接窗口最多128，
selected 分配为128的倍数且不超过512，capacity=128+selected_rows。Draft 使用独立
128倍数 capacity（最大4096），读取整个最后 query block 的非因果窗口。
无效 sparse ID 先限制 UB lookup，再独立阻止 GM 读取，并写入负无穷 mask。

QK/PV 使用 FP32 Cube 累加；softmax 和 sink 为 FP32。Direct 归一化后转 BF16 P，
PV 由 FIX 转 BF16；sparse 先导出未归一化 BF16 P，FP32 PV 再除 FP32 denominator。
保留 block8→repeat→row merge 的归约树和 draft reciprocal refinement。
Cast 为 RINT，入口显式设置 FLOAT IEEE 状态。InitSocState 负责默认 normal mask、
atomic-none、AIC 的零 PADDING/L1_3D_SIZE；矩阵与 Load3D/FIX 非默认寄存器由 Cube 设置。

bind 在捕获前完成实际几何的准备和 workspace 分配，device 接收地址与 runtime tokens/batch。
workspace 按 device、当前 stream 和分配几何隔离，Graph 内地址不变，metadata 内容可更新。
所有入口关闭 auto-sync；已有 forced inline 阶段保留原先防止调用/栈流量的选择。

## 参数与流水

保留 SWA/sparse/draft 的 QK→softmax→PV 数学顺序、双 C0、KV lookahead、三槽 gather
与两个 AIV 的发布协议。实际绑定几何直接进入 DeepJIT，device 接收地址与 runtime tokens/batch；删除
runtime Config、DirectConfig 和靠复制参数包建立单 resident tile 的包装。裸 API 保留
Load3D 的 half 位解释、fill 的 uint16 位解释和现有矩阵寄存器状态，不能统一改成 BF16
重载。已有资格只作为对应旧产物的证据。

| 字段 | 分类 | 说明 |
|---|---|---|
| mode,tile rows,heads,width,table columns,compressed columns,page rows,window rows,selected rows,ratio,worker budget,window ring | JIT 输入 | 实际物理布局、窗口政策和调度预算 |
| draft capacity | JIT 输入 | draft 分配的独立容量；SWA/sparse 容量直接派生 |
| coordinate32/coordinate_elements32 | JIT 输入（已证实的有限地址政策） | host 根据真实 cache 大小确立 INT32 坐标/元素偏移可用性 |
| capacity,compressed page rows,shifts,scale,workspace pitch | 编译期派生 | 使用原 host geometry 的等价公式，不形成额外特化轴 |
| tokens/batch、Sources 地址、CU/length/window/indices/page/sink/KV 内容 | runtime 输入 | Graph 地址固定、内容原地更新 |
| request cursor、可见区间、有效 selected IDs、tail extent、actor 任务数 | runtime 派生 | 设备 metadata 与 actor 坐标决定 |

最大 worker budget 决定任务步长和 GM workspace pitch；blockDim 按 tokens 裁剪。
不按 tokens/batch 裁剪发射；没有任务的 AIC 和配对 AIV 使用相同判定退出。
QK/PV 的有效 Cube Copy/MMAD extent 继续允许动态；只编译实际调用配置。

内存唯一公式保持 `state.h` / CubePipeline 中原有地址表：UB gather[2]、score[2]、P、
bias/partial、统计/sink/max/sum/merge/refinement、broadcast/final denominator、index/page
lookup 依次累加，32B 对齐；phase-local P/output 仅在其读者退休后别名。L1 为 Q/P，
两份 feature panel、两个 resident KV 和 tail P；L0A 为 query/probability，L0B[2] 为
operand slots，L0C[2] 为 score/product planes。最大容量保持原 static_assert。
GM score/P/product[2]、gather/bias[3] 按 budget 和实际几何分区，actor 初始地址只计算一次。

| actor / pipe 对 | ID | 保护对象与首尾生命周期 |
|---|---|---|
| AIC M→MTE1 | 4/5 | B0[2]；首次 seed，import 前消费，MMAD 后返还，退出逐槽消费 |
| AIC FIX→M | 6/7 | C0[2]；第三 score tile 起覆盖前等待，PV 读取前消费末两个 credit |
| AIC MTE2→MTE1 | 2/3 | QK feature slots，load 后发布、对应 import 前消费 |
| AIC MTE1→MTE2 / MTE2→MTE1 | 1/2 | streamed PV slots；只回收实际被覆盖的代，尾轮消费 |
| AIC S→FIX / S→MTE1 / MTE2→MTE1 / MTE1→M / M→FIX / FIX→M | 0 | 原即时阶段交接，同 pipe 对无重叠 token |
| AIC M→MTE1 | 3 | 下一 query Q operand 复用交接 |
| AIV MTE3→MTE2 / MTE3→S | 1/2 | gather input/mask[2]；首次不用等，每代覆盖前回收，退出消费 |
| AIV MTE2→MTE3 / S→MTE3 | 1/2 | gather 的 DMA/Scalar 双生产者发布 |
| AIV MTE2→V | 1/2 | sparse score 子组预取 |
| AIV MTE2→V / V→S / S→V / V→MTE3 / MTE3→V / V→MTE2 | 0 | softmax/统计/P，原调用点显式发布与消费 |
| mixed mode2 跨 AIC/两个 AIV | 0/1/2/3 | gather/score/P/product；两个 AIV 都参与，每请求完成实际发布 |

所有最后消费者按原协议退休；direct 最后 P store 的传递依赖与 sparse 的独立 drain
分别保留。修改后重新做独立 FP64、非默认 stream、changed metadata/state、较长窗口和
Graph/canary，再做同产物的普通 msprof 对照。旧 Event/Graph 区间不作为性能口径。

## 内存合同

UB 偏移和容量以下列 `state.h::UbLayout` 的唯一公式为准；均按32B块布局。
令 G=kGatherBytes、S=kScoreBytes、P=kProbabilityBytes、H=kHeadStatisticsBytes、
B=kBroadcastBytes。sparse/direct 分支只表达原有 arena 容量，无动态 allocator。

| buffer | byte offset | 容量 bytes / 生命周期 |
|---|---|---|
| gather[2] / direct staging | 0 | sparse G，direct G/2；MTE2/Scalar→MTE3 |
| score planes[2] | sparse G，direct G/2 | S；MTE2→Vector |
| probability / output overlay | scores+S | sparse P，direct 2P；V→MTE3，最后读者退休后 output 别名 |
| bias | probabilities+上述容量 | sparse640×4，direct4096×4；softmax mask |
| partial reduction | bias+上述容量 | sparse2×16×640/8×4，direct2×4×4096/8×4 |
| sink,max,sum,merge,refinement | partial+上述容量 | 连续5H；统计不与 output overlay 重叠 |
| broadcast | refinement+H | B；short-row BRCB |
| final denominator[2] | broadcast+B | 2H；sparse P 发布到对应 PV 结束 |
| indices | denominator+2H | 512×4；selected IDs |
| masks[2] | indices+512×4 | sparse2×32×4，direct只用32×4 |
| sparse page table,rows,offsets,sinks | masks+2×32×4 | 1024×4、512×4、1024×4、H，顺次累加 |

UB 最大 sparse195328 B、direct192512 B。L1 实际偏移由 CubePipeline 常量派生：
Q/P 从0开始，容量 `tile_rows*max(width,min(capacity,512))*2`；随后两个
128×256 BF16 feature slot，再是两个128×width BF16 resident KV，最后两个
 tile_rows×128 BF16 tail P。最大 L1=491520 B。L0A 从0开始，最大65536 B；
L0B slot 偏移 `slot*128*128*2`、共65536 B；L0C plane 偏移
`plane*tile_rows*128*4`、共65536 B。static_assert 对照 arch2201 资源预算。

GM workspace 顺序为 score[budget,2,H,capacity] FP32、同形状 P BF16；sparse 再接
product[budget,2,H,D] FP32、gather[budget,3,selected,D] BF16、bias[budget,3,selected]
FP32。host/device 共用该容量合同；局部 stride 均编译期派生，actor base 每次入口计算一次。

## 验证状态

本次裸API/实际几何迁移R16产物已通过12组扩展几何、114项状态/坐标/交错Graph、
40项IEEE/恢复检查。具体产物身份见[重构验收](../../docs/native_refactor_validation.md)。
性能尚未重新采集，历史结果不赋予当前产物性能资格。入口为
`tests.operators.test_attention_family_geometry --components attention`、
`test_attention_native_state`、`test_attention_special_values` 与 `test_attention_tp`。
普通msprof task duration是唯一性能口径；含L2命中的GM issued bytes不能称为物理HBM流量。
