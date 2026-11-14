# V4.1 / 910B elementwise

## Persistent blockDim 合同

RMS 按 rows；SwiGLU 按 ceil(capacity/tile_rows)。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

`elementwise.asc` 使用裸 C API、typed UB/GM 地址和显式静态事件。
RMSNorm、BF16/FP16 SwiGLU 使用实际绑定几何的 DeepJIT；single-tile/streaming
由原有tile policy派生，prepare只准备实际配置，device仅接收地址与可变政策标量。

`layout.h` 根据 dtype、arch2201 UB 预算推导容量与地址。RMS 使用一个或两个
最多4096元素的 r64 FP32 归约 panel，权重常驻，FP32 sqrt/div 得到 inverse。
inverse 保留在 Vector：Brcb 形成一个八 lane FP32 block，以零源 block/repeat
stride 供整行乘法复用，省去 V→S、Scalar GetValue 和再次传回 Vector 的往返。
归约、sqrt/div 与 FP32 乘法的数值顺序保持不变。
SwiGLU 的行 tile 根据实际核心数与 UB 预算选择；一个64元素 ones 向量以零 repeat
stride 广播。`row_pipeline.h` 显式保持连续FP32算术的NORMAL mask及barrier；Cast保留原舍入语义。

host 证明每 actor 至多一个 tile 时选择 single-tile：只有一份 raw/packed。
RMS 的一次性权重 ready 独占 MTE2_V ID2，与 raw slot0/1 分开；权重 Cast
与输入 DMA 重叠。固定 FP32 arena 的独立 operands 按32B错开起始相位，
容量仍由最大合法行宽推导，实际物理宽度进入编译计划。prefix count 使用 INT32 `[1]`，直接读取路由 metadata 的 total_rows，仍在设备读取，空 actor 在
异步工作前返回。streaming 使用两个 slot，按“存 t−2、载 t、算 t−1”推进；
只有存在后继消费者才发布 reuse credit。raw 和 packed 分别独占所在 pipe pair 的
ID0/1，没有隐式事件分配。最后 reuse Wait 都在最后 Pack→V_MTE3→DMA 链之前，
尾部 drain 覆盖实际 consumer；不存在未退休的回收 Wait。

Python `bind()` 按 device 与 row capacity 准备实际入口，然后返回绑定张量的热循环。
新尺寸可在 bind 后首次 dispatch 时直接捕获 Graph；对应回归测试在独立进程中
覆盖两种绑定顺序、20次连续 dispatch、changed-input replay 和稳定地址。

数值、Graph、性能与编译耗时结论以 `../../OPERATOR_STATUS.md` 登记的不可覆盖
产物为准；独立算子验收不代表模型任务质量验收。

## 本轮裸 API / 实际绑定参数迁移

保留固定 arena、r64 两级归约、slot 数、mask 顺序和所有事件，不调整 tile policy。
将输入/输出视图改为 typed UB/GM 指针；normalize/activate 的纯 Vector 阶段直接发射
公开 C API。BF16/FP16 转换只封装已有 unpack/pack 数值职责。

| 参数 | 分类 | 原因 |
|---|---|---|
| operation、width、tile_rows、single/streaming、packed、storage dtype、prefix、worker budget | JIT 输入 | 当前真实绑定的地址/循环/指令计划 |
| row_stride、tile_elements、UB offsets | 编译期派生 | 由上面参数与既有 tile policy 决定，不增加独立 key 轴 |
| input/weight/up/live-count/output 指针 | runtime 输入 | Graph 地址固定；live-count 内容允许原地更新 |
| epsilon / limit | runtime 标量 | 数值政策按调用传入，不选择另一套流水 |
| physical rows、full/extra tasks、prefix live rows、最后 tile lane | runtime 输入/派生 | 不按设备 count 内容编译 |

UB byte offset 和容量沿用 `RmsLayout` / `SwiGluLayout`，每个 raw/packed span 的
容量是 `active_slots*allocation_width*sizeof(storage)`；FP32 value/work/weight/negative
各自独立，RMS scratch/stat 各 512 bytes，SwiGLU ones 是 256 bytes。
无 L1/L0/GM workspace。所有 span 对齐、容量和 bank phase 的公式不变。

事件表：AIV MTE2→V raw-ready `slot=0/1`，V→MTE2 raw-reuse `slot`；
V→MTE3 packed-ready `slot`，MTE3→V packed-reuse `slot`；RMS weight-ready
MTE2→V 独占 ID2。首次槽不等待 reuse；只在后继存在时发布 reuse。
末轮消费最后 pending ready 后写回；MTE2/V/MTE3→S ID0 按入口实际消费者退休。
首轮/稳态/尾轮顺序沿用前述 Load(t)→Compute(t−1)→Store(t−2) 合同。

删除无参六入口预枚举、runtime 重复几何、LocalTensor/GlobalTensor 和私有地址 view。
实际 JIT 数量/冷准备耗时、数值、changed-input Graph 与普通 msprof A/B 待逐项记录；
旧 runtime-width 版本的资格不能用于本轮产物。

SwiGLU的runtime有效行数确定后，空actor在初始化和尾部同步之前退出；prefix仍读取当前设备live count。实际任务的tile、事件和persistent预算不变。对应数值/Graph和性能已复验，原始正差及范围见[最终验收](../../docs/native_refactor_validation.md)。
