# Engram hash / accepted commit / gate

## Persistent blockDim 合同

hash 按 rows×layers，commit 按 batch，gate 按 tokens×branches。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

Hash、commit latency/throughput、gate按实际绑定几何使用DeepJIT准备。
CMake只构建host；device采用裸C API和直接地址，参数分类见下表。
Vector gate无TPipe/TBuf，Scalar hash/commit只使用本入口的结果行arena。

Hash 保留 INT64 rolling XOR/product/modulo，按 slot/ID、多模态 sentinel 与历史位置
逐步传播 padding。启动时限制非负乘积在 INT64 正域内；独立整数参考覆盖完整该域、
大 prime 与非模型 axes。primes/offsets/multipliers 直接经 Scalar GM cache 读取，
没有另一份 UB 参数缓存；Graph replay 读取当前参数。每个四 head 的有限 packet
先载入 primes/offsets，再执行模运算和输出，其余 head 由运行时尾循环处理。
这只限制 Scalar code-size 和预取活跃量，不限制 heads/history，也不新增编译入口。
循环初始坐标经 runtime
divide/remainder 确定，后续按循环坐标推进。有限循环展开是 Scalar code-size 预算，
不代表 history/head 上限。Scalar-only hash/commit 只用公共 `DisableDmaAtomic`
重置 DMA 原子模式，不读写无关的 Vector mask 状态。

Accepted commit 将保留历史与新 ID 分成两个连续 source span，保持顺序并在整行
准备好后更新 GM。device传五个地址和 runtime rows/batch；
rows 的比较上界按 INT32 cu/end 域饱和，history_rows 按 INT32 slot 域饱和，保留
每个可表达 metadata index 的原比较结果，不限制 backing tensor 或 batch extent。
当实际 batch 超过 launch blocks、每个 actor 可领取多条请求时，host 选择双 tail 流水：
两块32B对齐 UB 存储和独立 MTE3→S credits，使下一请求的 Scalar 导入与前一输出
DMA 重叠；再次写同 slot 前等待，退出逐槽归还所有 pending credit。大 history
无法容纳双 tail 时在同一 UB 合同内回退到一个 slot。单请求 actor 保留独立 latency
入口，不承担轮转管理。只有原有的两种资源流水政策，按单波/多波和固定history几何准备，不预枚举。

Gate 的 BF16 hidden/key/value 与权重在 UB 转为 FP32，保持 r64 归约、RMS、signed
sqrt 和 sigmoid 语义，再写 BF16。私有布局按实际宽度和 dtype 推导；必要 FP32
统计/状态不降精度。`ReduceSum` 小归约会隐式访问 TPipe allocator，使用显式
ReduceRepeat 树替代。每行 raw/packed 回收后，末尾显式 V_S→MTE2_S→MTE3_S drain
覆盖最后 consumer Wait；各 ID 按 pipe pair 独立，不共享同 pair 的 live token。

数值、Graph、性能与编译耗时结论以 `../../OPERATOR_STATUS.md` 登记的不可覆盖
产物为准；测试包含 changed-input 的20 dispatch×20 replay压力。

## 参数、内存与事件

Hash、commit 和 gate 按实际绑定几何准备；地址和设备 metadata 仍为 runtime。
先去除 Tensor view 与重复 packet，再按原顺序替换 DMA/Cast/Vector/Reduce 指令。
Hash 保留 Scalar 64-bit 算术与四 head packet；commit 保留单/双 tail 策略；gate 保留
原 r64 reduction、Newton refinement、BF16 边界与精度状态，不调整分块/同步。

| 参数 | 分类 | 说明 |
|---|---|---|
| hash history_rows/vocab/pad/image/mm_shift/layers/history_tokens/heads/workers | JIT 输入 | 绑定容量、格式和 sentinel 政策 |
| commit history_rows/history_tokens/worker budget/streaming | JIT 输入 | rows/history_rows 按 INT32 metadata 域饱和后使用 |
| gate width/branches/worker budget | JIT 输入 | 实际 shape 和计划 |
| hash_columns、commit stride/slot_count、gate inv_sqrt/UB offsets | 编译期派生 | 不单独形成 key 轴 |
| rows/batch/tokens、GM 地址及 ids/CU/slots/accepted/history/active/参数表内容 | runtime 输入 | Graph 原地更新 |
| 请求定位、accepted-prefix、哈希值、gate score | runtime 派生 | 由设备数据产生 |

| buffer | offset bytes | capacity bytes | 生命周期与对齐 |
|---|---|---|---|
| hash result | 0 | align32(history_tokens*heads*8) | Scalar→MTE3→Scalar |
| commit tail slots | 0 | slot_count*align32(history_tokens*4) | Scalar→MTE3，每槽独立 reuse |
| gate raw hidden/key/packed | 0 / 2D / 4D | 各 2D | 32B；MTE2→V，packed 为 V→MTE3 |
| gate hidden/key/weight/work/scratch | 6D / 10D / 14D / 18D / 22D | 各 4D | 32B；V，统计完成后有限别名 |
| gate stat | 26D | 256 | 32B；八个 FP32 block；归一化结束后复用死 block |

不同入口互不共享 UB；无 L1/L0/额外 GM workspace。Gate 每行 Load→Cast→weighted
RMS/dot→signed sqrt/sigmoid→value blend→BF16 Store，退出保持原三个 pipe drain。

| actor / pipe 对 | ID | 初始、发布/消费及退出 |
|---|---|---|
| hash AIV S→MTE3 / MTE3→S | 0 | 每行当场发布/消费，退休后覆盖 |
| commit AIV S→MTE3 | 0 | 单/双 tail 每行当场发布/消费 |
| commit AIV MTE3→S | slot 0/1 | 首次无 pending；复用前和退出只等待实际发布槽 |
| gate AIV MTE2→V / V→MTE2 | 0 | load 发布与 raw 回收，当场消费 |
| gate AIV V→S / S→V | 0 | score/gate Scalar 检查前后交接 |
| gate AIV V→MTE3 / MTE3→V | 0 | packed 发布与退休，当场消费 |
| gate AIV V→S / MTE2→S / MTE3→S | 0 | 逐行 credit 已消费后尾部 drain |

删除无参数四入口预展开、维度 packet、Tensor reinterpret 与共享算术对象。
独立参考、changed-input/history Graph、数值边界和成对任务耗时按新产物重新验证。

Hash/commit/gate先按runtime行任务判断actor是否有工作，空actor在DMA状态初始化和尾部同步之前退出；固定persistent发射预算不变。此项针对最终A/B发现的decode额外开销，数值/Graph已复验；原始短任务正差保留，未将退出判断认定为主要耗时差的根因，见[最终验收](../../docs/native_refactor_validation.md)。
