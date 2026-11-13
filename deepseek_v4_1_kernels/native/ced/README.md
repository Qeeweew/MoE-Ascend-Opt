# CED tail metadata and row copy

## Persistent blockDim 合同

metadata 保留一个核；copy 按 ceil(owner_rows/row_group)，scatter 的 owner_rows 为 output_rows。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

`ops/ced.py` bind → checked prepare → DeepJIT；直接地址、裸 C API、静态事件。
Metadata 为单 AIV，copy 按完整 32B row group 分配 writer，worker 数在 prepare 查询并确定。

Metadata 输入 INT32 CU[B+1]，输出 row_map[capacity]、request_ids[capacity]、tail_CU[B+1]
和 live_count[1]。每请求取最后 min(length, window) 行，空余 map/request 填 −1。
容量不足时不发布部分路由，tail_CU 清零，live_count 返回负的所需容量。
Copy 接受连续 BF16/FP32/INT32/INT64 行，保持原始字节；无效 gather 填0，整数可填−1。
Scatter 无效 slot 不写，重复目的按源行顺序保留最后一次更新，其余目的不变。
Host 拒绝 source/output 别名；地址在 Graph 内固定，CU/row_map 内容可原地更新。

| 字段 | 分类 / 原因 |
|---|---|
| window、small_map计划 | metadata JIT输入；窗口政策、单DMA块/Vector两种指令计划 |
| row_bytes、scatter/fill | copy JIT输入；行布局与数据流 |
| batch/capacity、map/source/output rows | runtime输入；请求规模与有效映射 |
| row_group=32/gcd(row_bytes,32)、slots、chunk offsets | 编译期派生；DMA owner及完整/部分cache line计划 |
| tensor地址、CU/row_map内容 | runtime输入；Graph固定地址、变更内容 |
| needed/live、有效目的、当前chunk | runtime派生；设备数据及循环决定 |

| buffer | 空间 / offset bytes | capacity bytes / 生命周期 |
|---|---|---|
| map_tile | UB INT32 / 0 | 512，32B对齐，Scalar/Vector→MTE3 |
| request_tile | UB INT32 / 512 | 512，32B对齐，Scalar/Vector→MTE3 |
| copy_chunk[2] | UB byte / slot*4096 | 各4096，32B对齐，MTE2或fill→MTE3 |

Metadata 与 copy 是独立入口，不共用活跃资源；无 L1/L0/额外 GM workspace。
128-element map tile 和4KiB copy chunk沿用 HEAD。容量不超过8个INT32时，Scalar直接
生成一个完整UB块，包括DMA读取的padding；较大容量用Vector progression生成有效行，
只清空 `[needed,capacity)`，overflow才清全部路由，删除有效前缀的重复初始化与写回。

Copy 的完整32B行用两个4KiB槽重叠load/store；部分cache line行保持单槽，防止部分行
RMW并发。首轮槽为空；复用前等待上一store完成。Scatter每个源行结束退休所有slot，
然后再处理下一源行，保证重复目的last-wins；gather完整行可跨行重叠。
这是单独验证的流水优化，不改变map、writer分组或字节语义。

| actor / pipe | ID | 首次 / 发布 / 消费 / 退出 |
|---|---|---|
| metadata AIV V↔S | 0 | Scalar seed前退休Vector，seed后交给Vector，即发即等 |
| metadata AIV V↔MTE3 | 0 | 大容量tile发布与回收；首次无需reuse，末轮V→S退休 |
| small metadata AIV S→MTE3 / MTE3→S | 0 | 单块生成后发布，DMA退休后写live；容量0不发DMA |
| copy AIV MTE2→MTE3 | slot0/1 | 有效行load后发布，store前消费 |
| copy AIV V→MTE3 | slot0/1 | 无效gather填充后发布，store前消费 |
| copy AIV MTE3→S | slot0/1 | store后发布；复用前/Scatter每源行末/最终退出消费 |

各pipe对独立命名空间，没有事件池、隐含credit或遗留token。
删除无参数预编译、重复runtime几何、有效前缀清零及16KiB迁移chunk。

独立参考已覆盖小/大/0容量、空batch、overflow、改变CU的多代Graph、canary，完整
metadata→BF16/mHC/positions gather→scatter串联，以及随机/重复/无效map。
BF16 width5120、FP32 width3、INT64 width1025与INT32 width5120均通过，含跨4KiB部分行。
2026-11-09与HEAD普通msprof ABBA：metadata decode −1.429%/−9.261%，prefill
−3.471%/0.000%；scatter M2048/width5120为13.872→13.302μs、13.740→12.880μs，
配对 −3.902%/−6.696%，基本不退化。最终产物及记录见
`runs/perf_fix_20261109/perf/r11_npu4/ced_fix/`；完整身份见
[验收说明](../../docs/native_refactor_validation.md)。不包含全模型验收。

copy的空actor在初始化之前退出：gather按map行group数，scatter按output行group数给出owner的上界；空map直接退出。实际scatter仍逐源行处理，重复目的last-wins及固定persistent预算不变。对应数值/Graph和性能已复验，原始正差及范围见[最终验收](../../docs/native_refactor_validation.md)。
