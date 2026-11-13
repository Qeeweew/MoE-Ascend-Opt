# Router

## Persistent blockDim 合同

top-k/histogram/fragments 按原连续分片的非空分片数；compact 按 experts。只归约本次发射的 histogram 槽，保留最大预算的 UB/GM 容量。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

五个有限JIT entry：top-k、top-k+histogram、单core本地bucket、跨core fragments、compact。各数据流按experts/top-k与worker预算编译，rows和DP pitch保留runtime，tile rows由计划派生。专家轴按一个FP32 vector repeat对齐；容量由UB预算检查，不固定128/384。旧调用的top-k默认值保留，其他专家数显式传topk。

主阶段为稳定sqrt(softplus)分数、带correction选top-k、原始分数归一化、可选局部rank/histogram。跨核bucket由三个有序kernel发布，不使用隐含全核fence。fragment按cache line对齐；每个expert由单writer压紧，保证expert内原始slot顺序。小histogram保留UB缓存，大histogram逐core流式规约。

Histogram规约在进入core循环前选择驻留或流式入口，共用私有`accumulate_core`阶段；COUNTER mask覆盖绑定的专家轴，repeat字段保持1。流式入口独立回收输入覆盖credit，最后以V→S事件发布prefix计算所需的结果。已选择的expert用负无穷退休，避免有限correction为`-FLT_MAX`时重复选择。

所有事件与buffer属于本算子。`router_plan.h`私有封装bucket流水，公共grouped_metadata.h仅定义wire layout。独立测试覆盖64..1536专家、top-k2..11与changed-input Graph；既有模型合同与性能另行验收。

片上输入、算术、histogram、fragment/compact staging 均使用带类型的直接UB地址，
不构造 TPipe/TBuf/TQue。输入双槽的 MTE2→V/V→MTE2 credit 使用 ID0/1，
bias 装载在 MTE2→V 使用 ID2；结果单槽和即时 Scalar handoff 在各自 pipe 对使用 ID0。
宽 expert 的两级 value/index 归约使用私有 ID1，不调用隐式分配事件的 SDK ReduceMax。
退出明确消费每个输入/输出槽的 credit，再排空对应消费者，保留原单 tile lookahead。

## 参数、内存与事件

保留 sqrtsoftplus 的 FP32 顺序、top-k Scalar retirement、双 input ring 和 grouped
三阶段算法。先移除 Tensor view / Fp32Span，再将 experts/topk、worker
计划和 local/histogram/compact 数据流编译进去。输入 logits、valid descriptor、bias 内容
与路由结果仍为 runtime；factor 是调用接口允许逐次改变的数值政策标量。

| 字段 | 分类 | 原因 |
|---|---|---|
| experts,topk,worker budget,stage,has_dp | JIT 输入 | 物理 shape、布局和 worker 计划 |
| tile_rows,ArenaLayout,histogram cache policy/offsets | 编译期派生 | 由 shape/plan 和原资源公式决定 |
| tensor 地址、factor、logits/bias/valid/DP/image 内容 | runtime 输入 | 调用数据与逐次可变政策 |
| rows/dp_stride、groups_per_core、live rows、winner、counts/prefix/order、空专家 | runtime 派生 | 来自设备数据 |

Top-k UB：两份 tile_rows*experts*4B input 后接 `ArenaLayout` 的 score/bias/alternate/
exp/one_plus_exp/log/denominator/rank、partial、mask、winner/final、IDs/weights、
histogram/local ranks；每段唯一 offset 由 layout.h 累加，32B 对齐。input0/1 同时存活，
输出与下轮 softplus 允许重叠；rank/winner 在上轮输出退休后才重用。Histogram 阶段将
resident 的 cores*experts*4B 或 streamed 的 experts*4B 输入后接五个 experts*4B 向量；
fragment 的 ID/rank 和 offsets/metadata、compact 的 INT64 chunk 再接其后。无 L1/L0；
GM scratch 为 per-core counts、local ranks 和 32B 对齐 fragments，调用者固定分配。

| actor / pipe 对 | ID | 生命周期 |
|---|---|---|
| top-k AIV MTE2→V / V→MTE2 | slot 0/1 | input lookahead、读完发布 reuse；退出消费实际导入槽 |
| top-k AIV MTE2→V | 2 | bias/alternate 的即时导入 |
| top-k AIV V→S / S→V | 0 | winner/权重/退休 rank 的 Scalar handoff，逐次消费 |
| wide row AIV V→S / S→V | 1 | 两级 max 的 index 修复，保留原顺序 |
| top-k AIV V→MTE3 / MTE3→V | 0 | 输出异步发布，下一次 rank/output 覆写前等待；尾轮消费 |
| histogram AIV MTE2→V / V→MTE2 / V→S | 0 | streamed/resident reduction，最后 Scalar prefix 读取 |
| fragment/local AIV S→MTE3 / MTE2→S / S→MTE2 | 0 | metadata 发布、IDs/ranks 读取与回收 |
| compact AIV MTE2→MTE3 / MTE3→MTE2 | 0 | 单 chunk copy，最终 MTE2→S drain |

各阶段 kernel 边界发布 grouped GM 数据；fragment 的 Scalar GM 写回保留 dcci。
删除无参数五入口预展开和重复几何 packet；与现有独立参考、极值/空工作、changed-route
Graph 验证。新产物性能以普通 msprof 任务耗时登记，不沿用旧资格。

## HEAD A/B 修复

Top-k 的 Scalar winner/normalization 循环以实际 JIT `tile_rows` 为界，恢复 HEAD
每 tile 只展开实际 row 数的代码形状；删除容量 8 对 E384/tile4 的额外分支。
不改数学、top-k、tile、地址或事件。独立参考、changed-input Graph及原完整
M6/M2048 面板已通过。M6 第一配对 8.782→7.060μs，两组均无明显回退。
记录见 `runs/perf_fix_20261109/perf/r4_npu7/`，最终 device 源与该修复一致；
完整身份见[验收说明](../../docs/native_refactor_validation.md)。
