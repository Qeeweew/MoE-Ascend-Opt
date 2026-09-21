# 缓存替换与图回放：实现对应说明

本文档是解释材料，不是自动执行指令。正式运行以冻结清单及每个单元的 manifest 为准。

## 地址、生命周期与分区

1. `overlay/moe_ascend_npu/cache.py` 在捕获前分配权重/scale 池和层-专家映射表。控制器更新其中的数据，不换张量对象。`Controller.addresses` 保存五个持久张量的 `data_ptr()`，维护时及结束时核对。
2. `revision_policy.py::Controller.publish` 从空闲队列取槽，准备四个权重/scale 分量，再在回放流中提交复制，最后只提交一次完整映射表复制。
3. 所有复制、映射发布和图回放在同一流排序。逻辑上被淘汰的槽可立即回到空闲队列，但将来覆盖该槽的设备操作排在旧图读者之后，因此“队列已空闲”不等于允许任意其他流并发改写。
4. `done` 事件单独保护固定主机暂存区和 pinned 映射表。再次写这些主机内存之前，控制器等待之前的 H2D 消费完成。
5. `patches/expert_cache_method.py` 的捕获分支只做一次 device slot-table lookup，派生 resident slot IDs 与互补的 CPU expert IDs。CPU callback 从图中 D2H 的路由张量读取分区，不另读主机的 owner 字典。因此映射切换不会让两条分支使用两个独立策略状态。
6. 图中 batch bucket 和 top-k 张量维度固定；缺失分支的 route ID 为 -1，内核跳过对应项。命中数量变化不构造不同长度的捕获张量。

## CPU 任务与流顺序

`moe_forward_npu_graph_partial_start` 将任务交给常驻协调器后返回，NPU fused MLP 随后执行。`moe_forward_npu_graph_partial_wait_out` 在输出复制前等待 CPU 完成，再与 NPU 分支相加。每个捕获形状持有自己的 context 和缓冲地址。下一次图使用同一批缓冲之前，前一回放的 join 已按流顺序完成。

本运行时在图内捕获的普通计时事件没有有效 recorder，功能检查已将这一失败单独归档。实际时间线改用 torch_npu.profiler 的 CPU/NPU Level2 运行时记录：进入数学阶段 32 次 decode forward 后，采集八次实际 forward，记录完整任务名称、流与时间戳。具体层号与区段必须依据真实 profiler 任务和图执行边界核对，不根据 Python 捕获顺序推造时间戳。CPU join 与输出 H2D 的等待跨度不能解释成纯 CPU worker 计算时间。整套诊断与正式吞吐隔离。

## 维护节奏与计数

`Controller.before` 在即将回放的图之前运行。累计 token 使用上一条已测回放的有效 batch 大小；尚未执行的当前回放不预先计入。初始 warmup 计数清空；结束标记触发同步和最后一次收集，不将用于 flush 的请求计入正式回放。

当前维护阈值 Q=32：达到或超过 32 个有效 token 才触发收集；变长 batch 在阈值处可能产生少量超过量。EMA 使用收集到的实际 route 计数除以 top-k=8 得到 token 数，所以衰减使用真实窗口大小，不用假定的固定 Q 代替。

`set_valid_tokens` 只在有效 batch 数变化时更新；更新前同步流，避免旧 callback 读到下一步的有效长度。Prefill 路径不进行 decode 热度统计，graph padding 不进入计数。

## 替换选择

频率向量以 layer/expert 展平，校准结果初始化每层归一化频率。新专家按分数降序、旧专家按升序匹配；同分按 instance ID，超过 10% 相对阈值才替换，每次最多 8 个。

`_extreme_ids` 先 partition 确定边界，再对包含边界同分项的候选子集做确定性排序，保持与完整排序参考一致；同分退化时排序工作仍可能增大，不声称固定复杂度。驻留 bool mask、free-slot deque 和 pinned table 的 NumPy view 减少常规维护中的扫描与小张量操作。

交换后，新旧两个专家的 cooldown 记为 3，每个维护窗口先递减。接下来两个窗口仍被排除，第三个窗口重新具备资格，与“保护两个后续窗口”的描述一致。

## 验证范围

- `test_selection.py`：1600 个与完整排序参考的比较，包括同分、冷却、空/满集合和上限差异。
- `test_revision.py`：实际 NPU graph 上的交换、完整重置、有效路由/padding 计数、累计 token 触发、最后窗口 flush 与地址保持。
- `benchmark_replay_protocol.py`：相同 CPU callback、NPU 内核、输入和交换序列的 graph/eager/serial 对照；它是缩小专家数的层级机制测试，不是整模型服务。
- 正式服务：每个单元独立恢复初始状态，捕获次数、回放计数、交换和内存记录可审计。
- 当前策略质量检查与真实流时间线由各自独立进程执行，结果分别见 `results/quality_summary.json` 与 `results/timeline_summary.json`。实际 profiler 校验了每个并发八次回放、每次 62 个 MLP 任务及 124 个回调；完整逐层区段保存在 `timeline_summary_samples.json`。
