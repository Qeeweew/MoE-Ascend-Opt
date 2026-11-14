# DeepSeek V4.1 路由（910B）

`Router` 接收连续 ND FP32 logits。普通调用只运行全局 TopK；`.route` 在 TopK 后
运行一个融合分桶 kernel，供全局 CPU offload prefill 和 resident EP/TP 共用。
需要 ABI21 的 native 库；ABI20 及更早版本须重新构建，不复用旧 workspace。

每行计算 `score=sqrt(softplus(logits))`，按 `score+correction_bias` 选择专家，
权重为 `score/(sum(selected score)+1e-20)*factor`。默认 factor=1.5。
普通/视觉 bias 只影响选择；EP 筛选在全局归一化之后，不能重新归一化本地子集。
`1 <= topk <= min(experts,64)`；输入须为有限值，tie 顺序不作保证；独立参考逐阶段舍入 FP32，含次正规数。

```python
from deepseek_v4_1_kernels.ops.router import Router

router = Router(device="npu:0")
ids, weights = router(logits, bias)             # 384/top6 或 128/top3
plan = router.route(logits, bias)               # 全局 counts/offsets/order/metadata
local = router.route(logits, bias, first=336, experts=48)  # EP8 最后一个 rank
invoke = router.bind(logits, bias, plan=True, first=336, experts=48)
# invoke 在捕获前准备；重复调用复用它持有的输出和 workspace。
```

返回统一的 `RoutingPlan(ids,weights,counts,offsets,order,metadata)`：

- IDs 为 INT32 `[M,K]`；全局规划保留全局 ID，EP 输出本地 ID，非本地/无效 slot 为 -1。
- weights 为原始全局归一化的 FP32 `[M,K]`，不改值、不丢弃其他 EP rank 的贡献。
- counts 为 INT32 `[local_experts]`，offsets 为 INT32 自然前缀和 `[local_experts+1]`。
- order 为 INT32 `[M*K]`；有效前缀按专家排序，专家内保留原始 `token*K+slot` 顺序，
  重复 slot 分别计算。未使用的后缀不写。
- metadata 为 INT32 `[4*(local_experts+1)]`，header 为 `[active,total,0,1]`，随后是
  非空专家的 `[expert,begin,rows,0]`。未使用的后缀不写。

`valid_rows` 为设备 INT32 `[1]`；或提供设备 INT32/INT64 `dp_counts` 和 runtime
`dp_stride`，支持各 DP chunk 内的 padding/空洞。两种 live 描述互斥；无效 TopK ID=-1、
weight=0。`alternate_bias` 与 INT32 `image_mask[M]` 同时提供，非零 mask 选择视觉 bias。

`.workspace(logits, experts=...)` 返回 `RoutingWorkspace(ids,histogram)`：临时全局
TopK IDs 为 INT32 `[M,K]`；histogram 为 INT32 `[worker_budget,align16(local_experts)]`。
不再分配 local ranks/fragments。`.route` 接受 workspace 和各字段的 `*_out`，
`.bucket(ids,weights,first,experts)` 可直接对已有全局 TopK 生成同一种 plan。
输出、workspace、输入必须互不重叠，只有 plan.weights 保留输入 weights 别名。

M 没有 batch 上限，总 slot 数须在 INT32 索引范围内。M=0 发布合法空表。
所有调用使用当前 stream；Graph 使用稳定地址、改变路由/live 后 replay，不读设备
scalar 规划路由。所有M使用同一条分桶流水，仅发射核数、循环次数和尾部extent变化；
kernel 内仅一次显式全 AIV 硬件同步；没有 host 设备全局同步、原子直方图、
软件忙等或比较排序。参数、UB/GM 与事件合同见 [native Router](../native/router/README.md)。

resident 模型直接消费本地 plan，之后仍为 gather→gate/up GMM→SwiGLU→down GMM→combine。
CPU offload 的 eager prefill 消费全局 plan；它原有的 counts 回读和权重准备依赖仍存在。
普通 CPU decode/Graph 只需要 TopK，继续使用同一 TopK kernel。

设备入口包括 `test_router_plan`、`test_router_runtime`、`test_router_dp_graph`、
`test_router_finite_extremes`、`test_route_bucket`；串联入口为 `test_local_bucket_moe`、
`test_router_moe` 与 `test_moe_ep_routes`。原始数值/Graph/普通 msprof 结果放在根目录
`runs/moe-fused-bucket-20261114/`，不作为运行依赖。当前统一版验收状态见 native README；
此前旧实现的测试与性能记录不代替 ABI21 验收。
