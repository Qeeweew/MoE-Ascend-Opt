# MXFP4 prefill boundaries / arch2201

## Persistent blockDim 合同

gather/scatter 按 rows×ceil(hidden/row_capacity)，activate 按 rows×ceil(inter/activation_capacity)；decode 取各 segment 任务数的最大值。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
SGLang 的 native/common/jit.h 发射合同。

本轮方案：保留 ABI4 压缩格式、8×1024 decode 双槽、8192-element gather/scatter、
4096-element activation 和原事件次序；替换 Tensor view，固定 decode layout 由 CPU
prepare 输入直接编译，route 的 width/top-k/workers 进入实际 JIT 计划。
不恢复 AF grouped GEMM 或废弃单专家验收入口。原实现的 auto-sync 暂保留，不能在未
推演所有尾部消费者前关闭。

Decode 接受 ABI4 signed-rank nibble 与 byte(E8M0−1)，GM K tail 紧凑无补齐；输出
BF16 保留负零、次正规 E8M0 与 overflow。没有 INT8 或 BF16 主机权重暂存。
固定 layout 的每条记录为 [N,K,value_offset,scale_offset,destination,base,stride]，
来自 CPU staging API，不能从设备读取配置。packed 内容在同地址替换后可 replay。
Gather/scatter 的 order 和权重为 live 设备数据；scatter 由相邻重复 token 的第一个
路由归约全部贡献，保持逐项 FP32 累加，无原子或丢失路由。Activation 保持 clipped
SwiGLU 的 FP32 运算及 BF16 导出。

| 参数 | 分类 | 原因 |
|---|---|---|
| decode layout / workers | JIT 输入 | startup 已知的真实 shard 几何、格式和计划 |
| route width,top-k,workers | JIT 输入 | 固定 GM stride、tile 与 worker 计划 |
| activation intermediate,workers | JIT 输入 | 固定 GM stride 与 worker 计划 |
| row_capacity | host 分配合同 | 同一 bounded expert workspace 的有效 rows 每次可变，不影响 tile/grid/stride，不形成 key |
| segments、jobs、scale groups、UB offsets | 编译期派生 | 由 layout、容量及格式直接计算 |
| GM 地址、packed/order/weights 内容 | runtime 输入 | Graph 地址固定、内容原地改变 |
| first/live_rows、clamp limit | runtime 输入 | 同一 bounded expert workspace 逐次服务不同路由区间/政策 |
| token owner、重复路由数与 tile tail | runtime 派生 | 来自 live 路由及有效 extent |

Decode UB：每槽 raw4096B、scale256B、output16384B，共两槽；half、absolute 各16384B
并各后移256B bank phase，threshold16384B、value32768B、mask1024B、scale/index各1024B、
index 后移256B、broadcast8192B；总135424B。源码唯一公式定义全部 offset。
Scalar select scratch 沿 SDK TMP_UB_OFFSET=184KiB 放置32B，独立于 payload，需静态检查。
Gather UB0 为8192个 BF16；activation UB 的 raw两份BF16、output BF16、五份FP32和mask
按原公式累计；scatter UB raw BF16 后接三份FP32，各8192元素。均32B对齐，无L1/L0或
额外GM scratch。Decode input/output 槽独立，允许下一压缩导入与上次输出重叠。

| actor / pipe 对 | ID | 首次、稳态及退出 |
|---|---|---|
| decode AIV MTE2→V / V→MTE2 | slot0/1 | 初始 input reuse seed；load 后发布、decode 前等待，最终消费reuse |
| decode AIV V→MTE3 / MTE3→V | slot0/1 | 初始 output reuse seed；decode 后发布、store 后返回，最终消费reuse |
| gather AIV MTE2→MTE3 / MTE3→MTE2 | 0 | 每 chunk 导入/写出/复用；auto-sync 保留尾部退休 |
| activation/scatter AIV MTE2→V / V→MTE2 / V→MTE3 / MTE3→V | 0 | 单 chunk 的 load/compute/store/reuse，逐次消费 |

删减项：无参数四入口预展开、固定 layout 的 device metadata、Tensor reinterpret 和
重复稳定几何。host plan 生命周期持有 JIT handle，绑定/准备在 Graph 前，热路径不编译。
必要跨层改动是 `src/moe_ascend_npu/offload/prefill_ops.py` 与 `src/moe_ascend_npu/offload/prefill.py` 改为持有固定 decode plan。
独立 E2M1/E8M0 数值、signed zero/overflow、紧凑 K tails、M6/较大M、changed-input/route
Graph 与普通 msprof 性能按新产物分别验收；既有历史性能记录不作为本轮资格。

本组件单独注册到 `moe_offload`；构建时引用并快照已安装 SGLang 的 host helpers，
不复制其通用 NPU 算子、builder 或 DeepJIT 源码到本仓库。数值、tile、事件与 ABI4 保持不变。
