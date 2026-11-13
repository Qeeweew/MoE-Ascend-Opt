# Project-owned INT8 lightning indexer / arch2201

## Persistent blockDim 合同

score 按 rows×key_splits 的安全上界发射完整 AIC+2AIV 组，不读回 CU；merge 按 rows。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

生产实现只使用项目自有 score/rank/merge 与既有 DeepJIT；固定版本 vllm-ascend
只保留为独立语义/性能对照，不进入编译依赖。

连续 INT8 Q 为 `[rows,heads,depth]`，K 为 paged INT8 `[pages,page_rows,depth]`；
K 的最后两个维度连续，物理 page stride 可含间隙。weight/Qscale 是 FP16 `[rows,heads]`，
Kscale 是 FP16 `[pages,page_rows]`、行连续但物理 page stride可含间隙；所有真实stride
进入绑定。heads为16倍数，depth为32倍数，具体容量由layout.h的L0预算合同检查。
page_rows为至少16的16倍数。topk为8倍数、不超过2048。CU/length/residual/page和
输出ID为INT32。source/consumer候选为每row的2048个block ID；off不分配候选。

INT32 QK先ReLU并乘精确1/1024，经FIX舍入为FP16；weight*Qscale在FP16舍入，
Cube按head累加FP32，再乘Kscale。无效及因果不可见token为负无穷，consumer非成员
施加原FP32 -1e30 penalty；source强制纳入最新可见block。排序顺序与tie规则保持原指令。
空rows经host合同检查后不发射；空K任务不持有跨核token，输出保留规定的无效ID。

prepare_run/bind使用同一检查与入口选择，在捕获前准备实际Sources布局与固定workspace。
CU请求分区、长度、页号和候选可在Graph中原地改变；rows/batch是运行时extent，不构成编译轴。
所有入口关闭auto-sync，entry负责InitSocState和IEEE状态。Config只保留为host几何记录，
device接收13个地址及runtime rows/batch的Sources，不再重复传递固定参数。

## 当前整改方案

本轮保留项目 score/merge 算法、两个 L1 key slot、两个 ReLU slot、Cube lookahead、
两槽跨任务 GM score ring、head weighting 和原排序树。用直接地址/C API 替换 Tensor，
排序使用已核对的 arch2201 `vbitsort` / `vmrgsort4`，ID/value 提取保留 `vreducev2`
的 normal-mask 与 reserved-count 状态合同。删除 runtime Config，device 只接收 Sources。

| 字段 | 分类 | 原因 |
|---|---|---|
| query tile rows,key splits,heads,depth,topk,mode,page rows/columns,K/scale physical page stride,ratio,score worker budget,score/merge职责 | JIT 输入 | 实际绑定布局、分配与持久 worker 计划 |
| merge worker budget,N tile,operand offsets,UB/L1 spans,rank pitch | 编译期派生 | 沿用既有 tiling/资源公式，不增加组合轴 |
| rows/batch、Sources 地址、CU/length/residual/page/candidate/scale/weight/query/key 内容 | runtime 输入 | 固定地址，Graph 内容可更新 |
| request row partition,visible K,task ordinal,tail extent,candidate membership | runtime 派生 | live 设备 metadata 决定 |

| 空间 / buffer | byte offset | 容量及生命周期 |
|---|---|---|
| UB score / half scales / float scales / indices | 0；依次累加2048×4、2048×2、2048×4 | 2048×4的各自最后一个 span；scale 退休后可用于 block ranking |
| UB sort0 / sort1 / merge | indices+2048×4；依次累加2×2048×4 | 2×2048×4、2×2048×4、4×2048×4；排序轮次交替使用 |
| UB token ranks | merge+4×2048×4 | local_queries×2×align32(topk)×4 |
| UB candidate state | token ranks末尾 | source:local_queries×2×2048×4；consumer:local_queries×2048×4；off:0 |
| UB aux / sequence | candidate末尾；aux+2×2048×4 | 2×2048×4、2048×4；weight packing与candidate scratch阶段互斥 |
| L1 Q / W / key[2] / ReLU[2] | 0；Q末尾；W末尾；key末尾 | M×D、16×M×2、2×N×D、2×M×N×2，其中M=heads×queries |
| L0A Q / W | 0；资源可同时容纳时Q末尾，否则0 | M×D、16×M×2；shared分支在旧reader退休后覆盖 |
| L0B K / head | 0；流水重叠时N×D，否则0 | N×D、N×M×2；不改原 overlap 判据 |
| L0C QK / head | 0；L0CBytes/2 | 各半L0C，INT32与FP32 |
| GM score / packed weights / rank lists | 0；score_bytes；score_bytes+weight_bytes | 按score_workers、rows和key_splits公式，所有者与发布顺序保持原样 |

资源 static_assert 取 SDK arch2201 容量。表中 M/N 是实际编译期 tiling，不是模型常量。
事件沿用上文逐 pipe 对/slot 的0、2/3、4/5分配，原即时 set/wait 在调用处可见；
cross flags0..5分别为 weight、score[2]、score credit[2]、weight credit，两个AIV均参加。
首先没有未发布 credit；slot再用前消费旧reader信用，退出消费最后实际发布的token。
本轮代码完成后重新做独立参考、改变路由/长度/candidates的Graph、空工作与尾块，
最后以普通msprof比较固定的旧/新产物；当前尚未获得该轮资格。

## 原有流水与事件生命周期

Cube storage and scheduling are explicit:

- Query and head-weight left operands remain in disjoint A0 spans when
  `M*D + 16*M*sizeof(half) <= L0ABytes`, where `M = queries*heads`.
  Otherwise the shared-operand import schedule is retained.
- The overlapping schedule also reserves disjoint B0 spans, so its key tile
  satisfies `N*(D + M*sizeof(half)) <= L0BBytes`. Two C0 halves separately
  bound INT32 QK and FP32 head results. N is rounded down to a 16-row fractal;
  L1/UB sizes and import repeat counts remain within hardware capacities.
- Two L1 key spans prefetch one tile ahead. Two ReLU spans permit
  `QK(i)` followed by `head(i-1)`; the final head is explicitly flushed.
  Full QK tiles use constexpr instruction fields; tail extents stay runtime.
- The two GM score spans rotate across task boundaries. The next task's Cube
  work overlaps ranking of the previous task, including single-chunk tasks.
  Key partitions fill one core wave using `floor(cores/query_groups)`, bounded
  by the number of 2048-token chunks, with at least one partition.

Local events have one owner per pipe pair. ID 0 is an immediate stage
Set/Wait; key slots use IDs 2/3 for MTE2→MTE1 ready and MTE1→MTE2 free.
ReLU slots use IDs 2/3 for FIX→MTE1 ready and MTE1→FIX free. QK/head use
IDs 4/5 for M→MTE1 operand retirement and FIX→M C0 retirement. Each credit
is set after its actual reader, consumed before reuse, and its final token
is drained. Required short-MMAD PIPE_M fences precede operand credits.

Cross-core flags publish weights (AIV MTE3→AIC MTE2), return their GM span
after import (AIC MTE2→both AIVs), and publish/return the two score spans.
The vector lookahead skips empty tasks and prepares one future weight matrix
only after import credit. MTE3→V explicitly retires the UB weight scratch
before current ranking can reuse it. Both AIVs participate in the protocol
even when a query tail leaves one without rows. Empty tasks own no flags;
invocation exit drains the final score credits and each actor's PIPE_ALL.


## 验证状态

R18产物通过44项独立精度、tie/candidate及changed metadata Graph专项；另通过基础fixture。
实际身份见[重构验收](../../docs/native_refactor_validation.md)，性能尚未重新采集。
