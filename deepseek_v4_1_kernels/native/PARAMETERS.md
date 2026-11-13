# Native 参数与编译边界

分类以[代码标准](CONVENTIONS.md)和各组件 README 的逐入口合同为准。
本表描述当前源码的边界；验证资格单独见[验证记录](../docs/native_refactor_validation.md)，
不能由编译边界推导数值或性能通过。

请求 batch/M/T、仅由请求行数决定的 GM pitch/循环边界保持运行时。
有限 tile、指令 mask/广播粒度、数据流和实际片上资源计划可按请求规模选择；
同一计划的不同请求规模必须复用产物。固定模型 K/N、heads、权重组数、格式/stride、
cache/state 总容量和查询的最大 worker budget 继续进入 JIT。实际 blockDim 按运行时任务槽数
裁剪且不进入 key；constexpr 调度步长与 workspace pitch 保持最大预算，host排除空闲核。
规则及特殊映射见 [persistent blockDim 合同](JIT_HOST_API.md#persistent-blockdim-合同)。
从编译配置派生的 panel 数、UB/L1/L0 offset 与指令 repeat 不重复入 key。
只准备实际使用配置，预编译与 bind 共用入口，捕获前准备与预热。
| 组件 | 实际 JIT 输入 | 运行时数据 / extent |
|---|---|---|
| [attention](attention/README.md) | 模式、tile rows、heads/width、页表物理布局、窗口/selected/draft容量、压缩ratio、worker预算、coordinate计划 | tokens/batch；地址、CU/lengths/pages/indices/request状态；实际可见范围。运行时blockDim、constexpr预算步长和workspace pitch |
| [qli](qli/README.md) | query tile/K-split、heads/depth/top-k、候选模式、page/scale stride、ratio、score workers、score/merge入口 | rows/batch；地址、INT8/scale/weight、CU/lengths/residual/pages/candidates；live K和有效候选 |
| [compressor](compressor/README.md) | prepare/commit、ratio/width/state slots/worker budget | tokens/batches；地址、CU/request/accepted/pending/length/start和状态内容 |
| [position_quant](position_quant/README.md) | 实际operation/dtype/heads/dim/rotary、有限RoPE tile、固定cache/slots/trig布局与政策、worker预算 | rows；地址、positions/slots/trig/cache/输入内容、有效slot和实际尾块 |
| [page_metadata](page_metadata/README.md) | 请求表容量、context stride、mapping容量、page/window rows、workers | 地址、live batch、prefix/length/slot；有效query行数 |
| [elementwise](elementwise/README.md) | width/dtype/packed或separated布局、有限tile/流水和worker budget | rows；地址、input/weight、有效前缀metadata、epsilon/clamp等接口政策 |
| [mhc](mhc/README.md) | branches/width、实际project/stats/state plan、packed输出列数、initial/normalize、workers | rows/padded_rows；地址、BF16 residual/X、FP32 Fn/scale/base/系数；stats epsilon、mean column |
| [engram](engram/README.md) | 实际vocab/width和worker budget；FP8+E8M0格式派生常量 | rows；索引/host或device表地址及内容；注册host地址不形成代码轴 |
| [engram_ops](engram_ops/README.md) | hash/history/gate几何、state容量、commit单波/多波、heads/layers/history、固定token政策、workers | rows/batch/tokens；地址、token/history/request/accepted/length/embedding/gate内容 |
| [w8a8](w8a8/README.md) | K/N/weight batches/G、ND/NZ、BM/BN/pack、实际dataflow、quant row tile和worker预算 | M、activation/scale GM pitch、广播extent、尾波分片；三个quant/六个GEMM地址，BF16/INT8/FP16内容，当前worker的有效Copy/MMAD范围 |
| [projection](projection/README.md) | K/N/groups、short_rows、输出dtype、dense/grouped、tile/panel/dot和workers | M；三个地址、BF16内容、实际尾块范围 |
| [mxfp4_prefill](mxfp4_prefill/README.md) | decode真实shard/layout/ring计划；route width/top-k；activation intermediate；各workers | 固定expert workspace的first/live rows、clamp、order/weights/packed内容与地址 |
| [router](router/README.md) | experts/top-k、实际local/multi阶段、has_DP/dtype、worker budget | rows/DP stride；logits/bias/factor、live/DP/image内容、路由counts/offset/order |
| [moe_routes](moe_routes/README.md) | conversion hidden/top-k和有限capacity；partition experts；worker budget | rows/slots/first；地址、metadata/order/inverse/ids/weights和有效route total |
| [ced](ced/README.md) | metadata window/small_map计划；copy row bytes、scatter/fill和worker预算 | batch/capacity/map/source/output rows；地址、CU/map内容、有效copy索引 |
| [dspark_schedule](dspark_schedule/README.md) | prepare/rank、gamma、workspace columns、worker budget | rows/GM stride；地址、confidence/survival、budget/min/max/epsilon政策 |
| [fp8_weight](fp8_weight/README.md) | 当前shard rows/cols和workers；E4M3/E8M0、32×32 scale布局派生 | 地址、codes/scales/LUT/group offsets、实际尾块 |
| [mxfp4_weight](mxfp4_weight/README.md) | 当前K/N、启动UB chunk、compact格式和workers | 地址、压缩codes/scales；实际尾panel |
| [quant_grouped_gemm](quant_grouped_gemm/README.md) | K/N/experts/encoding、实际BM/BN、workers；StepK/UB容量派生 | 六个地址、expert metadata与实际路由行数；Cube有效extent |
| [grouped_gemm_metadata](grouped_gemm_metadata/README.md) | AICPU暂留AOT，无AICore JIT入口 | ends内容、experts/capacity、active count与输出地址 |

`host_memory`提供注册/注销及存活期管理，没有device入口、JIT变体或事件池。
Engram的host读取资格须验证实际设备读取，不能用注册API成功替代。

CMake只构建host扩展及AICPU metadata；device使用已有DeepJIT准备/原子发布机制。
新增容量或配置在捕获外准备，不预展开shape/核数/策略的笛卡尔积。
设备事件、内存和初始化所有权见各组件表，公共头不隐藏同步或scratch。
