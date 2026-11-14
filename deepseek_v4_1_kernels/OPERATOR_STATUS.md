# V4.1 / 910B 算子交付清单

2026-11-14：独立 [G256 W8A16 实验](native/w8a16/README.md) 保留单 mixed kernel、
双 bridge panel、独立 A1/B1 事件、MMAD/FIX unit flag2/3与8×8 swizzle；B8的batch/M/N
tile共用persistent任务池。统一默认tile，无具体K/N组合特判；已撤回未交付实验。
当前固定版本44项独立数值/Graph/canary/one-hot、21项配对fixture Graph及CPU单测6项通过。
21项二维shape两轮普通msprof配对均快于torch_npu：M6约1.25–1.99倍、M4096约1.05–1.30倍；
双方FP16/BF16 scale/product舍入边界不同，不能称等精度比较。B8不在Torch二维接口直接支持域。
Torch配对M4096 MFU：wo_b/shared_up约91%，其他二维投影约55–85%；B8不参与Torch对照。
另完成36项W8A8量化+GEMM配对，包含七种几何的M1/6/16/48/4096及wo_b M256；
所有W8A8权重含B8统一NZ启动repack，36项独立数值/变更输入Graph通过，两轮普通msprof通过。
M6的wkv/wo_b/shared_down更快，wq_a/wo_a/shared_up更慢，wq_b一轮相当、一轮更快；
M4096仅wkv更快，其他六项更慢。当前W8A16不能全面超过W8A8；完整分项与双轮结果见README。
全shape 90% MFU和小M 800GB/s目标仍未完成。
后续按用户2026-11-14指令，模型dense/shared接入已从W8A8切换为W8A16，
启动时INT8与raw FP16 scale做N16 repack，forward不量化激活。
73项相关CPU检查、12项接入数值/改变输入Graph，以及DP8/EP8的target/draft
Graph1..8、16短请求、八路4096-token prefill和3840-token前缀重放通过。
这不构成任务质量或W8A16全模型性能提升验收；本轮接入合同见
[包架构](../moe_ascend_npu/docs/architecture.md#v41-dense--shared-w8a16-接入合同)。

2026-11-13：persistent 发射已分离 constexpr 最大 worker 预算与运行时 blockDim，
删除 host 可排除的空闲核 return。构建、数值/Graph、JIT 复用及性能复测结论见
[本轮验收](docs/native_refactor_validation.md#persistent-blockdim)；本轮未重新验收全模型。

当前统一扩展 ABI21：路由统一 TopK + 一个 bucket，路由整数 payload 与消费端为 INT32；ABI20 及更早 host 库须重建。PCH 与批量准备继续保留。
完整模型启动耗时本轮未重新验收；以下旧产物的资格不能替代本轮顶部记录。
ABI18 曾删除 MXFP4 repack 的 `bn` 参数，GEMM geometry 改用原生 NZ
资源字段；ABI17 及更早的权重须重新 repack。下文历史记录属于对应产物。

本轮完成20组件的裸Ascend C/DeepJIT、动态请求extent、固定persistent预算和框架接入。
完整候选34个设备程序通过，六组件补修后的8个复验程序通过；14组热运行/Graph跟踪
确认0编译，八进程共享冷缓存实测1次编译。以HEAD `d65d613` 的实际AF/native实现
进行普通msprof A/B，重点看真实M2048、32K KV及完整48/384专家bank；另补EP8完整宽度
48专家/24576行、BM128/BM256的四项GMM两轮对照，全部在1%以内。小于10 μs的
任务只保留数据。大规模基本满足无明显回退，小正差和decode残差逐项保留。
八卡默认脚本已完成target/draft Graph1..8、16个短请求、八路4096-token prefill及
一次前缀命中3840-token重放，输出logprob有限；任务质量与跨batch一致性仍未验收。
最终产物、数值/Graph、性能及八卡默认启动的实时资格见
[重构验收](docs/native_refactor_validation.md)与[性能汇总](docs/native_performance_summary.md)。
下面的历史AOT/ABI资格不能自动替代当前证据。

## 历史集成范围

以下记录只说明指定旧产物的集成边界；本轮构建方式、最终产物及性能结论以上述重构验收为准。

`native_migration_final_20261107` 的记录属于前一轮产物，不能作为本轮验收结论。
ABI16统一基础版`3b1c5e4b…`已复现85个活跃设备入口的资格身份，通过646项CPU
检查和15组串行设备/链路检查；最终发布仍等待W8A8 B4 Graph的超1%点收敛。
项目自有QLI的Config/workspace已升级ABI17，旧ABI16资格仅覆盖对应冻结产物。
新QLI已通过182项独立数值/Graph及原失败输入复验、12工作负载×eager/Graph×4context
配对性能；24项均改善。命名清理后46个实际设备入口和host完整ELF逐项相同，
不借用旧vendor版的资格。全20组件ABI17候选`df5fa39e…`已构建，实际85个默认设备入口
完整ELF复现；QLI→attention六项、Compressor→QLI→attention二十二项、预编译运行十四项
通过。新进程prepare含device加载193.095ms；prepare及运行跟踪均0次实际编译/链接。
W8 B4超1%回退仍待解决，不能将该候选描述为全组件性能通过。
量化grouped GEMM的18入口独立修订已通过：原容量/UB地址/Cube流水保留，AIV使用
UB指针计算地址并在C++操作边界建立view；24工作负载×eager/Graph×4context最大
配对中位差+0.493272%，52项CPU、768项小矩阵、18项scale、144项大stride和12组poison
通过，四组Roofline含全输出FP64参考。初始化去重后资格见`runs/quant_aic_init_once_20261108/`；
已合入ABI17候选，该独立结果不表示全组件或模型已验收。
内容账本修复后的clean版`346fc74c…`运行时host节与基础版相同，85设备入口也已复现；
被撤销的私有host object混用实验不作为性能归因或采用证据。

本阶段交付独立算子、设备验证和串联资格，再进行 SGLang 全链路替换。
生产路径正迁移为提前编译的 Ascend C；有限模板、独立数值与 Graph、匹配 A/B 和 PMU/roofline 逐项验收。
下表记录实际证据；完整任务质量尚未验收，已通过的server路径另行标明。

2026-11-07：实际使用的 attention、elementwise、mHC、projection、W8A8 已有原生实现，
最终迁移资格见[迁移记录](docs/native_migration.md)。表中既有数值、server 与性能记录若未
注明本轮版本，仍是历史 AF 版本证据；不得外推为迁移版本的验收。既有原生 grouped GEMM
与 metadata 在本轮也纳入规范整改；旧 AF grouped / 单专家入口不属于本次迁移。

| 项 | 实现与关键语义 | 当前验证 |
|---|---|---|
| INT8 QLI | 项目自有Ascend C C++/DeepJIT；ratio1/2、候选source/consumer；heads/depth/query-tile/top-k/mode按实际配置constexpr | 本轮182项独立数值/Graph及24项四context性能通过；统一库两条链路通过；[接口与PMU](docs/qli.md) |
| BF16 C0/C1/C2 attention | Ascend C AOT；运行时 B/T、动态页表/物理池；直接读取真实 Q，window/compressed/sink联合softmax | 本轮原生最终版主代理722项及14项强边界通过，另有Draft/FP64/长窗资格；实际MQA verify Graph、workspace复用通过。部分prefill点保留0.x%正残差，严格逐点无回退未全部通过；[迁移记录](docs/native_migration.md) |
| RMSNorm / clipped SwiGLU | Ascend C AOT；RMS FP32统计与rsqrt Newton修正、主eps1e-20；SwiGLU统一FP32倒数sigmoid、FP16/BF16存储特化、默认div、clamp10 | 本轮原生94项BF16 elementwise、117项FP16与更新Graph通过，保持原容差；统一库compiler-free与实际SGLang调用通过。性能、历史shared MLP证据及验收边界见[迁移记录](docs/native_migration.md) |
| RoPE / Index quant / scatter | Ascend C；RoPE尾64维strided DMA/双缓冲/跨head trig广播；Q FP16 scale / K FP32 codes、重复slot last-wins | 原132数值组+22 cache gather组、新增56项tile/8K/32K/跨2GiB与Graph、真实SGLang两项串联通过；32K主RoPE27.79→1.73ms；重构前32K server已复测，见prefill记录；[接口](docs/position_quant.md) |
| C1/C2 compressor | Ascend C ABI2；C2 FP32 pool→BF16 norm、even RoPE anchor、只提交accepted prefix | 主代理272项通过；[接口](docs/compressor.md) |
| mHC pre/post/head | Ascend C AOT：FP32向量/Cube投影、归并/RMS/20轮Sinkhorn、分块stats/post与post→下一combine/norm融合；可选M9..64 BM64；保留lag与BF16边界，无SyncAll | 本轮原生452项独立参考/Graph、真实0/20/39层及M0..32768通过；mean/post最后DMA/grid与slot credit调整分别补跑64项通过。实际SGLang状态机、head与Graph通过；部分mean/collapse及低样本点仍保留正残差，见[迁移记录](docs/native_migration.md) |
| Engram host gather | Ascend C；主机E4M3/E8M0→命中行BF16 | 全编码、32项、实际2.06GiB/跨2GiB和Graph通过；[接口](docs/engram.md) |
| Engram hash/history/gate | Ascend C；真实tokenizer/prime/multipliers、整数hash、accepted commit；history紧凑INT32 `[slots,3]`，native ABI4 | 本轮36项及真实SGLang checkpoint/hash/history/gate Graph通过；未重新验收全量host表加载 |
| BF16 dense / grouped wo_a | Ascend C AOT；显式BF16/F32输出、wo_a直接读取checkpoint布局 | 本轮原生112组合、严格BF16点积误差预算、全新进程及矩阵寄存器交错通过；实际SGLang投影、MQA verify Graph通过。dense M8192同地址61组Graph约5144→975µs；[迁移记录](docs/native_migration.md) |
| shared MLP | 独立shared系数；部署默认G256 W8A16，保留BF16参考 | BF16三seed/M0..8/33/257、FP64误差预算和Graph通过；W8A16接入资格见本页顶部 |
| dense FP8 loader | Ascend C；32×32 E8M0 scale、有限分块staging | 主代理27项/真实shared w1全量逐位通过；[接口](docs/fp8_weight.md) |
| 原生 AOT/launch | 统一 CMake/Torch-NPU 扩展；运行时无 AF/xDSL/Z3，bind/forward/Graph 不编译；按组件增量与不可覆盖路径发布 | 最终20组件统一库通过禁止编译器导入/执行的14项数值与Graph、14项SGLang局部测试（完整draft checkpoint另1项跳过）、实际MQA verify与workspace回归；prepare和启动预检通过。新增43实例全新目录jobs4构建50.68秒；[迁移记录](docs/native_migration.md) |
| W8A8 group128/256 | Ascend C AOT blocked流水与macro复用块；无K1024限制；INT8 Cube、FIX→FP16、混合FMA累计FP32；ND/NZ；保留独立对照与启动权重量化 | 本轮原生量化精确Q/scale与101项边界、G128/G256、ND/NZ、112组合及变更输入/权重/scale Graph通过；大DMA stride B257/1025/8193通过。部分小M GEMM尚有约0.2–0.8µs正差，严格性能门槛未全部通过；[迁移记录](docs/native_migration.md) |
| W8A8量化优化 | Ascend C AOT；ROWS8/16短行、G256大M保留ROWS32流水，UB bank重排；FP16 scale、FP32 RNE及硬件[-128,127]饱和，不额外裁剪−127；六个有限量化实例，无后端开关 | 最终同输入/输出地址61组AB/BA的8点全部更快，B8/M6为4.149→4.040µs；M8192降低约16.48%。AF/native Q与scale逐元素精确一致，匹配PMU确认。旧不同allocation结果保留在原始记录，不能作为最终回退；[迁移记录](docs/native_migration.md) |
| Router | Ascend C；4行Block/WholeReduce top6、sqrtsoftplus、普通/视觉bias仅选集、128/top3；实际行bias准备；同时输出counts及紧凑稳定分桶，无Torch sort | 完整plan130项、普通接口60项及Graph通过；真实MoE/SGLang adapter M1/6/33/129/1025通过；draft M1设备task3.932→3.468 µs，32K完整路由38.78→2.20 ms；重构前32K server已复测，见prefill记录；有限输入，tie顺序未指定；[接口](docs/router.md) |
| Resident EP MoE 激活容量 | ABI15；Python编排、flat arena阶段复用、本地行数缩容、完整inverse槽容量；稳定arena按全局预算缩容；仅在安全容量条件下跳过item。decode/verify Graph保持稳定地址与保守容量 | 569项CPU检查（含32项arena/策略）与物理NPU0..7的EP8真实六专家FP64参考/HCCL/Graph通过，覆盖6..32768行、零本地路由、动态DP与arena变更后旧Graph replay。当前默认16K decode重测见[profiling](../docs/deepseek_v41_decode16k_profile_20261113.md)；历史容量对照、C++取舍与验收边界见[显存报告](../docs/design/deepseek_v41_ep8_moe_memory.md)。任务质量/跨batch数值一致性未验收 |
| CED tail primitives | Ascend C；per-request tail map、BF16/F32/I32/I64 row movement | 主代理142项、canary和Graph通过；[接口](docs/ced.md) |
| draft noncausal attention | Ascend C AOT；动态 B/T，分页KV直接读入L1；128context+完整draft block、sink一次；无独立GM window/gather | 本轮原生84项Draft、22项FP64边界及26项长窗/dispatch边界通过；T6完整参考，T1800按行抽样，含2048/4096长窗。实际SGLang请求1..8、padding与Graph通过；完整三阶段checkpoint项未运行；[迁移记录](docs/native_migration.md) |
| draft 页表元数据 | 纯 Ascend C；device prefix 只翻译末128context与完整draft block实际读取页，融合CU/length/slots/routed rows；保留完整context表与Graph地址 | 20组eager/Graph、B0..65/block1..257/近1M与映射重用/canary通过；真实DraftAttention三组输出逐位一致；10组匹配Graph矩阵无回退，msprof op Roofline确认减少无效gather。组合八卡16K/B1–64 decode、64槽准入通过，B1/B64八rank各八step覆盖通过；任务质量未验收；[合同与PMU](docs/page_metadata.md) |
| DSpark verify预算 | Ascend C；严格FP32 survival、向量排名、position/request稳定平局、32B安全输出 | 主代理5469+30项通过；[接口](docs/dspark_schedule.md) |
| CPU MXFP4 MoE | packed4bit、单字节重编码scale、group32激活、内部NUMA TP、4×20 worker | GEMM/MoE/真实checkpoint验证见外层CPU MoE文档；新增有界packed export |
| NPU 流式 MXFP4 MoE | packed ABI4；NUMA注册pinned ring、CPU压缩rank重排、双缓冲tile解码、FP32 scale广播及BF16专家GEMM | 全nibble/E0..254与负零、CPU TP1/2/4/8完整/尾tile逐位解码、真实3专家M1/6/33、ring/跨engine、原语及C++桥接Graph、真实SGLang适配器通过；当前ABI的HTTP性能未复测；[合同](docs/mxfp4_prefill.md) |
| Ascend C MXFP4 / INT4 group32 grouped GEMM | 裸 Ascend C / DeepJIT；原生 FP16 NZ C0=16，去掉 Width、存储 panel 参数与旧 BN 容量表；常驻权重4bit，完整128-lane解码和scale广播；UB输出容量独立，双槽均衡与C/V重叠；Cube普通GM→L1，整K FP32累加、FP16输出 | `a8155ad4cf5d103f`产物CPU67项、48配置768项eager/变更Graph、全部40个scale指数18项逐位/异步Graph、K65504边界48项通过；启动repack compact/FP16各14例通过，可执行源码未变。普通msprof六组为四项加速、两项1%内持平；真实gate/up 83.390→80.142µs、down 73.634→70.912µs。旧权重须重新repack；Resident启动repack已接入，补验CPU99项、MXFP4链路110项、INT4回归28项、compact repack14组及TP/专家编号四个投影通过；整模型HTTP/质量/多卡未重跑。[合同、身份与逐项结果](native/quant_grouped_gemm/README.md) |

EPLB 初始化曾因物理NPU7的设备侧 AICPU 库缺失而报 `PadV3` 507018；TSD仍按
包校验值跳过加载。刷新包缓存并重新下发原始签名包后，默认环境下八卡32项INT64
padding/计数检查通过；原生 grouped GEMM 的八卡服务完成target/draft Graph捕获、
预热与单请求HTTP冒烟。任务质量、跨batch一致性与性能验收边界仍按各算子记录。

TP8 grouped已移除权重与中间张量padding，严格使用gate/up K5120/N576、
down K288/N5120、激活[M,576]→[M,288]。旧共同padding基线的性能结论撤回；
原生上下投影12配置×3轮均快于匹配plain GEMM，24项数值/Graph及激活8项通过；
完整本地链路6配置×3轮同样快于逐专家，11项数值/Graph通过。
绝对MFU90%仍未达，未改编译器。

2026-10-30 padding审计：删除attention的B/T桶补齐与Q staging，元数据按真实
请求/查询数分配；draft直接读取分页KV；Engram history从8列改为3列；
grouped GEMM不再清零无效容量，融合SwiGLU从设备metadata读取有效行数。
上游Graph/DP的捕获行数仍按其调用合同传入，无效行不写请求状态或进入MoE路由。
上下投影各13项、prefix激活12项、真实层前6专家八卡TP8数值/Graph通过，
Router→两次GMM→prefix激活→SGLang边界36项通过，含TP1/2/4/8与有效行数变化；
profiler确认两次GMM、一次prefix激活、两次边界Cast，无AiCPU任务。
全部kernel CPU单元测试423项通过。以上修改未重新测量性能或运行完整模型HTTP；
历史吞吐/MFU及server记录不能作为本轮版本的验收结论。

G256 W8A8 新增 batched `[M,B,K]×[B*N,K]→[M,B,N]`，量化直接输出 batch-major
输入，GEMM 直接输出 token-major 结果；无需独立转置或 GM padding。
真实 wo_a B8/N1024/K4096 的 M1/6/128 eager 与更新输入 Graph 通过；
M6 另通过独立整数分组参考、量化和 canary 验收。普通/merged Linear 流式
INT8 加载及 M0/1/6/128 路径通过。M 已改为 runtime：M1..31 的多个长度、
blocked与macro复用各自的运行时M分块二进制，独立数值及 canary
通过；新版本 Linear/merged 与真实 batched wo_a 更新输入 Graph 通过，编译器
有效元素 DMA 的 131 项受影响回归通过。
此前完整模型 attention DP8 / MoE TP8 已分配 1M 缓存并捕获 decode Graph
batch 1，10 次 HTTP 请求完成且 logprob 有限，但跨 rank 重复输出不一致；
不能宣称端到端数值通过。动态 M 版本尚未复测完整 HTTP，DSpark 未开启。
部署范围见 [八卡部署](../docs/deepseek_v41_dp8_tp8.md)。

串联资格：

- compressor→accepted even-anchor trig→pre-RoPE Index投影/norm→K量化/cache→QLI→BF16 MLA→inverse RoPE：
  主代理22项通过，含拒绝全部、跨次pending、bonus完成pair；[记录](runs/integration/compressor_attention_chain.json)。
- Draft分页KV直接读取与非因果attention：本轮22项及独立边界19项通过；
  历史独立gather串联记录不再作为当前实现资格。
- mHC→shared/router→post/head、Engram hash→注册host表→wkv→gate→CED：subagent与主代理各64项通过；[主代理记录](runs/integration/mhc_engram_primary.json)。
- DSpark Markov/confidence、greedy acceptance：主代理4项；官方chain sampler3项；Markov随机drafting11项；committed SWA locations19项，均通过更新输入Graph。

DSpark verify预算排序：专用AscendC替换已完成，subagent与主代理各5469项通过；主代理另验实际gamma5的30项Graph。官方路径4185数值/80组主代理Graph作为基线。6请求×gamma6的Graph区间319.09→23.672µs；msprof仅2个AIV、0AiCPU。见[接口与性能](docs/dspark_schedule.md)。

性能仍存在明确优化项：QLI小T并行和candidate内稀疏QK、mHC FP32搬运与Sinkhorn/post、dense大M，以及DSpark预算排序的大请求数O(N²)扫描。
历史独立gather已移除，当前直接分页路径尚未重新计时。逐项报告不等同于峰值MFU或全模型速度。
SGLang 的 opt-in 接线位于 `moe_ascend_npu/patches/dsv41_*.py`：BF16 loader、
cache owner、实际 MQA C0/C1/C2、mHC、Engram、CPU routed/NPU shared 重叠，
以及 DSpark target accepted-prefix commit / 原生三层 draft 已有局部集成测试。
完整模型已完成一次权重加载（NPU 19.22 GiB）与普通 decode Graph 捕获，
两张共188.8 GiB Engram 表的主机注册实际成功。
全模型 DSpark 短 prompt HTTP 冒烟已通过：单请求、6/8 并发、共17请求、串行
重复 token 一致，target/draft Graph 捕获 batch 1..8。并发与单请求出现 token
差异；**跨 batch 一致性和任务质量仍未验收**。
Radix 128/256-token 前缀缓存的 10 请求回归已通过，5 组冷/热/共享前缀/请求释放后
重入的输出 token 与 selected logprob 完全一致，DSpark 与 Graph batch 1..8 保持开启。
CED已接通真实上游层循环。单卡CPU卸载路径的请求私有BF16 SWA与合并encoder replay
已通过局部数值/Graph、真实eager输入registry、Radix SWA驱逐及32K重复请求、32769-token
跨chunk的有限HTTP回归。八卡Attention DP4/TP2 + MoE EP8已接入CED/encoder replay，
空chunk跳过、提前上传与尾窗RoPE复用后，32K固定prompt冷TTFT为6.244→3.401秒；
本轮五组固定负载中位数均未回退。多卡验收合同与结果见[实施方案](../docs/design/deepseek_v41_dp4_bounded_replay.md)；
完整任务质量与最长上下文仍待验收。
不能从这些回归推断完整适配。部署入口与验收边界见
[部署指南](../docs/deepseek_v41.md)。

代码边界与测试分组见 [代码结构](docs/code_layout.md) 和 [测试入口](tests/README.md)。

## 统一构建与接口重构（2026-10-28）

Ascend C通过CANN原生ASC CMake目标编译，静态链接到同一个Torch-NPU扩展
`libdsv41_kernels.so`，以不可覆盖路径发布。Python统一调用`torch.ops.dsv41`，
移除ctypes与裸函数地址桥接；AscendFlow预编译产物的启动和workspace、NUMA注册内存
由扩展管理。显式runtime仍用于独立测试；模型尺寸由config及constexpr/runtime参数传入。移除旧native draft-window、不可达的旧RoPE分支、
MoE调试统计及源码审计原始JSON。

重构使用离线构建、独立数值/Graph、SGLang局部调用链与启动预检验收，server保持关闭。
历史server记录不替代本次完整HTTP回归；接口与使用方式见[构建说明](docs/build.md)。

本轮CMake/Torch-NPU扩展验证：17项CPU单元测试；native算子数值/Graph、152项mHC、
投影/shared MLP、draft gather/attention、NUMA pinned H2D和活跃专家MoE通过。
实际SGLang MQA prefill及更新输入decode Graph、FusedMoE CPU TP1/2/4/8与prefill选择器通过。
32K单MoE稳态：64/384活跃专家92.76/313.32 ms，与历史差异小于1%；完整计时条件见MoE文档。
启动脚本`--check-only`通过，未重新启动server。
