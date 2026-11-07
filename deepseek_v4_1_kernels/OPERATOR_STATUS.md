# V4.1 / 910B 算子交付清单

本阶段交付独立算子、设备验证和串联资格，再进行 SGLang 全链路替换。
AscendFlow 缺失能力暂用 Ascend C；小型通用编译器特性单独验证。
下表记录实际证据；完整任务质量尚未验收，已通过的server路径另行标明。

| 项 | 实现与关键语义 | 当前验证 |
|---|---|---|
| INT8 QLI | 固定 arch22、ratio1/2、TopK512、candidate source/consumer | 单算子、空K、canary、Graph和主代理串联通过；[接口](docs/qli.md) |
| BF16 C0/C1/C2 attention | AscendFlow；运行时 B/T、动态页表/物理池；直接读取真实 Q，window/compressed/sink联合softmax | 本轮90项动态shape比较、18项T8192比较、真实MQA verify Graph及跨prefill长度workspace复用通过；历史分页/1M局部索引资格见[接口](docs/ascendflow_ops.md) |
| RMSNorm / clipped SwiGLU | AscendFlow；RMS FP32统计与rsqrt Newton修正、主eps1e-20；SwiGLU统一FP32倒数sigmoid、FP16/BF16存储特化、默认div、clamp10 | 94项BF16 elementwise、117项FP16、396项shared MLP比较通过，含更新Graph；原容差；D128索引串联通过；scratch按32B对齐；[带宽与PMU](docs/ascendflow_ops.md#swiglu默认div验收) |
| RoPE / Index quant / scatter | Ascend C；RoPE尾64维strided DMA/双缓冲/跨head trig广播；Q FP16 scale / K FP32 codes、重复slot last-wins | 原132数值组+22 cache gather组、新增56项tile/8K/32K/跨2GiB与Graph、真实SGLang两项串联通过；32K主RoPE27.79→1.73ms；重构前32K server已复测，见prefill记录；[接口](docs/position_quant.md) |
| C1/C2 compressor | Ascend C ABI2；C2 FP32 pool→BF16 norm、even RoPE anchor、只提交accepted prefix | 主代理272项通过；[接口](docs/compressor.md) |
| mHC pre/post/head | 全部AscendFlow：FP32向量/Cube投影、归并/RMS/20轮Sinkhorn、分块stats/post与post→下一combine/norm融合；可选M9..64 BM64；保留lag与BF16边界，无SyncAll | 独立算子313项、shared/router串联60项、真实0/20/39层、8K/32K统计采样及checkpoint状态机Graph通过；本次八卡16K单流、8/64并发和实际融合task验收通过。BM64逐行/混合Graph及八卡16K组合通过，默认关闭，M≥65原几何保持。性能按单算子含prefill验收，不再追加整模型TTFT统计；完整任务质量未验收；[接口](docs/mhc.md) |
| Engram host gather | Ascend C；主机E4M3/E8M0→命中行BF16 | 全编码、32项、实际2.06GiB/跨2GiB和Graph通过；[接口](docs/engram.md) |
| Engram hash/history/gate | Ascend C；真实tokenizer/prime/multipliers、整数hash、accepted commit；history紧凑INT32 `[slots,3]`，native ABI4 | 本轮36项及真实SGLang checkpoint/hash/history/gate Graph通过；未重新验收全量host表加载 |
| BF16 dense / grouped wo_a | AscendFlow；显式BF16/F32输出、wo_a直接读取checkpoint布局 | wo_a新增54项通过，含8K/32K Graph及零额外layout allocation；真实SGLang投影2项、32K server和跨块通过；同进程wo_a A/B吞吐提升9.6%；历史projection/shared576项和checkpoint投影/Norm120项；[接口](docs/projection.md) |
| shared MLP | 独立shared系数；部署默认G256 W8A8，保留BF16参考 | BF16三seed/M0..8/33/257、FP64误差预算和Graph通过；W8A8资格见下方对应项 |
| dense FP8 loader | Ascend C；32×32 E8M0 scale、有限分块staging | 主代理27项/真实shared w1全量逐位通过；[接口](docs/fp8_weight.md) |
| AscendFlow JIT/launch | DSL直接声明@jit、提前bind；ops无离线兼容分支；删除项目AF C++桥接与runtime转发层；Graph捕获前准备 | 真实冷编译、禁止编译的跨进程缓存、预绑定/非默认stream/更新Graph验收；[接口与构建](docs/build.md) |
| W8A8 group128/256 | AscendFlow统一blocked流水与macro复用块；无K1024限制；INT8 Cube、FIX→FP16、混合FMA累计FP32；ND/NZ；target/draft dense及shared默认G256 | 独立尾组/尾行、G128/G256、ND/NZ、B1/3/8/21、M32769及更新输入/权重/scale Graph资格通过；普通/merged Linear与真实wo_a接入回归通过；新增真实draft/shared checkpoint80组数值与Graph、三阶段CPU桥接Graph通过；80题双轮接受率G256 40.09% / BF16例外40.58%；完整任务质量仍未验收；[合同与复验](docs/w8a8.md) |
| W8A8量化优化 | 统一AF；ROWS8/16短行、G256大M保留ROWS32流水，UB bank重排；FP16 scale、FP32 RNE及硬件[-128,127]饱和，不额外裁剪−127；原Ascend C量化组件撤回，无后端开关 | 物理NPU0的101组完整Q/scale/Graph/canary及8组Prepared→GEMM通过，CPU402项通过；物理NPU1的49点resident全部改善，小M降低8.73%–35.45%，prefill降低1.23%–6.22%。16点冷输入主要接近持平或略快，两个约1%的升高点局部复核转为改善，未见重复退化；PMU确认小M Vector时间1.236→0.485µs、大M bankgroup冲突9.04%→3.21%，GM流量不变。不追加整模型测试；[合同与复验](docs/w8a8.md) |
| Router | Ascend C；4行Block/WholeReduce top6、sqrtsoftplus、普通/视觉bias仅选集、128/top3；实际行bias准备；同时输出counts及紧凑稳定分桶，无Torch sort | 完整plan130项、普通接口60项及Graph通过；真实MoE/SGLang adapter M1/6/33/129/1025通过；draft M1设备task3.932→3.468 µs，32K完整路由38.78→2.20 ms；重构前32K server已复测，见prefill记录；有限输入，tie顺序未指定；[接口](docs/router.md) |
| Resident EP MoE 激活容量 | ABI15；Python编排、flat arena阶段复用、本地行数缩容、完整inverse槽容量；稳定arena按全局预算缩容；仅在安全容量条件下跳过item。decode/verify Graph保持稳定地址与保守容量 | 569项CPU检查（含32项arena/策略）与物理NPU0..7的EP8真实六专家FP64参考/HCCL/Graph通过，覆盖6..32768行、零本地路由、动态DP与arena变更后旧Graph replay。当前默认完整模型性能未重测；历史容量对照、C++取舍与验收边界见[显存报告](../docs/design/deepseek_v41_ep8_moe_memory.md)。任务质量/跨batch数值一致性未验收 |
| CED tail primitives | Ascend C；per-request tail map、BF16/F32/I32/I64 row movement | 主代理142项、canary和Graph通过；[接口](docs/ced.md) |
| draft noncausal attention | AscendFlow；动态 B/T，分页KV直接读入L1；128context+完整draft block、sink一次；无独立GM window/gather | 本轮22项含single-request257/S512与更新Graph通过；另19项独立FP64参考、future可见性、元数据边界与canary通过；SGLang B1..8/replay接线3项通过（全checkpoint加载项未运行） |
| draft 页表元数据 | 纯 Ascend C；device prefix 只翻译末128context与完整draft block实际读取页，融合CU/length/slots/routed rows；保留完整context表与Graph地址 | 20组eager/Graph、B0..65/block1..257/近1M与映射重用/canary通过；真实DraftAttention三组输出逐位一致；10组匹配Graph矩阵无回退，msprof op Roofline确认减少无效gather。组合八卡16K/B1–64 decode、64槽准入通过，B1/B64八rank各八step覆盖通过；任务质量未验收；[合同与PMU](docs/page_metadata.md) |
| DSpark verify预算 | Ascend C；严格FP32 survival、向量排名、position/request稳定平局、32B安全输出 | 主代理5469+30项通过；[接口](docs/dspark_schedule.md) |
| CPU MXFP4 MoE | packed4bit、单字节重编码scale、group32激活、内部NUMA TP、4×20 worker | GEMM/MoE/真实checkpoint验证见外层CPU MoE文档；新增有界packed export |
| NPU 流式 MXFP4 MoE | packed ABI4；NUMA注册pinned ring、CPU压缩rank重排、双缓冲tile解码、FP32 scale广播及BF16专家GEMM | 全nibble/E0..254与负零、CPU TP1/2/4/8完整/尾tile逐位解码、真实3专家M1/6/33、ring/跨engine、原语及C++桥接Graph、真实SGLang适配器通过；当前ABI的HTTP性能未复测；[合同](docs/mxfp4_prefill.md) |
| MXFP4 × FP16 NPU grouped GEMM | 本项目plain/grouped共用rank-INT4 v2解码与FP16 S/2；router直接metadata、融合FP32 SwiGLU、原生TP8 K/N无padding；显式SGLang runner | 数值/Graph、本地TP1/2/4/8及路由兼容回归通过；旧padding性能资格撤回；原生TP8上下投影12配置×3轮快于匹配plain；TP1持续gate/up8192行、down512行及AICPU部分配置仍未达性能门槛；真实层前6专家八卡TP8数值/Graph通过，完整模型HTTP待验收；[合同与性能](docs/mxfp4_grouped_gemm.md) |
| INT4 group32 × FP16 GEMM | AscendFlow；复用MXFP4 panel流水，signed −8…7、FP16 scale、FP16反量化/FP32 Cube累加；JIT、预绑定与Graph | INT4 90项、MXFP4 plain/grouped 84项回归与49项CPU检查通过；覆盖原生TP8尺寸、尾行/canary、更新A/P/scale的Graph。msprof op下M6上/下投影加速1.269×/1.161×，8192²为1.238×；大M约1%差异。独立plain算子，尚未接入模型或验收INT4重量化质量；[合同与PMU](docs/int4_gemm.md) |
| INT4 group32 × FP16 grouped GEMM | 独立INT4入口与MXFP4共用分组调度、路由计划和panel流水；支持metadata/GroupList、提前bind与Graph | INT4 90项、MXFP4 45项数值/Graph回归及51项CPU检查通过。360次BasicInfo task、18次Default读取量核对通过；B6/36活跃专家，两次GMM的权重读取吞吐TP1约594 GB/s、TP8本地尺寸约330 GB/s。含scale，重读与L2另计；未接入INT4模型；[权重带宽与PMU](docs/int4_grouped_gemm.md) |
| Ascend C MXFP4 / INT4 group32 grouped GEMM | BM/BN由CMake宏固定，共9个编译单元；唯一WeightEncoding模板默认18个mixed kernel，格式在host选择。只接受紧凑metadata，删除GroupList开关。UB固定双缓冲、单个micro-K及constexpr地址，超容量panel分块输出；删除单槽回退/地址切换。step、任务计数与坐标使用32位整数、普通除法/取余，无panel/block游标类。普通Torch算子、统一库ABI15，UINT8 scale合同不变、无scale查表；FP4+FP16 scale默认不编译 | 当前统一库2.689MiB，设备GEMM不变。此前768项小矩阵、40指数18项逐位/Graph、224项真实尺寸独立参考/canary/Graph通过，当前569项CPU/arena通过。性能按物理NPU5的msprof op中位数验收，见合同。此前八卡EP8/TP8真实六专家、HCCL与动态DP Graph通过；当前EP8 Python串联与历史HTTP范围见Resident行；任务质量未验收。[合同与性能](docs/quant_grouped_gemm.md) |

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
