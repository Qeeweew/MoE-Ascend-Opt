# V4.1 / 910B 算子交付清单

本阶段交付独立算子、设备验证和串联资格，再进行 SGLang 全链路替换。
AscendFlow 缺失能力暂用 Ascend C；小型通用编译器特性单独验证。
下表记录实际证据；完整任务质量尚未验收，已通过的server路径另行标明。

| 项 | 实现与关键语义 | 当前验证 |
|---|---|---|
| INT8 QLI | 固定 arch22、ratio1/2、TopK512、candidate source/consumer | 单算子、空K、canary、Graph和主代理串联通过；[接口](docs/qli.md) |
| BF16 C0/C1/C2 attention | AscendFlow；动态页表/物理池；window/compressed/sink联合softmax | 独立数值、分页/变长、T6/16/33/257、Graph通过；新增 T6/T16 共312比较，页表1..8192列/1M局部索引通过；[接口](docs/ascendflow_ops.md) |
| RMSNorm / clipped SwiGLU | AscendFlow；FP32统计与Newton修正、主eps1e-20、clamp10 | 主代理102项基础组合通过；D128索引串联通过；scratch按32B对齐 |
| RoPE / Index quant / scatter | Ascend C；尾64维交错、Q FP16 scale / K FP32 codes、重复slot last-wins | 主代理132数值组+22 cache gather组、边界、canary、Graph通过；[接口](docs/position_quant.md) |
| C1/C2 compressor | Ascend C ABI2；C2 FP32 pool→BF16 norm、even RoPE anchor、只提交accepted prefix | 主代理272项通过；[接口](docs/compressor.md) |
| mHC pre/post/head | AscendFlow+Ascend C Sinkhorn；完整FP32 Fn、previous-pre、last-pre head；嵌套UB credit缺陷已修复 | 主代理78项通过；[接口](docs/mhc.md) |
| Engram host gather | Ascend C；主机E4M3/E8M0→命中行BF16 | 全编码、32项、实际2.06GiB/跨2GiB和Graph通过；[接口](docs/engram.md) |
| Engram hash/history/gate | Ascend C；真实tokenizer/prime/multipliers、整数hash、accepted commit | 主代理25项+真实model参数通过；独立peer11项通过 |
| BF16 dense / grouped wo_a | AscendFlow；显式BF16/F32输出、8组4096→1024 | 主代理完整projection/shared测试576项、真实checkpoint剩余投影/Norm120项通过；[接口](docs/projection.md) |
| shared MLP | BF16 gate/up→clipped SwiGLU→down，独立shared系数 | 三seed/M0..8/33/257、FP64误差预算和Graph通过；见上一项 |
| dense FP8 loader | Ascend C；32×32 E8M0 scale、有限分块staging | 主代理27项/真实shared w1全量逐位通过；[接口](docs/fp8_weight.md) |
| Router | Ascend C；sqrtsoftplus、普通/视觉bias仅选集、384/top6与128/top3、renorm×1.5 | 68项及两种Graph通过；mixed image mask/alternate bias与Graph padding通过；[接口](docs/router.md) |
| CED tail primitives | Ascend C；per-request tail map、BF16/F32/I32/I64 row movement | 主代理142项、canary和Graph通过；[接口](docs/ced.md) |
| draft window gather | AscendFlow；BF16分页搬运、整数有效长度发布；native仅显式对照 | 动态行数新版本：主代理173项编译器回归、15项通用DMA、52项gather与22项attention串联通过 |
| draft noncausal attention | AscendFlow；128context+完整draft block、sink一次 | 主代理22项含single-request257/S512与变更输入Graph通过；future可见性辨别用例通过 |
| DSpark verify预算 | Ascend C；严格FP32 survival、向量排名、position/request稳定平局、32B安全输出 | 主代理5469+30项通过；[接口](docs/dspark_schedule.md) |
| CPU MXFP4 MoE | packed4bit、单字节重编码scale、group32激活、内部NUMA TP、4×20 worker | GEMM/MoE/真实checkpoint验证见外层CPU MoE文档；新增有界packed export |
| NPU 流式 MXFP4 MoE | NUMA注册pinned ring、CPU压缩panel分块重排写入、INT4直接Cast+幅值公式、scale广播、活跃专家BF16 GEMM | 全nibble/E0..254、真实3专家M1/6/33、ring/跨engine、原语及C++提交桥接Graph通过；8K/32K单MoE约2.55×/9.17×，32K chunk及32769-token跨块等23项HTTP回归通过；同进程固定32K prompt TTFT加速2.64×；[合同](docs/mxfp4_prefill.md) |

串联资格：

- compressor→accepted even-anchor trig→pre-RoPE Index投影/norm→K量化/cache→QLI→BF16 MLA→inverse RoPE：
  主代理22项通过，含拒绝全部、跨次pending、bonus完成pair；[记录](runs/integration/compressor_attention_chain.json)。
- AscendFlow draft gather→AscendFlow非因果 attention：主代理22项通过；
  [记录](runs/integration/af_draft_attention.json)。
- mHC→shared/router→post/head、Engram hash→注册host表→wkv→gate→CED：subagent与主代理各64项通过；[主代理记录](runs/integration/mhc_engram_primary.json)。
- DSpark Markov/confidence、greedy acceptance：主代理4项；官方chain sampler3项；Markov随机drafting11项；committed SWA locations19项，均通过更新输入Graph。

DSpark verify预算排序：专用AscendC替换已完成，subagent与主代理各5469项通过；主代理另验实际gamma5的30项Graph。官方路径4185数值/80组主代理Graph作为基线。6请求×gamma6的Graph区间319.09→23.672µs；msprof仅2个AIV、0AiCPU。见[接口与性能](docs/dspark_schedule.md)。

性能仍存在明确优化项：QLI小T并行和candidate内稀疏QK、mHC FP32小projection、dense大M，以及DSpark预算排序的大请求数O(N²)扫描。
AscendFlow gather已在对应工作负载与native对照达到设备task中位数相当。逐项报告不等同于峰值MFU或全模型速度。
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
CED已接通真实上游层循环，13项局部检查、跨chunk及图文server回归通过；
同进程固定prompt、零缓存命中时TTFT实测加速1.81348倍。encoder replay尚未实现。
不能从这些回归推断完整适配。部署入口与验收边界见
[部署指南](../docs/deepseek_v41.md)。

代码边界与测试分组见 [代码结构](docs/code_layout.md) 和 [测试入口](tests/README.md)。
