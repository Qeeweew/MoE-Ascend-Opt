# DeepSeek V4.1 / 910B 实施方案

更新：2026-11-07。模型 `/mnt/models/DeepSeek-V4.1-Flash-1017`。
按用户要求先完成独立算子、设备自测、主代理复验与串联，再处理全链路替换。
当前将实际使用的 AF 算子迁移为提前编译的裸 Ascend C；数值、Graph、
性能不回退与 PMU/roofline 资格见[迁移记录](docs/native_migration.md)。
既有原生 grouped GEMM 保持不动，不迁移已弃用的 AF grouped / 单专家入口。

2026-10-27 下一步专项见 [CED 与 bounded replay 实施方案](../docs/design/deepseek_v41_prefill_optimizations.md)。
CED已接通NPU eager prefill；单卡CPU卸载入口默认同时开启CED与encoder replay。
单卡CPU卸载路径已实现请求私有BF16 SWA与合并encoder replay；局部数值、Graph及真实
batch/缓存分配器回归通过，完整服务验收见部署文档。多卡Attention DP8/TP1（保留DP4/TP2）+ MoE EP8
已接入CED与请求私有SWA、合并encoder replay；全局无晚层工作的chunk跳过后19层，
晚层设备元数据提前上传、RoPE按尾窗复用，prefill保持eager。通信几何、AST融合引用与验收合同见
[多卡方案](../docs/design/deepseek_v41_dp4_bounded_replay.md)。
resident MXFP4 grouped GEMM已改用统一8-bit scale：主模型/draft均为FP16高字节交错布局，
符号标记与精确缩放保留subnormal；EP8每卡常驻scale减少2.026978 GiB，
有限Graph性能对照及DP8服务验收见[八卡部署](../docs/deepseek_v41_dp8_tp8.md)。
NPU流式MXFP4 prefill已实现并通过独立验证，激活留NPU、只传活跃专家，默认行数阈值8192；
单字节scale和4bit权重保留CPU压缩格式，所有层共享有界workspace。
pinned ring已绑定物理NPU对应NUMA并验证页归属；CPU worker将压缩panel在普通内存中重排后
连续拷入ring，NPU直接INT4 Cast并广播scale，消除原设备布局Gather。
每专家一次C++提交减少host开销；设备trace证实重叠改善，仍有传输空隙，未宣称充分重叠。
新路径已通过32K chunk及32769-token跨块等23项HTTP回归，脚本默认开启；固定32K prompt同进程TTFT加速2.64倍，完整任务质量尚未验收；见[接口与实测](docs/mxfp4_prefill.md)。
部署和质量边界见[部署指南](../docs/deepseek_v41.md)。本文其他章节保留原算子阶段安排。

## 精度与资源合同

| 部分 | 政策 |
|---|---|
| 主 attention / SWA / C1 / C2 KV | BF16 |
| Indexer Q/K | INT8；QLI head weight / Q scale / K scale ABI 为 FP16 |
| Engram | 主机 E4M3FN + E8M0 压缩存储，命中行解码 BF16 |
| target/draft dense、shared experts | W8A8 G256，BF16 输入/输出；shared 独立放 NPU |
| routed experts | 主机packed MXFP4；CPU激活group32 INT8/FP32 scale；大prefill走NPU BF16 |
| 其余 FP8 计算 | BF16 替代；必要 FP32 统计、累加和状态保留 |

40层、hidden5120、FFN2304、384 routed / top6、shared1、clamp10。
主 Q 为64×512，KV head1，RoPE 尾64维；Indexer Q 为32×128、TopK512、
candidate2048块×8；SWA128。Engram 层1/14，各24行/token×256。
主 RMS eps=1e-20，mHC pre / Sinkhorn eps=1e-6。
CPU TP 为内部 NUMA 分片和 FP32 规约，默认4 NUMA×20 worker，与 HCCL 和模型 TP 独立。
当前 CPU MoE 接入仍要求模型 TP/EP=1；权重不得预展开 INT8。

| 主干层（0起） | ratio | 长程 KV owner | index source |
|---|---:|---:|---|
|0–1|0|无|无|
|2–7|2|2|2|
|8–13|2|8|8|
|14–19|2|14|14|
|20–23|1|20|20，产生 candidate|
|24–27|1|20|24，消费 candidate|
|28–31|1|20|28，消费 candidate|
|32–35|1|20|32，消费 candidate|
|36–39|1|20|36，消费 candidate|

CED cut=21：层0..20全长 prefill，层21..39仅保留prompt末尾140行（含投机回退余量）；
更早chunk只保留占位行。采用近似bounded replay，decode/verify仍跑40层。
切点依据最后 KV source；保留全长 KV、tail 映射及 mHC pending，不能仅截 hidden。
NPU Graph 保持开启；权重/cache/workspace 地址稳定；forward 不进行 JIT。
流式eager MoE只回读有界expert counts/有效性标记，不回读激活；decode/verify仍使用CPU Graph。

## 算子分工与验收

详细实现和当前证据维护在[算子清单](OPERATOR_STATUS.md)，避免将计划当作完成状态。

- 新迁移的 Ascend C：C0/C1/C2 attention、draft 非因果 attention、RMSNorm、clipped SwiGLU、
  BF16 dense/wo_a/shared MLP、W8A8、mHC projection/combine/post/head。
- Ascend C：固定 arch22 QLI、RoPE/INT8 quant/cache scatter、C1/C2 pool/state、
  mHC Sinkhorn、Engram hash/history/gate/host FP8 decode、dense FP8 loader、router、CED、DSpark verify预算排序。
- draft attention 直接读取 INT32 页表和 BF16 分页 KV，不生成 GM 窗口副本。
  使用 Ascend C 与独立 CPU 数值参考，当前迁移资格按算子清单记录。
  旧 Ascend C 窗口算子与独立 GM gather 已移除，通用 DMA 编译器回归独立保留。

本轮按用户授权并行迁移，由主代理集成与复验；设备测试显式绑定物理卡。
每项覆盖真实 shape/dtype/layout/scale/clamp、独立 CPU 参考、小 batch（含6）、较大 batch、
边界/空输入/尾部、alias/canary、非默认 stream 以及更新输入的 Graph replay。
新串联覆盖 compressor→RoPE/quant/QLI→attention、mHC→shared/router→post/head、
Engram hash→真实 host gather→wkv→gate；accepted prefix 排除 rejected/bonus 状态污染。
全模型调度器接线不由这些合成串联测试代替。

QLI 保留上游 INT32 dot、ReLU/1024→FP16、head weight×Q scale 的 FP16 舍入、
FP32 head reduction 再乘 K scale 的顺序。新QLI使用项目自有Ascend C/DeepJIT，
旧vendor只保留在独立基线归档中，不参与生产编译；新实现资格尚待完成。
Q quant 使用 FP16-rounded scale；K codes 使用 FP32 dynamic scale，cache scale 才舍入 FP16。
C2 pool 保留 FP32，再 BF16 handoff / norm；完成位置为 odd，RoPE anchor 为 first/even。
mHC 使用上一连接的 pre；新 triplet.pre 属于下一连接。head 使用最后 pre，不引入旧 V4 hc_head_fn。
Engram dense FP8 scales 按32×32 block；表本身按每行32元素一组，二者不混用。

## 高效构建

独立源码位于本目录，CMake按native组件增量构建host/AICPU，AICore使用DeepJIT。
bind稳定且影响代码生成的K/N、heads/head_dim、top-k、tile可为constexpr，只准备实际配置；
live M、有效长度、路由、页表内容及实际核数/grid保留为运行参数。
构建核验所选源码、共享头及 CMake 身份；CMake 跟踪编译依赖。
不可覆盖的真实产物路径通过原子 symlink 发布；旧库/Graph 继续保留旧真实产物。
不编译 vllm-ascend 全库，不在 import/forward 编译，不绑定现有 monkey-patch 包构建。
独立 `.venv` 复用系统 Torch/TorchNPU；生产构建与加载无需 AF、xDSL 或 Z3。
忽略的 `AscendFlow/` worktree 仅供历史基线与独立编译器回归。
命令与性能口径见[构建说明](docs/build.md)。wheel / 注册方式留到模型接线阶段确定。

## 后续模型接线

独立算子资格完成后，再依次进行：

1. BF16 checkpoint 加载、KV/cache owner 和 stable workspace ABI；真实单层组合。
2. Engram 完整188.833 GiB主机注册/内存峰值、NUMA 放置及与 CPU MoE 组合竞争。
3. 普通 prefill/decode/NPU Graph、全模型生成与质量验证。
4. CED tail-aware runner、DSpark draft/verify/accepted-prefix scheduler、任务质量与端到端性能。

现有 Engram 2.06 GiB注册与跨2GiB地址证明机制可用，不能证明完整表容量。
旧QLI的小T调度与candidate consumer full-QK后mask是历史基线边界；
新实现的调度、候选计算范围与性能须按最终代码重新验收。
mHC所有token数迁移为原生 IEEE FP32 Cube/AIV流水线，保留两处 BF16 边界；
wo_a已改为直接读取checkpoint布局，32K去掉2 GiB副本；BM128/BN256独立验证通过。
大M dense仍需调优；新mHC/wo_a已通过32K server、跨块及target/draft Graph1..8回归，
同进程仅切换wo_a的A/B吞吐提升9.6%，不将该收益归为单独mHC效果；显存预算复测见[记录](docs/mxfp4_prefill.md)。
性能区分 device task、event stream span、host metadata/传输和端到端，不将单算子结果外推为 MFU/TTFT/TPOT。

原全链路讨论见[历史设计](docs/FULL_CHAIN_DESIGN.md)；早期 AF-01..08 大规模扩展已暂缓。
参考身份与48个 safetensors 头见固定 checkpoint 的 safetensors header 审计（原始快照在本地 `runs/`）。
