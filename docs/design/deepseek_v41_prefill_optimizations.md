# DeepSeek V4.1 / 910B Prefill 优化

CED与encoder SWA bounded replay已接通NPU eager prefill。单卡CPU卸载与八卡
Attention DP4/TP2、MoE EP8入口默认开启；多卡实施与验收合同见
[多卡方案](deepseek_v41_dp4_bounded_replay.md)。部署、关闭方式与验收范围见
[部署指南](../deepseek_v41.md)。

## Prefill 优化项

| 机制 | 当前状态 | 目的 |
|---|---|---|
| CED，`--enable-decoder-swa-bounded-replay` | 已实现 | 最后KV source之后只计算prompt尾部140行与当前chunk的交集；DP4/TP2全局无晚层工作时跳过后19层 |
| Encoder SWA bounded replay | 已实现 | 保留主KV/Indexer，重算命中前缀末尾128行以恢复请求私有SWA窗口 |
| NPU 流式 MXFP4 MoE | 已实现；32K server回归通过，脚本默认开启 | 激活留NPU，只传活跃专家的压缩权重并重叠H2D/解码/GEMM |

CED本身不重放输入token；两者都与NPU Graph replay和workspace复用独立。
支持单NPU910B、模型TP/EP=1、CPU NUMA TP4×20，以及八卡DP4/TP2、MoE EP8。
主KV/SWA/C1/C2为BF16，
Indexer K为INT8，Engram host表保留FP8/E8M0，shared experts使用NPU W8A8 G256、BF16输入/输出。
不修改官方SGLang/sgl-kernel-npu源码，decode/verify Graph保持开启。
NPU MoE 的数值、缓冲复用和CPU/NPU临界点见
[流式prefill合同](../../deepseek_v4_1_kernels/docs/mxfp4_prefill.md)。

## CED切点与行映射

切点由`cut=max(config.kv_source_layer_ids)+1`推导；本模型为21。
层0..20计算完整extend，层21..39仅计算各请求prompt最后140行与当前extend的交集；
DP4/TP2下所有DP的较早chunk均无真实尾窗，且无decode/verify peer时，统一跳过21..39层，
不提交SWA、不注入draft KV。有peer需要晚层工作时，每个EP rank仍须计算远端专家贡献；
空尾窗保留一个占位query，其SWA不提交到ring。
切点后不得有新的主KV owner、compressor、hash/Engram层；DSpark捕获层37/38/39
必须在切点之后。不满足检查点结构时拒绝，不硬编码通用于其他模型。

请求当前extend长度为n，当前chunk结束位置为L，完整prompt长度为P：

```text
tail_count = max(1, min(n, L - max(0, P - 140)))  # n=0时为0
tail_start = L - tail_count
tail_rows = 各请求尾部行按原请求顺序拼接
tail_cu = prefix_sum(tail_count)
```

保持原始绝对positions、request IDs和FULL/SWA物理地址，不取整个batch最后128行。
部署桶按实际batch/chunk生成，没有8请求的kernel接口限制。晚层不能填回全长query数。

## 模型与attention合同

`patches/dsv41_prefill.py`接到上游`_forward_layers_hc_pre_from_prev`，复用
`HcState.take_rows`，不复制40层forward。residual、pre、norm/input/stats、pending
post、positions、图像路由IDs、candidate和TopK必须使用相同row map。

full/tail metadata共享主KV、Indexer和页表。仅缩短query行数与cu；QLI读取的source K、
compressed历史长度保持完整。层20的candidate/C1 TopK按tail row map选择，
层24/28/32/36只为tail query运行QLI；晚层不推进source compressor状态。

对于tail query的绝对位置p，SWA有效长度为`min(128,p-tail_start+1)`，
阻止未计算的历史参与softmax。当前算子`window=0`表示不收窄，因此真实query要给正长度。
C2 pending及committed length仅由正常full阶段推进一次。

普通生成只返回实际计算的末token。DSpark aux hidden、token indices、SWA地址和
positions长度必须一致。prompt logprob和完整prompt hidden在CED组合中明确拒绝；
DSpark内部tail hidden捕获单独支持。图文沿已准备的embedding/路由标记切行。

正常、异常出口均恢复完整metadata及ForwardBatch原对象。部分写入失败时，将相关
request状态标为失效，阻止继续prefill/decode/verify；释放slot后原地清理。
DP晚层计数与设备标量在层0前准备，切点只切换已上传的视图；完整RoPE按同一row map
选出尾窗，后19层复用，退出时恢复完整memo。

## 分页SWA回退路径的Radix与物理窗口

以下物理覆盖准入用于关闭encoder replay后的分页target SWA。请求私有ring模式仅按
主KV命中，并在新请求入场时合并replay，不依赖缓存树中的target SWA覆盖。

FULL页存在不代表任意内部边界的晚层SWA完整。外部`match_prefix`按128-token页面边界
检查最后128行FULL→SWA物理覆盖，不完整时用真实树walker退回有效边界，保留node、
引用计数及页所有权。内部checkpoint的FULL所有权匹配不进行这种admission过滤。

当前只在target forward成功、且DSpark完成真实draft注入后发布prefill覆盖。
登记全部实际计算的尾行（最多140行）；不能只登记最后128行，否则非页对齐prompt
会漏掉补齐前一128-token页面边界所需的已计算行。
free/remap使覆盖失效。decode/verify新产生的边界暂不发布，因此可能降低命中率。

未结束请求走上游`advance_unpublished_req`，保留其已计算的私有SWA，回收旧私有页，
暂不共享新前缀；结束后再发布。这避免把活动请求窗口替换成已有FULL节点上未计算的晚层SWA。
覆盖表按物理pool容量分配，不随请求历史增长。

## 当前组合限制

CED仅支持eager prefill、128-token页面/SWA窗口、正chunk大小。新增的多卡组合限于
Attention DP4/TP2 + MoE EP8、A2A=none、CP/PP=1；单卡CPU路径与既有DP8 CED保留。
encoder replay多卡仅开放DP4/TP2 + EP8。
不支持prefill Graph、PD分离、同一DP内混合prefill/decode（`--enable-mixed-chunk`）、LoRA、session/hierarchical cache、
外部cache linker、unified memory或完整prompt hidden。保留上游其他特性校验。
SGLang直接启动仍为显式开关；脚本默认开启，可用`DSV41_ENABLE_CED=0`关闭。

## 已有验证

`test_dsv41_prefill.py`包含16项检查：checkpoint推导、部署桶、物理覆盖、真实NPU
metadata和typed movement、上游40层full/CED/full循环、图像路由IDs、DSpark aux、
真实层20/21 mHC/MQA/router、晚层QLI独立参考、Radix分裂/私有窗口、失败恢复及Graph交错。
输入覆盖1/6/127/128/129/257/8192行、不等长/空请求和高绝对位置。

默认冷启动图像warmup和server HTTP回归已通过；同进程无profiler对照的CED TTFT
收益为1.81348×。不将这些结果描述为完整任务质量、跨batch数值一致性或最长请求验收。
Torch-NPU producer和AF raw consumer之间的提交顺序由AscendFlow runtime保证，
保留相应CPU队列模型与NPU混合调用回归；正式forward没有诊断文件检查和额外设备同步。

## 请求私有SWA与encoder replay

已实现BF16请求私有ring、绝对位置与有效起点、线性attention窗口scratch及有限重算。
接口只服务V4.1/910B；不使用上游CUDA packed布局。

1. ring在slot分配时确定容量、稳定地址；覆盖wrap/page边界、slot复用和有效起点。
2. prepare产生本次attention可读的线性窗口，verify只提交实际接受前缀；拒绝部分不得污染ring。
3. 新slot、Radix命中或retract重入时，重算命中前缀末尾≤128 token并保持原始位置。
4. 重算期间主KV/Indexer source只读，不推进C1/C2 compressor；恢复Engram所需前驱token。
5. 真实37/38/39 aux必须沿相同窗口映射注入三层draft KV，失败时恢复或使请求失效。
6. 调度预算显式计入replay token，主cache所有权、前缀分裂和请求释放与ring保持一致。

图像replay沿用SGLang共享多模态embedder：保留原媒体对象和绝对offset，使用扩展后的
prefix/extend范围选择visual embedding行，支持窗口从图像中间开始或穿过多个图像。
不改写scheduler媒体hash token；模型侧仍使用image token做Engram屏蔽和视觉路由。
仅V4.1/NPU入口放开上游token-only校验，其余长度、schema、sampling、hidden-state
和cached prompt logprob限制保留。视频/音频是否可用仍由模型与processor决定；当前
V4.1图像processor的能力没有扩展为视频/音频模型。

`patches/dsv41_replay_inputs.py`还按请求绝对坐标重建dense input embedding及稀疏位置
替换，并用扩展后的请求长度重算batch内位置；冷请求和连续chunk保留原已准备输入。
保留上游dense embedding关闭Radix、稀疏替换隔离前缀缓存的规则，不支持将dense
embedding与图像输入混合为同一个forward。

独立算子先对独立数值参考验证eager/Graph，再测真实模型子模块，最后做server验收。
全量、仅CED、仅encoder replay、组合模式四组固定相同模型、chunk、CPU预算和prompt，
分别记录冷/热TTFT、TPOT、接受率、内存、有效Radix命中及重算量。质量差异和接受阈值
另行验收，不能由token-layer计算量直接推导端到端收益。
