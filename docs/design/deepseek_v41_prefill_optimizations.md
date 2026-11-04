# DeepSeek V4.1 / 910B Prefill 优化

CED已接通NPU eager prefill，并完成局部回归和server对照。启动脚本默认开启CED；
encoder SWA bounded replay尚未接入。部署、关闭方式、实测结果见
[部署指南](../deepseek_v41.md)。本文件保留当前合同和后续实施边界。

## Prefill 优化项

| 机制 | 当前状态 | 目的 |
|---|---|---|
| CED，`--enable-decoder-swa-bounded-replay` | 已实现 | 最后KV source之后只计算每请求当前extend的尾部≤128行 |
| Encoder SWA bounded replay | 未实现；当前明确拒绝开关 | 保留主KV/Indexer，通过有限重算恢复请求私有SWA窗口 |
| NPU 流式 MXFP4 MoE | 已实现；32K server回归通过，脚本默认开启 | 激活留NPU，只传活跃专家的压缩权重并重叠H2D/解码/GEMM |

CED本身不重放输入token；两者都与NPU Graph replay和workspace复用独立。
当前固定单NPU910B、模型TP/EP=1、CPU NUMA TP4×20。主KV/SWA/C1/C2为BF16，
Indexer K为INT8，Engram host表保留FP8/E8M0，shared experts使用NPU W8A8 G256、BF16输入/输出。
不修改官方SGLang/sgl-kernel-npu源码，decode/verify Graph保持开启。
NPU MoE 的数值、缓冲复用和CPU/NPU临界点见
[流式prefill合同](../../deepseek_v4_1_kernels/docs/mxfp4_prefill.md)。

## CED切点与行映射

切点由`cut=max(config.kv_source_layer_ids)+1`推导；本模型为21。
层0..20计算完整extend，层21..39仅计算各请求当前extend的最后`min(n,128)`行。
切点后不得有新的主KV owner、compressor、hash/Engram层；DSpark捕获层37/38/39
必须在切点之后。不满足检查点结构时拒绝，不硬编码通用于其他模型。

请求当前extend长度为n，总长为L：

```text
tail_count = min(n, 128)
tail_start = L - tail_count
tail_rows = 各请求尾部行按原请求顺序拼接
tail_cu = prefix_sum(tail_count)
```

保持原始绝对positions、request IDs和FULL/SWA物理地址，不取整个batch最后128行。
部署桶按batch/chunk生成，不能把8请求写成kernel接口限制；当前部署保留
128/256/512/1024尾部桶和8192 full桶。晚层不能填充回8192行。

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

## Radix与物理窗口

FULL页存在不代表任意内部边界的晚层SWA完整。外部`match_prefix`按128-token页面边界
检查最后128行FULL→SWA物理覆盖，不完整时用真实树walker退回有效边界，保留node、
引用计数及页所有权。内部checkpoint的FULL所有权匹配不进行这种admission过滤。

当前只在target forward成功、且DSpark完成真实draft注入后发布prefill覆盖。
free/remap使覆盖失效。decode/verify新产生的边界暂不发布，因此可能降低命中率。

未结束请求走上游`advance_unpublished_req`，保留其已计算的私有SWA，回收旧私有页，
暂不共享新前缀；结束后再发布。这避免把活动请求窗口替换成已有FULL节点上未计算的晚层SWA。
覆盖表按物理pool容量分配，不随请求历史增长。

## 当前组合限制

CED仅支持eager prefill、128-token页面/SWA窗口、正chunk大小及单卡TP/EP/DP/CP/PP。
不支持prefill Graph、PD分离、混合prefill/decode、LoRA、session/hierarchical cache、
外部cache linker、unified memory或完整prompt hidden。保留上游其他特性校验。
SGLang直接启动仍为显式开关；脚本默认开启，可用`DSV41_ENABLE_CED=0`关闭。

## 已有验证

`test_dsv41_prefill.py`包含13项检查：checkpoint推导、部署桶、物理覆盖、真实NPU
metadata和typed movement、上游40层full/CED/full循环、图像路由IDs、DSpark aux、
真实层20/21 mHC/MQA/router、晚层QLI独立参考、Radix分裂/私有窗口、失败恢复及Graph交错。
输入覆盖1/6/127/128/129/257/8192行、不等长/空请求和高绝对位置。

默认冷启动图像warmup和server HTTP回归已通过；同进程无profiler对照的CED TTFT
收益为1.81348×。不将这些结果描述为完整任务质量、跨batch数值一致性或最长请求验收。
Torch-NPU producer和AF raw consumer之间的提交顺序由AscendFlow runtime保证，
保留相应CPU队列模型与NPU混合调用回归；正式forward没有诊断文件检查和额外设备同步。

## 后续：请求私有SWA与encoder replay

先实现BF16请求私有ring、位置tags及线性attention窗口scratch，再接入有限重算。
接口只服务V4.1/910B；不能直接开放上游CUDA packed布局或绕过NPU硬件gate。

1. ring在slot分配时确定容量、稳定地址；覆盖wrap/page边界、slot复用和位置tags。
2. prepare产生本次attention可读的线性窗口，verify只提交实际接受前缀；拒绝部分不得污染ring。
3. 新slot、Radix命中或retract重入时，只重算窗口尾部≤128 token并保持原始位置。
4. 重算期间主KV/Indexer source只读，不推进C1/C2 compressor；恢复Engram所需前驱token。
5. 真实37/38/39 aux必须沿相同窗口映射注入三层draft KV，失败时恢复或使请求失效。
6. 调度预算显式计入replay token，主cache所有权、前缀分裂和请求释放与ring保持一致。

独立算子先对独立数值参考验证eager/Graph，再测真实模型子模块，最后做server验收。
全量、仅CED、仅encoder replay、组合模式四组固定相同模型、chunk、CPU预算和prompt，
分别记录冷/热TTFT、TPOT、接受率、内存、有效Radix命中及重算量。质量差异和接受阈值
另行验收，不能由token-layer计算量直接推导端到端收益。
