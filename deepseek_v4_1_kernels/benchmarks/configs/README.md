# V4.1 / 910B 性能面板

这些显式配置来自 `/mnt/models/DeepSeek-V4.1-Flash-1017/config.json` 和实际调用链，
记录模型配置 SHA256 及逐项 shape 来源。输入与路由为合成数据，运行不依赖模型权重文件。
所有配置先经过独立数值与 Graph，再进行固定产物的普通 msprof A/B。

| 配置 | 覆盖与口径 |
|---|---|
| `weight_repack_v41.json` | TP1/EP8 与 TP8/EP1 的真实上下投影；单专家，以及每卡48完整专家或384分片的整层输入/输出 bank。每个专家单独一个 kernel，保留逐任务与任务之和；CPU loader、repack H2D 不计入 kernel time |
| `decode_v41.json` | 6 token 的真实主模型/Indexer/Engram/共享专家维度；384专家的重复/分散路由、32K context、2048个QLI候选块，以及其他 native 组件 |
| `ep8_prefill_v41.json` | 默认DP8/EP8的全宽expert：单卡48专家、24,576行（8×4096 token×top-k6÷EP8），gate/up K5120/N4608、down K2304/N5120，分别验证既有BM128/BM256；合成均匀路由，不声称是完整MoE延迟 |
| `prefill_v41.json` | 2048 token、真实层 K/N 和32K context；完整384专家路由、主 attention、W8A8、mHC 与状态更新。DSpark调度和startup decode仍在其适用面板单测，不虚构prefill调用 |
| `w8a16_v41.json` | 独立 BF16 G256 W8A8量化+GEMM / 单 mixed W8A16 配对；7种真实投影各覆盖M1/M6/M16/M48/M4096，另wo_b M256，共36项。W8A8全部权重含B8启动时repack为NZ；统一默认tile，无逐shape覆盖。用 `benchmarks.cases.w8a16:suite` 采集；M≤64全行独立参考，大M首/中/尾行参考及完整输出finite检查 |

大矩阵 projection/W8A8 在完整输出上检查 finite；W8A8 的全部 Q/scale 精确比较，
另以首/中/尾行独立 FP64/INT64 dot 检查输出。小 batch 全行独立比较。
GMM 明确记录逐专家 counts、完整输出 finite 与独立 FP64 抽样行，不把这些表述成全量逐元素参考。

Engram 使用实际每行256-byte FP8 + 8-byte scale，3个ngram阶数×8 heads/token。
注册主机表为2GiB codes + 64MiB scales，64组不同IDs在固定地址原地更新，避免只重复读取
同一组命中行。该工作集是有界测量，不代表101GiB完整模型表已验收。
attention 的主路径采用32K唯一物理页表；draft实际只读128 context及draft block。

早期62-case混合面板含 N128 weight repack、缩小的 dense/FP8/staging 几何等边界用例，
只能提供这些输入的回归线索，不能作为真实规模的性能验收。其结果保留在任务 runs，
不得将小 fixture 的微秒数解释成实际专家或整层耗时。
