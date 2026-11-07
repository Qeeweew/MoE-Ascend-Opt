# DeepSeek V4.1 decode 优化实施与验收

基于 [16K、B1–64 profile](deepseek_v41_decode16k_profile.md)，保持 DP8/TP1 attention、
EP8、DSpark、NPU Graph、CED、encoder replay、Radix 和 1M context capacity。
主 attention/KV BF16、Indexer INT8、dense/shared W8A8 G256、MXFP4 压缩专家合同不变。

已完成的八卡实测：当时的`native_graph`、direct ring及BM64组合候选在16K输入、B1–64的
target+draft单轮延迟相对初始基线下降5.72%–10.21%；本阶段相对上一版候选再下降
0.36%–3.76%，默认64槽的分波准入回归通过。2026-11-07按用户最新要求，
**以单算子（含prefill形状）无劣化为性能验收依据，停止整模型TTFT统计复测**。
历史TTFT差异仅作为观测记录，不再阻塞本轮优化；不能据此判定算子回退。
当前量化最终统一为AF：删除后端开关及eager/Graph混合分派，权重加载与全部推理
阶段共用AF实现。新增ROWS8/16短行、保留大M流水及UB bank布局，移除额外−127裁剪，
采用原AF硬件`[-128,127]`饱和语义；原Ascend C量化组件已撤回。
101组量化及8组Prepared/Graph验收通过；49点驻留输入全部改善，小M降低8.73%–35.45%，
prefill降低1.23%–6.22%，冷输入检查及边界见[量化报告](../deepseek_v4_1_kernels/docs/w8a8.md)。
当前AF版本未追加整模型测试，下文保留此前组合测试的原配置身份。
direct ring/BM64仍需显式开启。
生成吞吐和任务质量的边界
见下文，不能由单轮计算结果推断全部请求的生成速度提高。

## 当前完成结果（2026-11-07）

下表为统一量化入口前的历史组合实测，比较初始匹配基线与当时最新组合候选，
不能将其标为当前AF量化版本的新模型实测。当时组合候选的decode Graph使用Ascend C量化。
不将各算子加速比相加。单位ms；
固定16K输入、512输出、DP8/EP8、64槽、1M context和Graph，一轮预热、三轮计时。
每step在同rank相加target+draft后取rank最大值，再按轮平均；target包含合并的accept/commit尾段。

| 全局batch | 初始target+draft | 当时组合target+draft | 累计延迟下降 |
|---:|---:|---:|---:|
| 1 | 51.142 | 47.591 | 6.94% |
| 2 | 54.682 | 51.553 | 5.72% |
| 4 | 58.781 | 55.125 | 6.22% |
| 8 | 64.055 | 58.666 | 8.41% |
| 16 | 72.346 | 67.158 | 7.17% |
| 32 | 83.069 | 75.009 | 9.70% |
| 64 | 97.639 | 87.673 | 10.21% |

已保留的优化包括：64槽refill阈值修复；target verify/prefill/decode删除冗余paged-SWA翻译；
draft纯Ascend C融合元数据；固定宽度请求直接访问BF16 ring以消除历史搬运；
mHC M9..64复用BM64几何；AF短行量化及UB bank布局调整。
当前量化统一AF，并恢复硬件全signed INT8饱和；额外−127裁剪不计为必要的数值修复。
此前的`native_graph`混合分派已删除，后文同名性能记录保留原测试身份。
grouped GEMM保持原实现，短K GEMM及mHC R2 stats实验未接入生产，不计为完成收益。

当前单算子prefill证据：AF M512/2048/4096驻留输入已测点比冻结旧AF快1.23%–6.22%；
16点冷输入主要接近持平或略快，两个升高点局部复核没有重复退化，原始样本保留。
mHC M≥65保留原几何，direct ring对长/变长prefill保持staged路径。
不再增加整模型统计测试；最新中止的同进程A/B实验不是完整验收结果。

## 优先级与实施范围

| 优先级 | 线索与成本 | 实施 | 验收状态 |
|---|---|---|---|
| P0 | 默认本地8槽时，7运行+1排队被 refill 阈值2阻挡 | 八卡入口显式 `--min-free-slots-delay 1`，保留用户末尾参数覆盖 | 策略最小复现、基线及组合候选64槽八卡准入回归通过 |
| P1 | target full→SWA Index约2.08 ms，随后被私有窗口覆盖 | 有 request window 时跳过页表与 token slot 的 paged-SWA 翻译 | 局部数值/Graph及组合八卡16K decode回归通过；任务质量未验收 |
| P1 | draft 同样扫描约8194页，但16K请求只读窗口尾部 | 裸 Ascend C 融合页表构建，按设备前缀选择可见页，保留绝对页坐标 | 局部、真实attention及八卡Graph覆盖通过；任务质量未验收 |
| P1 | 小 batch dense W8A8约12.3 ms，加量化约2.3 ms/轮 | AF ROWS8/16短行、UB bank布局和硬件饱和；大M保留原流水 | 独立量化及Prepared/Graph通过，按单算子prefill性能验收；历史native候选模型数据见后文，原生量化及短K GEMM均不进入当前生产 |
| P2 | routed GEMM从B1约5.1增至B64约31.5 ms/轮 | 裸 Ascend C 解码、搬运与 Cube 流水优化，补齐Memory PMU | 四个候选因泛化收益不足撤回；原内核保持 |
| P2 | target剩余full_pages gather仍覆盖1M容量 | 后续按设备total仅更新`[0,ceil(total/128))`压缩页 | 已沿QLI/C1/C2/CED消费者确认边界；尚未实现 |
| P3 | 窗口历史搬运与mHC补齐工作 | 私有ring直接attention；复用现有mHC JIT的BM64几何 | 独立数值/Graph通过；组合八卡性能验收见后文 |

## 算子分析合同

同时报告有效数学 FLOPs 与实际补齐/重算 FLOPs，明确 FP16/BF16/INT8 峰值类型。
算术强度 `AI = 有效 FLOPs / GM bytes`，参考下界
`t >= max(FLOPs / 峰值算力, bytes / 可持续带宽)`；硬件规格峰值、实测可持续峰值
和当前算子达成值分别记录。不得将 AIV vector ratio 或 AIC MAC ratio 当成全芯片 MFU。

带宽与字节数必须对应同一存储层级：含 L2 命中的 GM issued 字节不能直接除以 HBM
峰值形成时间下界。MXFP4 另检查 Vector 解码指令吞吐与 UB bank conflict，不能只用
Cube/HBM 两项排除向量流水瓶颈。

GM 字节账包括权重、scale、激活、输出及权重解码的 FP16 panel workspace，并区分
唯一权重量、M tile 重读量、L2与HBM流量。`msprof op` 至少采集 PipeUtilization 与
Memory 对应计数，保留指标原名/单位及 actor 数；不同 pipe 可重叠，不把它们相加为
实际时长。不将未包含路由、量化、SwiGLU、传输、通信的 GEMM 时间称为完整 MoE 成本。

匹配 A/B 使用相同物理卡、数据、路由、缓存驱逐/热身、计时边界、Graph 模式和
重复次数。新旧动态库使用各自不可变路径与独立进程，避免已加载代码被重编译覆盖。
原始 trace、PMU CSV、JSON 与构建身份保存在忽略目录 `runs/decode-opt-20261106/`。

## 泛化与正确性门槛

- decode、medium、prefill 均属于性能验收范围。覆盖真实投影形状、M1/5/6/16/48、
  M128/512/2048及更大 prefill，routed GEMM覆盖均匀、专家共享、热点与空本地路由。
- 局部最优只在明确的 shape/资源条件下分派。大M保留已验证路径，不能用总体均值
  掩盖 prefill 回退；出现回退先定位再决定是否保留。
- 独立数值参考、完整 canary、非默认 stream、更新输入/权重/路由的 Graph replay。
  页表覆盖 dummy请求、跨页、窗口边界、1M附近、连续 replay与状态复用。
- 框架改动分别验证 paged-SWA 与私有窗口路径；保持请求状态与 KV 生命周期不变。
- 整模型以16K输入、B1–64实测 target+draft 单轮 forward 为主指标，同时检查接受率、
  输出 token、TTFT与吞吐。历史prefill冷输入TTFT保留作观测；当前按单算子无劣化验收，
  不再追加整模型统计复测。性能profiler与普通计时分开。
- 合成负载、局部算子和短模型回归分别报告；本轮不据此宣称任务质量或完整适配通过。

## 已完成的局部验收

Target 元数据测试覆盖容量512/16384/1048576、batch1/8/17、私有窗口与 paged
fallback，共54组CPU输入；1M容量、本地batch8的两条路径各9次更新输入NPU Graph
replay通过，输出地址稳定。真实私有窗口的7项回归通过，包含窗口搬运、accepted-prefix
提交和已有prefill缓存行为。

物理NPU0、1M页表容量、相同合成非连续物理页映射与混合前缀，交替运行旧/新私有
target元数据Graph；每次replay四次调用，预热4轮、计时10轮，设备event中位数如下。
更新请求及前缀后的页表、slot、长度与mask和旧实现逐位一致。这里只计元数据，
不包含attention、模型投影或DSpark完整forward，不能替代16K整模型收益。

| 本地batch | 原元数据 µs | 删除冗余翻译后 µs |
|---:|---:|---:|
| 1 | 402.58 | 323.48 |
| 8 | 1125.20 | 526.91 |
| 17 | 1616.07 | 708.95 |

Draft融合元数据的B8/block5/16K prefix匹配Graph中位数490.01→12.59 µs；
20组eager/Graph与三组真实attention对照通过，主代理使用完整独立库复测通过。
保留旧库自动fallback和显式开关，完整接口与不同容量/大block矩阵见
[页表合同](../deepseek_v4_1_kernels/docs/page_metadata.md)。

原生W8A8量化覆盖70组普通/batched输入与16组边界/Prepared验收；主代理使用
修正后的完整动态库在物理NPU0复测16组通过，包括更新输入与权重scale的Graph。
数值复核发现原AF和初版native均未覆盖的subnormal scale问题：存储FP16 scale
向下舍入后，归一化绝对值可能超过127.5，硬件INT8饱和会产生-128。独立参考要求
`[-127,127]`，两条路径均补充下界裁剪，30组构造边界及符号翻转replay通过。
修后M≤16相对冻结的旧AF量化Graph延迟改善1.049–1.305倍。当时默认AF路径的
裁剪初版使M512/2048量化中位延迟增加约5.84%/6.62%。随后重排已有UB缓冲，
分散向量操作数bank相位，消除了大M开销：49点交错AB/BA复测中M512/2048/4096
全部比冻结旧AF快约1.4%–2.5%。M2048/K5120的PMU task39.48→38.80 µs，
bankgroup冲突9.05%→3.07%，GM流量相同。M48/K15360仍有+2.39%（约0.15 µs），
不能据大M结果宣称所有shape无回退。84组数值/Graph验收、G128/G256 subnormal
边界及主代理16组Prepared复核通过；当前不再以整模型TTFT作为算子性能门槛。
不能将量化加速比外推为完整GEMM或模型加速。GM读/写未变，改善来自短行向量与
同步流水；修正后的完整PMU见
[W8A8合同](../deepseek_v4_1_kernels/docs/w8a8.md#可选的原生-g256-短行量化)。

原生路径另外补充M>16的Rows32双缓冲：MTE2加载下一tile、Vector计算当前tile、
MTE3写出前一tile，并复用已失效的FP32输入区保存INT16 RNE结果。独立枚举32,640种
有限正BF16 absmax，其中19,198种具有有限FP16 scale；归一化最大值190，RNE均能
用INT16和FP16精确表示。主代理另枚举验证`absmax/127`与原生FP32乘倒数的存储
FP16 scale完全一致；没有改scale精度或对称饱和语义。

当时原生候选保留短行内核，G256在所有M使用原生实现，接口无
batch上限。大M的独立测试分别覆盖驻留输入多次Graph与512 MiB驱逐后单次Graph。
双端canary保持512B对齐：初期32B偏移引起额外GM事务的性能数据已弃用，不能替代
生产对齐结果。热L2的49点相对冻结AF延迟比0.8295–0.9933，中位0.882；冷输入
收益较小，B8/M4096、M8192分别约快2.4%、3.3%，B8/M2048约+0.12%接近测量波动。
不将热L2收益外推为完整prefill收益，也不保留曾使M17/K4096回退9.5%的Rows16
资源分派试验。完整数值/Graph、冷/热及PMU边界见W8A8合同。

最终完整组合库由主代理在物理NPU0复验：79组原生量化（M1–8192、B1/3/8/41/65，
含subnormal与RNE ties）、16组量化/Prepared GEMM、21组页表与接口检查、3组真实
DraftAttention对照全部通过，均含Graph或相应接口拒绝检查；target/draft的真实
context最后页及ratio1/2独立参考Graph再次通过。CPU检查5项通过、1项NPU开关项
跳过；该NPU元数据测试此前18次变更输入replay已单独通过。

64槽准入回归先预热64条独立16K前缀，启动56条请求（每DP七条），再提交最后8条。
原代码加阈值修复的基线中，最后八条在提交约1.429 s后开始，早于任一首批请求完成。
因此问题是refill策略与每DP八槽容量的组合，不是KV分配失败；不能用增大到72槽
掩盖默认容量下的准入问题。组合候选使用64槽的相同回归也通过，最后八条约
1.432 s开始输出，早于任一首批请求完成；最终`native_graph`候选为1.398 s，同样通过。

Routed GEMM实测production保守容量使用BM128/BN256；不能用精确专家上界选择的
BM16代替。decode均匀路由PMU显示AIV vector约87.6%、Cube约17.9%，实际16行补齐
使有效/padded FLOPs只有37.5%。约5.19 GB issued GM流量大部分来自L2命中的FP16
panel，不能作为HBM流量。布局、packet、microtile与BM切换四个候选均未达到
decode及prefill共同门槛，已撤回。字节账、完整PMU与拒绝边界见
[Routed GEMM分析](../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md#2026-11-0616k-decode-后续算子分析)。

## 匹配八卡基线与整模型验收进度

以提交`34673cb`的独立worktree和原不可变动态库运行基线，仅加入准入阈值1。
固定seed171164994，物理NPU0–7，DP8/EP8、64槽、Graph、1M context及上述功能均开启。
每点独立16K输入、512输出token，1轮预热及3轮计时；排除prefill与尾部ragged批次，
按相同`forward_ct`配对所有活动DP，并限制每条请求prefix在16400–16640。
先逐rank相加target+draft，再对rank取max，最后按轮平均；target/draft各自的rank max
可能来自不同rank，因此两列均值不保证恰好相加等于forward列。零retraction。

| 全局请求batch | target verify ms | draft ms | target+draft ms |
|---:|---:|---:|---:|
| 1 | 45.951 | 5.191 | 51.142 |
| 2 | 49.323 | 5.368 | 54.682 |
| 4 | 53.307 | 5.486 | 58.781 |
| 8 | 58.439 | 5.640 | 64.055 |
| 16 | 65.939 | 6.440 | 72.346 |
| 32 | 75.507 | 7.601 | 83.069 |
| 64 | 87.824 | 9.876 | 97.639 |

冷prefill每轮flush Radix cache，验证cached_tokens=0、完整输入长度及输出42。
4K/16K/32K的单请求中位TTFT分别0.587/1.795/3.434 s，八请求分别
1.758/4.398/7.946 s；启动、编译及首轮预热不计入。另采集B1/B64各八步完整
八rank硬件trace，并验证native GEMM归属与Graph覆盖。

首次整模型启动曾因其他进程占卡导致权重加载OOM；资源释放后已使用同一份
独立验收库重新启动，完成下面的匹配测试。启动/JIT时间不计入性能。
候选保持上述参数；相同自动KV规划策略得到max_total_num_tokens=2326656，
基线为2326784，相差一页128 token（约0.0055%），1M context和64请求槽均不变。
两侧原有native组件源码指纹一致，新增量化/页表组件及Python补丁单独记录。

### 第一版全原生量化的16K decode匹配结果

每点三轮，采用上文同forward_ct、prefix16400–16640及rank-local相加后取max的口径。
以下是未开启硬件profiler的设备event结果，单位ms；target/draft各列仍为独立rank max。
target verify沿用SGLang计时边界，包含合并在图尾的accept/commit；不再额外相加该尾段。

| 全局batch | target 旧→新 | draft 旧→新 | target+draft 旧→新 | 总延迟下降 |
|---:|---:|---:|---:|---:|
| 1 | 45.951→43.829 | 5.191→4.750 | 51.142→48.579 | 5.01% |
| 2 | 49.323→47.048 | 5.368→4.936 | 54.682→51.982 | 4.94% |
| 4 | 53.307→51.534 | 5.486→5.068 | 58.781→56.583 | 3.74% |
| 8 | 58.439→56.382 | 5.640→5.218 | 64.055→61.564 | 3.89% |
| 16 | 65.939→63.697 | 6.440→5.666 | 72.346→69.324 | 4.18% |
| 32 | 75.507→71.710 | 7.601→6.094 | 83.069→77.782 | 6.36% |
| 64 | 87.824→83.841 | 9.876→6.984 | 97.639→90.752 | 7.05% |

候选与基线输入token IDs完全相同；各508条请求（含预热）均为16384输入、512输出、
零缓存命中，输出共260096 token，均无abort/retraction。基线自身的重复greedy输出
已经不一致，DSpark接受长度有波动；这项既有质量边界未在本轮解决。tokens/s仅作辅助，
不能把接受率差异全部记为计算加速，也不能据本性能回归宣称任务质量或跨batch一致性通过。

初轮冷prefill所有输出/缓存条件通过，但部分TTFT点升高；下文为已完成的
线程提交/批量提交复核记录，不能仅据此认定单算子回退。B1/B64八rank各八步
硬件profile已经完成，native GEMM与融合页表的归属/覆盖检查通过。

B64 profile八rank平均task累计时间：target Index由8次/2.309 ms降到6次/0.044 ms，
draft的2次/2.263 ms Index被1次/0.016 ms融合元数据核替代；target量化2.499→1.735 ms。
这些是有重叠的任务占用，不相加作为forward分解。Routed GEMM仍约30 ms/target，
且路由内容及profiler扰动使其采样有波动，不将该项差异归因于未改动的kernel。
新页表位于draft首个Torch静态任务之前，Model ID为UINT32_MAX；分析器已按实际
native前缀归回draft，并检查每rank八次全部覆盖，新增CPU回归通过。

### 历史：按执行方式分派的修正（现已删除）

本节保留既有性能数据的原始配置身份；当前入口统一Ascend C，不再提供该分派。

冻结基线在同机重启后，以4K/16K/32K、B1/B8各五轮重新测prefill，并分别记录
线程提交与单次批量提交。全原生路径尚不能通过eager prefill性能门槛；因此新增
`native_graph`：eager保持AF，Graph捕获选择原生，replay沿用捕获的节点。
原生接口本身仍支持全部M/B，不通过batch阈值截断prefill能力。三种Rows入口在
捕获线程提前用小缓冲预热，不把首次模块注册移入capture。
主代理16组数值/Prepared/变更输入Graph再次通过，确认预绑定对象也正确选择执行路径。
该修正使用同一组合库、同一seed及上文全部配置，B1–64各一轮预热、三轮计时，
所有请求均冷输入16K、输出512 token。未开启硬件profiler的结果如下，单位ms：

| 全局batch | target 旧→新 | draft 旧→新 | target+draft 旧→新 | 总延迟下降 |
|---:|---:|---:|---:|---:|
| 1 | 45.951→43.722 | 5.191→4.719 | 51.142→48.442 | 5.28% |
| 2 | 49.323→46.899 | 5.368→4.864 | 54.682→51.739 | 5.38% |
| 4 | 53.307→51.079 | 5.486→4.986 | 58.781→56.043 | 4.66% |
| 8 | 58.439→55.048 | 5.640→5.104 | 64.055→60.121 | 6.14% |
| 16 | 65.939→63.986 | 6.440→5.590 | 72.346→69.548 | 3.87% |
| 32 | 75.507→71.916 | 7.601→6.058 | 83.069→77.939 | 6.18% |
| 64 | 87.824→83.611 | 9.876→6.906 | 97.639→90.473 | 7.34% |

这张表只验收单轮forward。B1实际稳定吞吐为56.623→54.066 token/s（−4.52%），
同时全请求draft接受率为38.55%→33.22%；B64为1830.756→1973.489 token/s
（+7.80%），接受率38.75%→39.10%。基线本身的重复输出已不一致，实际路由也未
逐step固定；既不能将吞吐变化全部归为算子收益，也不能据forward下降宣称所有batch
的最终生成速度提高。输出与接受率问题继续单独列为未验收边界。

五轮prefill在decode和profiler之前完成，每点另有一轮预热。对照为同机重新启动的
冻结基线，各轮flush Radix并检查零cached token、完整输入与输出42。下表为冷TTFT
中位数，单位秒；百分比为新相对旧的延迟变化，正值表示回退。

| 输入/全局batch | 线程提交旧→新 | 变化 | 批量HTTP旧→新 | 变化 |
|---|---:|---:|---:|---:|
| 4K/B1 | 0.5778→0.5671 | −1.85% | 0.5707→0.6016 | +5.42% |
| 4K/B8 | 1.6425→1.7576 | +7.00% | 1.6407→1.2864 | −21.59% |
| 16K/B1 | 1.7847→1.7700 | −0.82% | 1.7802→1.7963 | +0.90% |
| 16K/B8 | 4.4016→4.4304 | +0.65% | 4.8577→4.8795 | +0.45% |
| 32K/B1 | 3.4192→3.4110 | −0.24% | 3.4081→3.3983 | −0.29% |
| 32K/B8 | 8.0854→7.9739 | −1.38% | 9.2944→8.2936 | −10.77% |

历史整模型TTFT矩阵有升高点，当时默认量化backend保持AF。特别是4K/B8线程提交
仍有+7.00%，4K/B1批量提交有+5.42%，不能用其他点的收益抵消。多请求样本有明显
离散：4K/B8批量提交基线为1.2843/1.4090/1.6429/1.6594/1.6407 s，候选为
1.7732/1.2864/1.2862/1.6548/1.2840 s；仅凭这些样本不能认定调度或kernel是原因。
上述TTFT差异不作为当前单算子验收的阻塞项，也不据此宣称完整模型prefill加速。

原始基线、全原生尝试和最终分派候选分别保存在本地
`runs/decode-opt-20261106/e2e-baseline/`、`e2e-candidate/`与`e2e-native-graph/`；
五轮prefill新基线在`e2e-baseline-refresh/`，可重跑流程为`run_e2e.py`。
最终候选与基线各508条请求、260096个输出token，输入IDs相同，全部冷输入16K、
输出512、零retraction/abort。计算源码与不可变库SHA256核对通过，构建未覆盖运行库。
这仍不构成任务质量或跨batch数值验收；冻结基线重复输出不一致的边界保留。

最终候选B1/B64的全部八rank各八个完整step均通过Graph归属检查，每rank的688次
routed GEMM与8次融合draft元数据全部覆盖，target/draft量化任务均为原生入口。
B64八rank平均task占用：target Index 2.309→0.045 ms，draft Index 2.263 ms被
0.0156 ms融合核替代，target量化2.499→1.738 ms。routed GEMM为27.569→31.156 ms，
源码未改且实际路由/profiler扰动有差异，不能据此认定kernel回退或把其他项收益
简单相加为forward改善。完整16K/B8冷prefill的八rank trace确认量化均为AF入口，
没有原生量化任务。新旧prefill部分rank的任务数不同（650或772次），不把任务总时长
当作shape匹配的算子加速比。原始样本与审计分别保存在
`matched-summary-native-graph.json`和`final-validation-native-graph.json`。

## 私有窗口与 mHC 后续优化

本阶段不再修改 grouped GEMM。先判断工作是否可消除、现有 kernel 是否可复用：
窗口历史搬运由框架移除；mHC 只调整已有 JIT kernel 的几何，没有新增 native kernel。

`DSV41_DIRECT_REQUEST_WINDOW=1` 允许固定宽度 decode/verify 通过绝对逻辑页表
直接读取请求 BF16 ring。容量256行可同时容纳128行历史与6行 tentative query，
每个 query 仍只读取自己的128行因果窗口。未接受的未来行可以留在物理 ring，
但不进入已提交前缀；下一轮先覆写全部 live query，压缩 KV 的提交规则不变。
长/变长 prefill、显式 floor 或查询跨度超过空闲 ring 空间时保留 staged fallback。
默认关闭该开关，保留原 pending/accepted commit，先验收消除历史 gather/scatter。

物理 NPU1 的46组实际 WindowAttention/PositionQuant 验证覆盖页边界、1M附近、
连续拒绝、混合接受、slot复用、非默认stream、变更输入Graph与prefill→Graph；
staged/direct attention 输出逐位一致，独立字典KV与CPU attention参考通过。
主代理在物理NPU0复验H16及实际DP8/TP1的H64补强生产测试通过，dummy保持长度6、接受数0，
保留请求0的ring不被写入，私有dummy state与输出检查通过，地址/canary保持稳定。
同卡局部本地B8、每请求6行、40层的搬运Graph从2.79410降至0.347983 ms，
避免每rank每轮160MiB历史读写；该数值不含attention或完整模型，不代表端到端收益。
旧scatter的PMU为52.46µs、AIV scalar 99.22%、vector 0.056%，反映索引扫描/标量
开销；逻辑GM→UB与UB→GM各1MiB，主存计数含L2。直接移除该工作优于为它新增kernel。

私有窗口的prefill与普通decode也跳过随后会被窗口prepare覆盖的paged-SWA翻译；
paged fallback保持原路径。真实backend的prefill回归禁止访问该翻译方法，物理NPU0
通过；已有7项窗口测试和54组元数据输入回归通过。

`DSV41_MHC_PROJECT_BM64=1` 在M9..64复用BM64，其他M保持原路径；必须在构造和
workspace分配前设置，默认关闭。K split与FP32累加顺序保持原值，ring按
`(stream,BM)`分别持有。M9..64逐行、M65/96及代表性prefill的投影/平方和相对
BM128逐位一致；主代理的8种shape、caller workspace和交替Graph复验通过。
实际M48、80个Fn地址轮换的Graph为24.173→18.930µs；Roofline PMU为
23.66→17.90µs。有效投影FP32 FLOPs不变，padding Cube FLOPs减半，issued GM字节
31.299→20.564MB，投影算术强度1.508→2.295 FLOP/issued byte；另计向量平方和约
1.966M有效FLOPs后，总算术强度1.570→2.390。GM计数包含L2，
不据此推算HBM带宽。完整合同见[mHC](../deepseek_v4_1_kernels/docs/mhc.md)。
降低R8 stats阈值未显示M48收益，R2 stats仍仅为实验，没有接入生产。

该阶段使用同一b742a8不可变native库、`native_graph`量化和seed171164994，
开启上述两个实验开关做组合八卡验收；与上一阶段`e2e-native-graph`比较。
原始记录在`runs/decode-opt-20261106/e2e-direct-ring/`；默认开关未推广。

### 本阶段八卡单轮结果

16K精确输入、512输出，一轮预热及三轮计时，沿用同`forward_ct`、完整local batch、
prefix16400–16640、逐rank相加后取max再按轮平均的口径。旧列是上一阶段
`e2e-native-graph`，不是最初基线。target包含已合并的accept/commit尾段，单位ms。

| 全局batch | target新 | draft新 | target+draft旧→新 | 本阶段延迟下降 |
|---:|---:|---:|---:|---:|
| 1 | 42.915 | 4.676 | 48.442→47.591 | 1.76% |
| 2 | 46.713 | 4.853 | 51.739→51.553 | 0.36% |
| 4 | 50.184 | 4.963 | 56.043→55.125 | 1.64% |
| 8 | 53.613 | 5.076 | 60.121→58.666 | 2.42% |
| 16 | 61.689 | 5.504 | 69.548→67.158 | 3.44% |
| 32 | 69.049 | 6.022 | 77.939→75.009 | 3.76% |
| 64 | 80.815 | 6.897 | 90.473→87.673 | 3.10% |

B64生成吞吐1973.489→2055.572 token/s，draft接受率39.10%→39.66%；
B1吞吐54.066→65.215 token/s，同时接受率33.22%→42.95%，所以不能把B1的
20.62%吞吐变化全部归因于仅1.76%的单轮计算改善。该限制对所有batch同样适用。
64槽准入再次通过，最后8条提交后约1.437s全部开始输出，早于首波任意请求完成。
自动KV容量为2326016 token，较上一版2326656少640 token（约0.0275%）；
两侧使用相同自动规划策略，1M context与64槽保持不变。

B1/B64各八rank、每rank八个完整step的硬件profile通过，原生routed GEMM与draft
元数据的Graph归属/覆盖均完整；计算源码与不可变native库指纹保持冻结。
八rank平均task占用中，target每轮80次历史CED复制从B1的0.8849ms、B64的2.8534ms
降至0；accepted commit复制仍保留。B64 target的80次mHC投影2.0093→1.5319ms，
draft的6次投影0.1453→0.1122ms。B1向量投影80次、1.0846→1.0875ms，符合小M策略
未变的预期。B64 target attention/Indexer总task为5.9468→5.8751ms，未见直接ring
引起明显attention回退。这些任务存在重叠，不能相加当作完整forward的延迟分解。
未改动的通信与routed GEMM的采样task分别增加约0.362/0.353ms，实际路由内容及
profiler时序有差异，不将这些变化归因为未改动的kernel。冷16K/B8 prefill的八rank
trace均为AF量化入口，`native_graph`的eager分派保持正确。

### Prefill 冻结框架对照

为区分上一版历史样本与本阶段差异，另起独立源码副本，只还原本阶段的
`dsv41_attention.py`、`dsv41_window.py`、`ops/mhc.py`，其他Python计算源码与候选
相同，导入路径在启动前检查，全部文件指纹保留。物理NPU0–7、同一native库、
`native_graph`、seed、64槽、1M context与功能开关一致，OPENBLAS=1、OMP=4。
对照未启用direct ring/BM64；每点一轮预热及五轮冷输入计时，启动/JIT不计入。
两侧各324条prefill请求的完整输入、零缓存命中、输出42和零retraction检查通过。
下面为TTFT中位数，单位秒，正百分比表示候选回退。

| 输入/全局batch | 线程提交对照→候选 | 变化 | 批量HTTP对照→候选 | 变化 |
|---|---:|---:|---:|---:|
| 4K/B1 | 0.5828→0.5720 | −1.86% | 0.5779→0.5959 | +3.10% |
| 4K/B8 | 1.6828→1.6688 | −0.83% | 1.7974→1.2951 | −27.95% |
| 16K/B1 | 1.8211→1.7843 | −2.02% | 1.8076→1.8417 | +1.88% |
| 16K/B8 | 4.4331→4.4169 | −0.37% | 5.2377→4.9651 | −5.20% |
| 32K/B1 | 3.4577→3.4341 | −0.68% | 3.4113→3.4572 | +1.34% |
| 32K/B8 | 8.1261→8.0421 | −1.03% | 8.3427→8.3147 | −0.34% |

线程协议六点均改善，批量协议有三个单请求TTFT升高点；这些是历史观测，
不能仅凭HTTP TTFT将差异定位到某个kernel。按最新要求，不再追加整模型统计测试。
M≥65的mHC策略及带floor/变长prefill的staged窗口保留原计算路径，但这不替代
整模型性能结论。当前采用单算子验收口径，量化已统一AF；两个实验开关仍默认关闭。
对照自动KV容量2326272，候选2326016，差256 token（约0.011%），两侧自动规划
策略、1M context与64槽相同。原始样本及身份审计在
`runs/hotops-20261106/framework-prefill-control/`与`framework-final.json`。
候选与对照服务均已停止，物理NPU0–7无残留测试进程。

## 后续线索

Target压缩表可继续缩减更新范围：ratio1所需逻辑页为`[0,ceil(total/128))`，
ratio2的`ceil(floor(total/2)/64)`不超过它。QLI打分前仍读取完整可见历史，
因此不能只更新SWA尾部或事后selected页。CED尾部与encoder replay仍沿用完整
历史长度。target dummy的total=6、压缩长度6/3，QLI会读首个逻辑页；后续融合核
必须将dummy实际使用的页显式写0，不能保留上次真实请求映射。当前仅完成消费者
边界分析，未引入这一后续实现，不计为已完成优化。

## 构建与启用

当前服务量化和GEMM统一使用AF，不设后端选择开关；页表默认为按库能力自动启用。
native库不再需要w8a8组件。首次构建独立完整库，后续同目录可按组件增量发布；已有进程
保持其加载的不可变版本，切换版本需要重启。以下命令从仓库根目录执行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.native \
  --output runs/dsv41-native-optimized --jobs 2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
DSV41_NATIVE_DIR="$PWD/runs/dsv41-native-optimized" \
DSV41_DRAFT_PAGE_METADATA_NATIVE=1 \
DSV41_DIRECT_REQUEST_WINDOW=1 DSV41_MHC_PROJECT_BM64=1 \
  bash scripts/serve_dsv41_8npu.sh
```

本轮组合库、各组件与源码指纹记录在本地
`runs/decode-opt-20261106/combined-native/manifest.json`；Graph/eager分派、decode性能与
准入验证完成，prefill性能按上述单算子证据报告。统一入口后未追加模型实测；测试服务已停止。
