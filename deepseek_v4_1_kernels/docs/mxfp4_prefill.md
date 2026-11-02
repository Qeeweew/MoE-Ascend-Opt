# 910B 流式 MXFP4 prefill MoE

激活留在 NPU，只传本次路由中出现的压缩专家。CPU 仍保存 NR8/K32 的 4-bit
权重及每32元素一个字节的 scale，不增加完整主机权重副本，不修改 decode/verify Graph。
接口为 `runtime/mxfp4_prefill.py::StreamedMXFP4MoE`；设备原语位于 `ops/mxfp4_prefill.py`。

## 数值与布局

E2M1 的3位幅值编码为 `a=2e+m`。指数为0时数值为 `m/2`，其余为
`2^(e-1)*(1+m/2)`，得到 `0, 1/2, 1, 3/2, 2, 3, 4, 6`。
双倍幅值相邻增量在编码4、6处改变，因此
`mag2=a+max(a-4,0)+2*max(a-6,0)`。

CPU 导出时将符号幅值 nibble 无损转换为有符号 rank：正幅值编码为0..7，
负幅值编码为−1..−7，−8专门保存负零。CPU 驻留的 SDOT 权重布局和编码不变。
910B 直接 `Cast(int4b_t → half)` 后，对 FP16 位模式执行
`bits += max(abs_bits - 0x4400, 0)`，将 rank 5/6/7 映射为双倍 E2M1 幅值6/8/12；
负数使用相同修正，rank −8单独恢复为负零，随后转 FP32。
CPU 驻留 scale 的编码为 `c=ROR8(E+22,1)`。预取阶段以NEON恢复指数并写成
单字节 `uint8(E-1)`；设备只需Cast和移位构造 `2^(E-128)` 的IEEE FP32位模式。
相乘后舍入为 BF16；E=0/1 用次正规位模式，E=255 在 CPU 加载时拒绝。
没有 FP4/scale 数值 LUT，也不再执行权重布局和scale索引Gather；scale使用Brcb广播。

CPU producer 复用原NUMA worker把NR8/K32重排为紧凑的8×1024 tile。
tile内按行存放相邻nibble对和scale；末尾不足1024列的tile只存实际列，不补齐存储。
所有CPU权重保持原SDOT布局。worker先在复用的普通内存scratch中完成一个压缩panel，
再以连续memcpy写入既有pinned ring，提前于该专家H2D/GEMM执行。
禁止将nibble shuffle的16字节写入和scale的单字节写入直接散布到pinned ring。
H=5120时每worker最多21.25 KiB，80 worker合计1.66 MiB，按历史最大panel复用，
不随专家数或模型层数增长；没有新增常驻模型副本。进入NPU路径后统一采用此布局。
CPU与native都检查packed ABI4，避免旧扩展和新解码库混用。

每个专家一次 kernel 解码全部 NUMA shards，输出 BF16 gate/up `[2I,H]`、down `[H,I]`。
设备内部使用两组压缩输入/BF16输出 tile，分别按搬入和写回完成事件管理生命周期；
解码与下一 tile 的搬入、上一 tile 的写回重叠。尾 tile 只处理实际元素，不在 UB 补齐K。
激活为 BF16，gate 仅上限 clamp、up 对称 clamp，FP32 SiLU 后舍入 BF16；
两次 BF16 GEMM 后按路由权重累计到 FP32 输出，最后舍入 BF16。
这与 CPU group-32 INT8 激活量化路径有数值差异，不能要求两者逐位一致。

## 流水线与内存

全模型各层共享一套 workspace：8个 pinned host slot、8个 packed device slot、
2组 BF16 专家权重，以及最多1024路由行的 gather/GEMM/activation scratch。
CPU producer 复用原4 NUMA×20 worker重排活跃专家。每专家的gather、两次GEMM、
activation和scatter由`dsv41.mxfp4_prefill_expert`一次C++调用提交，减少Python往返。
该扩展直接链接本目录Ascend C原语和Torch-NPU GEMM，并在每次raw launch前刷新Torch
host task queue；不缓存NoWait句柄。独立 H2D、AIV decode、Cube compute
stream 通过事件保护 slot 复用，不同步整个设备，不传回 hidden states。
SGLang大块prefill使用融合Router的counts和紧凑分桶，只回读counts（384专家共1536字节），
不再执行Torch stable sort。显式ids/weights的独立入口保留有效性检查和排序。
重复专家 slot 全部计入贡献；同一专家跨 tile 只传一次。异常返回前等待 producer 退出。

H=5120、I=2304、tile=1024 时，共享 device workspace 为311.94 MiB，pinned 为143.44 MiB。
传输槽位通过 `DSV41_NPU_PREFILL_TRANSFER_SLOTS` 在启动时设置，默认8，最少2；
BF16展开权重仍仅两组。旧3-slot配置分别为222.29和53.79 MiB。
另有当次请求的 FP32 `[M,H]` 输出（32K时640 MiB），随调用释放；不按层常驻。
没有 `[M,topk,H]` 激活展开，也没有全模型 BF16 专家缓存。

pinned ring 使用匿名mmap，对每段VMA执行MPOL_BIND并首次写入后注册为pinned；
启动时抽样核实页归属。通过ACL解析可见设备的物理卡号，再查询拓扑近端NUMA，
不假定逻辑设备0对应NUMA0。`DSV41_NPU_PREFILL_NUMA_NODE=auto`默认自动选择，
也可显式指定节点；这不改变主机模型权重的NUMA放置或CPU计算worker绑核。
仅两个流水线协调线程在调用者允许的CPU范围内使用目标节点亲和性。
固定地址的注册缓冲在所有DMA完成后才解除注册；不在forward重新分配ring。

## 32K部署显存

32K时单份Q、attention输出各2 GiB；wo_a现直接读取token-major输入及checkpoint权重，
已消除旧einsum的2 GiB布局副本，只分配512 MiB输出。另有mHC残差等活跃张量。
全模型临时显存按各阶段峰值与实际生命周期规划，不按层累加；它明显大于上述MoE专用workspace。
启动脚本使用`mem_fraction_static=0.60`，为eager临时分配和Graph留出空间；
保持`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`及decode/verify Graph开启。
0.65仍会在连续32K请求触发allocator回收重试，0.60的连续/跨块复测结果见文末。

## 验证与性能

```bash
python -m deepseek_v4_1_kernels.build --jobs 2
PYTHONPATH=Int8-gemm/build/lib:moe_ascend_npu:.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case mxfp4_prefill router_moe --physical 0
```

独立参考覆盖16种nibble、E=0..254、signed zero/溢出、4 NUMA分片、部分K tile、
M0/1/6/8/33/129/1025、重复专家slot、padding、跨tile累加、非默认stream、
共享workspace及跨engine排队。解码和完整原语支持更新输入/权重的Graph replay；
流式调度用于eager prefill，decode/verify保留CPU callback Graph。
SGLang loader/选择器检查含CPU TP1/2/4/8、小行数/CED后备及Graph捕获/replay。

### 32K供给瓶颈与槽位深度

物理NPU0/910B3，CPU NUMA TP4×20，pinned NUMA6，H5120/I2304，
384专家池、top6、tile1024，无profiler，排除首次加载/repack。
三槽位使CPU producer频繁等待H2D回收：device packed slot还受decode和两组BF16
权重的compute依赖约束。增加的是压缩传输lookahead，展开权重仍仅两组。

| 活跃专家并集 | 3槽位完整MoE | 8槽位完整MoE | 改善 |
|---|---:|---:|---:|
| 64 | 92.24 ms | 92.24 ms | 持平 |
| 384 | 408.35 ms | 315.28 ms | 耗时减少22.79% |

上述为均匀路由、预热后七次中位数。计时含完整融合路由、counts回读、CPU重排、
H2D、FP4解码、两次GEMM、activation/scatter及BF16输出。
384活跃时约44.14 TFLOPS、有效压缩payload 22.90 GB/s；它们包含传输，
不能当作Cube纯GEMM利用率或单独DMA带宽。历史同卡纯H2D为23.80 GB/s，
7.219 GB payload对应约303 ms传输下界。

从已有trace恢复真实专家行数，使用合成压缩权重重放相同传输/GEMM负载。
第0/7层375/369活跃专家的3→8槽位中位数为391.06→304.08、391.33→302.83 ms；
第11层交错12次为399.28→307.92 ms，producer累计等待中位数205→35 ms。
输出逐位一致。该项是行数/负载重放，不是checkpoint数值重放。
CPU节点组0..3、4..7、0/2/4/6分别测试后保留原CPU默认放置和4×20预算。

```bash
python -m deepseek_v4_1_kernels.benchmarks.mxfp4_prefill \
  --tokens 32768 --active-experts 64 384 --repeats 7 --skip-cpu \
  --fused-routing --transfer-slots 8
```

### CMake / Torch-NPU 扩展重构回归（2026-10-28）

沿用上述32K单MoE工作负载和历史数据作参照。物理NPU0/910B3，384专家池、top6，
CPU内部NUMA TP4×20，pinned NUMA6，tile1024、8个传输槽；完整计时边界保持不变。
当前版本预热5次、取7次中位数；无profiler、不启动server。

| 活跃专家并集 | 重构前已有数据 | Torch-NPU扩展 |
|---|---:|---:|
| 64 | 92.24 ms | 92.76 ms |
| 384 | 315.28 ms | 313.32 ms |

两种负载差异均小于1%。384专家约44.41 TFLOPS，有效压缩payload为23.04 GB/s，
包含CPU重排、传输和路由等开销，不表示Cube纯GEMM利用率。
首轮仅预热一次时384专家样本从338.68连续下降至313.83 ms，因此补充显式预热后再报告稳态。
原始数据位于本地忽略目录 `runs/refactor_20261028/`。

### 最近一次server验收

以下是统一库/接口重构前的性能版本记录；本轮重构通过离线构建和独立数值/Graph回归，
server保持关闭。固定32768-token技术文本、单请求、CED cut21，前21层全长、
后19层每层128行；mem_fraction_static=0.60，Graph/Radix/DSpark保留，
每次唯一cache_salt且无缓存命中。

普通请求三次TTFT为11.631/12.456/12.618 s，中位12.456 s；
同输入3-slot版本为13.635 s，改善8.65%。输出token `[22,1]`、文本`4`和
selected logprob与历史完全一致。两次轻量事件请求TTFT为12.274/11.567 s，
prefill主stream跨度均值11.6415 s，阶段如下，包含供给空隙和依赖等待：

| 当前prefill阶段 | 秒数 | 占比 |
|---|---:|---:|
| Routed MoE（路由、counts回读、暴露等待及输出转换） | 7.965 | 68.42% |
| mHC | 0.945 | 8.11% |
| 其余attention准备及wo_a/wo_b | 0.851 | 7.31% |
| CED后19层全部计算 | 0.652 | 5.60% |
| Attention QK/softmax/PV | 0.562 | 4.83% |
| Compressor / Indexer准备及QLI | 0.256 | 2.20% |
| Shared expert | 0.212 | 1.82% |
| Engram | 0.087 | 0.75% |
| RoPE（含inverse） | 0.081 | 0.70% |
| 其他 | 0.031 | 0.27% |

两次21层异步MoE跨度合计8.432/7.713 s，仅作辅助，不重复加进上表；
单层仍有约300/450 ms波动，独立MoE的22.79%收益不能当作TTFT收益。
两次采样allocator重试及OOM均为0。CPU TP=1/2/4/8、prefill选择、
小行数/CED/decode后备及CPU Graph replay回归通过。
原始HTTP、轻量事件及聚合数据在忽略目录 `runs/prefill_pipeline_20261028/`。

单层仍有约300/450 ms波动，独立MoE收益不能当作TTFT收益。
Level1及Python stack采样会显著扰动流水线，不用于普通请求延迟结论。
原始数据保留在忽略的 `runs/moe_direct_20261028/` 和
`runs/prefill_pipeline_20261028/`；不提交JSON/CSV/trace及临时hook。

## 融合路由接入（2026-10-28）

大块eager prefill从FP32 logits直接生成top-k、无bias归一化权重、counts和紧凑专家分桶，
替代原检查/scatter直方图/stable sort；CPU仅回读counts，专家GEMM消费native order。
分桶以DataCopyPad按实际字节拼接，专家之间无padding，保持原token/slot顺序。
独立plan的130项和普通Router的60项数值/Graph验证通过；真实压缩MoE与SGLang adapter
在M1/6/33/129/1025通过，禁用Torch sort时与旧排序入口输出逐位一致。

物理NPU0/910B3、随机logits/bias、含eager分配及counts回读的完整路由准备：
8K为9.288→1.446 ms，32K为38.776→2.204 ms（5次中位数，已修复decode冗余bias准备）。
这些是路由区间的独立测量；融合路由及RoPE的server复测见后文，
不能将本节独立结果代入上一节宣称新的TTFT。
上节路由准备0.709 s加top-k约0.051 s是此次直接优化范围，MoE暴露等待8.221 s未因此消失。
完整接口、算法、内存及测试范围见[融合路由](router.md)。

## RoPE优化接入（2026-10-28）

独立RoPE改为只搬尾64维、跨head复用FP32 trig、UB分块双缓冲；原地调用不再读取或写回
完整512维前缀。32K/H64/D512的原地forward从27.793降到1.735ms，inverse从28.613
降到1.711ms；另一次msprof设备task核对forward为27.780→1.707ms。
原132项、额外56项tile/8K/32K/32769/Graph和真实SGLang层串联通过。
这些是单算子对照；前文1.177s的RoPE占比属于改动前。
数值、接口及测量边界见[RoPE合同](position_quant.md)。
