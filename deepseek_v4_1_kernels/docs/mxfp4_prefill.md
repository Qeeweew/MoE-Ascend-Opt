# 910B 流式 MXFP4 prefill MoE

激活留在 NPU，只传本次路由中出现的压缩专家。CPU 仍保存 NR8/K32 的 4-bit
权重及每32元素一个字节的 scale，不增加完整主机权重副本，不修改 decode/verify Graph。
接口为 `runtime/mxfp4_prefill.py::StreamedMXFP4MoE`；设备原语位于 `ops/mxfp4_prefill.py`。

## 数值与布局

E2M1 的3位幅值编码为 `a=2e+m`。指数为0时数值为 `m/2`，其余为
`2^(e-1)*(1+m/2)`，得到 `0, 1/2, 1, 3/2, 2, 3, 4, 6`。
双倍幅值相邻增量在编码4、6处改变，因此
`mag2=a+max(a-4,0)+2*max(a-6,0)`。

910B 直接 `Cast(int4b_t → half)` 得到有符号整数 `q∈[-8,7]`。
FP4 使用符号幅值，所以 `negative=(q<0)`、`a=q+8*negative`，不能使用 `abs(q)`。
在 FP16 中精确计算 `mag2` 并恢复符号，再转 FP32。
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
CPU与native都检查packed ABI3，避免旧扩展和新解码库混用。

每个专家一次 kernel 解码全部 NUMA shards，输出 BF16 gate/up `[2I,H]`、down `[H,I]`。
激活为 BF16，gate 仅上限 clamp、up 对称 clamp，FP32 SiLU 后舍入 BF16；
两次 BF16 GEMM 后按路由权重累计到 FP32 输出，最后舍入 BF16。
这与 CPU group-32 INT8 激活量化路径有数值差异，不能要求两者逐位一致。

## 流水线与内存

全模型各层共享一套 workspace：3个 pinned host slot、3个 packed device slot、
2组 BF16 专家权重，以及最多1024路由行的 gather/GEMM/activation scratch。
CPU producer 复用原4 NUMA×20 worker重排活跃专家。每专家的gather、两次GEMM、
activation和scatter由`nanovllm.mxfp4_prefill_expert`一次C++调用提交，减少Python往返。
该桥接仍调用本目录独立Ascend C原语和Torch-NPU GEMM，并在每次raw launch前刷新Torch
host task queue；不缓存NoWait句柄。独立 H2D、AIV decode、Cube compute
stream 通过事件保护 slot 复用，不同步整个设备，不传回 hidden states。
只回读 expert counts 和有效性标记（384专家约1.5KB），稳定排序与路由排列保留在 NPU。
重复专家 slot 全部计入贡献；同一专家跨 tile 只传一次。异常返回前等待 producer 退出。

H=5120、I=2304、tile=1024 时，共享 device workspace 为222.29 MiB，pinned 为53.79 MiB。
另有当次请求的 FP32 `[M,H]` 输出（32K时640 MiB），随调用释放；不按层常驻。
没有 `[M,topk,H]` 激活展开，也没有全模型 BF16 专家缓存。

pinned ring 使用匿名mmap，对每段VMA执行MPOL_BIND并首次写入后注册为pinned；
启动时抽样核实页归属。通过ACL解析可见设备的物理卡号，再查询拓扑近端NUMA，
不假定逻辑设备0对应NUMA0。`DSV41_NPU_PREFILL_NUMA_NODE=auto`默认自动选择，
也可显式指定节点；这不改变主机模型权重的NUMA放置或CPU计算worker绑核。
仅两个流水线协调线程在调用者允许的CPU范围内使用目标节点亲和性。
固定地址的注册缓冲在所有DMA完成后才解除注册；不在forward重新分配ring。

## 32K部署显存

32K时单份Q、attention输出和wo_a布局副本各2 GiB，会在attention阶段同时存活，
另有mHC残差等活跃张量。全模型临时显存按各阶段峰值与实际生命周期规划，不按层累加；
它明显大于上述MoE专用workspace。启动脚本使用`mem_fraction_static=0.65`，
并启用`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`，为eager临时分配和Graph留出空间，
同时减少大块内存在不同shape/stream之间复用时的碎片。decode/verify Graph保持开启。

## 独立验证与性能

```bash
python -m deepseek_v4_1_kernels.build --components mxfp4_prefill \
  --output deepseek_v4_1_kernels/build/mxfp4-prefill-repack --jobs 1
ASCEND_RT_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 \
  PYTHONPATH=Int8-gemm/build/mxfp4_prefill_submit/lib:. \
  python -m deepseek_v4_1_kernels.tests.operators.test_mxfp4_prefill \
  --model /mnt/models/DeepSeek-V4.1-Flash-1017
```

测试使用独立指数/尾数参考，覆盖所有16种 nibble、E=0..254、signed zero、溢出、
4 NUMA shards、非完整 K tile、M=0/1/6/8/33/129/1025、重复 slot/padding、ring 复用、
跨 engine 共享 workspace、错误输入，以及更新输入/权重后的 decoder 与完整计算原语 Graph。
流式调度本身只用于 eager prefill；decode/verify 继续使用既有 CPU callback Graph。
`Int8-gemm/test/test_mxfp4_sglang.py --library <新CPU扩展.so> --npu-prefill`
已验证真实加载hook、行数/模式切换与CPU Graph fallback；原NPU桥接和W4算子全套回归通过。

2026-10-27，物理NPU5（910B3，pinned NUMA0）、H5120/I2304、384专家/top6
均匀路由且全部激活，CPU TP4×20共80计算worker，协调线程允许CPU0–23，
预热后5次中位数，无profiler：

| 输入 token | NPU ms | CPU ms | CPU/NPU | 有效压缩权重 GB/s |
|---:|---:|---:|---:|---:|
| 8192 | 343.22 | 876.65 | 2.55× | 21.03 |
| 32768 | 386.90 | 3546.21 | 9.17× | 18.66 |

NPU计时包括路由准备、CPU压缩panel重排及连续写入、H2D、解码、GEMM、SiLU和规约。
CPU包括输入转换/量化、路由、计算和NUMA规约，未计CPU桥接的激活D2H/结果H2D。
两者均不含加载checkpoint时的首次CPU格式repack。路由为合成均匀分布，不能外推真实请求分布。

## 32K与活跃专家数

仅重排和传输当前层、当前chunk的路由并集中count>0的专家。每个活跃专家的完整
gate/up/down压缩权重和scale只传一次，1024路由行的计算分块复用已解码权重；
下一个chunk重新统计并传输，当前没有跨chunk的常驻专家缓存。激活始终留在NPU。

32K、top6并不表示整个chunk只需6个专家；不同token的路由并集可能覆盖几乎全部专家。
前述server技术文本每层命中354–380 / 384，平均370.86，即全专家权重payload的96.58%；
重复note文本仅命中41–150 / 384。未命中的专家不进行重排、H2D或GEMM。

2026-10-27独立MoE对照：始终保留384个CPU专家，只改变路由并集为64或384；
M32768/H5120/I2304/top6，共196608条路由，每种情况计算量相同。
物理NPU0、pinned NUMA6、CPU TP4×20共80 worker、tile1024、expandable segments开启，
预热后各3次中位数，无profiler：

| 活跃 / 专家池 | 每层压缩权重H2D payload | NPU ms | 整个MoE有效TFLOPS |
|---:|---:|---:|---:|
| 64 / 384 | 1.121 GiB | 117.94 | 117.99 |
| 384 / 384 | 6.724 GiB | 423.27 | 32.88 |

TFLOPS按6×M×topk×H×I、FMA=2计算；耗时包含路由、CPU重排、H2D、解码、GEMM、
SiLU和规约。这是合成round-robin路由的单层MoE测量，整模型结果见部署指南。
可用`benchmarks/mxfp4_prefill.py --tokens 32768 --experts 384 --active-experts 64 384 --repeats 3`
复测，CPU专家池大小保持不变；原始报告放忽略的`runs/`。

### 流水线的实测边界

CPU先在普通内存完成压缩panel，再连续写入pinned ring，避免细碎写入降低H2D带宽。
同卡设备任务计时中，384个专家的H2D合计约294 ms，即24.6 GB/s。
仅采集ACL设备任务的8K测量中，decode与H2D重叠48.57 / 110.29 ms（44.0%），
GEMM与H2D重叠16.65 / 19.37 ms（86.0%），H2D任务之间仍有68.98 ms空隙。
当前主机提交与设备传输尚未充分重叠；三个stream本身不代表完全隐藏传输开销。
profile会增加开销，不能将这些任务时长与上表无profiler的整体耗时直接相减。

显式NUMA页归属对照见[NUMA/H2D](../../docs/numa_read_bandwidth.md)：
物理NPU0的近端为NUMA6，NPU5为NUMA0；本地页比不同远端页约快6–32%。
保守NPU/CPU切换阈值为8192行，启动脚本默认32K chunk；CED尾部继续CPU。
32K已通过整模型23项HTTP回归，包括32769-token跨块与冷/热缓存输出一致。
相同32K chunk/CED/CPU预算、零缓存命中的同进程对照，CPU/NPU TTFT中位数为
102.61/38.85 s（每臂3次、已预热），实测2.64倍加速。
完整任务质量、更大chunk和GEMM峰值利用率仍未验收。部署见[指南](../../docs/deepseek_v41.md)。

重测入口为 `benchmarks/mxfp4_prefill.py`，路由分布、token数和tile均显式报告；
原始数据写入忽略的 `runs/mxfp4_prefill/`。
