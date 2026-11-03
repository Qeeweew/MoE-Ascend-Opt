# DeepSeek V4.1 decode：DSpark 与 CPU MoE

## 当前 W8A8 路径与 CPU 调度优化

2026-11-03，910B3 物理 NPU0/1（均邻接 NUMA6）、Kunpeng 920，模型 TP/EP=1，
CPU NUMA0–3各20 worker、CPU TP4，共80个计算 worker。主模型 dense 使用默认
W8A8 G256，draft/shared 使用 BF16；开启 CED、encoder replay、Radix，以及
target/draft Graph batch 1..8。请求按顺序测试，两个服务不同时运行推理负载。

官方 chat 编码、greedy、`ignore_eos=true`；单请求生成256 token，双请求各128 token。
每个配置一轮预热、两轮测量，下表为测量轮均值。CPU CSV 与 DSpark event 诊断均开启，
因此是带诊断的对照；不能直接视为无诊断服务的绝对性能。

| 请求 | 普通 decode token/s | 原 DSpark token/s | 调整后 DSpark token/s | 相对原 DSpark |
|---|---:|---:|---:|---:|
| CPU cache / bandwidth 解释 | 19.47 | 21.46 | 24.65 | +14.9% |
| 合并有序列表的 Python 代码 | 20.54 | 35.48 | 40.56 | +14.3% |
| prefill / decode 区别解释 | 20.29 | 20.55 | 23.68 | +15.2% |
| 前两个 prompt 双请求，总吞吐 | 未测 | 33.63 | 37.77 | +12.3% |

新旧 DSpark 对照的15个请求（含预热）、每版本3072个输出 token，token ID、文本、
verify 次数、正确 draft 数及接受直方图全部一致。这里只验证这些固定请求；
不代表完整任务质量、一般跨 batch 数值一致性或长上下文性能验收。

### 6-token target 的真实专家复用

每层36条路由平均激活约21.94–22.77个不同专家，为单 token 六个专家的3.66–3.79倍，
每个活跃专家平均接收约1.58–1.64行。一次验证有6行，不等于权重读取增加6倍，
也不等于六行全部复用同一组专家。

以 bandwidth 解释请求为例，层均值约22.15个专家，各层均值范围约15.80–30.90。
按活跃专家数统计，收到1/2/3/4/5/6行的比例分别约为
67.10% / 17.75% / 7.06% / 3.74% / 2.31% / 2.04%。
真实调用混合了不同 MR，均匀轮转路由的基准不能充分覆盖这种任务成本差异。

### 已修复的 gate/up 负载不均

原实现将 gate/up 按任务数量连续分给 worker，但每个任务的行数和列宽可以不同。
部分 worker 因而集中处理高复用专家，其他 worker 已经结束，却必须在 barrier 等待。
现在仅在 tile 行数或列宽不一致时交错分配；均匀 tile 保留连续读取。
不改变权重格式、量化、路由、数学运算或 CPU 规约顺序，没有 batch 上限。

独立合成验证：M=6、22个活跃专家，专家行数为`6,5,4,3`加18个`1`，
每个 token 的 top-k 内专家互不重复；384个专家的权重轮换访问，排除启动 repack。
原实现 worker 的 gate/up 平均约1.01 ms，最慢约2.92 ms，平均 barrier 等待约1.95 ms；
交错分配后最慢约1.09 ms，等待约0.08 ms。反序 A/B 的完整 CPU MoE 为
4.13–4.15 → 2.36–2.37 ms；DDRC 硬件读取约103 → 185 GB/s。
这是刻意构造的混合行数基准，其加速比不能外推真实服务。

真实 bandwidth 解释请求的 target CPU MoE 每层为2.679 → 2.206 ms，
有效权重带宽155.4 → 188.8 GB/s。单步设备 event 区间如下，包含 CPU callback 等待：

| 区间 | 原实现 ms | 调整后 ms |
|---|---:|---:|
| draft forward / proposal | 7.92 | 8.16 |
| target forward + folded verify/accept/commit | 135.10 | 116.42 |
| 整个 DSpark step | 143.06 | 124.62 |

draft 本轮略慢约0.25 ms，总体收益来自 target。folded accept/commit 已包含于 target
Graph，不能再单独加一次 verify 时间。CPU MoE 与 NPU shared MLP 有重叠，CPU 累计耗时
也不能与所有 NPU kernel 时间直接相加。

### 带宽、传输与输出波动

同机4×20、本地 first-touch、8 GiB 工作集的纯读约311.9 GB/s。
真实 target 调整后约189–192 GB/s 的有效权重带宽仍有距离；这个数按每个活跃专家
计一次压缩权重，包含完整 CPU MoE 时间，并非 DRAM 流量。
DDRC 32个控制器、无 multiplex、按约32 bytes/count交叉检查：解释请求中CPU专家所在
NUMA节点的 decode 墙钟读取约125.8 → 143.3 GB/s；分母包含 NPU 与等待，不能当成算子带宽。

独立 M=6、全部共享同一组6个专家时，完整 CPU MoE 约1.26 ms、有效权重带宽约90 GB/s，
本次调度调整基本不提速。更窄的 NR=4 微核、指令吞吐、缓存和同步仍需继续定位；
不能从有效字节带宽下降就认定 batch=6 已用满硬件算力。

原实现11个稳定 Graph step 的 trace 中，target/draft 所有设备侧 memcpy 平均合计约
0.94 ms/step，不到144 ms总延迟的1%；这是 MoE 显式拷贝的上界，还包含其他 Graph 拷贝。
不含 Engram 的直接 host-memory 读取。BF16输入、路由和FP32输出每层合计约184.6 KB，
decode 不传输专家权重。大量 `EVENT_WAIT` 是等待 CPU 计算，不能计作PCIe数据拷贝。

解释请求平均接受长度约3.08，代码请求约5.12，概念解释约2.98。
同样约143–144 ms的原始 step，接受长度不同就会产生约21与35 token/s的差异。
单次 SSE 返回的是接受的 token 块，收到1–6个 token 的停顿长度接近；
应同时看块间隔、每块 token 数和较长窗口的吞吐，不能按每个 SSE event 等于一个 token 计时。

### 诊断入口与验收

```bash
ASCEND_RT_VISIBLE_DEVICES=0 DSV41_PROFILE_DIR="$PWD/runs/dsv41_cpu_profile" \
  bash scripts/serve_dsv41_cpu_offload.sh

deepseek_v4_1_kernels/.venv/bin/python scripts/benchmark_dsv41_decode.py \
  --concurrency 1 --chat --prompt-offset 1 --tokens 256 --rounds 2 \
  --profile-prefix "$PWD/runs/dsv41_cpu_profile/cpu_moe" --dspark-profile \
  --output runs/dsv41_cpu_profile/http.json
```

`--dspark-profile`读取并清理上游诊断记录，输出 draft、target、整步延迟和接受分布；
CPU CSV 额外记录每专家路由行数直方图，报告保留每个 engine 的层级统计。
上游 observer 还可能记录 overlap scheduler 提前排入的收尾 step；
实际接受率与输出数量应以请求 meta counters 和流式 token 差为准。
原始 callback、每层CSV、DDRC、trace和逐请求审计保存在忽略的`runs/dspark_cpu_20261103/`。

新库通过 GEMM/repack、94个 CPU MoE 用例、真实 checkpoint CPU TP=1/2/4/8参考、
NPU FP16/BF16/FP32 eager与更新输入Graph replay、SGLang桥接及实际 shared/routed overlap
和padding测试；包级 cache policy、repack、W4A16与fused MoE回归也通过。
构建使用独立目录，新库按内容哈希原子发布，未覆盖已加载库。

## 进一步优化：权重预取与小行数量化

同日继续以上一轮负载均衡版本为基线，保持 NUMA0–3各20 worker、CPU TP4。
NR=4 微核原来只预取每个128-byte group的一条 cache line，但实际访问两条；
现在补齐第二条，并将 NR=4/8 的权重预取距离从1 KiB增至2 KiB。
不超过8行的输入量化在调用线程完成，减少线程池唤醒与等待；专家计算仍用全部80 worker。
权重格式、算术、CPU规约顺序和Graph接口不变。

### 同一物理 NPU、单服务驻留的端到端对照

物理NPU0顺序运行基线与本轮版本，保留W8A8、CED、Radix、encoder replay和
target/draft Graph batch 1..8，随机种子固定。沿用前述chat请求、greedy、
一轮预热加两轮测量；CPU CSV与DSpark诊断均开启。基线是上一轮负载均衡版本，
下表为本轮的增量收益，不能与前表不同运行时间的绝对数值混算。

| 请求 | 基线 token/s | 本轮 token/s | 增幅 |
|---|---:|---:|---:|
| CPU cache / bandwidth 解释 | 24.55 | 25.63 | 4.4% |
| 合并有序列表的 Python 代码 | 41.37 | 42.20 | 2.0% |
| prefill / decode 区别解释 | 24.37 | 24.54 | 0.7% |
| 前两个 prompt 双请求，总吞吐 | 38.22 | 39.81 | 4.2% |

0.7%的变化接近本次轮间波动，不能视为稳定收益；其余结果也只适用于这些固定请求。
每版本15个请求、3072个输出token，包含预热；实际非空token ID数组、文本、verify次数、
正确／提议draft数量及接受直方图逐项一致。

bandwidth解释请求的单步区间如下，target包含folded verify/accept/commit：

| 区间 | 基线 ms | 本轮 ms |
|---|---:|---:|
| draft forward / proposal | 7.57 | 7.25 |
| target forward + folded verify/accept/commit | 117.63 | 112.59 |
| 整个 DSpark step | 125.25 | 119.88 |

同一请求target CPU MoE层均值2.215 → 2.132 ms，有效权重带宽188.0 → 195.3 GB/s；
draft CPU MoE层均值1.139 → 1.066 ms。仍与纯读311.9 GB/s有距离。
接受长度保持约3.08；每次SSE仍可能只接受1–6个token，因此输出速度仍会波动。

首轮同时驻留两个大模型时，后启动服务的部分packed权重落到远端NUMA，
个别draft层CPU时间明显变长，掩盖了多数层的算子收益；该轮不用于上述性能结论。
重测改为同一NPU、单服务驻留。候选服务的4496个与packed arena大小相符的VMA中，
没有两节点各超过10页的混合落点；首轮候选有87个，原始`numa_maps`已留档。
这项检查用于排除明显落点干扰，不等同于对每个权重buffer的逐页归属验收。

### 独立算子与瓶颈判断

独立CPU测试使用H=5120、I=2304，target轮转384个专家，draft轮转128个专家。
按基线／候选／另一实验／基线顺序测量，每次7轮取中值；基线列为前后两次均值。
计时包含量化、路由、三个投影、激活与CPU规约，排除repack和NPU传输。

| 合成路由 | 基线 ms | 本轮 ms | 延迟下降 |
|---|---:|---:|---:|
| M=6、top-k=6，全部共享6个专家 | 1.2613 | 1.1863 | 5.9% |
| M=6、top-k=6，22个专家、混合行数 | 2.2358 | 2.1500 | 3.8% |
| draft M=5、top-k=3，8个专家、混合行数 | 1.1339 | 1.0407 | 8.2% |

target混合行数为`6,4,3,2,2,2,2`加15个`1`；draft为`5,3,2,1,1,1,1,1`。
每个token内top-k仍互异。全共享场景有效权重带宽约95 GB/s，混合场景约192 GB/s；
这里按活跃专家权重计一次有效字节，不能与DRAM实际流量等同。
PMU独立测量中，混合路由IPC约0.9、backend stall事件／cycles约0.68，
全共享约1.28／0.56，frontend stall约0.003，计数无multiplex。
backend stall不能直接归因于DRAM，但预取实测改善说明仍有延迟隐藏空间；
当前数据不足以声称batch=6已达到CPU计算峰值。

按同机80核纯SDOT实测峰值13.28 TOPS、纯读311.9 GB/s粗估，roofline拐点约
42.6 ops/byte。全部6行复用同一专家时，矩阵部分按FP4加单字节scale计算约
`2×6/(0.5+1/32)=22.6 ops/byte`，混合路由更低。
这个估算支持继续优化访存；实际还要承担FP4解码、分组scale、激活与同步，
不能用纯SDOT峰值推断当前微核的可达算力，也不能把低有效带宽直接称为compute-bound。

NR16宽微核、MR5/6专用宽微核与额外scale调度未带来足够的稳定增益，未接入。
显式2 MiB对齐的大页实验虽部分提速，RSS约6.80 → 9.45 GiB，未采用。
完整GEMM/repack、94个MoE用例、真实checkpoint TP1/2/4/8、NPU eager/Graph、
SGLang与shared/routed overlap及包级回归均通过。
原始数据保存在忽略的`runs/dspark_cpu_round2_20261103/`。

## 历史 BF16 路径对照（2026-10-28）

2026-10-28，本机顺序重启 A/B：物理 NPU0（910B3）、Kunpeng 920，模型 TP/EP=1，
CPU NUMA TP=4、节点0–3各20个计算worker，共80个。两边使用同一份独立构建的CPU扩展，
保留 NPU Graph（batch 1..8）、CED、Radix、BF16精度政策、32K prefill chunk。
DSpark开启时block=5，target verify每请求6行，draft每请求5行。

## Decode吞吐

所有请求greedy、`ignore_eos=true`、生成128 token，每种配置先预热一轮，再测三轮取中值。
下表为固定裸文本prompt组合的**总decode吞吐**，不是单请求吞吐。
单请求prompt为`The capital of France is`；更高并发按测试脚本中的固定列表增加不同prompt。
该短prompt会生成重复文本，不能用其较高接受率代表普通chat。

| 并发请求 | 关闭DSpark token/s | 开启DSpark token/s | 开启/关闭 |
|---:|---:|---:|---:|
| 1 | 17.42 | 32.68 | 1.876× |
| 2 | 21.76 | 29.77 | 1.368× |
| 4 | 33.46 | 28.30 | 0.846× |
| 8 | 43.43 | 37.22 | 0.857× |

另用官方V4.1编码器、`thinking_mode=chat`测两个单请求prompt，其他条件不变：

| 用户消息 | 关闭DSpark token/s | 开启DSpark token/s | 开启/关闭 | `spec_accept_length` |
|---|---:|---:|---:|---:|
| Explain how a CPU cache affects memory bandwidth, with a concrete example. | 18.13 | 18.45 | 1.018× | 2.723 |
| Write a Python function that merges two sorted lists. Explain its complexity. | 18.40 | 32.15 | 1.748× | 4.923 |

解释类chat基本持平，代码类收益明显；4/8并发关闭DSpark分别约快18.2%/16.7%。
收益取决于接受率、路由重合和并发，不能按一次验证6行推断6倍加速。

计时区间从“所有请求均收到首token”到“第一个请求生成结束”，排除prefill和并发收尾。
总吞吐按该区间实际流式新增token数计算；DSpark一次返回多个token，使用实际计数差。
CPU统计仅选择完整落在该区间内的callback。两边均开启CPU CSV测量和DDRC采样，
日志写入在CPU算子计时之外，仍包含于端到端墙钟。

## CPU MoE延迟与有效权重带宽

一个专家的gate/up/down及单字节scale共：

`3 × 5120 × 2304 × (0.5 + 1/32) = 18,800,640 bytes`。

有效权重带宽为callback实际活跃专家的压缩字节数总和除以CPU MoE时间总和，
每次调用的每个活跃专家计一次。它包含INT8量化、路由整理、三个投影、SwiGLU、CPU规约；
排除启动repack、NPU top-k、BF16输入转FP32、shared expert和D2H/H2D。
它不是DRAM硬件流量；高复用专家可能重复访问权重，cache和额外流量也不在该字节计数中。

裸文本矩阵的target部分，每列分别为“关闭 / 开启DSpark”：

| 并发 | CPU输入行数 | 活跃专家/层/调用 | CPU ms/层/调用 | 有效权重GB/s |
|---:|---:|---:|---:|---:|
| 1 | 1 / 6 | 6.00 / 15.80 | 0.695 / 2.470 | 162.2 / 120.3 |
| 2 | 2 / 12 | 11.80 / 34.49 | 1.480 / 4.557 | 150.0 / 142.3 |
| 4 | 4 / 24 | 22.18 / 65.68 | 2.146 / 8.453 | 194.3 / 146.1 |
| 8 | 8 / 48 | 39.53 / 106.68 | 3.594 / 15.797 | 204.2 / 127.0 |

单请求解释类chat，target每层CPU时间从0.643增至2.699 ms，活跃专家从6增至22.31，
36条验证路由平均每个活跃专家仅复用1.61行。有效权重带宽为175.4 → 155.4 GB/s。
加上3层draft的CPU计算，按本次平均接受长度折算，CPU时间约从25.7增至41.1 ms/输出token。
剩余NPU计算、桥接和调度的摊销抵消了这部分增长，最终decode基本持平。
代码类的target CPU延迟相近，但接受长度为4.923，所以仍有明显端到端收益。

4/8并发时，target单次CPU计算分别增加约3.94/4.40倍；还需计算3层draft。
正常测量轮中target+draft的CPU计算约占DSpark decode墙钟89%/92%，CPU成为主要限制。
这些比例是主机CPU累计耗时占比，不是完整NPU profiler的独占时间分解。

## DRAM计数器交叉检查

同样4×20、每节点2 GiB、本地first-touch且抽样页位置全部正确的独立纯读基准，
21轮中值为**307.9 GB/s**。关闭DSpark时，上述有效权重带宽为其约49%–66%；
两个chat单请求分别为175.4/178.7 GB/s，约为纯读的57%/58%。
纯读与MoE的指令、访问方式和同步成本不同，这个比值不是可直接兑现的加速比。

同时通过`perf_event_open`读取32个DDRC的`flux_rd`，50 ms采样，计数器运行时间等于启用时间，
无multiplex。用已知618.5 GB的纯读量校准，实测31.30 bytes/count，按约32 bytes/count换算，
校验差约2.2%，包含背景流量和采样边界误差。NUMA0–3对应的控制器由纯读响应确认。

关闭DSpark的decode墙钟区间：

| 并发 | NUMA0–3 DRAM读GB/s | 整机DRAM读GB/s |
|---:|---:|---:|
| 1 | 87.4 | 105.8 |
| 2 | 107.3 | 125.3 |
| 4 | 147.1 | 151.0 |
| 8 | 169.2 | 173.0 |

两个chat单请求整机DRAM读约102.7/101.5 GB/s，CPU MoE占decode墙钟约47%/46%。
硬件计数包括其他主机访问和系统背景，且分母包含NPU计算、传输、调度与等待，
不能将这个墙钟吞吐称为CPU MoE算子带宽，也不能据此精确归因单一算子的DRAM字节数。

## 验证范围和异常

- 1/2并发裸文本、两个chat单请求，全部三轮的开关对照输出token ID一致。
  4/8并发开关对照输出不同；这些行是同prompt的性能观察，不能作为等价推理验收。
  一般跨batch数值一致性与任务质量仍未验收。
- 开启DSpark的8并发三轮为38.69、37.22、23.00 token/s，均低于关闭时的43.59、43.43、43.06。
  最慢一轮在target最后一次CPU MoE结束至下一轮draft首次CPU MoE之间有9.594秒空档，
  CPU MoE单次耗时仍约15.8 ms。该空档保留在原始结果中，没有剔除；原因尚未定位，
  不能归因于CPU kernel，也不能据此声称已经分解所有DSpark额外开销。
- 测量扩展通过FP16/BF16/FP32、M=1/5/6/7/8/33的NPU eager与更新输入Graph replay；
  真实SGLang shared/routed路径及padding检查通过，CPU TP=1/2/4/8集成与context生命周期回归通过。
  没有修改SGLang/sgl-kernel-npu源码，构建使用独立产物路径。

## 复现

```bash
# 保留Graph，显式绑定物理卡；开启时将0改为1。
mkdir -p deepseek_v4_1_kernels/runs/decode
DSV41_ENABLE_DSPARK=0 ASCEND_RT_VISIBLE_DEVICES=0 \
  NANOVLLM_LIBRARY_DIR="$PWD/Int8-gemm/build/decode_bandwidth_20261028/lib" \
  NANOVLLM_MXFP4_PROFILE="$PWD/deepseek_v4_1_kernels/runs/decode/off_moe" \
  bash scripts/serve_dsv41_cpu_offload.sh

python scripts/benchmark_dsv41_decode.py --concurrency 1 2 4 8 \
  --tokens 128 --rounds 3 \
  --profile-prefix "$PWD/deepseek_v4_1_kernels/runs/decode/off_moe" \
  --output deepseek_v4_1_kernels/runs/decode/off_http.json

# 两个chat单请求分别使用offset=1、2。
python scripts/benchmark_dsv41_decode.py --concurrency 1 --chat --prompt-offset 1 \
  --tokens 128 --rounds 3 --output deepseek_v4_1_kernels/runs/decode/chat.json
```

CSV测量需使用已包含该测量入口的CPU扩展；构建和覆盖规则见[部署指南](deepseek_v41.md)。
原始HTTP、callback CSV、DDRC计数、校准、异常空档和启动参数保存在本地忽略目录
`deepseek_v4_1_kernels/runs/decode_bandwidth_20261028/`，入口为`summary.json`。
