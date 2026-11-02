# DeepSeek V4.1 decode：关闭 DSpark 对照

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
