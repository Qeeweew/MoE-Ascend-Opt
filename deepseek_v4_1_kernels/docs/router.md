# DeepSeek V4.1 融合路由（910B）

`ops/router.py::Router` 接收已经投影的 FP32 logits，支持主模型384专家/top6和
DSpark128专家/top3。gate线性层、shared experts和专家GEMM独立计算。

## 数值合同

每行先计算 `score = sqrt(softplus(logits))`，按 `score + correction_bias`
选择专家；返回权重只使用原始score，计算 `score / (sum(selected score) + 1e-20) * factor`。
默认factor=1.5，集成路径只乘一次。输入logits和bias须为有限值；相同rank的顺序不作保证，
没有NaN/Inf或tie专用逻辑。

softplus使用 `z=exp(-abs(x))`、补偿log1p及 `max(x,0)`，再开平方。
当 `1+z==1` 时直接取z，否则计算 `z*ln(1+z)/((1+z)-1)`，保留小分数，
避免正logit的exp溢出。独立参考以FP64计算并逐阶段舍入FP32，覆盖次正规数；
权重比较采用 `rtol=2e-6, atol=2e-7`。

可选 `alternate_bias` 和 `image_mask` 一起提供；非零mask行使用视觉bias，
其余使用普通bias。bias均只改变选择，不进入权重归一化。
`valid_rows` 为设备INT32 `[1]`；padding输出ID=-1、权重0，不进入counts和有效分桶。

## 接口

```python
from deepseek_v4_1_kernels.ops.router import Router

router = Router(library_dir="deepseek_v4_1_kernels/build/native")
ids, weights = router(logits_fp32, correction_bias_fp32, valid_rows=live)
plan = router.route(logits_fp32, correction_bias_fp32, valid_rows=live)
```

- 输入为连续ND FP32 `[M,384]` 或 `[M,128]`；bias为FP32 `[E]`。
- `ids` 为INT32 `[M,K]`，`weights` 为FP32 `[M,K]`，按rank降序输出。
- `plan.counts` 为INT32 `[E]`；`plan.offsets` 为INT64 `[E+1]`，是counts的自然前缀和。
- `plan.order` 为INT64 `[M*K]`。专家e的有效索引位于
  `[offsets[e], offsets[e]+counts[e])`，每个索引为原始 `token*K+slot`。
  专家内部保持token/slot顺序，padding对应的末尾空间不使用；专家段之间没有空洞。
- `router.workspace(logits)` 分配局部counts、local ranks和分桶片段。
  `.route` 接受 `workspace` 以及 `ids_out/weights_out/counts_out/offsets_out/order_out`，
  允许调用者复用和固定Graph地址。输入、输出和workspace必须互不重叠。

调用使用当前stream并记录allocator stream，不做设备全局同步。
eager调用不持有上一层logits；Graph调用者须保留所有捕获存储和Router对象。
M=0有效，接口不设固定batch上限；workspace使用INT32内部偏移并检查范围。

## 设备实现

主模型按4行处理 `[4,384]`，logits双缓冲搬入UB，bias和无bias score保留在UB。
每轮top-k先 `BlockReduceMax` 将每行384项降至48项，再 `WholeReduceMax`
取得获胜块；对该块的8项再做WholeReduceMax取得块内index。
四行并行重复6轮，选中项写为最小有限值，六轮全部在同一个kernel完成。
draft复用同一模板，按8行/top3处理；尾组只计算实际行数。
普通top-k没有分到token的核在初始化前返回；bias仅复制首组实际需要的行数。
plan模式的无工作核仍发布零counts，保证后续规约和Graph replay不读取旧统计。

完整路由只有一次native调用，内部在同一stream依次提交三个device kernel：

1. 计算top-k/权重，同时按原始row-major顺序累计每核counts和每条路由的local rank。
2. 规约counts、计算offsets，按local rank写入专家/核片段。标量GM写的片段按128字节
   隔离并在结束前清理数据缓存，防止不同核覆盖同一缓存行。
3. 每专家一个writer，按核顺序用 `DataCopyPad` 搬运实际字节数，直接拼接到紧凑order。
   支持相邻专家段起点不按32字节对齐，不重组边界块、不写padding字节。

kernel边界保证跨核可见性，没有手写全核忙等、全局atomic直方图或通用比较排序。
这里的分桶是token-major到expert-major的排列，不是top-6的数学要求。
此前Torch stable sort用于这一步；专家ID只有384种，counts和前缀和足以构造同样的排列。

32K/top6、40 AIV时，临时workspace约4.07 MiB：局部counts60 KiB、local ranks768 KiB、
片段约3.26 MiB（其中最坏128字节隔离余量约1.76 MiB）。全部输出合计约3.00 MiB。
这些均为索引和统计量，不展开hidden states，不创建 `[M,K,H]` 激活副本。

## SGLang接入

大块eager extend达到既有NPU prefill阈值时，`patches/dsv41_moe.py` 调用 `.route`，
将plan传入 `StreamedMXFP4MoE.start`。consumer直接使用native order，只回读counts
（384专家共1536字节）建立活跃专家列表，移除原Torch检查、scatter直方图和stable sort。
这是有限输入合同下的内部路径；显式提供ids/weights的独立MoE接口仍保留校验和排序。
小batch、decode/verify和Graph继续使用普通top-k及既有CPU callback路径。

流式prefill仍需等待counts回读以准备专家权重，未消除这项主机依赖。
启动脚本在模型加载前检查路由库的plan ABI1，避免慢加载后才遇到旧库缺入口。

激活仍由既有 `gather_routes` 按每专家最多1024行搬入复用scratch，没有新增激活gather。
同一IDs的有效分桶索引与旧stable sort逐项相同，padding仅改变有效段起点；
专家counts、分块次数和hidden读取顺序不变。新增fragments/compact阶段只搬运索引。

## 构建与验证

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m deepseek_v4_1_kernels.build --components router --jobs 1
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_router_plan \
  --physical 0 --library-dir deepseek_v4_1_kernels/build/native
```

`test_router_plan.py` 核对IDs/权重、独立histogram、自然前缀和与CPU stable argsort，
覆盖M0..9、33、127/128/129、255/256/257、8K/32K、不同valid_rows、视觉bias、
输出/workspace canary及非默认stream更新输入的Graph replay。
`test_router.py` 验证普通接口、次正规分数、Graph和eager激活释放。
`test_router_moe.py` 将新分桶接入真实压缩权重MoE和SGLang adapter，禁止Torch sort，
与旧排序入口逐位比较，再核对独立BF16 MoE参考；该测试不加载整模型或启动server。

2026-10-28，物理NPU0/910B3：完整plan的130项、普通接口60项及两种配置的
Graph/视觉bias验证通过。真实streamed MoE与SGLang gate/router/shared/routed串联
在M1/6/33/129/1025通过，禁止Torch sort时仍与旧排序入口逐位一致。
既有 `test_mxfp4_moe_npu.py` 和 `test_mxfp4_sglang.py --npu-prefill` 也通过，
覆盖CPU callback的多dtype eager/Graph、加载hook、prefill切换和Graph fallback。

同卡旧库/新库交错测试，完整路由每组预热2次、测量5次取中位数；输入为随机FP32
logits/bias、全部行有效，包含eager分配、top-k、统计/分桶、counts回读和CPU活跃列表：

| token数 | 旧Router + Torch准备 ms | 融合路由 ms | 该区间加速 |
|---:|---:|---:|---:|
| 8192 | 9.288 | 1.446 | 6.42× |
| 32768 | 38.776 | 2.204 | 17.59× |

独立激活gather对照使用同一32K/H5120/top6输入、384个活跃专家、tile1024，
每层均430次gather。11轮交错测量、每轮2次Graph replay：无padding时旧sort索引
3.550 ms、新分桶索引3.540 ms；最后1行padding时分别3.549/3.557 ms，差异均小于0.4%。
有效索引逐项相等，采样gather输出逐位相等。这里仅计激活gather，不含路由构造、H2D、
解码或GEMM；无padding时两条路径均读取1.875 GiB并写入1.875 GiB激活。
原始对照保留在 `runs/router_gather_20261028/`，不代表真实请求分布或整模型收益。

单独top-k采用同进程交错测量：每个Graph含64次路由，每轮3次replay，9轮取中位数。
这种方式减少逐次Python replay的供给空隙，仍不等同于纯device task时间：

| 专家数/topk | M | 旧Graph摊销 µs | 新Graph摊销 µs |
|---|---:|---:|---:|
| 128/3 | 1 | 3.764 | 3.239 |
| 128/3 | 6 | 10.352 | 4.042 |
| 128/3 | 8 | 13.485 | 4.929 |
| 384/6 | 1 | 4.082 | 3.326 |
| 384/6 | 6 | 12.665 | 5.399 |
| 384/6 | 8 | 13.078 | 5.565 |

同组主模型8K为0.606→0.191 ms，32K为2.382→0.732 ms；draft8K为0.328→0.095 ms，
32K为1.289→0.334 ms。复测入口支持显式baseline库和Graph节点数：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.router \
  --physical 0 --baseline-dir /path/to/old/library-directory \
  --tokens 1 6 8 8192 32768 --kernels-per-graph 64 --replays 3 --rounds 9
```

decode退化曾来自冗余准备：M1的draft仍在40个AIV上各复制8行bias，共320次小DMA；
旧版每核复制1行。修复后只有实际工作的核搬运所需行。msprof另测draft M1，
排除192个预热task后、1024个task的中位数为旧版3.932 µs、修复后3.468 µs；
冗余准备版本为14.256 µs。没有恢复旧top-k算法或引入小batch备用实现。

计时不含gate投影、专家H2D、解码和GEMM。本轮没有重启server，未测整模型TTFT收益。
改动前32K profile的路由准备加top-k约0.760 s/13.793 s（5.5%），不能将上述区间
加速比外推为整模型收益。原始日志和JSON只保留在忽略的 `runs/router_fused_20261028/`
及 `runs/router_decode_20261028/`。
