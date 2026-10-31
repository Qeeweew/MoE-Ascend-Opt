# DeepSeek V4.1：attention DP8 / MoE TP8

目标为八张 910B3，总共八个 rank。使用 `--tp-size 8 --attn-dp-size 8
--dp-size 1 --ep-size 1`；attention TP1，路由专家按中间维进行 NPU TP8。
不传 `--enable-moe-offload`，不使用 CPU MoE。原 FP8 dense/shared 投影使用 G256 W8A8，shared expert 独立 TP1，
上游先在本地 attention 行上计算，再加回本 rank 的 MoE 输出。

启动入口：

```bash
bash scripts/serve_dsv41_dp8_tp8.sh --check-only
bash scripts/serve_dsv41_dp8_tp8.sh
```

模型默认 `/mnt/models/DeepSeek-V4.1-Flash-1017`，监听 `127.0.0.1:31088`。
默认使用 1048576 context/token budget、每卡 decode Graph batch 1..8，
可通过 `DSV41_CONTEXT_LENGTH`、`DSV41_MAX_TOTAL_TOKENS` 和 CLI 覆盖；这些是部署
预算，kernel 没有 batch 上限。Radix 与 decode NPU Graph 保持开启。
该入口目前不启用 DSpark；八卡 CED 尚未接通，现有单卡 CED 验收不覆盖此拓扑。
`DSV41_PREFILL_CHUNK_SIZE` 原样传给 SGLang，默认16384为attention DP组的总预算；
上游按DP8除以8，因此scheduler日志中的每rank chunk为2048。DP按请求分流，
单条长请求也按2048分块。
普通 decode 默认使用 `SGLANG_DP_USE_REDUCE_SCATTER=1`：直接完成路由专家
TP partial 的 SUM 与 DP scatter。
设为0时使用 all-reduce 后本地 scatter，Graph仍开启。
首次 prefill JIT 可能超过默认的 300 秒通信等待；入口将 HCCL 连接、HTTP
warmup 和 scheduler watchdog 的冷启动等待设为 1800 秒，Graph 保持开启。

RoPE 保留两种配置各一张 `[1048576,32] complex64` 频率表，共 0.5 GiB/卡。
参照 CUDA 主 attention 的频率表访问方式，仅 gather 当前 positions，再生成本批
FP32 cos/sin；不降低频率精度。加载结束后释放 NPU adapter、legacy rotary 的
全长重复表，实测每卡释放 2.750 GiB；模型构造期间仍会临时创建这些旧表。
这说明无需保留原先所有重复缓存，不代表 1M RoPE 必须全部预计算。

八卡实测已分配 `max_total_num_tokens=1048576` 的缓存，并完成每卡 decode
Graph batch 1 捕获。模型加载后占用约 45.4 GiB/卡；缓存分配后可用约
11.7 GiB/卡，Graph 再占 0.68–0.71 GiB，剩余 10.99–11.06 GiB/卡。
其中 routed MXFP4 codes 为 31.640625 GiB、FP16 S/2 为 3.955078 GiB；
原 FP8 dense/shared 的 INT8 权重为 6.3672 GiB、G256 FP16 scales 为
0.0497 GiB，相比 BF16 权重节省约 6.3175 GiB/卡。
以上不含 DSpark/draft，且只是 1M 缓存容量与 Graph 的实测，尚未执行完整
1M-token prompt，默认 Graph batch 1..8 也未全部验收。

`MOE_DSV41_W8A8=1` 只替换原 FP8 Linear 及 batched `wo_a`；输入/输出为 BF16，
A/W 沿 K 每 256 个元素一个 FP16 scale。shared gate/up/down 同样量化，保持 TP1。
C1/C2 原生 BF16/FP32 compressor、Router/mHC 和 KV 精度政策不变。
加载器从构造时分配 INT8 参数，复用官方 checkpoint 分片规则，只暂存一个 BF16
本地矩阵；merged gate/up 收齐两片后量化。普通投影启动时转 NZ；`wo_a` 保持 ND，
直接完成 `[M,8,4096] × [8,1024,4096] → [M,8,1024]`，没有独立转置/拼接。
激活量化暂存按 stream 在所有层之间共享，Graph 捕获前预热。

权重、激活均使用实际维度：gate/up K5120、N576，down K288、N5120，
clipped SwiGLU `[M,576]→[M,288]`。没有权重或中间维 padding。
FP4 rank 解码、group32 scale 和 FP16 S/2 与独立 GEMM 一致。
模型边界 BF16，expert 中间张量 FP16，GEMM 和激活算子内部使用 FP32。
路由 gather 同时完成 BF16→FP16；combine 在 UB 内用 FP32 加权求和后直接写 BF16，
不生成 expanded FP32 route/weighted 临时张量。MAX_LEN 各 DP chunk 的无效行不会
进入专家 counts、排序桶或 GEMM metadata；Graph replay 使用设备计数。
GEMM仅写有效路由行，保留未使用容量；融合SwiGLU从同一metadata读取行数，
不再遍历无效尾部。combine只读取有效路由贡献。

Attention 的 B/T、页池与页表容量均为运行时参数，直接使用传入的Q；
已删除旧的B/T桶补齐、Q复制和补零。元数据按当前请求/查询数分配；
decode/verify捕获所需地址保持稳定，eager prefill只保留当前元数据。
单请求的window reuse为独立算法策略，不按精确B/T编译。
Draft attention同样直接读取分页KV，不再生成GM window。
上游Graph/DP提供的捕获行数遵循SGLang合同，无效行不写真实请求状态。

Engram 采用 CUDA shared-layout 的方式：TP rank 0 创建 codes/scales memfd，
全部 rank 映射和注册相同 backing。每个 rank 只加载自己的行分片，完成后同步；
查表直接读取共享全表。188.833 GiB 压缩表的目标是主机一份物理存储，不能用
相加后的 RSS 判断是否复制，应核对 inode、PSS 和实际跨 rank 读取。
完整模型构造时已核对八 rank 的四个 backing inode：全部一致；所有 Engram
映射的 PSS 总和为 188.83313 GiB，与两张压缩表总大小相符，物理存储是一份。

native ABI为4，Engram history使用紧凑INT32 `[slots,3]`，旧库必须重建。
预构建入口为 `deepseek_v4_1_kernels/build/sglang_dp8_tp8/native/`，
`DSV41_NATIVE_DIR` 可指定其他已经准备的产物。AscendFlow 算子使用工具链 JIT，
Graph 捕获前预热，新的 eager shape 首次调用仍可能编译。小/大 GEMM 策略必须
使用相同压缩布局，加载器使用统一 `native_policy` 确定 PANEL_K 和 BN。
启动脚本把 native 路径解析到本次版本的不可变目录，后续构建发布不影响该进程。
`--check-only`检查native ABI/入口与JIT依赖，不再要求离线GMM/attention目录。

专家 checkpoint 分片通过有界 pinned staging 传入 NPU；单个 Ascend C kernel
以整块 DMA 读取，在 UB 内向量查表与重排，直接写最终 P/S2。没有逐元素 GM
标量读取，也不在 GM 展开 FP4 权重。CPU 只做 TP 原始字节切片和范围验证。
真实专家 0/383、TP rank 0/7 的上下投影共八组与独立 CPU converter 逐字节一致；
单专家 up 约 0.64 ms、down 约 0.50 ms，含 pinned staging、H2D、转换、同步，
不含 checkpoint 文件读取和 TP 切片，不能作为完整模型加载时间。

当前验收：

- 原生 shape 的上下投影与本地 TP8 MoE 链路性能见
  [grouped GEMM](../deepseek_v4_1_kernels/docs/mxfp4_grouped_gemm.md)。
- 两卡共享 Engram 的实际模型加载入口、跨进程行读取和主机更新后 Graph replay 通过。
- 路由转换与 combine 覆盖 M1/6/128/2048，DP 中间空洞、NaN 无效行和更新计数
  Graph replay；非零逻辑设备的 FP8→BF16 加载通过。
- 八卡层测试通过：真实 layer 0 前六专家 TP8 分片，独立数值参考、HCCL gather/
  sum 和更改 DP 有效行后的 Graph replay。该测试没有加载其余专家。
- G256 dense 普通/merged loader 与 batched wo_a 的 eager、更新输入 Graph 通过；
  wo_a 真实 `[6,8,4096]→[6,8,1024]` 另通过独立整数分组参考、量化和 canary 验收。
- 完整模型八卡完成 1M 缓存分配及 decode Graph batch 1 捕获；首次 HTTP 预热
  遇到 rank 0 冷 JIT 导致的 HCCL 连接等待超时，延长冷启动等待后完成首个 prefill。
  随后修复空闲 DP rank replay 中空 cache-slot 张量与捕获行数不一致的问题；
  单卡活跃→空闲→重新活跃 Graph 回归通过，空闲时 KV 与真实请求状态均无写入。
- 完整模型八卡 HTTP 单请求、8 并发、重复请求共 10 次完成，各生成 16 token，
  selected logprob 均有限，decode Graph batch 1 保持开启；启动预热也成功。
  这些请求的首次延迟包含按精确 M 编译旧 W8A8 特化的开销，不作为稳态性能。
  同一 prompt 跨 DP rank 的重复输出 token 不一致，端到端数值一致性和任务质量
  未通过验收。测试服务已停止。
- 随后 W8A8 已改为运行时 M；独立量化/数值、紧凑 scale 尾部访问、不同 M
  共用二进制、普通/merged Linear 和 batched wo_a 更新输入 Graph 通过。
  此动态 M 版本尚未重新运行完整八卡 HTTP，不能沿用前一版本的全模型结果。
- 本轮padding清理通过90项动态attention、18项精确T8192、真实MQA verify Graph、
  跨prefill长度workspace复用，以及直接分页draft、紧凑Engram history、MoE有效行
  和真实层前6专家TP8 Graph测试；Router/GMM/prefix激活/SGLang边界另36项通过。
  本轮代理验收未重启服务，尚未重新测量性能或执行完整模型HTTP自动回归，
  历史数据不代表这一版本。当前版本另获用户基础试用正常反馈，未扩大任务质量
  或跨batch一致性的验收范围。

原始输出保存在本地忽略目录 `runs/dsv41_dp8_tp8/`、`runs/w8a8_dp8_int8/`。
