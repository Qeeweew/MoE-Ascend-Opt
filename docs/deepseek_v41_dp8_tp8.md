# DeepSeek V4.1：Attention DP4/TP2 + MoE EP8 + DSpark

八张 Ascend 910B3，共八个 rank。启动参数为 `--tp-size 8 --attn-dp-size 4
--dp-size 1 --ep-size 8`；路由专家按 EP8 分布，MoE TP1。入口为 `scripts/serve_dsv41_8npu.sh`。

```bash
# 首次启动/更新 native 源码后显式构建两层投影的全部计算块。
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.builders.quant_grouped_gemm --moe-tp 1
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/serve_dsv41_8npu.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/serve_dsv41_8npu.sh
```

模型默认为 `/mnt/models/DeepSeek-V4.1-Flash-1017`，监听 `127.0.0.1:31088`。
物理 NPU 通过 `ASCEND_RT_VISIBLE_DEVICES` 显式指定，必须包含八张不同的卡。

## 默认部署参数

| 环境变量 | 默认值与语义 |
|---|---|
| `DSV41_ATTN_DP_SIZE` | `4`，对应 attention TP2 |
| `DSV41_MOE_EP_SIZE` | `8`，对应 MoE TP1 |
| `DSV41_ENABLE_DSPARK` | `1`，每次五个 draft token，加一个 target anchor |
| `DSV41_CONTEXT_LENGTH` | `1048576` |
| `DSV41_MAX_TOTAL_TOKENS` | `1048832` |
| `DSV41_MAX_RUNNING_REQUESTS` | `64` |
| `DSV41_PREFILL_CHUNK_SIZE` | `16384`，上游除以 attention DP4，得到本地 chunk4096 |
| `DSV41_MEM_FRACTION_STATIC` | `0.94` |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True,per_process_memory_fraction:0.94`，为 CANN 独立分配保留空间 |
| `DSV41_NATIVE_DIR` | `deepseek_v4_1_kernels/build/native`，与单卡入口共用不可变库 |
| `DSV41_QUANT_GMM_DIR` | `deepseek_v4_1_kernels/build/quant_grouped_gemm`，resident MoE 两层投影的完整原生 family |
| `TASK_QUEUE_ENABLE` | `0`，Torch 与 ACL 直接提交 |
| `MOE_DSV41_W8A8` | `1`，主模型 G256；draft/shared 保持 BF16 |
| `MOE_DSV41_MOE_SP` | `1`，在符合条件的 MoE 边界启用本地 token 分片 |

单流单独验收 local chunk8192 时设置 `DSV41_PREFILL_CHUNK_SIZE=32768`；
DSpark + EP8 + 1M 配置的多请求 prefill 使用默认 local chunk4096。
可用 `DSV41_ENABLE_DSPARK=0` 切换普通 decode。Radix 和 NPU Graph 保持开启；
默认 target/draft 捕获本地 batch2、4、6、8、10、12、14、16，覆盖均衡的全局64并发。
这些是服务部署预算，kernel 接口没有 batch 上限。

## 数据与通信合同

主 attention、SWA、C1/C2 KV、shared experts 和 draft 投影保留 BF16；
Indexer K cache 为 INT8。主模型原 FP8 dense 投影使用 G256 W8A8，激活 scale
保持原值，权重 scale 在加载时一次性预折叠 `G/2`。普通 INT8 权重使用 NZ，
batched `wo_a` 保留 ND。shared experts 独立复制到每张 NPU。

路由专家保留 MXFP4 压缩权重与分组 scale，decode/medium/prefill 均使用 Ascend C grouped GEMM；
模型边界为 BF16，专家中间张量为 FP16，统计与累加按算子合同使用 FP32。
无效 Graph padding 不进入专家 counts 或有效 GEMM 行，所有有效路由均参与计算。

MoE-local SP 适用于 Attention DP4/TP2、MoE EP8、CP1、无 A2A 后端的
`MAX_LEN` 批次：本地切分复制的 attention 行，EP8 all-gather，专家计算，
EP8 reduce-scatter，再以 TP2 all-gather 恢复 attention 行。shared expert
仅计算本地分片，在专家规约完成后累加一次。复用现有通信组。
非均匀 `SUM_LEN` prefill 保留紧凑 gather、专家求和与本地切片，避免额外 padding。
设置 `MOE_DSV41_MOE_SP=0` 使用原通信路径，Graph 仍开启。

Engram 在主机保留共享的 FP8 codes 和 E8M0 scales，通过注册 host memory
读取命中行并解码为 BF16。各 rank 映射同一 backing，以 inode/PSS 核对共享存储，
不能相加 RSS 推断物理内存复制。

AscendFlow 算子使用工具链 JIT，在 Graph 捕获前预热。native 组件按需增量构建，
启动脚本将 `DSV41_NATIVE_DIR` 解析为不可变版本目录，后续构建发布不覆盖已加载的库。
`--check-only` 检查 native 入口、实际 MoE TP 的完整 family/hash 和 JIT 依赖，允许放在参数任意位置。
改变 `DSV41_MOE_EP_SIZE` 时，应以 `--moe-tp $((8 / DSV41_MOE_EP_SIZE))` 预构建对应投影；
推理进程不编译 native GEMM。接口与性能口径见[原生 grouped GEMM](../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md)。
公共环境与 native 构建命令见[部署指南](deepseek_v41.md)。
通过 `--max-running-requests` 覆盖并发时，默认 Graph 桶也会相应扩展。
默认开启 cache report；Radix 缓存按 attention DP rank 独立管理，前缀复用需要命中
同一 DP rank。

多卡独立验收入口见 [测试说明](../deepseek_v4_1_kernels/tests/README.md)。
完整 1M 请求、完整任务质量和跨 batch 数值一致性需要分别验收；
分配 1M KV 容量和捕获 Graph 本身不等于完成这些验收。原始测试数据保存在忽略的 `runs/`。
