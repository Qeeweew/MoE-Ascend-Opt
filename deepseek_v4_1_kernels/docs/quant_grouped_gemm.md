# MXFP4 / INT4 × FP16 grouped GEMM

当前 `native/quant_grouped_gemm` 使用硬件原生 FP16 NZ C0=16，去掉 Width、PACK_N
和权重存储 K panel。AIV 直接生成 NZ，Cube 普通 GM→L1 搬运；主解码与 scale multiply
均为完整128-lane。FP16 activation/output、whole-K FP32 accumulation 和 group32
数值语义保留。详细参数、布局、事件与本轮实测见
[组件合同](../native/quant_grouped_gemm/README.md)。

**新旧权重 Tensor 的形状相同、物理顺序不同，必须重新执行启动 repack。**
code 为4bit `[E,N/16,K,8]`，scale 为 `[E,N/16,K/32,16]`。MXFP4 保存自然 N16
顺序的 UINT8 FP16 S/2 high bytes，使用 sign tag 精确编码次正规值；INT4 保存真实 FP16
scale。E104..143、K32/N64、合法 compact routing 和未路由输出不写等合同不变。
FP16 scale 的 MXFP4 对照需要显式 reference build，默认仍只启用 UINT8。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --components quant_grouped_gemm mxfp4_weight --output runs/quant-gmm/build
```

host 扩展通过 CMake 构建，设备通过 DeepJIT 按实际 K/N、BM/BN、encoding、专家容量及
prepare 查询的 worker 计划准备。只编译实际绑定的配置；M、有效路由和 Tensor 内容不进
JIT key。bind 和预热在 Graph capture 前进行，热调用与 replay 不编译、不查询设备。
合法 BM 为16/128/256；默认0按调用方已知平均行数及上界选择，kernel 没有 batch 上限。

```python
from deepseek_v4_1_kernels.ops import NativeGroupedGemm, MXFP4WeightPacker

# panel_k 只决定启动时 UB 分块，与最终布局、GEMM BM/BN 无关。
packer = MXFP4WeightPacker(K, N, panel_k=startup_chunk)
packer.load_cpu(checkpoint_codes, checkpoint_exponents, packed=P[expert], s2=S[expert])

op = NativeGroupedGemm(K, N, experts=E, weight_format="mxfp4")
invoke = op.bind(x, P, S, metadata, out=out,
                 max_expert_rows=known_bound, mean_expert_rows=known_mean)
invoke()
with torch.npu.graph(graph, stream=stream):
    invoke()
```

P 为 INT32 `[E,K*N/8]`，S 为 UINT8 `[E,K*N/32]`；启动 packer 每次处理一个 expert。
compact metadata 为 `[active,valid_rows,0,1]`，后接 `[expert,begin,rows,0]`，专家和区间
合法且互不重叠。输入/权重/scale/metadata/输出/workspace 在 Graph 生命周期内地址稳定。
同一 stream/BM 的 workspace 由 Python 接口缓存，调用方也可显式传入稳定 workspace。
`tiling_rows` 只保留调用方建立的选块预算，不改变实际输入容量或设备访问边界。

`moe_ascend_npu` 的 Resident loader 已同步去掉存储几何参数，由 K 单独选择启动 chunk。
两次投影、FP32 clipped SiLU、BF16 模型边界、专家通信和 arena 复用语义未改。
本轮先验独立算子；**没有重新验收整模型 HTTP、任务质量或多卡 MoE**。
CPU MoE 卸载的压缩权重格式不受此改动影响。

数值使用独立 FP64 dot、全部40个合法 scale 指数、canary、非默认 stream和变更 Graph
验证。性能统一普通 `msprof --task-time=on` 的 GEMM device task，排除 repack、构建、
传输、路由、激活和通信；Graph 用于正确性，不用 replay/Event 区间替代 kernel 时间。
PMU pipe busy 时间重叠，GM 前端含 L2 流量不等于物理 HBM 流量。旧 AOT/stripe 记录和
旧库的吞吐结论不能作为当前 NZ 产物的资格。

历史重构边界见[早期记录](native_refactor_validation.md#grouped-gemm-的实际改动与归因边界)；
当前使用方法、产物身份及逐项性能以组件合同为准。
