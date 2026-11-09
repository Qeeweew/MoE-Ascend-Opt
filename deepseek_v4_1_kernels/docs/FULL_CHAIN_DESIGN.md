> 历史全链路设计（2026-10-26初稿）。当前暂缓全链路替换和大规模编译器扩展；
> 当前执行范围、实际算子语义和验证状态以 `../IMPLEMENTATION_PLAN.md` 及各算子文档为准。
> 本文的 AF-01…08、P0…08 和理想 QLI 计算流程不是本轮实现清单。

# DeepSeek V4.1 在 Ascend 910B 上的实施方案

日期：2026-10-26。目标模型：`/mnt/models/DeepSeek-V4.1-Flash-1017`。

本文基于当前镜像实际导入的 SGLang、固定版本的本地 vllm-ascend 参考代码、
AscendFlow worktree 和全部 48 个 safetensors 文件的头信息。
本轮完成源码、权重元数据和已注册算子 schema 审计，没有运行全模型或新增设备 kernel。
版本、文件 hash、权重样例和算子 schema 见
[审计快照](../source_audit_20261026.json)。下面的实施项均为计划，不能作为已实现能力。

## 1. 已确定的目标路径

| 部分 | 存储与计算政策 |
|---|---|
| Attention 原始 / SWA KV | NPU BF16，包含 RoPE 部分 |
| C1 / C2 主 attention 长程 KV | NPU BF16，只由 KV source 层生成，其他层共享 |
| Indexer K cache | NPU INT8，独立 scale；不随主 attention KV 改为 BF16 |
| Indexer Q | BF16 投影与 RoPE 后量化 INT8，供 INT8 × INT8 → INT32 点积 |
| Engram embedding 表 | 主机内存保留 checkpoint 的 E4M3 数据和 E8M0 scale；查表时解码为 BF16 |
| Engram 投影、gate | NPU BF16 数据路径，归一化、点积、gate 等必要步骤保留 FP32 |
| Shared experts | NPU BF16，权重加载时由 checkpoint FP8 反量化；与 routed experts 分开 |
| Routed experts | 复用现有 CPU packed MXFP4 × INT8；激活 group-32、FP32 scale |
| 其他原 FP8 GEMM / 激活量化路径 | 权重加载为 BF16，计算用 BF16，取消运行时 FP8 激活量化 |
| CED | 接入 decoder bounded replay，完整计算前半段，后半段只计算窗口尾部 |
| Graph | 保持 NPU decode / target-verify Graph；新增缓冲和状态使用稳定地址 |

上述 Indexer 与 Engram 的存储政策已经用户确认。BF16 替代 FP8 不意味着将原有
FP32 统计量、mHC 参数、C2 状态或累加器也降到 BF16。
主 attention 的 BF16 路径不照搬 CUDA 的 packed FP4/FP8 KV ABI；是否保留某种
低精度 round-trip 必须显式说明。本方案按未做 FP4/FP8 round-trip 的 BF16 主 KV
建立参考，与原生低精度路径的模型差异单独评估。

首个端到端里程碑覆盖文本主干、CPU routed experts、NPU shared experts、Engram
和 CED。模型另有 ViT/aligner 与 DSpark；二者都有明确后续验收项，文本路径通过
不代表多模态和完整推测解码已经通过。

CPU TP 继续表示 **CPU 内部 4 NUMA × 20 worker 的中间维切分和 CPU 规约**。
首期模型 MoE TP/EP=1，不引入 HCCL 或多卡 TP。

## 2. 审计基线和模型拓扑

### 2.1 版本身份

| 对象 | 本次审计身份 |
|---|---|
| 实际 SGLang | 0.5.22，导入位置 `/sgl-workspace/sglang/python/sglang` |
| sgl-kernel-npu | 2026.9.0 |
| Torch / TorchNPU | 2.10.0+cpu / 2.10.0.post6 |
| Triton / Triton Ascend | 3.5.0 / 3.2.2 |
| custom_ops | 1.0，已检查注册 schema |
| vllm-ascend 参考 | `reference/vllm-ascend`，`2581a69bcc16ee6af56e72985a15799bb5f61808`，审计时工作区干净 |
| AscendFlow | `AscendFlow/`，`7b3d0798a77593fb405165ff390aead8e02c47dd` |

镜像中的 SGLang 没有 Git 元数据，因此使用版本号加文件 SHA256 标识，不能给它
编造上游提交号。参考仓库的代码和文档包含本地扩展，引用时指明上述快照，
不将其能力笼统归为上游正式版已支持。910B 的目标是 `dav-2201`；A5 / arch35
分支不作为 910B 的设备支持证据。

### 2.2 真实尺寸

- 主干 40 层，hidden=5120；mHC 分支数 4，Sinkhorn 20 次。
- Attention 64 个 Q heads、1 个共享 KV head，head_dim=512，其中 RoPE=64。
- Q LoRA rank=1280；输出 8 个 group，每组输入 4096、输出 rank=1024。
- Routed experts=384、top-k=6；shared expert=1；中间维=2304；SwiGLU limit=10。
- SWA window=128；长程 attention TopK=512。
- Indexer heads=32、dim=128；candidate source=20，候选块数 2048、块宽 8。
- KV sources=`[2,8,14,20]`；index sources=`[2,8,14,20,24,28,32,36]`。
- Engram 层=`[1,14]`；每层 24 个 n-gram/head 查询，每行 256 维，拼接后 6144 维。
- 主干之后另有 3 个 next-N / DSpark 层；配置中的 43 项 compress_ratios 包含它们，
  主干仍是 40 层。DSpark draft 为 128 专家、top-k=3，不等于主干的 384 / 6。
- `rms_norm_eps=1e-20`，`hc_eps=1e-6`，二者不可混用。

主干层号均从 0 开始：

| 层 | ratio | 长程 KV 来源 | 本段重新选择 TopK 的层 |
|---|---:|---:|---|
| 0–1 | 0 | 无，仅 SWA | 无 |
| 2–7 | 2 | 2 | 2 |
| 8–13 | 2 | 8 | 8 |
| 14–19 | 2 | 14 | 14 |
| 20–23 | 1 | 20 | 20，产生跨层候选块 |
| 24–27 | 1 | 20 | 24，消费候选块 |
| 28–31 | 1 | 20 | 28，消费候选块 |
| 32–35 | 1 | 20 | 32，消费候选块 |
| 36–39 | 1 | 20 | 36，消费候选块 |

KV 来源、index K 来源、TopK 输出复用、候选块复用是四种不同关系。实现必须
分别建表，不能把 index_source 当作新的长程 KV cache owner。

## 3. 当前支持状态与缺口

状态说明：“有代码”指源码存在；“已注册”仅说明符号可解析；设备正确性和性能
都必须在目标 910B 上重新验收。本次不把它们合并成“已支持”。

| 部件 | 当前 SGLang / 镜像 | 本地 vllm-ascend 参考 | AscendFlow / 需要做的工作 |
|---|---|---|---|
| V4.1 配置与模型 | 已有嵌套 config 展平、模型映射、C1/C2 模块 | 有独立 V4.1 模型与 cache topology | 复用拓扑，补 910B 接线和语义校验 |
| 主 KV BF16 | NPU dtype 解析已经强制 BF16；V4 NPU pool 有 BF16 存储 | 910B 分支的 SWA / 长程 KV 使用 BF16 | 缺 C1/C2 物理分页、owner 映射与 allocator 的完整接入 |
| C1/C2 cache ABI | NPU `_make_kv_pool` 只接受 `KVLayout.V4`，分页逻辑按 C4/C128 判别 | 有 C1/C2 分层 cache spec | 不能仅修改 dtype 或去掉 assert；需要独立、真实的 BF16 pool ABI |
| NPU attention backend | 有 V4 backend；metadata、compressed dispatch 和 verify 仍多处按 C4/C128 分支 | 有 C0 SWA、C1/C2 SparseFlashMla 路径 | 需要 V4.1 backend 边界和 metadata，不改旧 V4 语义 |
| C1/C2 compressor | 通用 V4.1 代码存在；fused kernel 为 CUDA/gfx950；C2 有 FP32 torch 路径 | 有 FP32 C2 ring、C1 投影与 epilogue | 新写 AscendFlow C1/C2 和 cache 发布融合 |
| Indexer INT8 | NPU 已有 C4 QLI；通用 V4.1 路径仍带 FP4 round-trip / CUDA 假设 | 有 INT8 Q/K、QLI candidate source/consumer | 新增 INT8 Cube、量化、score、TopK 与 candidate 算子 |
| 两级候选筛选 | 通用代码有；安装的 `custom::npu_quant_lightning_indexer` schema 没有 candidate 输入输出 | 本地 QLI V2 arch22 有 candidate 扩展及 V3 Python 适配 | 不是换个函数名即可接入，需独立 ABI 或 AscendFlow 实现 |
| Sparse MLA，C1/C2 | 当前 NPU dispatch 与 page 参数不能直接套用 | 参考代码扩展了 arch22 ratio=1/2 | AscendFlow 已有 BF16 C1/C2 算子，优先适配输入而非重写主体 |
| 纯 SWA | NPU 已注册 sparse shared-KV 算子 | 有 SWA 路径 | AscendFlow 当前 sparse 示例明确不包括独立 SWA，需补 C0 |
| Norm / RoPE | 有 NPU RMSNorm 和 RoPE；通用 V4.1 仍有 GPU kernel 分支 | 有部分 RoPE / cache store 组织 | 新增 BF16 fused norm/rope/store；核对 V4.1 `q_head_norm=False` |
| mHC | `custom::npu_hc_pre/post` 已注册，有 NPU wrapper | 有 pre/post 与头部融合接口 | 可做显式基线；AscendFlow 需实现统计、20 次 Sinkhorn、mix/post/head |
| Engram hash / gate | 有 torch 非 CUDA路径，hash history / commit 逻辑可参考 | 有 hash、lookback、gate、host UVA 管理 | AscendFlow 缺整数 hash、字节解码和高效 indexed gather 等能力 |
| Engram 主机表 | 已有 host table，但注册和设备指针处理为 CUDA/HIP | 有 `aclrtHostRegisterV2` / `HostGetDevicePointer` | 需 CANN host backing、生命周期与 910B 软件 FP8 解码 |
| Shared expert BF16 | 有独立 shared 模块与 NPU clipped-SwiGLU，但默认继承全局 quant config | 可分开 shared/routed | 加载时反量化 shared 权重，强制独立 BF16 method；禁 shared fusion |
| Dense BF16 | 通用 BF16 linear 可用，部分 `wo_a` 已有 BF16路径；FP8 quant config 仍影响其他投影 | 有相应模型投影组织 | 增加按模块分类的 loader / method；AscendFlow GEMM/BMM 专门验收实际尺寸 |
| CPU routed MoE | 本项目已有完整 kernel、CPU TP 和 NPU Graph 桥接 | 不作为本轮重写对象 | 复用，验证新路由与 shared 分支的组合和并行 |
| CED | 有 `--enable-decoder-swa-bounded-replay` 和 tail metadata / 层循环 | 有 MRV2 replay adapter，含明确限制 | 复用语义，补 NPU metadata、mask、cache 状态和输出读者检查 |
| DSpark | 有 NPU 分支，但包含 ModelSlim 权重重映射等假设 | 有 draft / verify / rollback 组织 | 对当前原生 FP8/FP4 checkpoint 单独适配，不能宣布现成可用 |

还需在模型接线时处理两处具体风险：`MQALayer._apply` 直接访问
`self.indexer.compressor`，而 V4.1 indexer 没有 C4 那样的 compressor；
通用 NPU prepare 对 Q heads 执行 RMSNorm，没有按 V4.1 的 `q_head_norm=False`
跳过。前者在触发 module `_apply` 时可能失败，后者会改变模型语义。
应修正适配入口的实际分派，而不是用异常兜底或额外归一化绕过。

## 4. 目标执行流和统一 metadata

```text
token IDs → n-gram hash / Engram 行预取
           ↓
每层 residual [T,4,5120]
  → 可选 Engram：host gather + 解码 → BF16 wkv → FP32 gate / residual
  → mHC pre + norm
  → BF16 Q_a / Q_norm / Q_b + RoPE；BF16 SWA K + norm / RoPE / store
  → 若为 KV source：C1 或 C2 → index K 的 norm / RoPE / INT8 store
                              → 主长程 K 的 RoPE / BF16 store
  → 若为 index source：INT8 QLI → TopK512；层20另输出 candidate blocks
  → 联合 SWA + 长程选中项 + sink 的单次 softmax / PV
  → inverse RoPE → 按8组 wo_a → wo_b
  → mHC post/pre + FFN norm
  → router + TopK6 ──→ CPU packed MXFP4 MoE ──┐
                  └→ NPU BF16 shared MLP ─────┼→ 加和 → mHC post
                                            ↓
                          CED tail 切换 / 下一层 / head
```

建立一个 V4.1 语义 metadata 边界，内容至少包含：

1. `cu_q[B+1]`、请求槽、原始绝对 positions、原始序列长度与真实 token 数。
2. 每个 KV owner 的物理页表、页内行数、实际有效长度、C2 residual 和新增写槽。
3. 每层的 SWA 页表、可见下界、写槽；CED 的 tail gather / scatter、原始位置映射。
4. index K owner 映射、INT8 数据与 scale 页表；TopK/candidate buffer 的生产层和有效范围。
5. speculative live / provisional / committed 长度；Graph padding 与 dummy slot。

页大小、布局、stride、逻辑长度与物理容量在 ABI 中分别描述。可以选择与现有
AscendFlow sparse MLA 兼容的 `PA_BBND` BF16 view，但必须由物理布局证明其合法，
不能将 SGLang `PA_ND`、FlashMLA packed cache 和参考后端的页表直接互相 reshape。
所有索引先过滤有效性再读取页表，`-1` 不得变成一个合法物理地址。

metadata 准备优先使用调度器已有的 CPU 长度和 NPU 常驻表；避免从 NPU `.item()`
回读决定每层分派。设备端的状态更新走有明确写集合的小算子，Graph 使用固定容量
buffer 和 runtime 有效长度，不在 replay 时重建 tensor 或重新捕图。

## 5. AscendFlow 编译器扩展

已有 BF16/FP32 Cube、FP32 向量运算、INT32/INT64 metadata 读取、动态分支、
稀疏逐行搬运和自动同步是起点。当前公开 DSL 的 dtype 只有
`f16/bf16/f32/i32/i64`；native 层虽有部分 `u8` footprint，不等于公开的 INT8
张量、INT8 matmul 或 FP8 解码已经支持。高层 Torch runtime 也没有字节 dtype。

| 编译器任务 | 最小通用能力 | 首个消费者 | 验收重点 |
|---|---|---|---|
| AF-01 字节类型 | `i8/u8` 的声明、view、DMA、ABI、runtime 校验；位解释与数值 cast 分离 | Indexer、Engram | 有符号性、32B 搬运尾部、别名、全字节值域 |
| AF-02 INT8 Cube | INT8 L1/L0 布局、C0=32、装载和 MAD；INT32 L0C、store/转换 | QLI score | 不复用 b16 的16元素布局；I32 累加上界、尾块和真实访问 |
| AF-03 量化/整数向量 | absmax、RNE、饱和 cast、FP16 scale、bitcast、位运算与显式转换 | Q/K 量化、FP8 decode | 零行、最小scale、舍入边界、负零与特殊编码 |
| AF-04 排序原语 | 通用 value/index pair 小块排序、有界 merge、索引抽取 | QLI TopK512、candidate2048 | 参考910B `Sort32/MrgSort/GatherMask`；scratch、别名、写覆盖和同步 |
| AF-05 间接访问 | typed indexed UB/GM read、整行 gather/scatter、行序与有效长度 | Engram、TopK epilogue、CED | 当前 scalar逐行路径保留；新增向量路径不能隐藏不规则访问 |
| AF-06 整数 hash | i32/i64 XOR、shift/bitcast、乘法/余数的明确机器语义 | Engram n-gram | 与 token map/multiplier/prime 逐项一致，不能用浮点代替整数hash |
| AF-07 Host memory ABI | 显式只读 registered-host 引用及合法device pointer、owner保活 | Engram UVA | 已有底层指针launch可复用；补高层合同，禁止把任意CPU tensor当NPU tensor |
| AF-08 常用向量组合 | 窄轴归约、select、exp/log/sqrt、交错RoPE与小矩阵mix需要的组合 | mHC、gate、RoPE | 先用已有原语表达；仅对确实缺失的通用操作扩展 |

先完成 AF-01 → AF-02/03 → AF-04，尽快得到可独立运行的 INT8 QLI。
Engram 同时依赖 AF-01/05/06/07。mHC/RoPE/shared MLP 可先用现有浮点原语实现，
遇到最小反例再扩展 AF-08，不预先建设一套完整的通用算子库。

所有新增操作都走现有唯一链路：DSL/source → native effects/geometry →
admission → ownership/同步 → 有限事件分配 → executable → ASC/CANN。
扩展类型时同时覆盖 `frontend`、source/physical IR、`target/native.py`、layout、
初始化与别名检查、backend打印、ABI及runtime。不能只在ASC emitter打印一个函数调用。
排序、gather和量化的所有scratch显式声明；不靠全局barrier、扩大UB或关闭检查过编译。

## 6. 算子实施细节

### 6.1 权重加载与 BF16 dense

先按 checkpoint 名称建立分类表，而不是给整个模型传一个无量化配置：

1. Routed FP4 原始字节交给现有 CPU loader，保持4bit存储。
2. Engram 表原始 FP8/scale 流式落主机映射，不经过整表NPU分配。
3. Attention、Engram wkv、shared、DSpark中的 FP8 dense 权重按32×32 block及
   E8M0 scale反量化一次，形成BF16权重，释放临时FP8/scales。
4. 原本BF16/FP32参数按其语义加载；wo_a 保留 `[8,1024,4096]` 的分组解释。

权重/scale可能位于不同分片，加载器需要有界配对与单tensor流式转换，不能先把
所有FP8权重载到NPU再复制一份BF16。核对hf到runtime名称、gate/up拼接、转置和
`wo_a` group顺序。SGLang `_dequant_fp8` 是可参考的32×32公式，不能假定只调用
已有 `wo_a` helper就完成所有dense替换。
`--dtype bfloat16` 本身不会关闭checkpoint声明的FP8 method；也不能简单删除全局
quantization_config，否则会丢失routed FP4和scale的加载语义。使用按模块分类的
method/loader，明确消费或释放每一项scale，不让BF16参数继续进入FP8后处理。

AscendFlow先验收实际的 Q_a、Q_b、wo_a BMM、wo_b、Engram wkv、shared gate/up/down。
小M使用独立策略减少panel、launch与padding；大M使用Cube流水和加载时打包。
权重layout在启动时确定，forward不临时转置/反量化。FP32输出的C2投影不能复用
会先写BF16的普通GEMM epilogue。

### 6.2 C1/C2 compressor 与状态

C1：BF16投影 → RMSNorm → 分出未旋转latent供index K投影 → 分别RoPE →
index K量化/store、主KV BF16 store。

C2：BF16输入和权重，以FP32累加得到两个 `[T,512]` 投影 kv/score；同请求
相邻两token按每通道score做二元softmax加权。池化中间值与ring保留FP32，
只在参考规定的位置转BF16、做norm，然后发布index K与主KV。
不能先把两个投影舍入BF16再池化。

重点是奇偶边界和跨chunk状态：新增完整pair数为
`floor((prefix+extend)/2)-floor(prefix/2)`，不可用 `extend//2`。
保存未配对的kv/score；每请求独立ring，状态必须在request释放后安全复用。
压缩latent的RoPE position和可见时刻沿用参考source语义，不将压缩行号直接当原始位置。
把一个pair拆到两个prefill chunk、prefill→decode、6token verify均要覆盖。

第一版拆投影和epilogue，随后融合norm/RoPE/quant/store，避免重复读回中间latent。
DSpark阶段增加provisional写入和commit/rollback，不能让被拒绝draft污染下一pair。

### 6.3 INT8 Indexer、TopK 和 candidate

Indexer projection用BF16；Q shape=`[T,32,128]`，K=`[L,128]`。
Q按每个token/head的128维量化，**不使用CPU MoE的group-32规则**。
对齐参考的FP16 scale舍入后再量化、RNE、`[-127,127]`与零行最小scale
`2^-24`。K沿参考动态量化及scale存储规则建立独立oracle，不假定Q/K规则完全相同。

INT8点积先保留INT32结果，再以Q/K scale恢复FP32，做ReLU和head加权归约：

```text
D[t,h,j] = sum_d Q8[t,h,d] * K8[j,d]
S[t,j]   = sum_h weight[t,h] * relu(D[t,h,j] * sq[t,h] * sk[j])
```

128维INT8点积绝对值保守界为 `128*128*128=2^21`，INT32足够。
head weights中的 `128^-0.5 * 32^-0.5` 系数只应用一次。

先实现不带candidate的精确TopK512，再加入两级筛选：

- 2/8/14层在对应source K范围上选TopK。
- 20层同时产生TopK512与2048个候选块；块宽8，块分数按参考的token-score
  块归约计算。保留参考中最新可见块的强制保留规则及不足2048块时的处理。
- 24/28/32/36层消费20层本次forward的候选块，使用各层自己的Q重新评分并选TopK512。
  最终512项不等于直接复用20层TopK。

TopK采用tile-local排序和跨tile有界merge，不物化全量 `[T,context,32]` 分数。
source同时维护token和block候选；consumer仅gather候选块的K参与点积，不能先
做全context GEMM再mask并将其称为候选计算加速。候选数量不足时仍保持固定容量，
以长度或-1标记无效项，不使用CPU数据相关分支。

输出ABI区分逻辑token位置、压缩位置、candidate块号和物理页号。先过滤每query的
causal可见范围，后整理有效前缀、-1尾部及必要的时间顺序；AscendFlow MLA可以
接收无序有效索引，但复用参考ABI时需满足它的排序约定。并列分数、NaN与无穷
处理显式写入合同；有严格名次间隔的测试必须得到相同ID，并列情形按合同验收。

### 6.4 Sparse MLA、SWA、Norm/RoPE

从 AscendFlow `examples/sparse_attention/` 复制 C1/C2 主体到本库
`native/attention/attention.asc`，本地 helper 位于 `native/attention/vector_pipeline.h`；不再运行时
导入编译器 examples。它已经实现
BF16 QK/PV、FP32统计与累加、window+compressed联合softmax和每head一个sink。
为SGLang metadata适配页表、INT32 indices、原始长度和C2 residual。
不能分别对SWA和长程分支softmax后相加；重复索引也不能擅自去重。

普通 C0 与 draft SWA 位于同一个 `native/attention/`，共用 sink softmax 和输出归一化。
普通 C0 支持每query可见下界和causal多query；draft 使用 gather 后的非因果完整草稿块。
decode小T再评估split-KV：分片输出FP32 `(m,l,o)` 后稳定合并，sink只计一次。
它是新增优化任务，当前入口尚不支持split-KV。

Norm/RoPE融合先覆盖Q LoRA norm、主KV norm/64维交错RoPE/store、index K
norm/RoPE/INT8 store、attention输出inverse RoPE。V4.1主Q没有额外head norm，
draft若有自身norm则按draft配置处理。epsilon、YaRN、normal/compress两个theta、
RoPE正反方向均独立核对；避免为复用V4 kernel而插入错误归一化。

### 6.5 mHC

先用已注册NPU pre/post和独立torch公式建立显式基线，再实现AscendFlow版本。
拆成FP32 RMS/linear统计、4×4的20次Sinkhorn、pre/post mixing和head投影。
参数保持原FP32，residual存BF16；内部mix/归一化保留FP32。

小batch减少launch并采用一次读取residual的分块；大batch按token与hidden tile分工。
第一个正确版本之后再融合post+下一sublayer pre或norm。Engram、DSpark hidden
capture、CED行切换和模型输出均是显式边界，不能跨过这些读者延迟materialize。
4×4归约可以在DSL中padding表达；只有现有原语无法有效表达时才加通用窄轴归约。

### 6.6 Engram 主机表与查表计算

两张表分别有384006168、384016682行，256维E4M3数据和8个E8M0 scales。
保持只读主机backing，通过CANN注册和`HostGetDevicePointer`取得设备可访问地址，
不能照搬SGLang CUDA/HIP的host_ptr处理。910B参考注册flags与A5不同，按当前CANN
实测决定。只读表地址、页映射和owner存活期覆盖所有Graph与异步reader。

现有vllm参考中的native MXFP8能力只在A5 profile打开，不能直接用其FP8 cast
证明910B能够解码。本目标需要软件E4M3/E8M0解码：将code按字节加载，使用通用
查表/位操作构造可计算浮点值，在FP32完成scale乘法后舍入BF16。
不依赖910B原生FP8指令，也不把整表预展开。

实施步骤：

1. 实现与现有tokenizer压缩词表、乘数、prime、offset完全一致的n-gram hash。
   支持序列开始、padding、chunk history；模型入口一次生成两层所需hash IDs。
2. 小表测试CANN host映射、远程gather和软件解码，验证所有编码及scale边界。
3. 每token收集24×256个值，输出BF16 `[T,6144]`；避免按head单独host同步。
4. NPU BF16 wkv得到key/value；FP32归一化和dot、带符号平方根、sigmoid及residual
   按参考Engram gate顺序实现。当前checkpoint按原始basis核对，不盲目引入ModelSlim/QuaRot旋转。
5. 对相同hash行的读取可合并，但必须保留token/head对应；跨请求调度、prewarm和
   NUMA放置以实测决定，不默认复制两张表到每个rank或worker。

对照两种明确可选的执行后端：NPU直接读registered-host表；CPU gather/软件解码
后将紧凑BF16行异步H2D。后者可作为910B映射尚不满足合同期间的显式对照，不作
静默fallback。主模型token IDs可提前得到，允许在层入口前批量预取Engram行。
Graph内使用稳定staging和事件；不能每层同步D2H IDs再阻塞CPU查表。

DSpark只提交anchor+已接受draft的history，bonus留给下一块；被拒绝draft不得
进入n-gram历史。多模态阶段按参考规则处理image边界，不能把图像pad当普通词。

### 6.7 Shared expert、router 与 CPU routed MoE

shared保持单独模块：NPU BF16 gate/up → clipped SwiGLU → BF16 down。
gate仅上界10，up在[-10,10]，核对舍入位置与参考。禁用shared/routed fusion，
shared贡献不得被top-k概率缩放或误传给CPU的FP4 loader。

Router使用V4.1 `sqrtsoftplus`、correction bias选专家、原始score计算权重、
renormalize及routed_scaling_factor=1.5的语义。先保留FP32 logits/score参考，
再实现AscendFlow router与小TopK6；它与QLI的TopK512是不同规模的选择问题。
检查Graph非真实行、bias与NaN排序，不把V3 grouped sigmoid路径当成V4.1。

CPU MoE本轮只做接口复用及回归。NPU shared分支应在会阻塞同stream的CPU callback
之前发射，或使用有事件依赖的独立stream。安排D2H→CPU MoE→H2D与NPU shared并行，
两者完成后求和，避免同stream排队导致名义并行实际串行。
保留CPU内部TP规约及4bit权重，不为适配模型改成多卡collective。

## 7. CED 的具体实现与边界

本模型最后KV source层为20，因此切点为21。现有decoder bounded replay语义是：

```text
每次prefill / extend：
  layers 0..20 处理完整extend，发布所有source主KV和index K
  保存每请求最后 min(extend_len,128) 行及原始positions
  layers 21..39 只处理这些尾部行
  保留需要的最终logits、SWA状态与DSpark捕获状态

普通decode / target verify：按当前真实query行运行全部40层
```

对新请求的单chunk长度L，粗略token-layer工作量为
`21*L + 19*min(L,128)`，全层基线为`40*L`；长L极限约52.5%，这是工作量比，
不是端到端延迟承诺。短于128的prompt没有这项跳算收益，chunk越碎额外尾部工作越多。
40层权重仍须驻留其各自CPU/NPU位置，CED不等于释放后19层权重。

必须处理：

- 在21层入口gather residual和所有mHC pending字段、positions、token相关路由状态。
  每请求独立tail，不得把整个batch最后128行当作所有请求的tail。
- tail metadata仍引用完整encoder主KV和index K；index source24/28/32/36只对tail
  query重新计算，不截断source K，也不能错误复用未切片的candidate行。
- SWA可见下界按实际已保留/已重建状态设置。空页/零页不是有效历史KV；没有写过的
 旧行不能仅靠“数值为零”获得softmax权重。对chunk已有状态按参考窗口合同处理。
- prefill后续decode、请求slot复用、prefix命中、chunk边界和6token verify检查cache。
- prompt全量hidden/logprob返回存在语义冲突，沿上游限制显式拒绝或另建完整计算模式。
  不能返回零填充的未计算位置作为真实结果。
- Graph padding的tail行写dummy slot，不污染ring、Engram history或TopK/candidate。

现有开关可以作为接入入口，但NPU backend仍需为full/tail两套metadata准备对应
物理页表和算子参数。不能只开放开关或删assert就宣称支持。
首期采用eager prefill + 已开启的decode Graph；这不要求全局关闭NPU Graph。
后续根据实际NPU runner能力单独验证prefill graph的full/tail切换。

CED验收对齐相同cut/window/chunk政策的参考。主KV/index K的完整存储不代表
后半段hidden/logits与完整40层prefill逐位一致；相对full-prefill的数值、质量和
chunk敏感性应另列实验，不能把“KV完整”写成“输出精确无损”。

## 8. 小 batch、大 batch 与性能测量

小batch以B=1、目标verify6行及专家重合为重点，但接口不限制最大batch。

| 部件 | 小batch策略 | 大batch / prefill策略 |
|---|---|---|
| Dense/shared | 减少launch、合并pointwise、复用加载时权重布局 | Cube GEMM流水，控制Q与Engram中间激活容量 |
| QLI | query-head并行；必要时按KV范围拆分、有限TopK merge | 多query tile复用INT8 K；候选内真实稀疏计算 |
| MLA | 评估split-KV与小T核数利用 | 复用现有B1常驻SWA窗口策略，多query共享已取KV |
| Engram | 模型入口批量预取、请求间重复行复用，减少host往返 | 分块gather/解码，控制staging、远程流量和FP32临时值 |
| CPU routed | 按expert聚合重复路由，复用压缩权重加载与寄存器解码 | 80 worker固定预算下的计算利用率和任务均衡 |
| CED | 短prompt按真实tail长度，不制造固定128行空算 | 尽量避免过小chunk让后半段窗口反复执行 |

shape分派在capture前选产物或使用稳定bucket；实际有效行由device metadata控制。
不以batch1结果决定所有batch的缓存策略，也不以大batch吞吐掩盖6token延迟退化。

测量分别记录：kernel device task时长、metadata/host开销、D2H/H2D和CPU MoE、
整层延迟、TTFT/TPOT、吞吐和峰值内存。使用msprof task duration作为NPU kernel
时间，ACL event/stream interval另报。CPU/host shared NUMA资源会竞争，Engram
与CPU MoE必须在组合负载下测量，不能用各自峰值相加。

## 9. 内存预算

以下为checkpoint头信息或公式，均不是运行峰值实测：

| 项目 | 容量 |
|---|---:|
| Engram E4M3 payload + E8M0 scales | 188.833 GiB主机内存 |
| 若整表展开BF16，仅payload | 约366.222 GiB；本方案不采用 |
| 全checkpoint routed专家，按现有BF16 scale repack布局 | 约291.885 GiB主机内存，含next-N专家 |
| 两者合计 | 约480.718 GiB，不含加载峰值、CPU scratch和系统内存 |
| 主干40层shared专家，BF16权重 | 2.637 GiB NPU |
| 全checkpoint非routed/非Engram表，FP8转BF16后的参数payload估算 | 约17.625 GiB，包含vision/next-N；不含workspace/cache/内存格式padding |

审计JSON中routed payload的safetensors dtype为`I8`，它承载的是打包后的FP4
nibble字节，不代表已经展开的INT8权重；上表repack仍按4bit数据和每32项BF16 scale估算。

长程主KV有3个C2 source和1个C1 source，理想有效行数为约`2.5*L`。
主KV每行512×2B；L=128K时约320MiB/请求。
Indexer K若同样共享这4个source，每行128B加1个FP16 scale，约40.625MiB/请求。
40层各保留128行SWA时约5MiB/请求，另有C2 ring、draft和分页padding。
这些是容量估算，实际pool是否还有重复分配必须用地址/owner审计和峰值实测确认。

KV source共享不能意外退化为40层各分配完整长程KV；Engram共享表也不能按worker
或模型层重复映射成独立物理副本。加载采用有界转换，记录原始、repack、BF16新旧
参数共存的峰值。prefill按真实scratch预算选chunk，不把1M最大位置长度当默认预分配长度。

## 10. 分阶段任务与交付顺序

| 阶段 | 工作 | 出口 / 后续依赖 |
|---|---|---|
| P0 合同冻结 | 保存本审计；定义precision、owner映射、page ABI、CED语义和算子golden | 源码身份、shape/dtype/语义明确；不启动缺省配置不明的全模型 |
| P1 BF16加载/接线 | dense/shared反量化、CPU FP4分类、禁shared fusion、修Q norm和模块假设 | 真实权重小层可构造；无意外FP8 method或NPU routed权重副本 |
| P2 cache/metadata | C1/C2 owner/pool/allocator、SWA、index INT8、padding/slot生命周期 | 单独写入/读取/释放回归通过；C2跨chunk计数正确 |
| P3 浮点子图 | C0/C1/C2 MLA、norm/RoPE、compressor、mHC、BF16 shared/dense | 真权重attention层与MoE组合正确；建立相同精度eager基线 |
| P4 QLI编译器/算子 | AF-01/02/03/04，INT8量化/score、TopK、candidate和indices epilogue | 512/2048两类TopK与长context因果边界通过；无全量分数暂存 |
| P5 Engram | host backing、AF-05/06/07、软件decode、hash/gate、异步预取 | 两个真实表可加载，内存驻留与读取正确；小表Graph/生命周期通过 |
| P6 CED端到端 | tail metadata、21层cut、SWA下界、mHC与candidate切片、CPU/shared合并 | 文本prefill→decode通过；21全长+19tail调用量有证据 |
| P7 Graph与DSpark | decode/verify replay、当前checkpoint draft映射、接受/拒绝与全部状态commit | 默认6token因果verify和完整draft流程分别验收；不混同二者 |
| P8 优化与扩展 | split-KV、小M、pipeline overlap、prefill多query；再验ViT/aligner | 匹配工作负载的性能报告、质量报告和支持矩阵 |

P3可先使用明确选择的已注册NPU算子作为基线，P4/P5完成后替换为AscendFlow；
这只是分阶段验收，不将暂时基线登记为AscendFlow已实现。
任何非AscendFlow算子需在实现清单中显式标记，最终逐项关闭缺口，禁止静默fallback。

关键依赖：完整文本模型同时依赖P1/P2/P3/P4/P5；CED依赖其稳定的cache和层接口；
DSpark依赖普通decode与CED已经正确，不能用推测解码的复杂状态问题掩盖主干错误。
工程上按这些可独立审查的改动拆提交，不给未经profile的阶段承诺固定加速倍数。

## 11. 验证与验收

### 11.1 四层参考

1. **CPU/IR与最小反例**：新增type/native/alias/同步、初始化、尾部和资源回归。
   先用受影响路径测试；每次算子构建遵守Python→IR→ASC→CANN合计300秒硬限。
2. **独立算子oracle**：用独立公式/CPU FP64或NPU FP32表达选行、quant、pool、
   mHC、Engram，不能调用被测kernel生成golden metadata。
3. **相同精度层/模型eager**：BF16 dense/主KV、INT8 index、CPU group-32 MoE、
   同样的CED政策，对比fused/AscendFlow版本，逐层定位漂移。
4. **模型质量**：相对原低精度模型、相对CED关闭，分别报告logits/PPL、固定任务
   集准确率与长上下文指标。BF16和INT8替换可能改变TopK，不保证端到端位等价。

现有AscendFlow sparse MLA的`atol=0.005, rtol=0.02`是其已有输入集合的合同，
不能直接用于所有新算子。各算子在参考实现上固定容差、舍入点和选集判据，再优化；
优化失败不通过放宽阈值转为成功。TopK先测分数误差和边界margin，再测最终ID与下游输出。

### 11.2 必测场景

| 范围 | 场景 |
|---|---|
| M与请求形态 | 空batch、1..8行（含6）、更大M；多请求变长、空请求、padding；无硬batch上限 |
| C1/C2状态 | 0/1/2/3 token、奇偶prefix、跨chunk pair、页边界、prefill→decode、slot释放复用 |
| QLI/candidate | 不足512项、空cache、并列、极值、2048块前后、块宽8尾部、最新块pin、consumer真实过滤 |
| MLA | window-only、mixed、重复/无序indices、-1尾部、每query causal、sink、page边界、CED可见下界 |
| Engram | 两层真实布局、序列起点、chunk历史、重复hash、编码/scale边界、两个后端相同结果 |
| Shared/router | BF16权重与clamp、bias只参与选择、scale只应用一次、384/6与draft128/3分别测试 |
| CPU MoE | CPU TP1/2/4/8与默认4×20；专家重合分布；沿用已有独立参考 |
| CED | L<128、128/129、长prompt、多请求tail、chunked prefill、prefix命中、logprob限制、后续连续decode |
| Graph | eager/capture/replay更换值、页表、ID、系数与有效长度；地址稳定；dummy行不提交状态 |
| DSpark | 6query因果verify；接受0..5草稿、全拒绝、bonus、C2/Engram回滚、请求结束；draft非因果mask另测 |
| 多模态 | ViT/aligner BF16、image mask/hash边界、vision routing；单独发布能力状态 |

### 11.3 性能报告

固定默认CPU资源，至少包含单token、6token verify、B=1/4/16/64/128的decode/verify，
prefill 1K/8K/32K并逐步扩展长context；最终shape按显存与真实请求范围补充。
route重合、context、prefix、chunk、CED、Graph、warm/cold权重分别说明。
报告中保留以下A/B而不是只报最优点：

- 同精度eager/native基线 vs AscendFlow；CED关闭 vs 开启。
- CPU MoE单独耗时 vs shared并行后的整层耗时。
- Engram UVA vs CPU gather；固定NUMA预算下的组合负载。
- 初始普通decode vs 因果6token verify vs 完整DSpark端到端。

若新kernel没有改善实际瓶颈，保留原始证据再调整策略。现有CPU完整MoE测量和
AscendFlow sparse MLA历史结果不能直接外推为V4.1整模型加速。

## 12. 代码边界、首批交付与定位入口

新kernel源码仍放仓库根目录 `deepseek_v4_1_kernels/`；编译器通用扩展在独立
`AscendFlow/` worktree提交。当前不决定最终wheel、算子namespace或构建系统。
不修改SGLang、sgl-kernel-npu、reference仓库。现有包的集成如需扩展，继续使用
包内patch入口；新kernel最终由谁安装/加载单独决定，不能因写方案就预先并包。

建议首批实施提交依次为：权重分类/BF16 loader；V4.1 cache ABI与slot测试；
C1/C2 compressor与MLA适配；INT8 Cube最小primitive；QLI量化/TopK；
Engram host backing与小表decode。每项先有可运行的独立验收，再接下一层。

源码定位（路径相对各自仓库根，hash见审计快照）：

| 编号 | 文件 / 关键入口 |
|---|---|
| S1 | SGLang `srt/configs/deepseek_v41.py`，配置展平和V4模型映射 |
| S2 | `srt/models/deepseek_v4.py`，MQALayer、prepare、`late_layer_start`、层循环和loader |
| S3 | `srt/layers/attention/dsv4/dsv41_sparse.py`，C1/C2投影、norm和index公式 |
| S4 | `srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`，NPU metadata/dispatch/Graph |
| S5 | `srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py`、`dsv4_allocator.py`，V4布局限制 |
| S6 | `srt/layers/engram.py`，`_HostTable`、`_EngramEmbedding`、hash/history/gate |
| S7 | `srt/layers/attention/deepseek_v4_backend.py`，low-ratio与tail metadata通用实现 |
| S8 | `srt/arg_groups/deepseek_v4_hook.py`、`fields/exec_.py`，CED开关和兼容限制 |
| V1 | vllm-ascend `models/deepseek_v41/{model,indexer,compressor,cache_config}.py` |
| V2 | `attention/dsa_v41.py`，source发布、选集、SWA可见下界和MLA调用 |
| V3 | `models/deepseek_v41/decoder_replay_layers.py`，cut+1/tail策略及限制 |
| V4 | `models/deepseek_v41/engram/{embedding,npu,common,layer}.py`，CANN host与gate |
| V5 | `ops/triton/{quantize_indexer_query,prepare_indexer_indices}.py`，量化/indices精确合同 |
| V6 | `csrc/attention/quant_lightning_indexer_v2/op_kernel/arch22/`，INT8流水和Sort32/merge |
| V7 | `csrc/attention/sparse_flash_mla/docs/ratio2_a2a3.md`，C1/C2倍率与实际裁剪边界 |
| A1 | AscendFlow `docs/operators/{sparse-mla,grouped-gemm}.md`，现有能力及明确排除项 |
| A2 | `src/frontend/syntax.py`、`src/target/native.py`、`src/runtime/torch.py`，类型/native/ABI缺口 |

SGLang路径表的共同前缀为`python/sglang/`，vllm Python路径共同前缀为
`vllm_ascend/`；`csrc/`不带该前缀。这些定位入口与审计快照一起使用，后续镜像或
参考版本更新时重做差异审计，不沿用旧状态结论。
