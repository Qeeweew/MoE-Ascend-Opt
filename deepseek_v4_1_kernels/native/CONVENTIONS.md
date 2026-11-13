# Ascend C kernel 代码标准

本标准约束本轮 native 算子重构，适用 `.asc`、device 私有/公共头、host binding/launch、
JIT 参数和对应验证。
**使用 DeepJIT、裸 Ascend C API、直接地址和提前规划的事件；以简单、可读的流水为目标。**
旧的“默认 C++ API”规范已被替代。本文规定目标，不能据此认定当前实现已经完成整改。

## 1. 支持域与改动边界

先在组件 README 写明实际调用与数学合同：

- 输入/输出的逻辑 shape、物理布局、stride、dtype、地址对齐和支持的倍数。
- weight/activation scale 粒度、压缩格式、舍入/饱和/clamp、累加精度和中间存储边界。
- 哪些值固定于一次绑定，哪些设备数据在 replay 中变化，哪些输出范围必须保持不变。
- 空工作、尾块、无效 slot、持久状态和 workspace 生命周期的真实语义。

只实现本项目实际使用的 910B 路径。通用 kernel 仍用通用的参数与命名，不能把
“当前由 V4.1 使用”变成写死 shape、核数、模型名或 batch 上限的理由。
可以要求输入按硬件/格式规定的倍数对齐，不必为任意输入写兼容算法。

API/可读性迁移保留已成立的数学顺序、tile、地址布局、缓冲数量、同步和调度。
改进算法、分块、prefetch 深度或数据布局作为独立改动，先有瓶颈依据，采用前证明收益。
不要为了减少类/函数数量改坏流水，也不要为了把文件拆短隐藏流水。

## 2. 参数、constexpr 与 DeepJIT

### 2.1 每个入口必须有参数分类表

| 类别 | 判定依据 | 表达与传递 |
|---|---|---|
| JIT 输入 | 稳定模型/格式几何，或真正改变指令、片上资源与流水的有限计划 | 实际配置加入 key/编译选项；device 直接使用模板参数或 `constexpr` |
| 编译期派生 | 只依赖上述配置、dtype、格式/架构约束 | 从常量计算，不再增加独立 key 或 runtime 字段 |
| 运行时输入 | 地址、请求 batch/M/T、由请求 extent 决定的 GM pitch，或可变设备数据 | 参数/设备张量；不按内容或地址编译 |
| 运行时派生 | 依赖 live 长度、路由、页表或请求状态 | 必要的 host/device 计算；固定部分先移到编译期 |

需要编译进去的典型参数：K/N、heads/head_dim、top-k、权重 batch/group 数、
量化 group、固定物理 stride、dtype/encoding/layout、tile/slot 数和 persistent worker 计划。
由它们决定的 panel 数、repeat 数、buffer stride、workspace pitch、倒数和偏移直接派生。
**已知且参与代码生成的量必须使用编译常量，不能只因旧 ABI 把它放在参数包就继续读取。**

请求 batch/M/T 不得直接进入模板、JIT key 或编译宏；固定 Graph 行容量也不能作为
例外。由它们决定的行循环、GM pitch 和有效 extent 使用运行时值。
允许根据 M/batch 选择真正不同的有限 tile、数据流、mask 粒度或资源计划；同一计划的
不同请求规模必须复用同一产物。不能把精确 M 换成 padded M 或裁剪 worker 数后继续特化。
权重 batch/group、固定 cache/state 总容量与请求 batch 分开；前者仍按实际模型布局编译。
例：GMM 的 K/N、packed panel stride、编码和 workers 已知；每个 expert 实际有多少行未知。
attention 的 heads/head_dim 与页物理 stride 已知；可见长度、页号、索引和请求状态未知。
不要通过读取设备 `.item()` 把后者“变成”编译期参数。

### 2.2 让常量真正进入生成代码

以通用 quantized grouped GEMM 为例，host 按实际配置提供 `QUANT_GMM_K`、
`QUANT_GMM_N`、`QUANT_GMM_BM`、`QUANT_GMM_WORKERS` 等编译选项；device：

```cpp
constexpr int kLogicalK = QUANT_GMM_K;
constexpr int kLogicalN = QUANT_GMM_N;
constexpr int kTileRows = QUANT_GMM_BM;
constexpr int kWorkers = QUANT_GMM_WORKERS;
```

这些是命名/常量传播示例，不是现有 launcher 已改好的声明。实际宏必须与 host key、
编译 flags 和源码同步更新，避免共存两套别名或遗漏缓存 key。

- host `const`、`constexpr` 函数声明、只读参数包、用了 JIT 后端，都不自动等于 device 常量。
- 不采用“先传 runtime packet，再逐项写回常量”模拟特化；直接引用编译常量，
  删除无用字段，避免额外 store、参数副本、`alloca` 和 `memcpy`。
- 不在每次 launch 重新拼字符串、解析参数、读源码、算 hash、查询设备或创建编译器。
- bind/prepare 准备并持有入口；Graph 捕获、热循环和 replay 不编译、不分配。
- 常量循环不等于全部 `unroll`。只展开实际小规模指令结构；较长 panel/job 循环保留可读循环，
  避免生成代码和编译时间膨胀。

### 2.3 核数与 Cube extent

persistent worker 数在 prepare 查询和选择后是该计划的编译常量，不写死 `20/40`。
区分 device 总容量、选定 worker 预算、AIC/AIV actor 比例、实际 launch grid 和 workspace pitch。
host 发射与计划一致；不能让 device 循环步长使用一个核数，而 workspace 按另一个核数布局。

所有 AICore 入口使用 persistent launch：prepare 选定的最大 worker 预算决定 constexpr
调度步长与 workspace 容量；实际 blockDim 可按运行时任务槽数裁剪，不加入 JIT key。
循环映射只省去首波无任务核，有后续波时保留完整预算；连续分片按非空分片数发射。
不能任意缩小 blockDim 后仍沿用最大预算步长而漏算任务。跨kernel只读取本次生产的槽；
设备路由决定归属时保留安全上界。host可确定的无任务actor不发射，删除device空闲核return；
普通零任务跳过发射，空元数据入口显式保留writer。混合AIC/AIV按完整组发射；
稀疏的逻辑group压紧为发射索引，并保持原workspace映射。接口见 JIT_HOST_API.md。

Cube 分配容量、调度 tile 与实际有效 extent 分开。稳定 BM/BN/BK 可以编译进去；
尾块 M/N/K 可以动态 Copy/MMAD。除非数据流、资源或调度真正不同，不为每种有效 extent
生成模板入口。不要沿用 AF 要求所有 Cube 计算块编译期确定的限制。

### 2.4 控制编译数量

只准备实际使用的配置，不能枚举 shape × workers × dtype × 所有策略的笛卡尔积。
key 只包含影响代码生成的独立配置；从其他 key 可推导的值不再形成一条特化轴。
真正改变流水的有限策略用命名 enum；不使用 `Geometry=0..6`、混合位域或多组无依据布尔开关。
记录本任务实际生成的入口数量、冷准备时间和使用的配置；不把有限 tile 计划数当成总产物数。

## 3. 命名标准

### 3.1 按算子职责命名，不给通用实现加模型前缀

`native/quant_grouped_gemm` 是通用算子，宏不得命名成 `DSV41_GMM_*` 或
`DEEPSEEK_*`。使用该算子自己的前缀，如 `QUANT_GMM_*`。
其他通用组件同理：`W8A8_*`、`ATTENTION_*`、`ROUTER_*`，不因源码位于本包就加 `DSV41`。
模板、内部 namespace、类型、函数和 device 入口同样表达操作职责。
只有确实承载特定模型策略/格式的代码，才使用相应模型名称。

命名整改同步处理 host 编译参数、device 使用点、JIT tag/key、测试和文档。
不加 `#ifndef 新宏 -> 旧 DSV41 宏` 的兼容层；清理过渡别名和重复来源。
既有 Python 包名/Torch 注册 namespace 是接口边界，按任务接口范围统一处理，
不能由改几个内部宏擅自扩大成全仓 ABI 重命名。

| 对象 | 规则 | 示例 |
|---|---|---|
| 文件、目录、namespace | `lower_snake_case`，按职责命名 | `cube_pipeline.h`、`quant_gmm` |
| 结构体、类、enum 类型 | `UpperCamelCase` | `TileShape`、`WeightEncoding`、`UbLayout` |
| 函数、方法 | `lower_snake_case`，动词表达真实工作 | `load_panel`、`compute_tile`、`store_tile` |
| 参数、局部变量、POD 字段 | `lower_snake_case` | `valid_rows`、`panel_slot`、`row_stride_elements` |
| 需区分类成员的私有状态 | 字段名尾加 `_` | `generation_`、`initialized_rows_` |
| 编译常量 | `kUpperCamelCase`，含含义和必要单位 | `kLogicalK`、`kInputOffsetBytes`、`kInputReadyEvent` |
| 必要的编译注入宏 | `OPERATOR_UPPER_SNAKE_CASE` | `QUANT_GMM_PACKED_K`、`QUANT_GMM_WORKERS` |
| SDK 指令/API/宏 | 保持 SDK 原名 | `asc_mmad`、`set_flag`、`__NPU_ARCH__` |

标准矩阵维度 M/N/K 可以按约定使用，不能在不同阶段让同一名字同时指逻辑 K、
packed K 和本次 dot K；分别写 `logical_k`、`packed_k`、`dot_k`。
地址/stride/容量用 bytes、elements、rows、blocks 等单位；禁止混用同名整数。
指针必要时注明空间，例如 `activation_gm`、`weight_l1`、`weight_l0b`、`accumulator_l0c`。
不要用 `a/b/x/tmp` 隐藏长期存活的缓冲职责。

### 3.2 不用宏和缩写缩短本应清楚的代码

宏仅用于编译注入、头文件保护和 SDK 必需条件；普通值用 constexpr，普通操作用函数。
不要新增 `UB()`、`S()`、`W()`、`COPY()`、`MMAD()` 之类宏或指令同义词。
不要堆叠 `inline __attribute__((always_inline))` 当作优化：遵循目标编译器需要的声明，
显式强制内联/禁止内联必须有生成代码依据。
一次资源操作或控制流写一条语句；少用嵌套三元表达式、复杂 cast 和一行多次状态修改。

## 4. 文件组织与抽象边界

| 位置 | 职责 |
|---|---|
| `ops/<op>.py` | 张量接口、显式准备、调用者持有的稳定资源；不复制编译器和同步框架 |
| `native/<op>/binding.cpp` | 必要的 host 合同检查、tiling/准备、当前 stream、Torch launch |
| `native/<op>/launch.h` | 精简的 host/device ABI、声明；仅放实际需要的字段 |
| `native/<op>/launch.cpp` | 实际配置的 DeepJIT key、准备与发射；不重复维护离线变体列表 |
| `native/<op>/<op>.asc` | device 入口、初始化和可顺序阅读的主流水 |
| 算子私有 `layout.h` / 阶段头 | 真实布局、资源和有完整职责的阶段；同步所有权属于该算子 |
| `native/common/` | 多算子实际共享的纯计算、格式、单位和架构合同；没有同步策略 |

不是每个算子都要有上述全部私有文件。简单 kernel 保持少量文件；复杂 mixed kernel
按真实 Cube/Vector/发布阶段拆分。不要制造通用 `BaseKernel`、allocator、queue、event manager，
也不要复制流水为每个 shape 一份源码。

项目 device 头使用带组件目录的 include，如 `<quant_grouped_gemm/layout.h>`，
保证 JIT 追踪依赖。头文件声明自包含，不依赖 include 顺序或外部匿名 namespace。
不跨算子借用私有头，例如 mHC 不能 include elementwise 的私有 vector 实现。
公共候选 helper 只有多个实际调用者、语义一致时才提取，不为预测未来复用而抽象。

允许封装：格式转换、纯向量运算、明确的 mask 操作、地址/布局公式，以及私有的完整阶段。
纯算术 helper 的前置 mask、有效范围、精度与副作用写清楚；不能隐藏 DMA、event、
跨核 flag、持久状态或 scratch 所有权。不能用一个通用 `reduce()` 偷带 Scalar 同步。

## 5. 裸 C API 与地址布局

### 5.1 API 的选择

默认使用目标 SDK 的公开 C API，总入口为 `<c_api/asc_simd.h>`，以及必要的公开指令接口。
使用 C++ 组织源码不等于使用 AscendC C++ Tensor/Queue API。
在阶段开始绑定一次带正确地址空间和元素类型的指针，直接执行 Copy/Vector/MMAD/FIX 指令，
不要在每条指令周围构造 Tensor view、descriptor 对象或做来回 cast。

若某个必须的操作只有合适的 C++ API，可以局部保留；先核实目标 SDK 实现中的
mask 设置、额外 barrier、寄存器写入、scratch 和事件依赖，并记录具体理由。
不能声称所有 C++ API 自动零开销，也不能为了“全部裸 C”重写已有可靠公共指令。
生产代码不直接 include SDK `impl/` 内部头；内部实现用于查合同，不作为长期依赖。
优先使用符合现有流水的非 `_sync` 原语，避免它与手工同步重复；先核对 `_sync` 的实际实现。

CATLASS 是可选参考，不是默认框架。只有确实使该段 Cube 计算更简单且符合性能/资源合同
才引入局部组件，不能绕过“静态资源、显式事件、无 allocator”的要求。
不叠加两套事件所有权；不能把旧流水迁到 Block 组件后再叠一层手工同步。

### 5.2 资源布局必须显式

不实例化 `TPipe`、`TBuf`、`TQue`、`TQueSync`，不使用隐式 allocator 或 Scratch 查询。
每块 UB/L1/L0/GM workspace 在组件内给出表：

| buffer | 空间、类型 | offset bytes | capacity bytes | 对齐 | 生产/消费阶段 | 何时允许别名 |
|---|---|---|---|---|---|---|
| 输入 slot | UB/L1 等实际空间 | 由前一 span 累加 | 从格式和容量推导 | SDK 指令对齐 | Load → Compute | 消费退休之后 |

偏移按唯一公式计算，host workspace 分配与 device 访问共用同一合同。
布局静态时用 constexpr 和 static_assert 检查对齐/总容量/重叠。
确有依赖 runtime extent 的布局，只在入口推导一次，不在每个 tile 内重复搭建地址表。
修改布局或 overlay 要给出存活区间；“都用静态地址”不等于可以随意让两个流水复用同一 span。

DMA 参数单位必须对应 SDK：字节、元素、32B block、fractal、repeat stride 不能混算。
GM 大矩阵偏移用能覆盖实际范围的整数；调度标量用满足范围的简单类型，不无故全面升级到 64 位。
不要用全缓冲清零掩盖未定义 padding。只初始化被实际读取而未写入的 lane，写明其数学值。

资源预算使用安装 SDK 的 arch2201 合同及项目架构头，不查询设备 UB 容量，也不添加猜测容量 fallback。
SDK 保留区与可用空间按实际使用的服务合同处理，不能为通过 static_assert 无依据加回。

## 6. 事件和流水：先规划再编码

### 6.1 每个入口/actor 的事件表

写清：**actor + producer pipe + consumer pipe + event ID + 保护对象 + 生命周期**。
至少列出首次可用状态、发布点、等待点、何时可复用、最后一轮如何消费和退出如何退休。

| actor | producer → consumer | ID/slot 公式 | buffer/含义 | 首次状态 | 发布/消费 | 最后一次 |
|---|---|---|---|---|---|---|
| AIV | MTE2 → V | `kInputReadyEventBase + slot` | 输入已可读 | 未发布 | copy 后 / vector 前 | 每次发布有对应消费 |
| AIV | V → MTE2 | `kInputReuseEventBase + slot` | Vector 不再读输入 slot | 空 slot 首次无需等 | vector 最后读取后 / 下次覆盖前 | 未再覆盖时按协议收尾 |

上表是填写格式，不是所有算子通用分配。事件由自己的完整流水确定，不能直接复制别的 kernel 的 ID。
同一 pipe 对内同时存活的 token 不能共用 ID；不同 pipe 对按硬件命名空间规划。
本项目可用 ID 为 0..7，没有 TPipe 隐含保留区。不要把 7 当万能 event，也不要认为 0..2 被框架占用。
若所选 SDK 对某个 pipe 对/指令有额外限制，以实际合同为准，并写出依据。

### 6.2 同步直接写出来

```cpp
constexpr uint32_t kInputReadyEvent = 0;  // AIV MTE2 -> V，单输入 slot。

// 前面的 GM -> UB copy 完成后，Vector 才能读取输入。
set_flag(PIPE_MTE2, PIPE_V, ::event_t(kInputReadyEvent));
wait_flag(PIPE_MTE2, PIPE_V, ::event_t(kInputReadyEvent));
```

直接使用 SDK 原名；`asc_sync_notify/asc_sync_wait` 等版本内公开等价原语若被选用，
也必须显式展示相同 pipe/ID，并在该 kernel 内一致使用。不要再定义项目层
`Signal`、`Await`、`fence`、`Dependency<...>` 去改名或偷偷选择 ID。

`set_flag` 是生产者完成标记，`wait_flag` 是消费者依赖，不是全流水 barrier。
区分同 pipe 顺序/必要 barrier、跨 pipe event、跨 AIC/AIV flag、任务结束；不能互相替代。
禁止运行时获取/分配/释放 event ID，包括 SDK helper 中的隐式 `GetTPipePtr()`。
sync helper 只允许存在于有完整职责的私有流水阶段，不能进入 `common/`。

### 6.3 首轮、稳态、尾轮都要推演

对每个 slot 分别说明：第一次是否需要等待、上一消费者在哪里退休、下次生产者何时覆盖、
最后发布的 credit 谁消费。局部 Set/Wait 数量相等不等于协议正确，还要证明发生顺序。
不要给不存在的 slot 预发 credit，不要遗留下一次 invocation 会误消费的 token。

混合 AIC + AIV 明确 actor 比例和地址映射。GM 发布需要生产者写回完成与消费者读取次序；
消费者完成读取前不能归还可覆盖 credit。跨核 flag ID 与本地 event ID 分表，不混为同一资源。
所有参与者即使没有有效行，也按真实协议完成需要参与的 handoff；是否允许直接返回由任务映射决定。

退出只退休实际仍在使用的流水/缓冲。不要每个 tile 插 `PIPE_ALL`，也不要为删除 TPipe
顺便丢掉原本必要的尾部依赖。实现应能顺序读出 Load → Compute → Store 和多槽重叠关系。
auto-sync 逐入口声明；手工管理的入口在核对完整依赖后使用既有显式同步编译选项，
不全局切换其他尚未审计的算子。

## 7. Cube、Vector 和初始化的专项要求

### Cube

- 分清 GM→L1、L1→L0A/B、MMAD→L0C、FIX→GM 的资源与依赖。
  说明 operand slot、accumulator 的所有者以及下一次可复用的条件。
- MMAD 的 M/N/K、累加初始化、unit flag、矩阵状态和 Fixpipe 模式逐项对应目标 SDK/硬件合同。
  不能根据函数名推断是否自动等待，不能将 C++ API 的额外 barrier 原样又加在裸指令后。
- 短矩阵 MMAD 是否需特定 `PIPE_M` 依赖，必须查 910B 指令和实际调用序列；
  不能无依据删除已有依赖，也不能给所有 MMAD 无条件补一个 barrier。
- 非默认矩阵寄存器改变、L0C footprint 改变和 ND export 的同步单独说明。
  不因 constexpr 整改改变矩阵方向、row stride、padding、unit flag 或 lookahead。

### Vector

- 写明 mask 模式、元素数、repeat/stride，以及 helper 是否改变 mask。
  count-mask/NORMAL 切换在清晰边界完成，不反复做无用设置。
- reduction 的实际累加顺序、结果寄存器/UB 写回、Scalar handoff 公开可读；
  不用带隐式 allocator/event 的高层 reduction 掩盖流程。
- Cast 的舍入/饱和、中间 FP16/BF16 存储、次正规数、INT8 负极值按真实数值合同处理。
  不因 API 替换改变这些边界；测试覆盖合同内确实可能出现的值。

### 初始化

每个入口为自己依赖的寄存器/精度/mask 状态负责，不能依赖上一个 kernel 遗留状态。
初始化只有一个明确所有者；若入口使用 `InitSocState()`，逐项核实它在当前 SDK/actor
已经设置的默认状态，私有 AIC/AIV 阶段不重复设置。
非默认设置、阶段内 mask 恢复、真正被读取的 padding 初始化和必要同步不算重复初始化。

`SetSaturationFlag<SaturationMode::FLOAT>(false)` 这类调用不能按字面名称猜作用，
需要跟到实际寄存器位和 dtype 行为，确定 IEEE Inf/NaN/饱和合同后决定。
检查的目的是保留必要状态、删除同值重复写入；不为“保险”把默认寄存器整套写两遍。

## 8. 不做防御性编程

host 在准备阶段确立真实支持域，device 按已成立的条件直接执行。
必要合同检查与给不存在的输入实现通用 fallback 是两回事；禁止后者，避免前者在各层反复重复。

| 情况 | 规定做法 | 不要做 |
|---|---|---|
| ND2NZ 源 stride 超过 uint16 字段 | host 检查字段范围并拒绝 | `CopyWideActivation`、device 宽 stride 分支、逐行兜底 copy |
| 当前接口只接受固定 dtype/layout | host 检查一次，编译相应路径 | kernel 中试探 dtype、任意 layout fallback、捕获异常切 backend |
| shape 需格式倍数 | host 明确倍数并检查 | 给根本不使用的任意 shape 补完整兼容算法 |
| 编译期已保证 buffer 容量 | 布局公式和 static_assert | 每 tile 再查容量、动态申请更大 scratch |
| 只有一种数据流 | 直接实现该数据流 | 多个永不选择的策略、可空指针/默认参数层层兜底 |
| 真正的 live 尾块/空路由/无效 slot | 按接口语义处理 | 将实际会发生的情况当“不可能”并删掉必需逻辑 |

不要新建通用“安全加载器”、输入修复器、自动 backend 重试或运行时 capability fallback。
同一合同由明确的 host 边界负责；内层 pipeline 不再次确认调用者已经保证的条件。
性能采集对任务身份的核实属于测量正确性，不是给 kernel 增加运行时防御逻辑的理由。

## 9. Magic number 与调优依据

每个非平凡常量属于以下一种：

| 来源 | 要求 |
|---|---|
| 模型/调用配置 | 从 host/JIT 传入，不在通用 kernel 中写固定 shape 或 core 数 |
| dtype/压缩格式 | 从类型大小、位宽和格式合同推导，注明如 nibble/group 的含义 |
| 指令/架构限制 | 对应实际 SDK 字段、对齐、fractal、repeat 或资源定义 |
| 有限 tile/流水容量 | 名称表达资源/调度作用，说明约束和沿用或选择依据 |
| 性能策略阈值 | 有对应 workload 的比较证据，不能凭感觉写常数或混入 API 迁移 |

字面 `0/1`、标准循环增量无需逐个另起名字；事件 ID、布局偏移、unit flag、掩码位域等
必须有语义。不要用 `kTwenty`、`kHidden5120` 给硬编码换皮，也不要为了避免字面量
增加会遮住指令含义的包装层。

## 10. Host、CMake、Graph 与发布

- 组件清单只维护 `native/components.json` 一份，复用现有 CMake/builder。
  host 用统一 C++20 扩展；AICore 交给固定版本 DeepJIT；`grouped_gemm_metadata` AICPU 暂留 AOT。
- 预编译与 bind 共用实际入口选择/参数来源，不新增第二张变体表或 shape 扫描列表。
  host/device ABI 一起修改，移除无用字段和旧注册/调用，而不是保留一层兼容转发。
- 根据当前 stream 发射，workspace 按实际 device/stream 合同隔离；不能缓存旧 stream
  导致普通调用/Graph 空发射或发往错误 stream。
- Graph 生命周期内 input/output/workspace 地址稳定；设备 metadata 只原地更新。
  prepare、首次分配、device 查询和预热在捕获前完成。
- host 库、device 源快照和 JIT cache 使用既有不可覆盖发布机制；不要自建第二套校验/缓存框架。
  比较和资格绑定具体发布身份，源码改动不能靠重用旧报告取得资格。

构建与提前准备见 [构建说明](../docs/build.md)，物理设备绑定和数值/Graph 入口见
[测试说明](../tests/README.md)，采集口径见 [benchmark 合同](../benchmarks/README.md)。
SDK 接口以实际安装头和 `reference/cann-source/asc-devkit-public-v9.1.0/` 的目标架构实现核对。
旧设计文档、参数进度表和 README 只提供历史线索；冲突时按用户最新要求和本标准整改。

## 11. 验证与性能结论

按顺序完成：代码/合同自查 → 相关 host 单测 → 组件构建与实际配置准备 → 独立数值 →
非默认 stream/Graph 更新与地址稳定性 → 最终产物的性能/PMU。
阶段未完成就明确记录，不从“用了 DeepJIT”或“已编译”推导 kernel 已迁移成功。

测试范围围绕实际改动：真实 decode/prefill、6 token、较大 M、允许的不同几何/尾块、
空工作以及状态/路由更新。删除不再支持范围对应的 device 测试，改为 host 合同检查；
不为历史越界测试恢复无用 fallback。无需为纯改名或缩写包装另写一批镜像实现的测试。

性能只使用普通 msprof 导出的 kernel `Task Duration(us)`；`op_summary` 文件名不等于
`msprof op` 子命令。排除 JIT、输入构造、传输、host 发射间隔；多入口调用保留逐 kernel
结果，任务耗时和不冒充完整调用延迟。不将 eager/Graph 分成两套性能结论。

A/B 使用相同物理设备、数据、布局、workspace、预热和缓存策略，保存原始配对样本。
用户允许忽略 1% 以内小差；不得用这一门槛引入明知无收益的调度变化，也不自动围绕
小于 10 us 的任务反复试验 host/Event/Graph 开销。超过门槛先核对实际代码/产物和测量归属，
再针对差异定位，不先臆测“constexpr 使它变慢”。

结合普通 msprof 的任务 PMU 做 roofline：有效/补齐 Cube 工作量、Vector/SFU 工作、
逻辑 payload、包含 L2 命中的 GM 前端流量、可观测的物理 HBM 流量分开。
缺失/sentinel 不作为 0，重叠 pipe 时间不相加；不同 dtype/core/tiling 的经验结果不冒充理论屋顶。
已有可靠结果可复用为对照记录，不自动重测全部；用户要求暂停测量时先完成代码整理。

## 12. 每个组件的交付核对

1. README 有真实合同和逐参数分类，JIT key/flags/device 表达式一一对应。
2. 命名按算子职责；通用实现没有 `DSV41`/模型前缀宏和多余兼容别名。
3. 主流水可顺序阅读；有内存表和 actor/pipe/ID/生命周期事件表。
4. 静态地址和 ID 已确定，没有 allocator/event pool，也没有 `Await`/`Signal` 等同义词层。
5. 不存在的情况从 host 支持域排除，device 没有对应 fallback 和重复检查。
6. API 替换没有夹带数值、tile、布局或同步调度变化；优化/正确性修复单独说明依据。
7. 实际准备入口数量、冷准备时间、独立数值、Graph、性能/PMU 的通过和缺项如实记录。

以上是代码交付标准，不是自动启动全量测试的脚本清单。原始实验产物放忽略的 `runs/<task>/`，
正式文档只保留用法、合同和可核实的验收结论。
