# mHC / arch2201

## Persistent blockDim 合同

small project 按 panel_count×ceil(projection_columns/8)，mixed project 压紧 live row-group 的发射索引，仍使用原逻辑 group 与最大预算 ring 布局；stats 按行tile，stats_post 按行×列tile；combine/post_combine 按行，其余 state 按行×列tile。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

host由CMake构建，AICore通过已有DeepJIT按真实几何准备；裸C API和直接指针，静态事件。
`MHC.prepare(residual)`只准备当前stream的稳定GM rings；捕获前在实际stream上完整预热
所需调用。每个调用通过对应`prepare_mhc_*`共享已检查的host路径，只准备观察到的配置；
热调用与Graph replay不编译。切换几何需在捕获外预热，不预枚举入口目录。

| 入口 | 数据流 |
|---|---|
| project_small | 八个 Fn 行常驻 UB，BF16→FP32、乘法、block8/block8/row 归约 |
| project | AIC IEEE FP32 MMAD 与成对 AIV 转换/归约，双 GM ring |
| stats_scalar / stats_block | 单行 / 整 block resident Gather，复用同一 Sinkhorn 主体 |
| stats_post | 单行系数与隐藏列 tile 的 post，tile0 发布系数 |
| combine / collapse | FP32 加权、显式 BF16 collapse 边界；前者再做 FP32 RMS |
| mean / mean_single_tile | 多 tile 双缓冲 / 单 tile 单缓冲，保留顺序 FP32 求和 |
| post | FP32 线性组合、BF16 输出 |
| post_combine | BF16 updated、BF16 collapse，再 FP32 RMS |

`params.h`保留纯规划与布局；`geometry.h`从实际JIT配置派生device常量。
residual为BF16[M,B,H]，Fn为FP32[B*(B+2),B*H]，scale/base与系数均FP32。
B=1..8，H为128的正倍数且≤8192，M无硬编码上限。projection列按16对齐；
小投影compute tile与allocation pitch分离，间隙不读不写。mixed Fn源stride须≤UINT16_MAX。

投影保留原block8/block8/row归约、FP32 MMAD关闭HF32、两个AIV和双GM ring。
统计保留source-major[B,R,8]、20轮Sinkhorn、首轮行归一化无epsilon与live-column epsilon、
source顺序列和。scale/base每次invocation重新读取，统计输出仅写live rows。
state保留FP32累加→BF16 updated/collapse→FP32 RMS→BF16输出的全部舍入边界。
post_combine归一化固定两个half，COUNTER段使用repeat1，Reduce/Scalar边界显式恢复NORMAL。
各actor用InitSocState初始化默认状态并显式关闭FLOAT饱和；不依赖前一kernel遗留寄存器。

## 本轮裸 API / 实际配置迁移方案

保留全部数学顺序、分块、L1/L0和GM ring布局、FP16/BF16舍入边界与静态事件。
project_small/mixed、stats scalar/block/fused、state各真实数据流只准备实际调用配置。
入口不再接收重复几何packet；device直接引用编译常量。epsilon和packed column保留为
逐次调用的政策/选择标量，device系数/输入内容仍可在Graph中原地更新。

| 参数 | 分类 | 原因 |
|---|---|---|
| branches,width,project tile/panel/splits/row-groups,stats splits/state tile,worker budget,packed output columns,initial/normalize,single_mean | JIT输入 | 真实物理容量、已选择的tile/worker计划与数据流；不预枚举 |
| input width,projection columns/stride,panel count,UB/L1/L0偏移、任务步长、inverse width | 编译期派生 | 从绑定几何、实际plan和格式直接计算 |
| rows/padded_rows、GM地址、residual/Fn/scale/base/pre/post/comb内容 | runtime输入 | Graph固定地址、原地更新内容 |
| stats epsilon、mean column | runtime标量 | 接口允许逐次改变的数值政策与packed列选择 |
| row_tiles、当前task/panel/tail、有效行 | runtime派生 | actor与循环位置；保留真实尾部 |

| 内存 | byte offset / 容量 / 生命周期 |
|---|---|
| project small UB | SmallProjectionLayout：weights→value→products→raw→scratch→output→sums→stat，逐span累加；容量由panel与八列归约推导 |
| mixed project UB | ProjectionVectorLayout：raw→value→squared→scratch→sums→accumulator→product→stat；原两AIV各拥有半个row tile |
| mixed L1 | A[slot]偏移slot*tile_rows*l1_tile_k*4，随后常驻Fn[projection_stride,panel_k]；MTE2→MTE1 |
| mixed L0A/B | 各slot偏移slot*tile_rows/stride*64*4；MTE1→M，两个operand slot |
| mixed L0C | offset0，tile_rows*projection_stride*4；M→FIX→M退休 |
| stats UB | StatsLayout原a→b→stat→gate→bias→matrix→reduction→broadcast→column→ones→base→gate/matrix index→matrix bias，32B对齐 |
| state UB | Combine/Post/MeanLayout原公式与bank phase；BF16 collapse和norm weight常驻，phase-local output只在reader退休后别名 |
| mixed GM rings | inputs[group,2,tile_rows,panel_k]与products[group,2,tile_rows,stride] FP32，原分配与双向credit不变 |
| projection/squares GM | [splits,padded_rows,stride]与[splits,padded_rows] FP32；小project分配间隙不写不读 |

| actor / pipe对 | ID | 保护对象与首尾 |
|---|---|---|
| AIC MTE1→MTE2 / MTE2→MTE1 | 0/1 | A[2]，seed空槽、导入后回收、退出消费 |
| AIC M→MTE1 / MTE1→M | 0/1 | L0 operands[2]，MMAD后发布、复用前消费 |
| AIC MTE2↔MTE1 | 2 | 常驻Fn，panel载入及最后reader回收 |
| AIC FIX↔M / M→FIX | 0 | 单C0 export，首次seed与最终drain保留 |
| AIV MTE2↔V / V↔MTE3 / V↔S | 0 | 序列化输入/输出/统计Scalar交接，逐次消费 |
| AIV MTE2→V / V→MTE2 | 1/2 | raw双槽lookahead，实际后继才发reuse |
| AIV V→MTE3 / MTE3→V | 1/2 | packed双槽；退出仅消费实际pending |
| stats_post AIV MTE3→V | 1/3 | updated两个BF16 bank；显式pending，无隐藏事件管理 |
| mixed mode2跨核 | ready0/1,free2/3,product4/5,product-free6/7 | 原两AIV均参加；无后继不发credit |

删除Fp32Span/CounterTileMath指令同义词、Load/Store薄包装、UpdatedOutputEvents同步包装、
不使用的Norm参数/分支和宽ND2NZ逐行fallback。mixed的Fn源stride超uint16由host拒绝。
迁移后先独立参考、changed-input/state Graph/canary，再以冻结旧/新产物普通msprof逐项A/B。

裸C count API仅恢复NORMAL，原C++ count API还恢复全mask；在原count Cast/算术边界显式
恢复全mask，避免stats_post第二个destination等重复段读取count位图。此项保留原语义，
不是改变tile或数值顺序。

## 已撤销的 Fused statistics 编译选项试验

普通 msprof 完整混合面板显示 stats_post 的 Scalar 停顿增加。保持原平方和加载、
投影归并、20 轮 Sinkhorn、tile、post 缓冲及事件组织，单独比较 Bisheng O3。
当时仅 fused stats_post 选择该选项，未产生额外的策略轴。该试验已撤销，当前恢复
开工前 DeepJIT 默认 `-O2`。R34/R35 中真实M6/2048数值、Graph及对应性能属于O3
试验产物，不能转移给恢复O2后的代码，也不能据此证明原回退的源码根因。

框架head的collapse也接受二维`[M,B*H]`，由已知物理宽度计算H后reshape；M=0时不能使用`view(0,B,-1)`。二维M0/M1/M6、调用方输出和canary已补验，device分支不变。
