# CMake host 扩展与 DeepJIT device 构建

CMake 构建一个 C++20 Torch-NPU 扩展 `libdsv41_kernels.so`，负责张量合同、
host tiling、当前 stream 和已有 AICPU metadata。AICore 算子的编译、缓存与加载
统一交给固定版本 DeepJIT；device 默认裸 Ascend C API，C++ 用于模板与 constexpr 等代码组织。
生产路径不依赖 AscendFlow、xDSL 或 Z3。
详细代码标准见 [native/CONVENTIONS.md](../native/CONVENTIONS.md)。

## 构建与提前准备

环境需要 GCC/G++13、CMake≥3.22、Torch/Torch-NPU、CANN9.1 和 libnuma 开发库。
项目的构建器显式选择 `g++-13`，不更改系统默认 GCC。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m deepseek_v4_1_kernels.build --jobs 2

# 同一目录增量加入组件；组件名来自 native/components.json。
python -m deepseek_v4_1_kernels.build --components elementwise attention

# 独立产物并提前编译该组件的全部有限 device 变体。
python -m deepseek_v4_1_kernels.build --components quant_grouped_gemm \
  --output deepseek_v4_1_kernels/build/quant-gmm-check --jobs 2 \
  --precompile-device --physical 7 --precompile-config runs/<task>/geometry.json
```

`--components` 与该构建目录此前选中的组件取并集。`--jobs` 限制 host 构建并行度；
显式 device 预编译将实际入口放入有界编译队列，不按输入尺寸生成笛卡尔积。
`DSV41_JIT_COMPILE_THREADS` 控制该队列并发，默认 8；主线程在编译完成后加载 handle。
编译队列进度默认静默，显式设置 `DSV41_JIT_DEBUG=1` 才打印。
需要稳定几何的组件通过 `--precompile-config path/to/geometry.json` 指定实际配置。
JSON 将组件名映射到具名参数对象的列表，例如：

```json
{
  "quant_grouped_gemm": [{
    "k": 5120, "n": 576, "experts": 384,
    "block_m": 16, "encoding": "mxfp4", "workers": 0
  }]
}
```

这些是调用者实际使用的配置示例，不是输入尺寸限制或预展开表。参数名对应该版本的
`precompile_<component>` Torch schema；每个对象只准备这一组参数，不交叉展开列表。
所有所选组件的必需参数在开始准备前一起检查，缺失实际几何时明确报错；不猜模型尺寸。
无几何参数的组件仍可省略配置。通过算子 `bind/prepare` 提供真实输入同样会提前准备
实际入口，无需另写配置文件。
Host 使用共用 Torch/DeepJIT 预编译头。AICore 在 DeepJIT 后端另行缓存 Cube/Vector
各自的 SDK PCH，第一次准备后供不同项目几何宏复用；AICPU 保留原编译路径。
`DSV41_JIT_USE_PCH=0` 显式关闭 device PCH，供编译 A/B 使用。
`--physical` 将指定物理卡映射到逻辑0。编译/加载需要可用的 NPU 上下文，不能将
`compile_without_load()` 描述为无设备编译。

未显式预编译时，算子构造或 `bind()` 可以准备所需入口。捕获前必须完成准备与预热；
热循环和 Graph replay 只使用已有 handle，不编译、不解析源码、不算 hash 或查磁盘。
冷入口在捕获中被明确拒绝。每次 launch 读取当前 stream，workspace 按调用合同隔离。

预编译缓存的独立验收可使用 `tests.integration.test_native_precompiled --trace-commands`：
进程级 `execve` 跟踪覆盖 C++ DeepJIT，拒绝实际编译/链接；Python audit 单独阻止 AF 等
导入。冷进程仍查询 Bisheng/linker 版本以校验缓存身份，允许版本探测不代表可以移除工具链。

`grouped_gemm_metadata` 的 AICPU 路径保留 CANN AOT 构建：当前 DeepJIT 的
AICPU bootstrap 未通过此环境资格，不能用它替代已经验证的路径。

## 不可覆盖发布与增量缓存

构建器校验所选 host/device 源及头依赖，成功后原子发布：

- `versions/<release>/libdsv41_kernels.so` 与 manifest：host ABI及库身份、选中组件、源快照与工具链签名；release包含完整源身份，重复构建不改写历史manifest。
- `sources/<bundle>/`：稳定的 device 源、私有头、必要第三方代码；不会覆盖已加载版本。
- `jit-cache/`：DeepJIT 原子缓存入口，每个逻辑入口及有限选项单独跟踪源码/头依赖。

纯 device 实现变化可复用 host 二进制，发布新的源快照。host ABI、binding 或
host tiling 变化仍由 CMake 追踪并重编。失败保留原发布；历史产物不自动删除。
构建目录另存实际host库对应的内容账本，独立于已发布manifest。
源码/头内容变化却保留旧mtime时强制clean，防止copy2或分支恢复漏编；账本缺失、
上次构建中断或库被外部CMake改写时也先clean。正常新mtime修改仍按CMake增量。
这解决了仅对源码计算hash、却将旧object发布为新源码版本的问题；纯device `.asc`
及文档变化不触发host clean。未验证的既有构建目录首次会完整重建。
版本manifest先于库别名发布；显式预编译按manifest中的不可覆盖库路径工作。
SDK和第三方内容纳入签名，项目 include 由 DeepJIT 递归跟踪。
修改一个私有头会使依赖它的入口重新编译。实际稳定几何或 persistent worker 计划
变化时按需生成对应入口，live 行数和路由变化不编译。
升级 CANN/Torch 工具链后用 `--force` 重建并重新验收。

源快照在rename发布前复核复制结果、生成的身份头、文件清单和bundle元数据；
已存在的同名快照也接受同样复核，拒绝残缺或额外混入的文件。复制期间源文件变化
会使本次构建失败并清理临时目录，保留原库和manifest。
加载时按DeepJIT实际SDK选择顺序，核对所选SDK头文件内容与发布签名，之后才注册
Torch扩展；首次创建device runtime还会拒绝配置后切换SDK根目录。
这些检查只在构建/冷加载发生；运行中应保持SDK文件与环境稳定，不逐次检查热调用。

测试通过 `DSV41_NATIVE_DIR=/path/to/versions/<release>` 选择固定版本。
Torch 注册为进程全局；同一进程只加载一版扩展。切换版本使用新进程，已有 Graph
继续持有旧 handle 和稳定地址。不要重编覆盖被进程加载的库。
直接 CMake 可检查 host 链接；可运行的发布包应通过构建器生成 manifest 与源快照。

## 代码和变体边界

| 位置 | 职责 |
|---|---|
| `native/<op>/binding.cpp` | 张量/别名合同、host tiling、stream与launch |
| `native/<op>/launch.cpp` | 同一份有限入口登记、准备与热调用 |
| `native/<op>/*.asc`及私有头 | 实际 runtime extent、资源布局、流水、同步和排空 |
| `native/common/` | 共享纯算术/格式/架构合同与host支持；没有公共同步策略 |
| `builders/` | CMake host/AICPU构建、源快照与原子发布 |
| `runtime/` | DeepJIT配置、加载、提前准备与稳定资源 |
| `ops/` | 公共张量接口、workspace、预绑定调用与组合 |

bind 时稳定的几何/stride/tile 配置可按实际使用进入 DeepJIT key并用constexpr实现；
编译数量和并发有界，不预展开尺寸组合。live行数/长度、路由、page内容保留运行时。
persistent最大worker预算由prepare查询确定并用于constexpr；blockDim由运行时任务数裁剪，
不加入JIT key，调度步长和workspace容量保持最大预算合同。
Cube Copy/MMAD/Fixpipe 的边界使用实际 extent，具体参数分类见统一规范。
device 默认裸 C API；不增加 `Await` / `Signal` 等指令同义词包装。
CATLASS 仅在简化实际 Cube 段且保持资源/事件单一所有权时局部使用。
遵循[统一规范](../native/CONVENTIONS.md)。

quant_grouped_gemm 保留有调度/存储差异的有限 BM/BN 计划与编码；实际 K/N、expert 数和
worker 计划按绑定进入编译配置，只准备真实使用的配置。有限 tile/encoding 组合数不等于
所有稳定几何的 JIT 产物总数，不能继续用历史 18/27 项作为当前总入口数。
可选 `--enable-mxfp4-fp16-scales` 仅增加参考编码。其他组件入口和资源预算见各自 README，
参数整改、代码审查与验收状态分别记录。

## 验证

```bash
DSV41_NATIVE_DIR=/path/to/published/build/versions/<release> \
  python -m pytest deepseek_v4_1_kernels/tests/unit -q
python scripts/prepare_dsv41.py --output /path/to/published/build --check-only
```

`--check-only` 只读检查发布清单，不创建 DeepJIT runtime 或初始化 NPU。
数值与 Graph 按[测试入口](../tests/README.md)显式绑定物理卡；性能须对最终固定版本
做成对 A/B，统一用普通 msprof 的 kernel `Task Duration(us)` 与任务 PMU/roofline。
不使用 msprof op 或 Event/Graph 区间代替 kernel time。编译通过、数值通过与性能通过分别记录。
构建、测试产物分目录，原始 JSON/CSV/trace 放忽略的 `runs/`。
单算子资格不能替代全模型质量、跨 batch 一致性或端到端验收。
