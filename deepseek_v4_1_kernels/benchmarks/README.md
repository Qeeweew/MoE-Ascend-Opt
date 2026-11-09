# Native benchmark 合同

性能入口只使用普通 `msprof --task-time=on` 的 `op_summary` 中
`Task Duration(us)`。`op_summary` 是普通 msprof 的导出文件名，不表示使用
`msprof op`。Graph replay 的数值和地址稳定性由 `tests/` 验证。

代码分四层：

| 文件 | 职责 |
|---|---|
| `workload.py` | 一次调用的输入合同、命名设备阶段、独立校验和状态恢复 |
| `capture.py` | 预热、当前 stream 上的发射和 task 边界记录；不计算耗时 |
| `msprof.py` | 仅 CPU：按设备、stream、task 边界关联 CSV，检查归属并汇总 |
| `__main__.py` | 普通 msprof 进程与产物目录；不构建 kernel，不修改算子函数 |

算子 fixture 只创建输入、预绑定调用和数值检查，不实现自己的计时循环。
禁止从 `runs/` 导入驱动或使用 monkey patch 替换计时函数。
构建、独立正确性检查、性能采集是三个显式步骤，不能由检查脚本自动启动性能扫描。

每个阶段必须声明实际设备任务的名称和类型。采集记录调用前后的 task ID，
解析器检查该边界内**全部**任务及其顺序；禁止从最后一个 task 倒数若干项猜测流水。
状态恢复在记录边界之前，校验在同步之后；二者都不能计入阶段时间。
多入口调用报告每个 kernel 和设备任务耗时之和，不能把这项和称为包含等待间隙的
完整调用延迟。原始任务 PMU 保留，跨 Cube/Vector 的 pipe 时间不能直接相加。
单次采集的task ID不能回绕；完整专家bank含大量独立任务时，减少重复次数或拆成
独立面板，保持实际矩阵/专家规模。解析器遇到重复身份会拒绝结果，不猜测任务归属。

输入、输出和 workspace 在预热后地址固定。计时期间不能编译、分配张量、
访问 `.item()`、构造 Graph 或临时改变缓存策略。小于 10 us 的任务仍报告实测
kernel 时间，不靠 host/Event 区间判断性能，也不自动发起追测。

产物写入显式、全新的 `runs/<名称>/`：host 库 SHA256、发布 manifest 的设备源码签名、
物理设备映射、输入配置、随机种子、预热和样本数、任务计划、原始 profiler 输出及报告
放在同一个目录。不得覆盖先前结果；失败保持失败状态，不能因 msprof 返回 0 判通过。
同一进程只加载一个 Torch 扩展版本；历史 ABI 的对照需单独实现明确的 adapter，不能
把不同版本的 Torch 注册库硬塞进同一进程。

A/B 只有在输入、状态恢复、缓存策略和阶段合同相同且样本有明确配对时才计算
配对变化。原始差值全部保留，1% 以内忽略；超过1%标为待审查，结合重复性、绝对
差值和测量波动判断是否基本不退化，不机械把所有正差判失败，不扣控制实验偏差。
单份采集只报告耗时，不据此声称通过不回退验收。
roofline 的独立工作量与原始 PMU 分开记录：有效/补齐计算、逻辑 payload、
GM 前端流量和物理 HBM 流量不能混用。没有观测值的指标保持缺失。

显式采集入口如下；每次使用实际不可覆盖产物与全新的输出目录：

```bash
python -m deepseek_v4_1_kernels.benchmarks run \
  --physical 7 --library /path/to/versions/<sha>/libdsv41_kernels.so \
  --factory deepseek_v4_1_kernels.benchmarks.cases.quant_grouped_gemm:create \
  --case runs/gmm-case.json --output runs/gmm-capture --dry-run
```

`gmm-case.json` 示例：`{"k":288,"n":5120,"counts":[6,6,6,6,6,6],"format":"int4"}`。
去掉 `--dry-run` 才会显式启动采集。`--aic-metrics PipeUtilization` 可附带任务 PMU。
离线解析使用 `python -m deepseek_v4_1_kernels.benchmarks.msprof --profile DIR
--plan PLAN --output NEW_JSON`，不访问 NPU。

所有 native 组件已有对应 fixture；逐入口覆盖和未完成范围见
[清单](cases/README.md)，代码覆盖不等于设备验收。旧 Event/Graph/msprof-op 驱动已删除，
独立 payload 计算保留在 `traffic.py`，原始历史结果归档到忽略的 runs。
新解析器拒绝缺少前边界/任务名称的旧 plan，不补造采集身份。

`roofline.py --task-json TASK_ROW --useful-flops N --output NEW_JSON` 接受已关联的普通
msprof 单任务行；它保留原始 task PMU，未观测 GM/HBM 指标保持缺失。
历史 OpBasicInfo/Memory CSV 只可通过显式 `--profile` 离线分析，不发起 profiler replay。

`cases.suite:create`可将显式JSON `cases`列表组合为一个resident workload：每项包含唯一
`name`、`factory`和`case`，采集仍记录每个阶段的完整任务边界。全部恢复与独立校验在
测量边界之外，按列表顺序预热/执行；A/B须使用相同顺序与缓存策略。

历史host ABI需要对应Python接口时，显式传入`--operator-python-root /snapshot/package`。
该目录的`ops/`逐文件SHA256写入request/plan并在采集前核对；只替换算子接口搜索路径，
fixture、独立参考、collector与parser共用当前实现。此选项不切换device源码或覆盖产物。

对照 Git HEAD 的完整实现时使用 `--implementation-root /head/package`，HEAD AOT 库同时
传 `--aot-manifest /head-build/manifest.json`。该模式在新进程切换完整 `ops/runtime/config`
和 `ascendflow_ops`；共享当前 fixture、独立参考、collector 和 parser，不能用当前 ABI 的
loader 加载 HEAD 的库。HEAD 原为 AscendFlow 的组件仍调用其原实现。显式设置编译器及
虚拟环境依赖的 Python 路径；普通 msprof 会将虚拟环境可执行文件解析为真实 Python 路径。
request/plan 保留 Python 源码、实际导入模块、AF ready 记录、库与 device cache 哈希及编译命令。

`run` 在性能采集前独立执行一次 eager/Graph 检查。相同产物、完整实现、fixture/reference
哈希、case、seed 和物理卡可用 `--qualification /first/checks.json` 复用该检查；采集进程仍执行
独立数值校验。W8A8 fixture 的 B=1 使用生产二维输入，B>1 才用三维输入；可用
`changed_input=true` 检查两组激活原地交替更新后的 replay。Engram host fixture 查询实际页节点，
`numa_node` 可要求这些采样页位于指定节点，A/B 还须使用相同固定 CPU affinity/first-touch 政策。

跨进程固定产物比较使用`python -m deepseek_v4_1_kernels.benchmarks.compare --pair
A/summary.json B/summary.json --output NEW_JSON`；可重复`--pair`显式列出AB/BA上下文。
输入、随机种子、预热次数、物理卡、任务顺序和工作量ledger须相同；缺失seed/warmup的旧summary须从保留的完整plan重新解析。每个上下文、阶段与子任务分别保留原始
样本和配对变化，任何一项超过1%都标为待审查，不靠多任务总和或跨上下文平均值放行。

W8A8 的 `cases.frozen_w8a8:create` 可比较原 AF 发布二进制与当前 native：case 显式
固定每个 ready 记录及其 SHA256，适配器核对 library SHA256、实际几何、公开 C ABI
和设备核数。双方共用输入、权重、Q/scale、输出和 GM workspace 地址；只加载一个
Torch 注册库，AF 通过其原 C ABI 在 collector 当前 stream 发射。固定 payload 的
相邻 AB/BA 用于分离跨进程 allocation/cache 波动，变更输入 Graph 资格仍单独验证。
原 ready/编译命令/source/device binary 身份保留在 case 与 ledger；不重新生成基线
kernel，不引入生产 AF 依赖。结果仍逐语义阶段和任务报告，不能只看整个面板总和。

算法的设备任务数量/类型不同时显式加 `--different-implementations`，按同名语义阶段的完整
任务和比较；双方逐任务耗时仍在原始 summary 中，不按索引强行配对不同职责的 kernel。

同一显式性能面板可先经`tests.operators.test_benchmark_fixtures --physical 7 --suite-case
CASES_JSON --output NEW_DIR`验证：所有成员的独立参考、完整交错Graph、三次恢复/replay和
稳定地址均检查通过后，才启动普通msprof采集。

采集request/plan记录并核实应用CPU affinity，跨进程比较拒绝不同affinity。
注册host读取的A/B还须固定first-touch政策；CPU邻近NUMA节点不自动证明实际页放置。
