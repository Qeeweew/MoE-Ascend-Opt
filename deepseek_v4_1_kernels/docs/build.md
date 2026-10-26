# 独立算子库的构建策略

当前使用 **按算子增量构建、离线 shape specialization、不可覆盖的产物路径**。
不编译 vllm-ascend 全库，不在 import / forward 自动 JIT，不调用安装脚本修改 SGLang。
最终 wheel / ACLNN 注册方式留到模型接入阶段决定；现阶段 Python 接口直接加载共享库。

## 环境和命令

以下均从仓库根目录运行。当前 CANN 为 `/usr/local/Ascend/cann-9.1.0`，目标 `dav-2201`。
原生构建仅需 Python 标准库、g++、CANN，不依赖 Torch 或 xdsl，也不初始化 NPU。

```bash
python -m deepseek_v4_1_kernels.build --jobs 2
# 只改一个算子时只构建它；QLI运行另需schedule组件
python -m deepseek_v4_1_kernels.build --components engram
python -m deepseek_v4_1_kernels.build --components qli schedule
```

AscendFlow 使用独立环境。此环境已经建好；若重建，保留与当前worktree匹配的依赖：

```bash
python -m venv --system-site-packages deepseek_v4_1_kernels/.venv
deepseek_v4_1_kernels/.venv/bin/pip install xdsl==0.73.0 z3-solver==4.15.4.0
deepseek_v4_1_kernels/.venv/bin/pip install --no-deps -e ./AscendFlow

# 十二个默认入口：RMS/SwiGLU、C0/C1/C2、draft gather/attention、mHC三项、dense和wo_a
# 建库不初始化NPU，可以与其他卡上已加载旧版本的测试隔离进行。
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build --backend ascendflow --jobs 2

# 额外shape显式放到另一个目录，不覆盖默认shape选择
# B4T16无需同时重建动态M的两个elementwise算子。
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build --backend ascendflow \
  --operators swa c1 c2 --batch 4 --tokens 16 --max-seq 1024 \
  --output deepseek_v4_1_kernels/build/af-b4t16
```

专用投影可以直接构建到独立目录，避免不同参数互相覆盖公共选择：

```python
from deepseek_v4_1_kernels.builders.ascendflow import build_operator
build_operator("dense_projection", "deepseek_v4_1_kernels/build/shared-up",
               K=5120, COLUMNS=2304)
build_operator("dense_projection", "deepseek_v4_1_kernels/build/shared-down",
               K=2304, COLUMNS=5120)
build_operator("dense_projection", "deepseek_v4_1_kernels/build/c2-project",
               K=5120, COLUMNS=512, OUT_DTYPE="f32")
build_operator("rms_norm", "deepseek_v4_1_kernels/build/index-norm", D=128)
build_operator("draft_window", "deepseek_v4_1_kernels/build/draft-b1",
               B=1, S=256, PAGES=32, COLUMNS=32)
```

构建统一放在 `builders/`。`build_operator(name, output, **parameters)` 返回包含
不可覆盖库路径的记录；`build_native(output, components=[...])` 返回发布目录。
调用模块 `ops/` 不再提供构建 helper，forward 只加载和调用已发布产物。
支持显式 `force=True`。它现在也使用内容缓存；forward完全不调用builder。
同一进程中不要并发调用这个离线接口：它临时设置DSL helper的导入路径。
CLI通过独立Python子进程实现并发，避免共享这些状态。

运行方传入以下路径，内部先resolve为唯一真实路径再加载：

```text
build/native/libdsv41_engram.so
build/native/libdsv41_qli.so
build/native/libdsv41_schedule.so
build/af/rms_norm/rms_norm.so
build/af/clipped_swiglu/clipped_swiglu.so
build/af/swa/swa_mla.so
build/af/c1/sparse_mla.so
build/af/c2/sparse_mla.so
```

## 为什么分开编译

- attention DSL 全部位于 `ascendflow_ops/`：C1/C2 为 `sparse_attention.py`，
  分页与选行为 `attention_gather.py`；普通与 draft SWA 在同一个 `swa.py` 中，
  共用 softmax/归一化 helper。构建依赖本地算子源码和 AscendFlow 编译器，
  不导入 `AscendFlow/examples`。来源见 `ascendflow_ops/SPARSE_ATTENTION_SOURCE.json`。
- 原生当前12个独立组件：engram、qli、schedule、engram_ops、position_quant、compressor、mhc、draft_window、router、ced、fp8_weight、dspark_schedule。QLI只编所需arch22实例，不拉起vLLM/Torch extension；native draft_window仅显式对照，主接口使用AscendFlow。
- C0/C1/C2虽共用helper，但语义不同，分别生成artifact；RMS/SwiGLU的M是runtime维度，
  不为M1..8/128/2048分别编一遍。
- 默认并发2，控制CANN编译进程和solver的CPU/内存竞争；不要同时启动多个各自jobs=2的
  大构建后把竞争结果当独占构建峰值。大机器可以显式改jobs并实测。
- 每个算子构建最多300秒，失败保留log。AscendFlow由其自身进程组watchdog覆盖
  Python→IR→ASC→CANN；原生builder杀掉超时编译进程组，不能只杀父shell。
- attention当前B/T、MAX_SEQ与物理页容量为编译期参数，长度/页表/indices为runtime数据。
  只预构建部署所需shape，不生成B×T×context×所有页容量的笛卡尔积。
  后续Graph bucket如需padding，必须先证明dummy请求、mask和写slot合同，不能任意补零。

单个总`.so`目前没有必要：动态库只在启动时加载，小型多个库不会增加每次kernel的设备launch数。
把所有算子塞进同一translation unit反而扩大重编译范围；未来打wheel可以将这些独立产物一起分发。

## 缓存身份和发布

原生key包含源文件和递归本地quoted includes的内容hash、编译flags、目标芯片、
编译器真实路径/文件身份、SDK版本头与builder版本。AscendFlow key进一步包含
整个compiler `src`、由AST追踪的实际传递DSL helpers、构建包装、xdsl/z3版本和全部显式参数。无关算子DSL不进入当前key。
修改编译器lowering、同步分析或helper后不会误用旧库；只改测试/文档不触发重编译。
若SDK被原地替换却沿用相同版本头，应显式`--force`，不假定版本身份可以捕获任意安装损坏。

同一个key的并发构建用目录内锁串行化，不同算子可以并行。发布前复核输入没有变化，
校验成功库的SHA256；缓存命中也验证库hash。原生发布到input-key/library-hash目录，
AscendFlow每次成功或强制构建拥有独立artifact目录，IR/ASC/verification日志与库一起保留。

公共库名是原子更新的symlink。旧库和已加载的内存映射继续有效；失败不改变上次成功选择，
诊断留在构建目录。不要用原路径覆盖已dlopen的库，也不要在Graph活跃时清理其真实artifact。
原生`manifests/*.json`和AscendFlow`operator.json`记录key、库hash、命中和用时。
当前缓存不自动GC；清理应在所有使用进程退出之后执行。

## 本机验证

早期五算子构建记录：[build_validation_910b3.json](build_validation_910b3.json)。扩展库最新身份和构建记录：[expanded_build_validation_910b3.json](expanded_build_validation_910b3.json)。

| 构建 | 本次结果 |
|---|---|
| Native冷构建，默认jobs2 | Engram7.67s、QLI18.40s、schedule1.06s（各组件时间） |
| Native三组件热CLI | 约0.13s，无编译器调用 |
| AscendFlow五算子冷CLI，jobs2 | 39.29s |
| AscendFlow五算子热CLI，jobs2 | 0.55s，无编译器调用 |

AF冷构建期间同时存在native构建，因此39.29s不是独占机器最优值。
RMS/SwiGLU/SWA/C1/C2单项分别约6.92/7.19/10.41/21.27/21.26s。
热构建仍启动独立Python工作进程做身份检查，但不导入Torch、初始化设备或运行CANN。

`tests/unit/test_build.py`使用真实小型C++动态库验证：缓存命中、传递头变化触发重编、
旧库已加载时新旧版本同时可用、编译失败保留上次成功发布和诊断。
最终native库与AF缓存产物另在物理NPU6通过独立数值和Graph串联复验。

```bash
python -m pytest deepseek_v4_1_kernels/tests/unit/test_build.py -q
ASCEND_RT_VISIBLE_DEVICES=6 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.integration.test_index_attention
```

这些是离线构建和独立算子的资格，不代表已经接入SGLang、完整模型或CED。

## 扩展算子库

12个AscendFlow默认入口在jobs2下的一次扩展冷构建为63.28s（有并行subagent构建，
不是独占机器极限）。native12组件、AF12入口均使用同一内容缓存和稳定产物发布策略。
额外shape仅构建需要的入口；mHC/dense/wo_a/elementwise的M均是runtime维，不对M1..8单独编译。
BF16 dense支持显式FP32输出用于C2 projection或router logits；wo_a默认8组4096→1024。
draft_window只特化B/S/物理pages/table列数，cu/length/table值是设备输入；超出容量明确返回负状态。

编译器本次新增小型通用`store_index`用于INT32/INT64 UB标量发布，沿既有S访问/同步路径，
未扩展INT8/TopK/FP8算术。编译器变更自动使旧key失效；原生成物保持可用直到调用者释放。
库分发应一并保留`.so`及其metadata文件，不能只复制symlink。

扩展到最后预算算子之前，热CLI实测：native11组件0.194s，AscendFlow12入口1.309s，均无编译器调用。最终12+12身份和热调用见expanded_build_validation_910b3.json。
