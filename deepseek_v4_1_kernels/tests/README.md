# 测试入口与分工

从仓库根目录使用独立 venv。CPU 测试使用 pytest；设备资格使用独立进程执行，
每组固定映射同一物理卡到逻辑 0，失败立即停止。

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests --suite unit

# 列出全部设备用例；case 可写成 suite:case 消除同名歧义
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --list --suite operators integration compiler upstream checkpoint

# 使用已构建的库，在物理 NPU6 上依次执行；每项独立 log，summary.json 保存结果
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case router ced position_quant --physical 6

# 特定 shape 的显式构建参数传给对应单个用例
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case attention_elementwise --physical 6 -- --build --only attention
```

| 目录 | 职责 |
|---|---|
| `unit/` | CPU pytest：真实共享库的缓存失效/原子发布、DSL 传递依赖、导入与层次隔离 |
| `operators/` | 单算子数值、边界、canary、非默认 stream、更新输入 Graph；不计时 |
| `integration/` | compressor→Indexer→attention、mHC/Engram、QLI→attention 等串联 |
| `compiler/` | 通用 DMA 和嵌套 UB 生命周期的 NPU 回归 |
| `upstream/` | 官方 SGLang/Torch-NPU DSpark、sampler 与映射原语的独立资格 |
| `checkpoint/` | 读取真实模型投影/Norm 权重的验证，显式依赖模型目录 |
| `references/` | 独立公式、误差预算与上游数值参考，共享时不导入其他 test 脚本 |
| `support/` | 输入 fixture、canary、显式 native draft gather 对照 |
| `probes/` | 编译器回归所需 DSL，不能作为生产算子调用 |

pytest 默认只收集 `unit/`，避免把设备资格脚本的参数误认成 fixture。
设备脚本仍可通过完整模块名独立运行，参数见各模块 `--help`。
`--` 后的参数原样传入选中脚本，只有单个用例接受的参数不要用于整组。

native 默认库位于 `build/native/`，默认 AF 算子位于 `build/af/`。
额外 shape fixture 位于 `build/tests/<功能>/`；测试的 `--build` 仅在显式传入时构建。
性能脚本全部位于 `benchmarks/`，Graph event 区间与 msprof device task 分别记录。

`operators:mxfp4_prefill` 需要显式使用新 CPU 扩展目录：

```bash
PYTHONPATH=Int8-gemm/build/mxfp4_prefill_submit/lib:. \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case mxfp4_prefill --physical 5 -- \
  --model /mnt/models/DeepSeek-V4.1-Flash-1017
```

仅读取3个真实专家，不启动server；省略`--model`只测合成权重。
需要先离线构建 `mxfp4_prefill` 组件到 `build/mxfp4-prefill-repack/`。

原 `repros/mhc_nested_raw.py` 已纳入 `probes/mhc_nested_raw.py` 和
`compiler/test_nested_raw.py`。CPU 反例与同步回归属于 AscendFlow 自身的
`tests/sync/test_nested_cell_channels.py`；不再保留一个无验收入口的悬置复现。
