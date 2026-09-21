# 第三版证据索引

本文件说明各项结论对应的测量来源。不同协议的结果不可合并为同一组独立重复。

| 论文结论 | 数据入口 | 适用范围 |
|---|---|---|
| C=1/4/8 相对固定层的全负载吞吐提升 6.9%/24.7%/30.2% | `results/formal_summary.json` 的 `paired_contrasts`，以及六个 `formal_trial*` 原始目录 | 三轮独立、配对、软件到数学的受控负载切换；每单元 10240 输出 token |
| 三个并发的 95% 区间均高于零 | 同一文件；`analyze_formal.py` 使用三个 trial 的配对 log ratio，Student-t，df=2 | 不能把单条请求、窗口或 timing block 当作额外独立重复 |
| 在线更新在领域切换后的独立收益 | `formal_summary.json` 中 `baseline=static` 的配对结果；`formal_cells.csv` 保留所有单元 | 相同初始专家、内存、内核、遥测和异步图执行，仅切换在线替换 |
| 地址不变、无 recapture/eager decode | 各池单元 `cache.jsonl` 的 finish 记录；各服务 `capture_audit.jsonl` | 18 个池单元共 84480 次回放、22902 次替换；预填充不是 decode replay |
| 保留 graph replay 的单 token 层级延迟收益 41.6% | `results/protocol_micro.json`，`benchmark_replay_protocol.py` | MiniMax 单专家维度、总专家数缩为 32 的机制消融；不是整模型吞吐 |
| B8 串行相对异步层级延迟增加 51.9% | 同一机制消融；CPU start/wait API、NPU kernel、发布序列一致 | 五个轮换顺序的 timing blocks，setup/capture 不计入 |
| 替换选择不改变排序语义 | `results/selection_test.json`、`test_selection.py` | 1600 个确定性完整排序对照，包括边界同分与冷却 |
| 路由覆盖、重置、计数与图安全回归 | `results/revision_smoke.json`、`test_revision.py` | 159 次实际图回放、288 次显式交换；包括 padding 和末窗口 flush |
| NPU/CPU 稀疏算子结果 | 第二版及历史实验目录、正文 `results.tex` | 本轮沿用同一已测扩展二进制；不能表述成本轮修改了算子二进制 |

`formal_protocol/manifest.json` 冻结代码、输入、参数、统计方法和实验次序。源文件指纹、实际加载的二进制指纹和 CPU 绑定同时核对；所有 CPU 性能测量固定四 NUMA 节点、每节点 20 worker。

生成质量检查和实际图时间线在正式计时后各自运行，分别由 `analyze_quality.py` 和 `analyze_timeline.py` 汇总。它们的服务时间不加入正式吞吐；质量检查也不等于通用任务质量等价性证明。原始输出和运行时 trace 是各自结论的依据。

诊断中发现本环境的普通图内计时 Event 无法返回有效 recorder，失败保存在 `results/diagnostics/captured_event_unavailable/`。这些无效 Event 没有被用于论文中的时间值。时间线只允许使用随后导出的实际运行时 profiler 记录。

打包完成后，`results/artifact_audit.json`、总包 SHA256 清单和 PDF 独立评审元数据共同标明交付版本。代码与完整实验记录公开于 [iscas2027-v3](https://github.com/Qeeweew/MoE-Ascend-Opt/releases/tag/iscas2027-v3)；不包含模型权重。

## 修订后补充核查

`analyze_tail_diagnostics.py` 从全部正式日志复算 54 个阶段单元的 P95/P99，结果在 `results/tail_diagnostics.json/md`。这是对已有记录的事后描述性分析，未增加独立试验数。P99 请求平均 TPOT 与 P99 client chunk gap 分开报告；后者不能自动等同 token 级 ITL，也不能由平均吞吐推断其改善。

`runtime_identity/` 包含实验结束后补采的安装包版本、SGLang Python 源码和模型配置指纹。它不替代 `formal_protocol/manifest.json` 的预先冻结记录。安装源码没有可用 Git commit，模型配置未提供权重 revision；不据目录名推断来源。实际配置为 compressed-tensors symmetric INT4、group=32。
