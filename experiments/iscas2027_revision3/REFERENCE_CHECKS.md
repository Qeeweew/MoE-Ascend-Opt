# 本轮重点相关工作核查

以下是在 2026-09-21 对论文中时间较新的或与贡献边界直接相关的引用做的补充核对；不是声称本轮重新核验了全部 33 条文献。正文保持对既有工作的克制定位，不声称频率缓存、固定地址或算子融合本身是首次提出。

- **Ascend W4A16**：作者、题名、2026 年及 arXiv 2601.16536 与[作者论文页面](https://arxiv.org/abs/2601.16536)一致。摘要描述 Vector 反量化、Cube 矩阵乘及额外全局内存传输瓶颈，支持正文对架构与 staging 的概括。
- **Multi-Scale Dequant**：作者、题名、2026 年及 arXiv 2605.13915 与[作者论文页面](https://arxiv.org/abs/2605.13915)一致。其方法分解激活，支持正文相应分类；正文未引用其模拟收益作为实机性能。
- **AscQLUT**：[出版商页面](https://www.sciencedirect.com/science/article/pii/S1383762126001578)确认其在 Ascend 上融合低比特解码与 GEMM。本文仅作相关方法引用，不采用跨硬件加速比作自己的对照。
- **Cloud-grade SLOs**：[USENIX 正式页面](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin)确认作者、OSDI 2026、页码 1089–1106，以及 dual-batch attention–MoE overlap 的描述。正文用它区分跨 batch 与层内两分支重叠。
- **KTransformers 调度接口**：[官方教程](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/experts-sched-Tutorial.md)列出 frequency placement 和动态更新，并将 `kt-gpu-prefill-token-threshold` 解释为 prefill 中的重分布触发阈值。正文只说明该接口所记录的触发方式，不推断整个代码库不可能支持其他形式的图兼容。

这些外部资料用于相关工作定位；本论文所有性能数字均来自材料包内的自身实验，没有将外部报告的性能当成本系统测量。
