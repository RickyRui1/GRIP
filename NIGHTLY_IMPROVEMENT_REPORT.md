# Nightly Improvement Report

本文件保留为简短索引。完整实验过程、每一版为什么做、怎么做、指标如何、下一轮如何改，已经统一整理到：

```text
EXPERIMENT_HISTORY_CN.md
```

当前提交版采用：

- 主结果：`Paper-Faithful Lite SFT220`
- 补充实验 1：`Mixed SFT220`
- 补充实验 2：`Professional SE-QA v2`

最终主结果 HotpotQA eval 100：

| Mode | EM | Token F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP-Lite | 40.00 | 48.71 | 45.81 | 1.30 | 69.00 |

当前结论：

> GRIP-Lite 在 4060 可运行的轻量设置中复现了控制 token、自触发检索、query reformulation 和停止回答的核心机制。SFT220 是主结果；Mixed 和 SE-QA v2 证明数据多样性和软件工程文档 QA 的补充价值，但不替代主结论。

下一步如果继续研究，建议从 Self-RAG 风格的 evidence critique token 入手，而不是继续堆旧实验目录。

