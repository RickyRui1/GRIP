# GRIP-Reflect v8 3 分钟答辩稿与 QA

## 3 分钟答辩稿

各位老师好，我的项目围绕 GRIP，也就是 *Retrieval as Generation* 里的 self-triggered retrieval planning。目标是在 RTX 4060 轻量预算下，复现 GRIP 的核心机制，并进一步引入 Self-RAG-style evidence reflection，提升多跳问答效果。

首先是主复现。我的 A0 Paper-Faithful Lite 使用 Qwen2.5-1.5B、LoRA、SFT220 和 HotpotQA-style eval100。Direct AvgScore 是 `17.39`，SingleRAG 是 `37.50`，GRIP-Lite 是 `45.81`。这说明让模型自己生成 `[RETRIEVE]` 和 `[ANSWER]` 来控制检索，比固定单跳 RAG 更有效。

然后我分析了失败 case。GRIP-Lite 的主要问题集中在 evidence 判断：证据相关但不够时会提前回答，比较题会丢候选，bridge entity 找到后下一跳 query 仍可能不够精准。因此我借鉴 Self-RAG 的显式 evidence critique 思想，设计了 GRIP-Reflect v8。

v8 保留 GRIP 原始 A/B/C/D 数据结构，只在有 retrieved evidence 的 Type-C/Type-D 阶段加入两组 token：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

动作仍由 `[RETRIEVE]` 和 `[ANSWER]` 决定。REL/SUP 的作用是让模型在生成动作前先表达当前 evidence state。比如证据只找到 bridge entity 时，模型输出 `[SUP_PARTIAL]` 并继续检索；证据足够回答时，输出 `[SUP_FULL]` 并回答。

最终最好的设置是 A5：Type-C balance、v8 reflect teacher planning、REL/SUP evidence scaffold 三者结合。A5 的 AvgScore 达到 **`51.76`**，比 A0 GRIP-Lite 高 **`5.95`**，比 SingleRAG 高 **`14.26`**。过程指标也支持这个结论：二跳 F1@3 从 `18.67` 提升到 **`21.67`**，二跳新增 support 从 `46.67%` 提升到 **`54.17%`**。

为了验证这个机制不是表面格式，我做了 counterfactual：使用同一个 A5 adapter，只在推理时关闭 reflect prompt。结果 AvgScore 从 `51.76` 掉到 `45.61`，Forced answer 变成 `100%`，FullStop 变成 `0%`。这说明 REL/SUP prompt scaffold 确实参与了 evidence 后的动作决策。

所以我的最终结论是：**GRIP-Reflect v8 在轻量小模型和 4060 可运行预算下，显著提升了 GRIP-Lite 的多跳检索规划能力，并最终提升答案质量。**

## 评委可能 QA

### Q1：你的主复现结论是什么？

A：主复现 A0 中，Direct AvgScore `17.39`，SingleRAG `37.50`，GRIP-Lite `45.81`。这说明 self-triggered retrieval planning 在轻量设置下成立。

### Q2：A5 的核心提升是什么？

A：A5 AvgScore `51.76`，比 A0 高 `5.95`，比 SingleRAG 高 `14.26`。更关键的是二跳质量提升：2ndF1@3 从 `18.67` 到 `21.67`，2nd AddSupport 从 `46.67%` 到 `54.17%`。

### Q3：A5 是不是只因为检索更多？

A：不是。A2 的 AvgRet 是 `2.08`，比 A5 的 `1.80` 更高，但 A2 AvgScore 只有 `46.48`。A5 检索次数不是最多，二跳质量和最终答案最好。

### Q4：REL/SUP token 起什么作用？

A：它让模型在 evidence 后先显式表达证据状态，再生成动作。`[SUP_PARTIAL]` 对应“证据相关但还缺关键事实”，倾向继续 `[RETRIEVE]`；`[SUP_FULL]` 对应“证据足够”，倾向 `[ANSWER]`。

### Q5：v8 reflect teacher 做了什么？

A：它只离线改写 Type-C 的 `intermediary` 和 `search_query`，让下一跳规划更自然、更保留问题约束。REL/SUP label 仍由规则 oracle 决定，teacher 不生成最终答案，也不参与推理。

### Q6：怎么证明 reflect prompt 真的影响推理？

A：同一个 A5 adapter 关闭 reflect prompt 后，AvgScore 从 `51.76` 掉到 `45.61`，Forced answer 从 `8%` 变成 `100%`。这是最直接的 counterfactual 证据。

### Q7：能举一个 case 吗？

A：Para Hills West 这个问题，A0 检到 Para Hills 页面后直接答错 `400,000`。A5 输出 `[REL_RELEVANT] [SUP_PARTIAL]`，说明当前证据只知道它属于 City of Salisbury，还缺 city population，于是继续检索 `City of Salisbury South Australia population estimate`，最后答对 `138,535`。

### Q8：为什么不直接只靠 intermediary？

A：intermediary 是自然语言，信息量更大；REL/SUP 是结构化状态。v8 的做法是两者结合：teacher planning 负责写清楚“已知什么、缺什么”，REL/SUP 负责把 evidence state 固定成稳定前缀，帮助小模型形成更一致的动作决策。

### Q9：为什么不直接照搬完整 Self-RAG？

A：当前项目是 4060 轻量复现与改进实验，GRIP 已有 `[RETRIEVE]` 控制检索，也不做 passage-level rerank。因此我选择最贴合失败模式的 REL/SUP 两个维度，把 Self-RAG 的 evidence critique 思想融入 GRIP，而不是引入完整复杂推理框架。

### Q10：最终推荐设置是什么？

A：最终推荐 A5：

```text
Type-C balance + v8 reflect teacher planning + REL/SUP evidence scaffold
```

这是本项目在同一轻量预算下的最佳设置。
