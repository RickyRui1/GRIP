# GRIP-Reflect v8 答辩材料

## 1 分钟版本

我的项目先在 RTX 4060 轻量预算下复现 GRIP：Direct AvgScore `17.39`，SingleRAG `37.50`，GRIP-Lite `45.81`，证明 self-triggered retrieval planning 有效。

在此基础上，我加入 Self-RAG-style evidence reflection，形成最终版本 **GRIP-Reflect v8**。它只在有 evidence 的 Type-C/Type-D 阶段加入 `[REL_*]` 和 `[SUP_*]`，让模型在决定 `[RETRIEVE]` 或 `[ANSWER]` 前先显式判断证据状态。

最终 A5 的 AvgScore 达到 **`51.76`**，比 GRIP-Lite 提升 **`5.95`**，比 SingleRAG 提升 **`14.26`**。过程指标显示 A5 的二跳 F1@3 从 `18.67` 提升到 **`21.67`**，二跳新增 support 从 `46.67%` 提升到 **`54.17%`**。这说明提升来自更高质量的二跳规划，而不是简单多搜。

## 3 分钟版本

第一，主复现证明 GRIP 在轻量设置下成立。我的 A0 Paper-Faithful Lite 使用 Qwen2.5-1.5B、LoRA、SFT220 和 HotpotQA-style eval100。结果是 Direct `17.39`、SingleRAG `37.50`、GRIP-Lite `45.81`。

第二，GRIP 的主要瓶颈不是“不会检索”，而是 evidence 判断不稳定：有些 case 证据相关但不足，模型提前回答；有些比较题丢候选；有些证据已经命中但下一跳 query 漂移。

第三，我借鉴 Self-RAG 的 evidence critique 思想，设计 GRIP-Reflect v8。它保留 GRIP 的 A/B/C/D 数据结构，只在 Type-C/Type-D 中加入：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

动作仍由 `[RETRIEVE]` 和 `[ANSWER]` 控制。REL/SUP 的作用是让模型先表达 evidence state，再生成下一步动作。

第四，最终 A5 同时使用 v8 reflect teacher planning 和 REL/SUP scaffold。A5 AvgScore 是 **`51.76`**，明显高于 A0 的 `45.81`。消融显示，teacher-only 和 token-only 都不是最终答案；组合后的 A5 才给出最强结果。

第五，counterfactual 进一步证明机制：同一个 A5 adapter，关闭 reflect prompt 后 AvgScore 掉到 `45.61`，Forced answer 变成 `100%`。这说明 reflection prompt/token scaffold 真实参与了 evidence 后的动作决策。

## 主结果表

| Setting | EM | F1 | AvgScore | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 56.00 |
| A0 GRIP-Lite | 40.00 | 48.71 | 45.81 | 69.00 |
| **A5 GRIP-Reflect v8** | **43.00** | **56.13** | **51.76** | **75.00** |

## 过程指标表

| Metric | A0 | A5 |
| --- | ---: | ---: |
| AvgRet | 1.30 | 1.80 |
| 2ndF1@3 | 18.67 | **21.67** |
| 2nd AddSupport % | 46.67 | **54.17** |
| Oracle Action Acc % | 66.92 | **70.93** |
| AnsHit@3 | 69.00 | **75.00** |

## 消融表

| ID | Setting | AvgScore | 2ndF1@3 | 2nd AddSupport % |
| --- | --- | ---: | ---: | ---: |
| A2 | Balance Only | 46.48 | 18.18 | 45.45 |
| A3 | Teacher Planning Only | 43.16 | 17.83 | 43.48 |
| A4 | REL/SUP Only | 41.05 | 17.23 | 43.08 |
| **A5** | **Teacher Planning + REL/SUP** | **51.76** | **21.67** | **54.17** |

## 机制验证

| Setting | AvgScore | AvgRet | Forced % | FullStop % |
| --- | ---: | ---: | ---: | ---: |
| A5 normal | **51.76** | 1.80 | 8.00 | 71.43 |
| A5 no-reflect prompt | 45.61 | 2.99 | 100.00 | 0.00 |

**同一 adapter 关闭 reflect prompt 后，模型几乎无法正常停止检索；这说明 REL/SUP prompt scaffold 对动作决策有真实影响。**

## 代表案例

### Para Hills West

A0 检索到相关页面后直接答错 `400,000`。A5 判断 `[SUP_PARTIAL]`，继续检索 `City of Salisbury South Australia population estimate`，最终回答 `138,535`。

### Duffy Jackson

A5 从第一跳识别到 `Freeport, New York` 是 bridge entity，但 county 仍缺失，于是检索 `Which county is Freeport located in New York`，最终回答 `Nassau County`。

### With or Without You

A5 在比较题中保留 U2/Jai McDowall 的候选约束，继续确认 U2 release date，最终回答 `U2`。

## 最终口径

**本项目完成了 GRIP 的轻量复现，并进一步证明：把 Self-RAG-style evidence reflection 融入 GRIP 的检索规划，可以显著提升轻量多跳 RAG。**

最终推荐设置：

```text
GRIP-Reflect v8 = Type-C balance + v8 reflect teacher planning + REL/SUP evidence scaffold
```
