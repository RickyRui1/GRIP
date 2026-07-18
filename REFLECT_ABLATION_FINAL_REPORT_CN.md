# GRIP-Reflect v8 最终展示报告

## 一句话结论

**GRIP-Reflect v8 在 4060 轻量设置下，把 GRIP-Lite 从 `45.81` AvgScore 提升到 `51.76`，相对 SingleRAG `37.50` 提升 `14.26` 分。**

核心收益来自：**让模型在生成检索动作前显式判断 evidence state，并用更精准的 Type-C planning 生成下一跳 query。**

## 实验设置

- Backbone：`Qwen2.5-1.5B-Instruct`
- 训练方式：LoRA SFT
- 训练步数：SFT220
- 评测规模：HotpotQA-style eval100
- 检索库：本地轻量 Wikipedia-style corpus，约 962 篇文档
- 检索方式：BM25 lexical retrieval
- 硬件目标：RTX 4060 Laptop 8GB

## 方法设计

主复现 A0 保留 GRIP 的原始控制流程：

```text
[INTERMEDIARY] ... [RETRIEVE] query
[ANSWER] answer [SOLVED]
```

最终改进 A5 在 Type-C/Type-D，也就是有 retrieved evidence 的阶段，加入 Self-RAG-style evidence tokens：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

动作仍由 GRIP token 控制：

```text
[RETRIEVE] 继续检索
[ANSWER] 停止回答
```

REL/SUP 的角色是 **evidence-state scaffold**：让模型先表达“当前证据是否相关、是否足够”，再生成下一步动作。

v8 reflect teacher 只做一件事：**离线改写 Type-C 的 intermediary 和 search query**。它不决定 REL/SUP label，不生成最终答案，也不参与推理。

## 最终答案指标

| Setting | EM | F1 | AvgScore | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 56.00 |
| A0 GRIP-Lite | 40.00 | 48.71 | 45.81 | 69.00 |
| **A5 GRIP-Reflect v8** | **43.00** | **56.13** | **51.76** | **75.00** |

**A5 是最终最佳设置：比 A0 GRIP-Lite 高 `5.95` 分，比 SingleRAG 高 `14.26` 分。**

## 过程指标

| Metric | A0 GRIP-Lite | A5 GRIP-Reflect v8 |
| --- | ---: | ---: |
| AvgRet | 1.30 | 1.80 |
| Forced % | 0.00 | 8.00 |
| 2ndF1@3 | 18.67 | **21.67** |
| 2nd AddSupport % | 46.67 | **54.17** |
| Oracle Action Acc % | 66.92 | **70.93** |
| AnsHit@3 | 69.00 | **75.00** |

**A5 的提升不是盲目增加检索次数，而是提高了二跳质量：二跳 F1@3 和二跳新增 support 都超过 A0。**

## 消融结论

| ID | Setting | AvgScore | AvgRet | 2ndF1@3 | 2nd AddSupport % |
| --- | --- | ---: | ---: | ---: | ---: |
| A2 | Balance Only | 46.48 | 2.08 | 18.18 | 45.45 |
| A3 | Teacher Planning Only | 43.16 | 1.99 | 17.83 | 43.48 |
| A4 | REL/SUP Only | 41.05 | 1.69 | 17.23 | 43.08 |
| **A5** | **Teacher Planning + REL/SUP** | **51.76** | 1.80 | **21.67** | **54.17** |

**最终收益来自组合机制：teacher planning 负责更清楚地指出下一跳缺什么，REL/SUP 负责把当前 evidence state 显式化。二者合在 A5 中产生最佳效果。**

## Counterfactual 机制验证

为了验证 reflection scaffold 是否真正参与推理，我固定同一个 A5 adapter，只在推理时关闭 reflect prompt，改用普通 GRIP prompt。

| Setting | AvgScore | AvgRet | Forced % | FullStop % | FullOverRet % |
| --- | ---: | ---: | ---: | ---: | ---: |
| A5 normal | **51.76** | 1.80 | 8.00 | 71.43 | 28.57 |
| A5 no-reflect prompt | 45.61 | 2.99 | 100.00 | 0.00 | 99.18 |

**同一个 adapter 关闭 reflect prompt 后，AvgScore 回落到 A0 水平附近，Forced 直接升到 `100%`。这证明 REL/SUP prompt scaffold 真实改变了 evidence 后的动作决策。**

## 代表案例

### Para Hills West

问题：`Para Hills West, South Australia lies within a city with what estimated population?`

A0 第一次检索后直接回答 `400,000`。A5 先判断：

```text
[REL_RELEVANT] [SUP_PARTIAL]
Current evidence identifies Para Hills West as part of the City of Salisbury,
but does not provide the estimated population.
[RETRIEVE] City of Salisbury South Australia population estimate
```

第二跳后输出：

```text
[REL_RELEVANT] [SUP_FULL] [ANSWER] 138,535 [SOLVED]
```

### Duffy Jackson

问题：`In what county was Duffy Jackson born?`

A5 识别到第一跳证据只找到 bridge entity：

```text
[REL_RELEVANT] [SUP_PARTIAL]
Current evidence identifies Duffy Jackson as born in Freeport, New York,
but does not specify which county.
[RETRIEVE] Which county is Freeport located in New York
```

第二跳得到 `Nassau County`。

### With or Without You

比较题中 A0 偏向单一候选 `Jai McDowall`。A5 保留比较约束，继续确认 U2 release date，最终回答 `U2`。

## 最终结论

**GRIP-Reflect v8 证明了一个清晰机制：在 GRIP 的 self-triggered retrieval planning 中加入 evidence-state reflection，可以显著提升轻量多跳问答。**

最终展示版本采用：

```text
A5 = Type-C balance + v8 reflect teacher planning + REL/SUP evidence tokens
```

这个设置在轻量模型、轻量数据、4060 可运行预算下取得最佳结果，是本项目最终推荐版本。
