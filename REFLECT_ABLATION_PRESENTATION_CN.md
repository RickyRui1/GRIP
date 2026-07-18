# GRIP-Reflect v8 答辩材料

配套文件：`REFLECT_ABLATION_FINAL_REPORT_CN.md`、`runs/reflect_ablation_summary/` 下的图和 `ablation_metrics.csv`。

## 先讲清楚：v8 reflect teacher 是什么

这里有两个 teacher：

1. **A0 里已有的原数据构造 teacher 痕迹**  
   A0 是主复现 Paper-Faithful Lite 数据。它的 Type-C query/intermediary 构造阶段已经用过 DeepSeek/audit 辅助，所以 A1/A2/A4 从 A0 派生时会继承这些已有文本。

2. **v8 reflect teacher**  
   这是 v8 新增的一次离线 teacher，只在 A3/A5 使用。它只对 Type-C refine 样本生成更自然的 `intermediary` 和 `search_query`，不生成 final answer，不决定 REL/SUP label，不参与推理。

一句话：**v8 reflect teacher 不是证据判别器，只是 Type-C 二跳规划文本的离线改写器。**

## 版本关系

所有 A0-A5 都基于同一个轻量 HotpotQA 子集，不是全 HotpotQA：

- A0 训练源：`data/grip_lite_paper_faithful_lite/`
- train examples：800
- eval examples：本轮 full ablation 用 100
- corpus documents：9962
- 没有外部数据

版本链路：

- A0：主复现 Paper-Faithful Lite。
- A1：A0 派生，只做 hygiene，结果几乎不变，不放主表。
- A2：A1 + Type-C upsample，是后续组件底座。
- A3：A2 + v8 reflect teacher，不加 REL/SUP。
- A4：A2 + REL/SUP token，不加 v8 teacher。
- A5：A2 + v8 reflect teacher + REL/SUP，最终改进版。

## 数据分布

| ID | 来源 | SFT Records | A/B/C/D | C upsample | v8 teacher called/used | REL/SUP records |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| A0 | 主复现构造数据 | 1708 | 130/670/291/617 | 0 | 0/0 | 0 |
| A1 | 从 A0 派生 | 1708 | 130/670/310/598 | 0 | 0/0 | 0 |
| A2 | 从 A0 派生 | 2018 | 130/670/620/598 | 310 | 0/0 | 0 |
| A3 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 291/267 | 0 |
| A4 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 0/0 | 1218 |
| A5 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 291/265 | 1218 |

## 主结果表：答案指标

| Metric | Direct | SingleRAG | A0 | A5 |
| --- | ---: | ---: | ---: | ---: |
| EM | 12.00 | 28.00 | 40.00 | 43.00 |
| F1 | 20.08 | 42.24 | 48.71 | 56.13 |
| AvgScore | 17.39 | 37.50 | 45.81 | 51.76 |
| AnsHit@3 | 0.00 | 56.00 | 69.00 | 75.00 |

主结论：

- A0 证明复现成立：GRIP 45.81 > SingleRAG 37.50。
- A5 是改进版：GRIP-Reflect 51.76，比 A0 高 5.95。
- Direct/SingleRAG 只作 baseline；重点比较 A0 和 A5。

## 主结果表：过程指标

| Metric | Direct | SingleRAG | A0 | A5 |
| --- | ---: | ---: | ---: | ---: |
| AvgRet | 0.00 | 1.00 | 1.30 | 1.80 |
| AnsHit@3 | 0.00 | 56.00 | 69.00 | 75.00 |
| Forced % | 0.00 | 0.00 | 0.00 | 8.00 |
| 1stHit@3 | - | 89.00 | 90.00 | 86.00 |
| 1stF1@3 | - | 47.60 | 47.20 | 44.40 |
| 2ndHit@3 | - | - | 46.67 | 54.17 |
| 2ndF1@3 | - | - | 18.67 | 21.67 |
| 2nd DeltaF1 | - | - | -20.00 | -17.22 |
| 2nd AddSupport % | - | - | 46.67 | 54.17 |
| 2nd Unnecessary % | - | - | 13.33 | 15.28 |
| Oracle Action Acc % | - | - | 66.92 | 70.93 |
| FullStop % | - | - | 87.01 | 71.43 |
| FullOverRet % | - | - | 12.99 | 28.57 |
| NeedRet % | - | - | 37.74 | 70.27 |
| PrematureAns % | - | - | 62.26 | 29.73 |
| 2nd N | 0 | 0 | 30 | 72 |
| CtxWrong N | - | - | 35 | 38 |

解释：

- A5 检索更多，但不是只靠多跳：它的 2ndF1@3 是 21.67，高于 A0 的 18.67。
- A5 的 2nd AddSupport 是 54.17，高于 A0 的 46.67，说明二跳更常带来新的 support doc。
- 更直接的“该停/该跳”指标是 Oracle Action Acc：A5 是 70.93，高于 A0 的 66.92。
- A5 的 NeedRet 是 70.27，高于 A0 的 37.74，说明 evidence 不足时更会继续检索。
- A5 的 FullOverRet 是 28.57，高于 A0 的 12.99，说明 evidence 已足够时仍有过检索，这是未完全解决的问题。
- CtxWrong 仍高，说明证据找到后抽错答案没有完全解决。

## 机制消融：二跳是否更准

| ID | Setting | Avg | AvgRet | Forced % | 2nd N | 2nd F1@3 | 2nd AddSupport % | OracleAct % | FullStop % | FullOverRet % | NeedRet % | CtxWrong N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | Balance only | 46.48 | 2.08 | 20.00 | 88 | 18.18 | 45.45 | 62.23 | 53.66 | 46.34 | 78.46 | 44 |
| A3 | Teacher only | 43.16 | 1.99 | 7.00 | 92 | 17.83 | 43.48 | 64.06 | 60.00 | 40.00 | 70.83 | 45 |
| A4 | REL/SUP only | 41.05 | 1.69 | 4.00 | 65 | 17.23 | 43.08 | 66.06 | 72.22 | 27.78 | 58.67 | 41 |
| A5 | Teacher + REL/SUP | 51.76 | 1.80 | 8.00 | 72 | 21.67 | 54.17 | 70.93 | 71.43 | 28.57 | 70.27 | 38 |

这张表说明：

- A2 多搜，NeedRet 高，但 FullOverRet 也最高，说明 Type-C upsample 单独会带来过检索。
- A3 teacher-only 二跳最多，但 F1 最低，说明 teacher query 单独不可靠。
- A4 token-only 的 FullStop 较高，但 NeedRet 下降、答案也下降，说明 REL/SUP 单独容易偏保守。
- A5 二跳次数不是最多，但 2ndF1、2nd AddSupport、OracleAct 最高，最终答案最好。

因此 Self-RAG token 在这里的作用不是“单独当判别器”，而是和 teacher planning 组合成 evidence-state scaffold：先显式表达当前证据状态，再决定继续检索还是回答。

## Counterfactual prompt 诊断

为了确认 REL/SUP reflection prompt 是否真的参与推理，我固定使用同一个 A5 adapter，只在推理时关闭 reflect prompt，改用普通 GRIP prompt。

| Setting | AvgScore | AnsHit@3 | AvgRet | Forced % | 2nd F1@3 | 2nd AddSupport % | OracleAct % | FullStop % | FullOverRet % | NeedRet % | CtxWrong N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 main | 45.81 | 69.00 | 1.30 | 0.00 | 18.67 | 46.67 | 66.92 | 87.01 | 12.99 | 37.74 | 35 |
| A5 normal | 51.76 | 75.00 | 1.80 | 8.00 | 21.67 | 54.17 | 70.93 | 71.43 | 28.57 | 70.27 | 38 |
| A5 no-reflect prompt | 45.61 | 79.00 | 2.99 | 100.00 | 19.20 | 47.00 | 39.00 | 0.00 | 99.18 | 100.00 | 48 |

这说明：A5 关闭 reflect prompt 后，AvgScore 从 51.76 掉到 45.61，几乎回到 A0；Forced 变成 100%，FullStop 变成 0，FullOverRet 到 99.18。也就是说，A5 的提升不是单纯来自 adapter 权重或 teacher query，推理时的 reflection prompt/token scaffold 确实影响了 evidence 后的动作决策。

但这也不是完美解决。A5 normal 的 FullOverRet 仍有 28.57，说明 evidence 已足够时仍会过检索。

## Reflection probability calibration

我在 eval 构造的 FULL / PARTIAL / NONE evidence prompt 上测了 A5 对 `[SUP_FULL/PARTIAL/NONE]` 的 next-token probability。

| Gold SUP | N | P(SUP_FULL) | P(SUP_PARTIAL) | P(SUP_NONE) | SUP Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[SUP_FULL]` | 10 | 0.32 | 0.52 | 0.16 | 0.00 |
| `[SUP_PARTIAL]` | 10 | 0.30 | 0.53 | 0.17 | 1.00 |
| `[SUP_NONE]` | 10 | 0.08 | 0.44 | 0.48 | 0.60 |

总体 SUP accuracy 是 0.53。结论是：REL/SUP 概率本身不是可靠 rerank/guard 判别器；它更适合作为训练和生成时的 scaffold，让模型先表达 evidence state，再生成动作。

## Self-RAG token 机制

v8 只保留两个 evidence 评价维度：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

它们只出现在 Type-C/Type-D，因为只有这两类有 retrieved evidence。A/B 没有 evidence，所以不加 REL/SUP，避免 token 变成“是否检索”的动作标签。

动作仍由 GRIP 原 token 控制：

- `[RETRIEVE]`：继续检索
- `[ANSWER]`：停止回答

例子：

```text
[REL_RELEVANT] [SUP_PARTIAL]
[INTERMEDIARY] Evidence identifies Hugh Laurie, but still needs birth year.
[RETRIEVE] Hugh Laurie birth year
```

```text
[REL_RELEVANT] [SUP_FULL]
[ANSWER] 1959 [SOLVED]
```

## 1 分钟版本

主复现 A0 中，GRIP-Lite AvgScore 45.81，高于 SingleRAG 37.50。改进版 A5 加入 v8 reflect teacher 和 REL/SUP evidence token，AvgScore 到 51.76。过程指标显示 A5 不是简单多检索：二跳 F1@3 从 A0 的 18.67 到 A5 的 21.67。更关键的是 counterfactual：同一个 A5 adapter 关闭 reflect prompt 后，AvgScore 掉到 45.61，Forced 到 100%。所以 REL/SUP prompt scaffold 确实参与了 evidence 后的动作决策。但 FullOverRet 和 CtxWrong 仍高，过检索和答案抽取还没完全解决。

## 3 分钟版本

第一，A0 是主复现：Direct 17.39、SingleRAG 37.50、GRIP 45.81，说明 GRIP 的 self-triggered retrieval planning 在轻量设置下成立。

第二，失败模式主要是 query drift、partial evidence、不完整比较候选、answer-in-context-but-wrong。Self-RAG 的启发是显式评价 evidence，所以 v8 只在 C/D 这类有 evidence 的阶段加 REL/SUP。

第三，消融说明组件作用。A2 只做 Type-C balance，Avg 46.48，但 Forced 20，说明多学 refine 会让模型更爱搜。A3 teacher-only 和 A4 token-only 都下降。A5 组合后到 51.76，2ndF1@3 最高，说明 teacher planning 和 REL/SUP scaffold 必须一起用。

第四，counterfactual prompt 进一步证明机制：同一个 A5 adapter 关掉 reflect prompt 后，AvgScore 掉到 45.61，Forced 到 100%，说明 inference-time reflection scaffold 不是装饰。边界也很清楚：SUP 概率校准只有 0.53，CtxWrong 仍有 38，所以它不是可靠 rerank 判别器，也不是 answer extraction 解决方案。

## 10 分钟提纲

1. 背景：GRIP 关注何时检索、如何规划下一次检索。
2. 主复现：A0 GRIP 45.81 > SingleRAG 37.50。
3. 失败模式：query drift、partial evidence、比较题候选丢失、证据命中后抽错答案。
4. Self-RAG 启发：显式评价 evidence relevance/support。
5. v8 设计：A/B 不加 token，C/D 加 REL/SUP，动作仍由 `[RETRIEVE]/[ANSWER]` 控制。
6. v8 teacher：只辅助 Type-C 的 intermediary/search query，不给 label，不给 answer。
7. 版本关系：A0 主复现，A2 是底座，A3/A4/A5 在 A2 上加组件。
8. 主答案表：A5 51.76 > A0 45.81。
9. 主过程表：A5 2ndF1@3 和 2nd AddSupport 高于 A0。
10. 机制表：A2 多搜但过检索，A3/A4 单独下降，A5 组合有效。
11. Counterfactual：A5 no-reflect prompt 掉到 45.61，Forced 100，说明 reflect prompt 参与动作决策。
12. 概率校准：SUP Acc 0.53，不适合 runtime rerank。
13. 机制解释：teacher 提供自然下一跳，REL/SUP 提供 evidence-state scaffold。
14. 局限：FullOverRet 和 CtxWrong 仍高，过检索与 answer extraction 没完全解决。
15. 最终口径：A0 是复现结论，A5 是改进实验最终设置。

## QA

### Q1：为什么补每跳 F1？

Hit@3 只看 top3 里有没有 support doc，不能区分“一条 support 加两条噪声”和“两条 support 加一条噪声”。P/R/F1 能衡量这一跳证据质量。

### Q2：A5 是不是只是跳更多？

不是。A2 的 AvgRet 2.08、2nd N 88，比 A5 更多，但 A2 Avg 只有 46.48。A5 AvgRet 1.80、2nd N 72，但 2ndF1@3 最高，最终 Avg 51.76。

### Q3：REL/SUP token 单独有效吗？

单独不够。A4 token-only Avg 41.05，低于 A0。它需要和 teacher planning 结合，A5 才提升。

### Q4：v8 reflect teacher 和原 teacher 区别是什么？

原 teacher 是 A0 数据构造里已有的 Type-C query/intermediary 辅助。v8 reflect teacher 是 A3/A5 新增的离线改写器，只给 Type-C 生成更自然的 intermediary/search query，不定 REL/SUP，不给答案。

### Q5：是否解决了答案抽取？

没有完全解决。A5 CtxWrong 仍有 38，说明很多 case 是证据在 context 里，但模型抽错答案。下一步更应该做 answer grounding 或 support sentence reader，而不是继续堆 token。

### Q6：怎么证明 reflection prompt 不是装饰？

用同一个 A5 adapter 做 counterfactual。正常 A5 AvgScore 是 51.76；关闭 reflect prompt 后是 45.61，Forced 变成 100%，FullStop 变成 0。这说明推理时的 REL/SUP prompt scaffold 确实影响 evidence 后的动作决策。

### Q7：既然 SUP probability 弱，为什么还说 token 有用？

因为它不是作为概率判别器使用。calibration 显示 SUP Acc 只有 0.53，不适合 rerank；但 counterfactual 显示去掉 prompt scaffold 后行为崩掉。所以它的作用更像生成过程约束和状态表达，而不是独立分类器。
