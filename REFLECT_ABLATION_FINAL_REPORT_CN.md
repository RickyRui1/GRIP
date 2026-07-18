# GRIP-Reflect v8 Full Ablation 最终报告

## 一句话结论

同为 SFT220、eval100 时，最终改进版 **A5 v8 Full** 的 GRIP AvgScore 是 `51.76`，高于主复现 A0 的 `45.81`，提升 `5.95` 分；也高于同 run 的 SingleRAG `38.73`，差距 `13.03` 分。Ablation 说明收益不是单独来自 teacher 或 Self-RAG token，而是 Type-C balance、evidence-only REL/SUP token、离线 teacher planning 组合后出现。

## 版本差异

- **A0 Main Paper-Faithful**：主复现设置，原 GRIP-Lite A/B/C/D 数据和控制 token。
- **A1 Hygiene Only**：从 A0 派生，清理 A/B/C/D stage，并严格要求 support doc 中含 gold answer 才能作为 full answer；不加 upsample、teacher、REL/SUP。
- **A2 Balance Only**：在 A1 上轻量 upsample Type-C refine，测试更多“证据不足继续检索”样本是否有用。
- **A3 Teacher, No Reflect**：在 A2 上加入离线 teacher，只辅助 Type-C 的 intermediary/search query；不加 REL/SUP。
- **A4 Reflect, No Teacher**：在 A2 上加入 evidence-only REL/SUP token 和 reflect prompt；不使用新 teacher。
- **A5 v8 Full**：A2 + A3 + A4，即 Type-C balance、teacher planning、REL/SUP token/prompt 的组合版。

## 数据来源与分布

| ID | 数据来源 | SFT Records | A/B/C/D 分布 | C upsample | v8 teacher called | v8 teacher used | REL/SUP records |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 主复现构造数据 | 1708 | 130/670/291/617 (retrieve_1=551, type_b=119) | 0 | 0 | 0 | 0 |
| A1 | 从 A0 派生 | 1708 | 130/670/310/598 | 0 | 0 | 0 | 0 |
| A2 | 从 A0 派生 | 2018 | 130/670/620/598 | 310 | 0 | 0 | 0 |
| A3 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 291 | 267 | 0 |
| A4 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 0 | 0 | 1218 |
| A5 | 从 A2 派生 | 2018 | 130/670/620/598 | 310 | 291 | 265 | 1218 |

这里的 teacher/no teacher 指的是是否额外使用 **v8 reflect teacher**。A0 主复现数据本身已经可能包含原数据构造阶段的 teacher/audit 痕迹；A1/A2 从 A0 派生，A3/A4/A5 再从 A2 加组件，因此都会继承这些已有信息。A1/A2/A4 不新增 v8 teacher；A3/A5 才额外对 Type-C 调用/复用 v8 reflect teacher，用来生成更自然的 intermediary/search query。

A4/A5 的 REL/SUP label 不是 teacher 决定的，而是规则 oracle 决定的：support doc 中含 gold answer 才能标 `[SUP_FULL]`；命中 support/bridge 但答案不足标 partial；answer-only distractor 不能标 full。teacher 在 v8 只负责 Type-C 的自然语言计划和 query，不负责 label。

## 为什么每个版本都跑 Direct 和 SingleRAG

每个 ablation 都重新训练一个 LoRA adapter。Direct、SingleRAG、GRIP 是同一个 adapter 的三种推理方式：Direct 不检索，SingleRAG 用原问题检索一次，GRIP 自己生成 `[RETRIEVE]` 或 `[ANSWER]` 控制检索。完整逐版本 Direct/SingleRAG 结果保存在 CSV；由于这些 baseline 的过程行为基本固定，报告主表把它们折叠成 A0 的统一 baseline 列，再横向比较 A0/A5；A2-A5 放在机制消融小表里。A5 同 run 中 Direct Avg `16.43`、SingleRAG Avg `38.73`、GRIP Avg `51.76`，说明主要收益来自多步控制和 evidence reflection，而不是普通单跳 RAG。

## 结果表 1：答案指标

| Metric | Direct | SingleRAG | A0 | A5 |
| --- | --- | --- | --- | --- |
| EM | 12.00 | 28.00 | 40.00 | 43.00 |
| F1 | 20.08 | 42.24 | 48.71 | 56.13 |
| AvgScore | 17.39 | 37.50 | 45.81 | 51.76 |
| AnsHit@3 | 0.00 | 56.00 | 69.00 | 75.00 |

![Answer Metrics](runs/reflect_ablation_summary/answer_metrics.svg)

答案指标主表只保留复现参照 A0 和最终改进 A5：A5 `51.76` 明显高于 A0 `45.81`。A1 `45.64` 几乎等于 A0，所以不单独展示；A2/A3/A4 用后面的机制消融表说明各组件作用。机制消融显示：A2 `46.48` 小幅提升，A3 `43.16` 和 A4 `41.05` 单独使用都下降，A5 组合后最好。

## 结果表 2：过程指标

| Metric | Direct | SingleRAG | A0 | A5 |
| --- | --- | --- | --- | --- |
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

## 机制消融表：二跳是否更准

| ID | Setting | Avg | AvgRet | Forced % | 2nd N | 2nd F1@3 | 2nd DeltaF1 | 2nd AddSupport % | 2nd Unnecessary % | OracleAct % | FullStop % | FullOverRet % | NeedRet % | CtxWrong N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2 | v8 Balance Only | 46.48 | 2.08 | 20.00 | 88 | 18.18 | -26.36 | 45.45 | 25.00 | 62.23 | 53.66 | 46.34 | 78.46 | 44 |
| A3 | Teacher, No Reflect | 43.16 | 1.99 | 7.00 | 92 | 17.83 | -28.70 | 43.48 | 29.35 | 64.06 | 60.00 | 40.00 | 70.83 | 45 |
| A4 | Reflect, No Teacher | 41.05 | 1.69 | 4.00 | 65 | 17.23 | -20.31 | 43.08 | 15.38 | 66.06 | 72.22 | 27.78 | 58.67 | 41 |
| A5 | v8 Full | 51.76 | 1.80 | 8.00 | 72 | 21.67 | -17.22 | 54.17 | 15.28 | 70.93 | 71.43 | 28.57 | 70.27 | 38 |

这个表的重点不是二跳次数，而是二跳质量和动作决策。A2 的 AvgRet 和二跳次数最高，说明 Type-C upsample 会推动模型多搜；但 A5 的 2nd F1@3 和 2nd AddSupport 更好，同时 FullStop 更高、FullOverRet 更低，说明 A5 更接近“该跳时跳、该停时停”。

![GRIP Process Metrics](runs/reflect_ablation_summary/grip_process_metrics.svg)

![GRIP Retrieval Quality](runs/reflect_ablation_summary/grip_retrieval_metrics.svg)

过程指标解释了为什么 A5 更好。A2 的 AvgRet `2.08`、Forced `20.00`，说明它更愿意继续检索，也更容易过检索。A5 的 AvgRet `1.80`、Forced `8.00` 低于 A2；同时 A5 的二跳命中 `54.17`、二跳 F1 `21.67` 和新增 support `54.17` 都更强。这说明 A5 不是靠盲目多跳，而是提高了有效二跳质量。A5 的 CtxAnsWrong 仍有 `38`，说明找到证据后抽错答案仍是主要剩余问题。

## Counterfactual prompt 诊断

为了区分“训练数据/teacher 让 adapter 变好”和“推理时 REL/SUP reflection prompt 真的参与行为”，我固定使用同一个 A5 adapter，只在推理时关闭 reflect prompt，改用普通 GRIP prompt，得到 `A5 no-reflect prompt`。

| Setting | AvgScore | AnsHit@3 | AvgRet | Forced % | 2nd F1@3 | 2nd AddSupport % | OracleAct % | FullStop % | FullOverRet % | NeedRet % | CtxWrong N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 main | 45.81 | 69.00 | 1.30 | 0.00 | 18.67 | 46.67 | 66.92 | 87.01 | 12.99 | 37.74 | 35 |
| A5 normal | 51.76 | 75.00 | 1.80 | 8.00 | 21.67 | 54.17 | 70.93 | 71.43 | 28.57 | 70.27 | 38 |
| A5 no-reflect prompt | 45.61 | 79.00 | 2.99 | 100.00 | 19.20 | 47.00 | 39.00 | 0.00 | 99.18 | 100.00 | 48 |

这个 counterfactual 很关键：同一个 A5 adapter 关闭 reflect prompt 后，AvgScore 从 `51.76` 掉到 `45.61`，接近 A0；Forced 变成 `100%`，FullStop 变成 `0%`，FullOverRet 到 `99.18%`。这说明 A5 的收益不只是权重里学到了 teacher query，而是推理时的 reflection prompt/token scaffold 确实帮助模型在 evidence 后停止或规划下一步。

但它也说明 REL/SUP 不是完美 stop controller：A5 normal 的 FullOverRet 仍有 `28.57%`，说明 evidence 已足够时仍偏积极检索。

## Reflection probability calibration

我还在 eval 构造的 FULL / PARTIAL / NONE evidence prompt 上测试了 A5 的 `[SUP_FULL/PARTIAL/NONE]` next-token probability。结果是 `SUP accuracy = 0.53`，其中 FULL evidence 上经常更偏 `[SUP_PARTIAL]`，而不是 `[SUP_FULL]`。因此当前 REL/SUP 概率不适合直接做 runtime rerank 或 guard；它更适合作为训练/生成 scaffold 和过程诊断信号。

## Self-RAG token 在这里的机制

v8 使用 `[REL_RELEVANT]/[REL_NOISY]` 判断当前 evidence 是否和问题约束相关，使用 `[SUP_FULL]/[SUP_PARTIAL]/[SUP_NONE]` 判断当前 evidence 是否足够支持答案。它们只出现在 Type-C/Type-D，因为只有这两类 prompt 里有 retrieved evidence；A/B 没有 evidence，不加 token，避免 token 和动作标签耦合。

动作仍由 GRIP 原 token 决定：`[RETRIEVE]` 继续检索，`[ANSWER]` 停止回答。REL/SUP 的作用不是 runtime guard，而是训练期 scaffold，让模型先表达 evidence state，再生成下一步动作。例如 partial evidence 对应 `[REL_RELEVANT] [SUP_PARTIAL] ... [RETRIEVE] Hugh Laurie birth year`；full evidence 对应 `[REL_RELEVANT] [SUP_FULL] [ANSWER] 1959 [SOLVED]`。

从诊断看，A4/A5 的 reflection format 都能稳定输出，但 A4 单独 token 只有 GRIP Avg `41.05`；A5 才达到 `51.76`。新的 eval calibration 显示 SUP accuracy 只有 `0.53`，且 FULL evidence 常被打成 `[SUP_PARTIAL]`。所以当前不适合把 REL/SUP 概率直接用于 beam rerank 或 guard，更适合作为训练/生成 scaffold 和过程诊断。

## 结论口径

主复现结论仍然使用 A0 Paper-Faithful Lite：GRIP-Lite 45.81 > SingleRAG 37.50。改进实验最终设置使用 A5 v8 Full：GRIP-Reflect 51.76。Self-RAG 思想在这里有用，但它主要改善 evidence-state awareness 和二跳规划，不是直接解决全部 answer extraction。

代表性成功 case 是 `With or Without You` 和 `Blackadder / Hugh Laurie`：A5 能保留比较候选或 bridge entity，并生成更有效的二跳 query。代表性失败 case 是 `Sinclair Oil` 和 `Twisted Fortune / Eddie Murphy brother`：前者仍有 query drift，后者体现 answer-in-context-but-wrong。

## 输出文件

- `REFLECT_ABLATION_PRESENTATION_CN.md`
- `runs/reflect_ablation_summary/ablation_metrics.csv`
- `runs/reflect_ablation_summary/ablation_metrics.json`
- `runs/reflect_ablation_summary/answer_metrics.svg`
- `runs/reflect_ablation_summary/grip_process_metrics.svg`
- `runs/reflect_ablation_summary/grip_retrieval_metrics.svg`
- `runs/reflect_mechanism_diagnostics/summary_metrics.md`
- `runs/reflect_mechanism_diagnostics/reflection_calibration/reflection_calibration.md`
- `PAIRED_REFLECT_CASE_STUDY_CN.md`
