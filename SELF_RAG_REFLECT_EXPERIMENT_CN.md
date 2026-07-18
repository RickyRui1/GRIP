# GRIP-Reflect Lite / Self-RAG 风格改进实验

本报告记录 v8 A/B/C/D evidence-only reflection 实验。v8 保留 GRIP 原始四类样本，只在已有 retrieved evidence 的 Type-C/Type-D 上加入 REL/SUP token；A/B 不加 reflection token。

## 设计

- Type-A: `[ANSWER] gold [SOLVED]`，不评价 evidence。
- Type-B: `[INTERMEDIARY] ... [RETRIEVE] ...`，不评价 evidence。
- Type-C: `[REL_*] [SUP_*] [INTERMEDIARY] ... [RETRIEVE] ...`。
- Type-D: `[REL_RELEVANT] [SUP_FULL] [ANSWER] gold [SOLVED]`。
- Teacher 只离线辅助 Type-C 的 intermediary/search_query，不再生成 label、should_stop 或 answer_span。
- 推理时不加 runtime guard，不做 beam rerank；reflection token 只作为训练监督和诊断信号。

## Smoke 结果

- Smoke 尚未运行。

## Full SFT220 结果

- GRIP-Reflect AvgScore: `41.0518`
- GRIP-Reflect AnsHit@3: `69.0`
- Reflection valid: `100.0`
- Reflection cover: `100.0`
- Reflection weak-oracle agreement: `57.5758`
- Answer-in-context but wrong: `41`

## 结论口径

- v8 是改进实验，不覆盖当前 Paper-Faithful Lite 主复现结论。
- 如果 REL/SUP 概率诊断不能区分 full/partial/noisy evidence，则说明当前小模型和 weak-label 数据下 token 尚未形成可靠判别器。
- 如果 AnsHit 提升但 answer-in-context-but-wrong 仍高，则瓶颈主要在 evidence reading / answer grounding，而不是 retrieval planning。
