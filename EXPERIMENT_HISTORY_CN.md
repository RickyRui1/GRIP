# GRIP-Lite 实验历史与版本演进

本文档记录本项目从轻量复现到最终提交版的主要实验过程。它的作用是替代大量历史 `runs/` 和 `data/` 原始产物：旧实验的大模型 adapter、checkpoint 和中间缓存可以清理，关键思路、指标和失败经验保留在这里。

## 0. 最终结论

最终主结果采用 **Paper-Faithful Lite SFT220**：

| Mode | N | EM | Token F1 | ROUGE-L | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 100 | 12.00 | 20.08 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 100 | 28.00 | 42.24 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP | 100 | 40.00 | 48.71 | 48.71 | 45.81 | 1.30 | 69.00 |

过程指标：

| Variant | Ctrl Valid | Trigger | Forced | Early Stop | Avg Ret. | 2nd N | 2nd Hit@3 | Query Novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT220 GRIP | 100.00 | 100.00 | 0.00 | 0.00 | 1.30 | 30 | 46.67 | 100.00 |

主结论：

- 在 4060 可运行的轻量设置中，GRIP-Lite 基本复现了“控制 token + 自触发检索 + query reformulation + 停止回答”的核心机制。
- SFT220 在 Hotpot100 上同时优于 Direct 和 SingleRAG，且 AnsHit@3 从 SingleRAG 的 56.00 提升到 69.00，说明收益不只是答案格式。
- Mixed 和 SE-QA v2 是补充实验，不替代主结果。

## 1. Quick Run：最小链路跑通

最初目标是从空目录快速跑通完整链路：数据构造、BM25、LoRA SFT、Direct/SingleRAG/GRIP 推理、评测报告。

设置：

- HotpotQA quick 子集。
- Qwen2.5-1.5B-Instruct + LoRA。
- 本地 BM25 top-3。
- 20-step quick SFT。

现象：

- quick eval 只有 24 条，GRIP 看起来高于 baseline，但统计不稳定。
- 过程上模型能输出 `[INTERMEDIARY] / [RETRIEVE] / [ANSWER] / [SOLVED]`。
- 早期报告主要证明“能跑通”，不能充分证明“收益来自 self-triggered retrieval planning”。

关键问题：

- 样本太少。
- 缺少过程指标和消融。
- GRIP 的提升可能来自短答案 SFT，而不一定来自更强检索规划。

后续改进：

- 增加 process metrics。
- 增加 ablation。
- 增加 case study。

## 2. 过程指标与消融

新增过程指标：

- Control Token Validity
- Retrieval Trigger Rate
- Fallback Rate
- Forced Answer Rate
- Avg Retrieval Count
- First-hop Support Hit@3
- Second-hop Support Hit@3
- Query Novelty
- Early Stop Proxy

新增消融：

- Base + Direct
- Base + SingleRAG
- GRIP-SFT + SingleRAG
- GRIP-SFT + GRIP
- Answer-only SFT
- GRIP max_retrievals=1

结论：

- 过程指标让项目能解释“模型是否真的在规划检索”。
- Answer-only 对照说明短答案格式确实贡献了部分收益，因此报告不能把所有提升都归因于 GRIP planning。
- 这一步把项目从“能跑通 demo”变成“有过程证据的小复现”。

## 3. SFT100：训练更充分但仍缺二跳

动机：

早期 quick adapter 只训练 20 steps，太浅。于是使用完整 SFT records 训练 100 steps，并把 max retrievals 提到 3，更靠近原论文默认 3 轮检索。

结果摘要：

| Variant | AvgScore | Trigger | Early Stop | 2nd N |
| --- | ---: | ---: | ---: | ---: |
| old_grip_maxret2 | 19.95 | 39.00 | 46.00 | 0 |
| new_grip_maxret3 | 29.49 | 100.00 | 0.00 | 1 |

改善：

- Trigger 从 39.00 提升到 100.00。
- Early Stop 从 46.00 降到 0.00。
- AvgScore 明显提升。

不足：

- 2nd N 仍然只有 1，说明模型学会“要检索”，但没有稳定学会“继续二跳检索”。

下一步：

- 改善二跳训练样本质量。

## 4. HardHop80：强推二跳但牺牲答案

动机：

怀疑二跳少是因为训练数据没有教模型在真实 BM25 第一跳证据不足时继续检索。因此加入 hard-hop 样本：prompt 使用真实 BM25 top-3 evidence，target 要求继续 `[RETRIEVE]` 缺失 support。

设置：

- 追加约 400 条 hard-hop 样本。
- LoRA 80 steps。
- 60 条 focus eval。

结果：

| Variant | AvgScore | 2nd N | Forced |
| --- | ---: | ---: | ---: |
| SFT100 对照 | 32.19 | 0 | 低 |
| HardHop80 | 28.29 | 28 | 96.67 |

改善：

- 二跳次数大幅增加，说明 hard-hop 数据确实能强化继续检索行为。

问题：

- Forced Answer 接近 100%，答案指标下降。
- 模型过度学习“继续检索”，但没有同步学会“证据足够后停止并回答”。

结论：

- 二跳样本有用，但不能只增加 retrieve 样本，必须同时平衡 evidence sufficient 后的 answer 样本。

## 5. PaperMini120：论文式分型的第一版

动机：

早期数据构造太依赖 HotpotQA supporting title 模板，不像原论文的 Type-A/B/C/D 分型。于是实现 paper_mini：根据 BM25 第一跳证据状态构造 retrieve、refine、answer 样本。

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N | Forced |
| --- | ---: | ---: | ---: | ---: | ---: |
| PaperMini120 | 37.31 | 58.00 | 1.09 | 9 | 0.00 |

改善：

- 比 SFT100 更稳定。
- Forced 维持 0。
- 有少量二跳。

问题：

- Type-C 的中间状态仍然偏模板。
- refined query 质量不稳定。

下一步：

- 引入 DeepSeek 作为离线 Type-C query teacher。

## 6. PaperMini-V2：DeepSeek Type-C Teacher

动机：

用本地模型生成 query 太弱，于是使用 DeepSeek 只作为离线 Type-C teacher，生成短 refined query，不参与 inference。

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N | Forced |
| --- | ---: | ---: | ---: | ---: | ---: |
| PaperMini-V2 | 32.71 | 59.00 | 1.13 | 13 | 0.00 |

改善：

- 2nd N 从 9 增加到 13。
- AnsHit@3 维持在 59。

问题：

- AvgScore 下降。
- 中间状态还是不够 faithful，teacher 只写 query，不完整写 bridge_entity / missing_target / intermediary。

结论：

- 仅改善 query 不够，还要让 teacher 生成结构化中间状态，并用本地规则过滤 query drift。

## 7. Paper-Faithful Lite 140：最关键的数据构造改进

动机：

尽量按原论文四类行为构造 SFT：

- Type-A：backbone 直接答对，训练 `[ANSWER] answer [SOLVED]`。
- Type-B：backbone 部分/噪声回答，训练自然语言 intermediate state + retrieve。
- Type-C：第一跳证据不足，DeepSeek 生成 `intermediary / bridge_entity / missing_target / refined_query`。
- Type-D：noisy retrieved evidence 已含答案，训练短答案抽取。

关键修复：

- Type-B 不再把 partial answer 原样放进 `[INTERMEDIARY]`。
- Type-C 不再用“retrieve more focused evidence for 首词”的坏模板。
- DeepSeek query 必须经过 gold leakage、长度、bridge entity、BM25 score 等过滤。

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N | Forced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper-Faithful Lite 140 | 45.42 | 64.00 | 1.42 | 42 | 0.00 |

结论：

- 这是第一次同时显著提升答案指标和过程指标。
- 数据构造质量确实是此前最大瓶颈。

## 8. Paper-Faithful Lite SFT220：最终主结果

动机：

在已经通过审计的数据上，不再改数据，只把训练从 140 steps 增加到 220 steps。

结果：

| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 100 | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 100 | 28.00 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP | 100 | 40.00 | 48.71 | 45.81 | 1.30 | 69.00 |

与 140-step 相比：

- AvgScore 从 45.42 到 45.81，小幅提升。
- AnsHit@3 从 64.00 到 69.00。
- 2nd N 从 42 降到 30，但 2nd Hit@3 从 30.95 提升到 46.67。

解释：

- SFT220 没有更频繁地二跳，但二跳更有效，答案抽取更稳。
- 它是当前最适合作为最终主结果的版本。

## 9. SFT300：过训下降

动机：

测试继续训练是否继续提升。

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N |
| --- | ---: | ---: | ---: | ---: |
| SFT220 | 45.81 | 69.00 | 1.30 | 30 |
| SFT300 | 43.17 | 66.00 | 1.20 | 20 |

结论：

- 300 steps 低于 220 steps。
- 当前数据和 1.5B LoRA 下，220 steps 左右是较优点。
- 继续训练会削弱二跳和答案质量。

## 10. Planner-Balanced：过程更像 GRIP，但答案变差

动机：

上采样 Type-B / Type-C 规划样本，试图增强二跳规划。

数据变化：

| Item | Before | After |
| --- | ---: | ---: |
| SFT records | 1708 | 2118 |
| Type-B | 119 | 238 |
| Type-C | 291 | 582 |

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N | Forced |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT220 | 45.81 | 69.00 | 1.30 | 30 | 0.00 |
| Planner-Balanced | 43.91 | 68.00 | 1.42 | 41 | 1.00 |

结论：

- 二跳次数增加，但答案质量下降。
- 单纯提高 retrieve 样本比例会牺牲“何时回答”和答案抽取。
- 它适合作为过程消融，不适合作为主结果。

## 11. Role-Aware Teacher：负实验

动机：

尝试通过更长、更细的 teacher prompt 解决 query drift，强调 actor/character、company/founder、entity/relation 等角色约束。

结果：

| Variant | AvgScore | AnsHit@3 | AvgRet | 2nd N |
| --- | ---: | ---: | ---: | ---: |
| SFT220 | 45.81 | 69.00 | 1.30 | 30 |
| Role-Aware Teacher 180 | 40.07 | 58.00 | 1.07 | 7 |

结论：

- 简单加长 teacher prompt 反而降低性能。
- 问题不是“prompt 不够长”，而是需要更系统的 Type-C 分类、query verifier 或 evidence critique。

## 12. Mixed SFT220：跨数据分布补充

动机：

用户担心 Hotpot-only 会过拟合，于是尝试加入 TriviaQA/NQ-lite，提高数据多样性。

实际数据：

- HotpotQA train：600
- TriviaQA `rc.wikipedia` train：250
- NQ-lite：0，原因是没有拿到足够带真实 context/evidence 的可用样本
- SFT records：1701
- Mixed eval：TriviaQA 50

Hotpot100 结果：

| Mode | AvgScore | AnsHit@3 |
| --- | ---: | ---: |
| SingleRAG | 28.89 | 57.00 |
| GRIP | 42.38 | 59.00 |

Mixed50 结果：

| Mode | AvgScore | AnsHit@3 |
| --- | ---: | ---: |
| SingleRAG | 44.56 | 98.00 |
| GRIP | 58.44 | 98.00 |

结论：

- Mixed 在 TriviaQA eval 上显著强于 SingleRAG，说明 GRIP 行为有跨分布补充价值。
- 但 Hotpot100 上低于主结果 SFT220，因此不替代主结果。
- 本轮发现 fallback 配置实际用了 Trivia250/Mixed50；代码已修正，后续 NQ 不可用时会使用 Trivia400/Mixed100。

## 13. SE-QA v2：软件工程场景补充

动机：

旧 SE-QA 只是软件工程主题的一句话 QA，不够工程化。于是构造 Professional SE-QA v2：问题是任务卡格式，包含 `Scenario / Artifacts / Task / Expected answer format`，语料包含 README、config、pytest log、GitHub Actions、Dockerfile、requirements、安全公告、release checklist、runbook 等。

规模：

| Item | Count |
| --- | ---: |
| Eval examples | 55 |
| Corpus documents | 28 |
| SFT records | 146 |

任务类型：

- bug_localization
- config_debugging
- test_failure_triage
- api_usage
- dependency_security
- multi_file_reasoning
- release_ci
- insufficient_evidence

主 SFT220 adapter 直接迁移：

| Mode | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: |
| Direct | 5.60 | 0.00 | 0.00 |
| SingleRAG | 42.15 | 1.00 | 63.64 |
| GRIP | 47.45 | 1.31 | 58.18 |

SE-QA v2 60-step 小 adapter：

| Mode | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: |
| SingleRAG | 52.18 | 1.00 | 63.64 |
| GRIP | 49.01 | 0.98 | 47.27 |

解释：

- 主 adapter 迁移到 SE-QA v2 时，GRIP 高于 SingleRAG，说明机制能迁移到软件工程文档/日志 RAG QA。
- SE 小 adapter 提升了短答案/一次检索能力，但削弱 GRIP planning，因此只作为 demo。
- SE-QA v2 仍不是真实 repo issue repair。它比旧 SE-QA 更专业，但本质仍是文档检索问答。

## 14. 遇到的主要问题与经验

1. **数据构造比训练步数更关键。**  
   早期训练更久也无法解决二跳和 query drift；Paper-Faithful Lite 的四类数据构造才带来最大提升。

2. **二跳越多不等于效果越好。**  
   HardHop80 和 Planner-Balanced 都提高了二跳次数，但答案质量下降。有效二跳比二跳数量更重要。

3. **teacher prompt 不是越长越好。**  
   Role-Aware Teacher 失败说明 query teacher 需要结构化分类和验证，而不是堆更多自然语言规则。

4. **短答案 SFT 会贡献一部分提升。**  
   因此报告不能把所有收益都归因于 retrieval planning，需要保留 answer-only 和 SingleRAG 对照。

5. **SE-QA v2 适合展示迁移，不适合作为主论文复现证据。**  
   它说明机制能用于软件工程文档 QA，但不是 SWE-bench 式 patch repair。

## 15. 后续最值得做的改进

如果继续做研究型改进，最自然的是融合 Self-RAG 的 evidence critique：

- GRIP 负责 retrieval planning：何时检索、查什么、何时停止。
- Self-RAG 风格 critique 负责 evidence reflection：当前证据是否 sufficient / partial / irrelevant。

可以新增轻量 token：

```text
[EVIDENCE_SUFFICIENT]
[EVIDENCE_PARTIAL]
[EVIDENCE_IRRELEVANT]
```

目标不是替代 GRIP，而是在 `[INTERMEDIARY]` 和 `[RETRIEVE]/[ANSWER]` 之间加入可监督、可评测、可控的证据状态判断，减少错误早停、query drift 和无证据回答。

