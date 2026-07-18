# GRIP-Lite 最终中文汇报

## 1. 项目定位

本项目轻量复现论文 **Retrieval as Generation: A Unified Framework with Self-Triggered Information Planning**。原论文的核心思想是把检索动作本身放进语言模型的自回归生成流程：模型不只是输出答案，还会输出 `[INTERMEDIARY]`、`[RETRIEVE]`、`[ANSWER]`、`[SOLVED]` 等控制 token，从而自己判断何时检索、如何改写 query、何时停止回答。

我的目标不是复现论文完整开放域 benchmark 分数，而是在本地 RTX 4060 Laptop 8GB 的现实预算下，做出一个可运行、可对比、可解释的 GRIP-Lite。项目重点是验证核心机制是否能在小模型、小数据、本地 BM25 环境中成立，并清楚说明哪些地方和原论文不同、这些不同会造成什么影响。

最终主结果采用 **Paper-Faithful Lite SFT220**。Mixed 数据和 Professional SE-QA v2 是补充实验，用于说明数据多样性和软件工程文档 QA 场景迁移，不替代主复现结论。

## 2. 原论文方法概述

原论文把检索规划统一到生成式框架中。传统 RAG 通常固定执行“问题 -> 检索 top-k -> 拼接 evidence -> 回答”，而 GRIP 让模型在生成过程中显式输出控制 token：

| Token | 含义 |
| --- | --- |
| `[INTERMEDIARY]` | 当前中间状态，例如已经知道什么、还缺什么 |
| `[RETRIEVE]` | 触发检索，并在其后生成检索 query |
| `[ANSWER]` | 开始输出最终答案 |
| `[SOLVED]` | 停止推理和检索 |

论文完整流程大致包括：

1. 使用 NQ / TriviaQA 等开放域 QA 数据。
2. 使用 Wikipedia 作为检索语料，并用 BM25 / Elasticsearch 检索 top-k 文档。
3. 构造四类 SFT 行为数据，让模型学习直接回答、继续检索、query reformulation 和 evidence 足够后停止。
4. 使用较强 backbone 生成中间状态和候选 query，再用检索结果与答案指标筛选可用轨迹。
5. 训练 LLaMA3-8B 级别模型，规模约 40k SFT 样本。
6. 使用 DAPO / RL 进一步优化答案质量和检索控制行为，尤其是减少冗余检索。
7. 评测 Direct、SingleRAG、Self-RAG、DRAGIN、GainRAG 等 baseline。

原论文的关键不是“多检索几次”，而是让模型内化一种 self-triggered information planning：信息不足时继续检索，证据足够时停止，且 query 应该根据中间证据动态改写。

## 3. 轻量复现方案

本项目保留原论文核心机制，但做了工程压缩：

| 组件 | 原论文 | 本项目 |
| --- | --- | --- |
| Backbone | LLaMA3-8B 级别，全参训练 | Qwen2.5-1.5B-Instruct + LoRA |
| 训练方式 | SFT + DAPO/RL | SFT-only |
| 训练数据 | NQ / TriviaQA，大约 40k SFT + 5k RL | HotpotQA 800 条主数据，约 1708 SFT records |
| 检索语料 | Wikipedia 大语料 | HotpotQA context 本地 mini corpus |
| 检索器 | BM25 / Elasticsearch | rank-bm25 本地 BM25 |
| 最大检索轮数 | 默认最多 3 轮 | 最终主实验 max_retrievals=3 |
| Teacher | 较强模型与规则筛选 | DeepSeek 只做离线 Type-C query teacher |
| 运行环境 | 多卡/较大算力 | 本地 4060 Laptop 8GB |

这些修改会降低绝对性能和开放域可比性，但没有改变核心接口：模型仍然通过生成控制 token 来决定是否检索、检索什么、何时停止。

## 4. 最终采用的数据构造

早期版本主要依赖 HotpotQA supporting title 模板，二跳 query 容易质量差。最终版改成更接近原论文的四类行为构造，命名为 `paper_faithful_lite`。

**Type-A：Direct Correct**

先让 backbone 直接回答训练问题。如果 direct answer 与 gold answer 严格 EM 命中，则构造：

```text
[ANSWER] gold_answer [SOLVED]
```

这类样本教模型：有些问题不需要检索，可以直接停止。

**Type-B：Partial / Noisy Answer**

如果 backbone 没有完全答对，但给出了部分相关实体或近似信息，则不把 partial answer 当最终答案，而是整理为自然语言中间状态：

```text
[INTERMEDIARY] The backbone answer suggests Sally Ride, but the question still needs evidence verification.
[RETRIEVE] STS-7 first American woman in space
```

这一步修复了早期版本的一个问题：直接把 partial answer 放进 `[INTERMEDIARY]` 会让模型误以为中间状态就是最终答案，从而早停。

**Type-C：Refined Query**

对 Type-A/B 之外的样本，用原问题先跑 BM25。如果第一跳 evidence 不足，则调用 DeepSeek 作为离线 teacher，输出结构化 JSON：

```json
{
  "intermediary": "Evidence identifies the narrator as Hugh Laurie but does not specify his birth year.",
  "bridge_entity": "Hugh Laurie",
  "missing_target": "birth year",
  "refined_query": "Hugh Laurie birth year"
}
```

系统会过滤空 query、过长 query、包含 gold answer 的 query、复制长 evidence 的 query，以及明显不如规则 query 的结果。DeepSeek 不参与推理时判断，只参与离线数据构造。

**Type-D：Evidence Compression**

如果 noisy retrieved evidence 已经包含答案，则训练模型从证据中抽取短答案：

```text
[ANSWER] gold_answer [SOLVED]
```

这类数据用于修复“小模型找到了证据但答案写长、写偏、写成页面标题”的问题。

最终主数据审计结果：

| 指标 | 数值 |
| --- | ---: |
| Type-A | 130 |
| Type-B | 119 |
| Type-C | 291 |
| Type-D | 617 |
| Type-B state quality | 100.00% |
| DeepSeek adopted | 157 / 291 = 53.95% |
| Bridge entity in query | 67.01% |
| Valid structured teacher | 66.67% |
| Semantic improved | 34.36% |
| Bad first-token template count | 0 |

这说明最终版已经解决了早期最严重的两个数据问题：中间状态不再是粗模板，二跳 query 不再大量复制长 evidence 或只取首词。

## 5. 训练与推理实现

训练使用 `Qwen2.5-1.5B-Instruct + LoRA`。LoRA rank 为 8，target modules 包括 attention projection 和 MLP projection，最大长度 1024，batch size 1，gradient accumulation 8，开启 gradient checkpointing。

训练时只对 response 部分计算 loss，prompt 部分 label mask 为 `-100`。也就是说，模型优化目标是：在给定问题和当前 evidence 后，生成正确的控制 token、检索 query、中间状态或最终答案。

推理有三种模式：

| 模式 | 行为 |
| --- | --- |
| Direct | 不检索，直接回答 |
| SingleRAG | 使用原始问题 BM25 top-3，一次检索后回答 |
| GRIP-Lite | 模型生成 `[RETRIEVE] query` 时动态检索，生成 `[ANSWER] ... [SOLVED]` 时停止 |

GRIP-Lite 推理循环最多检索 3 轮。每一轮会把新 evidence 追加到 prompt，再让模型继续生成下一步动作。

## 6. 最终实验结果

主实验为 HotpotQA eval 100。结果如下：

| Mode | N | EM | Token F1 | ROUGE-L | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 100 | 12.00 | 20.08 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 100 | 28.00 | 42.24 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP-Lite | 100 | 40.00 | 48.71 | 48.71 | 45.81 | 1.30 | 69.00 |

主结论：

- GRIP-Lite 明显高于 Direct，说明检索证据确实有帮助。
- GRIP-Lite 高于 SingleRAG，说明动态检索规划在该设置下带来了额外收益。
- AnsHit@3 从 56.00 提高到 69.00，说明收益不只是短答案格式 SFT，也包括检索到答案证据的能力改善。
- AvgRet 为 1.30，不是盲目检索到预算耗尽。

过程指标如下：

| Metric | Value |
| --- | ---: |
| Control Token Validity | 100.00 |
| Retrieval Trigger Rate | 100.00 |
| Fallback Rate | 0.00 |
| Forced Answer Rate | 0.00 |
| Early Stop Proxy | 0.00 |
| Avg Retrieval Count | 1.30 |
| First-hop Hit@3 | 90.00 |
| Second-hop N | 30 / 100 |
| Second-hop Hit@3 | 46.67 |
| Query Novelty | 100.00 |

这组过程指标证明模型不只是最终分数提升，而是确实学会了合法输出控制 token、触发检索、生成不同于原问题的二跳 query，并在不 forced answer 的情况下完成回答。

## 7. 版本迭代总结

完整时间线和每轮指标见 `EXPERIMENT_HISTORY_CN.md`。核心迭代结论如下：

| Variant | AvgScore | AnsHit@3 | AvgRet | Second-hop N | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| Quick run | 25.61 | 23.00 | 0.42 | 很少 | 跑通链路，但样本太小、早停严重 |
| SFT100 | 29.49 | - | 1.00 左右 | 1 | 触发检索和早停改善，但二跳仍弱 |
| HardHop80 | 28.29 | - | 接近预算 | 28 | 二跳显著增加，但过检索和 forced answer 严重 |
| PaperMini120 | 37.31 | 58.00 | 1.09 | 9 | 分型数据有效，较平衡 |
| PaperMini-V2 | 32.71 | 59.00 | 1.13 | 13 | DeepSeek 和 mixed corpus 提高过程，但答案分数下降 |
| Paper-Faithful Lite 140 | 45.42 | 64.00 | 1.42 | 42 | 四类行为构造明显改善 |
| Paper-Faithful Lite SFT220 | 45.81 | 69.00 | 1.30 | 30 | 当前最佳主结果 |
| SFT300 | 43.17 | 66.00 | 1.20 | 20 | 训练过久退化 |
| Planner-Balanced | 43.91 | 68.00 | 1.42 | 41 | 多跳更多，但答案质量下降 |
| Role-Aware Teacher | 40.07 | 58.00 | 1.07 | 7 | 简单加长 teacher prompt 无效 |

这说明项目的主要进展来自数据构造质量，而不是单纯加训练步数或强行增加二跳样本。最有效的版本是四类行为更 faithful，同时训练步数适中的 SFT220。

## 8. Mixed 数据补充

为了缓解 Hotpot-only 的数据单一性，补充做了 Mixed SFT220。实际可用训练数据为 HotpotQA 600 + TriviaQA 250，NQ-lite 因缺少稳定 evidence/context 未进入本轮结果。

Mixed eval 结果：

| Eval | Mode | N | EM | Token F1 | AvgScore | AnsHit@3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hotpot100 | SingleRAG | 100 | 17.00 | 35.02 | 28.89 | 57.00 |
| Hotpot100 | GRIP | 100 | 36.00 | 45.65 | 42.38 | 59.00 |
| Mixed50 | SingleRAG | 50 | 38.00 | 47.84 | 44.56 | 98.00 |
| Mixed50 | GRIP | 50 | 56.00 | 59.67 | 58.44 | 98.00 |

Mixed 结果说明：加入 TriviaQA 后，GRIP 在跨数据分布上仍明显高于 SingleRAG。但 Hotpot100 低于主实验 45.81，因此 Mixed 是泛化补充，不是最终主结果。

## 9. Professional SE-QA v2 补充

SE-QA v2 是一个软件工程文档/日志 QA demo，共 55 条任务卡。每条问题不再是一句话，而是包含：

- Scenario
- Artifacts
- Task
- Expected answer format

任务覆盖：

- bug localization
- config debugging
- test failure triage
- API usage
- dependency security
- multi-file reasoning
- release / CI
- insufficient evidence

主 adapter 直接迁移到 SE-QA v2：

| Mode | N | EM | Token F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 55 | 1.82 | 7.48 | 5.60 | 0.00 | 0.00 |
| SingleRAG | 55 | 32.73 | 47.59 | 42.15 | 1.00 | 63.64 |
| GRIP-Lite | 55 | 40.00 | 51.17 | 47.45 | 1.31 | 58.18 |

这个结果可以说明 GRIP-Lite 的检索规划机制能迁移到软件工程文档问答场景。但它仍然是自建 artifact QA，不是现实 repo issue repair，也不包含真实代码修改、测试运行和 patch 验证。因此报告中只把它定位为“软件工程方向展示”，不把它包装成完整软件工程 agent benchmark。

## 10. 与原论文的主要差距

**数据源差距**

原论文使用 NQ / TriviaQA 和 Wikipedia，大量样本来自真实开放域检索环境。本项目主结果仍以 HotpotQA 为主，本地 corpus 由样本 context 构成。影响是检索环境更小、更封闭，结论不能等价推广到完整开放域。

**数据规模差距**

原论文约 40k SFT + 5k RL，本项目主数据约 1708 条 SFT records。影响是泛化能力、停止策略、多样 query reformulation 都更弱。

**Teacher 能力差距**

原论文的数据构造依赖更强 teacher 和更充分的轨迹筛选。本项目使用 DeepSeek 做 Type-C 离线 query teacher，但调用量和输入信息都受控。影响是部分 query 仍会 drift，尤其是比较题、角色归属题、属性归属题。

**模型能力差距**

原论文使用 8B 级 backbone，本项目使用 1.5B LoRA。影响是即使 evidence 命中，模型也可能抽错实体、输出非最短答案或受噪声干扰。

**训练目标差距**

原论文有 DAPO/RL，本项目不做 RL。影响是无法显式惩罚冗余检索、错误 query、非最短答案和错误停止。

**检索库差距**

原论文基于完整 Wikipedia，本项目用 mini corpus。影响是更容易受到候选文档覆盖范围和局部歧义影响。

这些差距都可能导致当前性能低于原论文，但它们不否定轻量复现的核心价值：在受限资源下验证了统一生成式检索规划接口是可训练、可运行、可超过固定 SingleRAG 的。

## 11. 局限与下一步

当前最主要局限不是“不会触发检索”，而是 Type-C query 仍会漂移。例如比较题可能只保留一个候选实体，角色题可能把演员属性和角色属性混淆。下一步最值得做的是借鉴 Self-RAG，引入 evidence critique token，让模型不仅生成 `[RETRIEVE]`，还显式判断检索结果是否 relevant、support、useful，然后再决定是否继续检索或回答。

可行改进方向：

1. 在 GRIP 的 `[INTERMEDIARY] / [RETRIEVE] / [ANSWER]` 之间加入轻量 evidence critique 标记，例如 `[RELEVANT]`、`[INSUFFICIENT]`、`[CONFLICT]`。
2. 用 teacher 离线标注 evidence 是否支持当前问题，而不是在推理时调用 teacher。
3. 构造反例样本，教模型识别“检索到了相关页面但不支持答案”的情况。
4. 小规模做 preference / DPO，对错误 query drift、冗余检索、非最短答案进行偏好优化。
5. 在预算允许时尝试 3B backbone 小规模验证，判断瓶颈到底是数据构造还是模型阅读抽取能力。

## 12. 最终结论

本项目已经完成一个可提交的 GRIP-Lite 轻量复现：代码链路完整，训练和评测可重复，最终主结果在 HotpotQA eval 100 上同时超过 Direct 和 SingleRAG，并且过程指标显示模型确实学习到自触发检索、多跳 query reformulation 和停止回答行为。

更准确的表述是：

> 这是一个面向低资源环境的 GRIP 机制复现与工程验证。它证明了核心思想在 1.5B LoRA、本地 BM25、小规模 SFT 下仍然可以工作，但由于数据规模、teacher、Wikipedia 检索库、8B backbone 和 RL 都被压缩，不能声称复现了原论文完整开放域性能。

