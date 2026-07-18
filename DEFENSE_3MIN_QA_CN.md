# GRIP-Reflect 项目 3 分钟答辩稿与 QA

## 3 分钟答辩稿

各位老师好，我的项目是在轻量预算下复现并改进 GRIP，也就是论文 *Retrieval as Generation* 里的核心思想：让小模型自己决定什么时候检索、下一步检索什么，而不是固定只做一次 RAG。

我先做了一个轻量复现版本 A0，使用 Qwen2.5-1.5B、LoRA、SFT220、eval100。结果上，Direct 的 AvgScore 是 17.39，SingleRAG 是 37.50，GRIP-Lite 是 45.81。这个结果说明，在同一个小模型设置下，让模型生成 `[RETRIEVE]` 和 `[ANSWER]` 来控制多步检索，确实比固定单跳检索更有效。

但我在 case study 里发现，GRIP 仍有几个典型问题：第一，query drift，第二，证据看起来相关但还不足，第三，比较题容易丢候选实体，第四，证据已经在上下文里但模型抽错答案。所以我借鉴 Self-RAG，不是照搬完整 token 和 rerank 流程，而是在 GRIP 的 C/D 两类有 evidence 的阶段加入两个证据评价维度：`REL` 判断当前证据是否相关，`SUP` 判断当前证据是否足够支持答案。动作仍然由 GRIP 原来的 `[RETRIEVE]` 和 `[ANSWER]` 决定，REL/SUP 只作为 evidence-state scaffold。

最终最好的版本是 A5：在 A2 的 Type-C balance 基础上，加入 v8 reflect teacher 生成更自然的二跳 planning/query，同时加入 REL/SUP token。A5 的 GRIP AvgScore 达到 51.76，比主复现 A0 的 45.81 高 5.95 分，也高于 SingleRAG。过程指标也支持这个结论：A5 的二跳 F1@3 是 21.67，高于 A0 的 18.67；二跳新增 support 比例是 54.17%，高于 A0 的 46.67%；Oracle Action Acc 从 66.92 提升到 70.93。这说明 A5 不是单纯多检索，而是二跳更有效。

为了验证 Self-RAG-style token 是否真的参与推理，我又做了 counterfactual：使用同一个 A5 adapter，只在推理时关闭 reflect prompt，改用普通 GRIP prompt。结果 AvgScore 从 51.76 掉到 45.61，Forced answer 变成 100%，FullStop 变成 0%。这说明提升不只是来自 teacher query 或训练权重，推理时的 reflection prompt/token scaffold 确实影响了 evidence 后的动作决策。

不过结论也要谨慎。SUP 概率校准只有 0.53，说明 REL/SUP 目前还不是可靠的概率判别器，不适合直接拿来做 beam rerank 或 runtime guard。它在这里更像一种生成过程中的状态表达：让模型先判断当前证据状态，再决定继续检索还是回答。剩余主要问题是 FullOverRet 仍有 28.57%，说明证据足够时仍会过检索；CtxWrong 也有 38 个，说明证据命中后抽错答案还没有解决。

所以我的最终结论是：主复现证明了 GRIP-Lite 在轻量小模型上优于 SingleRAG；改进实验说明，Self-RAG-style evidence reflection 与 teacher planning 结合后，可以提升多跳检索质量和最终答案效果。但它主要弥补的是 evidence 判断和二跳规划，不是完整解决答案抽取。

## 评委可能 QA

### Q1：你的主复现结论是什么？

A：在 Qwen2.5-1.5B、LoRA、SFT220、eval100 下，Direct AvgScore 17.39，SingleRAG 37.50，GRIP-Lite 45.81。说明 GRIP 的 self-triggered retrieval planning 在轻量设置下成立。

### Q2：A5 比 A0 好，是否只是因为检索次数更多？

A：不是。A2 的 AvgRet 是 2.08，比 A5 的 1.80 更多，但 A2 AvgScore 只有 46.48。A5 的二跳次数不是最多，但二跳 F1@3 最高，为 21.67，二跳新增 support 也是最高的 54.17%。所以关键不是多搜，而是二跳更准。

### Q3：Self-RAG token 在这里到底起什么作用？

A：它不是替代 `[RETRIEVE]` 或 `[ANSWER]` 的动作 token，而是让模型在有 retrieved evidence 时先表达 evidence state。`REL` 判断相关性，`SUP` 判断支持充分性，然后再生成下一步动作。也就是 evidence-state scaffold。

### Q4：为什么不直接照搬 Self-RAG 原论文所有 token？

A：Self-RAG 原论文有 retrieve、relevance、support、utility，并且会用 critique token 做 passage/segment 级别筛选。当前项目是轻量 GRIP 复现，小模型、eval100、不做 runtime rerank，也已有 `[RETRIEVE]` 控制检索。所以完整照搬会增加小模型负担。我只保留和失败模式最相关的 REL/SUP。

### Q5：teacher/no teacher 是什么意思？是不是一直都用了 teacher？

A：A0 数据构造本身继承了早期 teacher/audit 痕迹，这是主复现数据。ablation 里的 teacher/no teacher 指的是是否额外使用 v8 reflect teacher。v8 teacher 只给 Type-C 生成更自然的 intermediary 和 search query，不决定 REL/SUP label，也不生成最终答案。

### Q6：REL/SUP label 是谁定的？

A：A4/A5 的 REL/SUP label 是规则 oracle 定的，不是 teacher 定的。比如 support doc 中含 gold answer 才能标 `[SUP_FULL]`；只命中 support 或 bridge 但答案不足则是 `[SUP_PARTIAL]`；answer-only distractor 不能标 full。

### Q7：怎么证明 reflect prompt 不是装饰？

A：做了 counterfactual。固定同一个 A5 adapter，只把推理 prompt 从 reflect prompt 换成普通 GRIP prompt。A5 normal AvgScore 是 51.76；no-reflect prompt 掉到 45.61，Forced answer 变成 100%，FullStop 变成 0%。所以 inference-time reflection scaffold 真的影响动作决策。

### Q8：既然 SUP probability 只有 0.53，为什么还说 token 有用？

A：因为它不是作为独立分类器使用。概率校准弱，说明不能直接拿来 rerank 或 guard；但 counterfactual 显示去掉 prompt scaffold 后行为明显崩掉。所以它更像生成过程约束和状态表达，而不是可靠概率判别器。

### Q9：A5 还有什么不足？

A：两个主要不足。第一，FullOverRet 仍有 28.57%，说明证据足够时仍会继续检索。第二，CtxWrong 有 38 个，说明很多 case 证据已经在上下文里，但模型还是抽错答案。这说明下一步更应该做 answer grounding 或 support-sentence reader，而不是继续堆 reflection token。

### Q10：为什么 Direct 和 SingleRAG 要作为 baseline？

A：Direct 测模型无检索的内在回答能力，SingleRAG 测固定一次检索的上限。GRIP/A5 的收益必须相对这两个 baseline 才有意义。最终 Direct 17.39，SingleRAG 37.50，A0 45.81，A5 51.76，说明收益主要来自多步检索控制和 evidence reflection。

### Q11：你的 ablation 说明了什么？

A：A2 说明 Type-C balance 会让模型更愿意继续检索，但容易过检索；A3 teacher-only 和 A4 token-only 单独都不稳定；A5 把 teacher planning 和 REL/SUP scaffold 结合后最好。因此结论不是“加 token 就好”，而是“更自然的二跳规划 + evidence-state scaffold”组合有效。

### Q12：如果继续做，下一步怎么改？

A：我会优先解决 answer-in-context-but-wrong，而不是继续增加检索 token。具体可以做 support sentence reader、answer grounding 数据、或把最终回答阶段单独训练成从 support evidence 抽答案的任务。同时，REL/SUP 概率暂时不适合做 runtime rerank，除非后续校准明显提高。
