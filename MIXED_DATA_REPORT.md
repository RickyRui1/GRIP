# Mixed 训练数据实验报告

## 做了什么

本轮新增 `paper_faithful_lite_mixed` 数据模式，目标是只改变训练/评测数据分布，不改变模型、LoRA、BM25、GRIP 推理循环、RL/guard 设置。

实际执行结果：

- 主体仍是 HotpotQA。
- 尝试 NQ-lite，但没有拿到足够带真实 context/answer 的可用样本，因此没有混入 NQ。
- 成功混入 TriviaQA `rc.wikipedia` evidence 样本。
- 由于本轮运行时的 fallback 配置优先级问题，实际规模是 `HotpotQA 600 + TriviaQA 250`，mixed eval 是 TriviaQA 50。代码已经修正，后续 NQ 失败时会按计划走 `HotpotQA 600 + TriviaQA 400` 和 mixed eval 100。

## 数据规模

| Item | Count |
| --- | ---: |
| Hotpot train examples | 600 |
| TriviaQA train examples | 250 |
| NQ-lite train examples | 0 |
| Total train examples | 850 |
| Mixed eval examples | 50 |
| SFT records | 1701 |
| Corpus documents | 7412 |

输出目录：

```text
data/grip_lite_paper_faithful_lite_mixed/
runs/grip_lite_qwen25_1_5b_mixed_sft220/
```

## 结果

### Hotpot100

| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 100 | 3.00 | 15.12 | 11.06 | 0.00 | 0.00 |
| SingleRAG | 100 | 17.00 | 35.02 | 28.89 | 1.00 | 57.00 |
| GRIP | 100 | 36.00 | 45.65 | 42.38 | 1.07 | 59.00 |

### Mixed50

| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 50 | 2.00 | 16.99 | 12.00 | 0.00 | 0.00 |
| SingleRAG | 50 | 38.00 | 47.84 | 44.56 | 1.00 | 98.00 |
| GRIP | 50 | 56.00 | 59.67 | 58.44 | 1.04 | 98.00 |

## 怎么解释

这组实验不能替代当前主结果 `Paper-Faithful Lite SFT220`，因为它在 Hotpot100 上的 GRIP AvgScore 是 `42.38`，低于主结果 `45.81`，下降超过 2 点。

但它有价值：在 TriviaQA mixed eval 上，GRIP 从 SingleRAG 的 `44.56` 提升到 `58.44`，说明当前 self-triggered 控制行为不只是在 Hotpot 封闭子集上有效，也能迁移到另一个 QA 数据分布上。

直白结论：

- 主结果仍然采用 Hotpot-only `Paper-Faithful Lite SFT220`。
- mixed 实验作为“数据多样性和泛化可信度”的补充证据。
- 下一步若继续做 mixed，应使用已修正的 fallback：NQ 不可用时直接训练 `Hotpot600 + Trivia400`，并跑 Mixed100，而不是本轮的 Mixed50。

