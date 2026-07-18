# GRIP-Lite Case Study

本文只保留最适合提交展示的代表性样例。主线采用 **Paper-Faithful Lite SFT220**，补充 Mixed 和 SE-QA v2 各少量 case。

主结果：

| Mode | N | EM | Token F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 100 | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 100 | 28.00 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP-Lite | 100 | 40.00 | 48.71 | 45.81 | 1.30 | 69.00 |

过程指标：

| Metric | Value |
| --- | ---: |
| Control Token Validity | 100.00 |
| Trigger Rate | 100.00 |
| Forced Answer Rate | 0.00 |
| Early Stop Proxy | 0.00 |
| Second-hop N | 30 / 100 |
| Second-hop Hit@3 | 46.67 |

## Case 1: 二跳成功，SingleRAG 失败

- id: `5adc597d55429947ff17392f`
- question: `In what year was the narrator of "Blackadder's Christmas Carol" born?`
- gold: `1959`
- SingleRAG prediction: `1952.`
- GRIP-Lite prediction: `1959`
- retrieval_count: 2
- supporting titles: `Blackadder's Christmas Carol`, `Hugh Laurie`

GRIP-Lite trajectory:

```text
[INTERMEDIARY] Need evidence to answer the question.
[RETRIEVE] In what year was the narrator of "Blackadder's Christmas Carol" born?
```

第一跳定位到作品页面，但还缺 narrator 对应的人物出生年份。

```text
[INTERMEDIARY] Evidence identifies the narrator as Hugh Laurie but does not specify his birth year.
[RETRIEVE] Hugh Laurie birth year
```

第二跳检索到 Hugh Laurie 页面，证据包含出生年份。

```text
[ANSWER] 1959 [SOLVED]
```

这个例子最适合展示 GRIP 的价值：模型先找到桥接实体 Hugh Laurie，再自己改写 query 查 birth year，最后输出短答案。

## Case 2: 公司 founder 二跳成功

- id: `5ac39f7b554299218029dbe7`
- question: `Robert Earl Holding owned an oil company that was originally founded by who?`
- gold: `Harry F. Sinclair`
- SingleRAG prediction: `National Iranian Oil Company.`
- GRIP-Lite prediction: `Harry F. Sinclair`
- retrieval_count: 2

GRIP-Lite trajectory:

```text
[INTERMEDIARY] Need evidence to answer the question.
[RETRIEVE] Robert Earl Holding owned an oil company that was originally founded by who?
```

第一跳识别出 Robert Holding owned `Sinclair Oil Corporation`。

```text
[INTERMEDIARY] Evidence identifies Robert Holding as owner of Sinclair Oil Corporation but does not specify founder of Sinclair Oil Corporation.
[RETRIEVE] Sinclair Oil Corporation founder
```

第二跳直接查询公司 founder。

```text
[ANSWER] Harry F. Sinclair [SOLVED]
```

这个样例说明 Type-C 数据学到的不是“机械多检索”，而是“已有 evidence 指向一个实体，再围绕缺失属性改写 query”。

## Case 3: Type-B 中间状态为何要清洗

训练构造样例：

- id: `5aba813f55429955dce3ee63`
- question: `STS-7 was NASA's seventh Space Shuttle mission carried the first American woman in space in 1983 who name was?`
- gold: `Sally Ride`
- backbone partial answer: `Sally Ride`

最终 Type-B target：

```text
[INTERMEDIARY] The backbone answer suggests Sally Ride, but the question still needs evidence verification.
[RETRIEVE] STS-7 STS-7 NASA's seventh Space Shuttle mission carried first American woman
```

早期做法容易把 `Sally Ride` 裸放进 `[INTERMEDIARY]`，模型会误学“中间状态就是最终答案”。最终版把它改成“backbone 建议了一个候选答案，但还需要检索验证”，更接近原论文中 intermediary state 的语义。

## Case 4: Query Drift 失败

- id: `5ac3a76e554299741d48a2be`
- question: `Who released the song "With or Without You" first, Jai McDowall or U2?`
- gold: `U2`
- SingleRAG prediction: `U2`
- GRIP-Lite prediction: `Jai McDowall`
- retrieval_count: 2

GRIP-Lite trajectory:

```text
[INTERMEDIARY] Need evidence to answer the question.
[RETRIEVE] Who released the song "With or Without You" first, Jai McDowall or U2?
```

第二跳：

```text
[INTERMEDIARY] Evidence identifies Jai McDowall released 'With or Without You' but does not specify release date; need release dates of both artists.
[RETRIEVE] Jai McDowall song release date
```

最终错误：

```text
[ANSWER] Jai McDowall [SOLVED]
```

失败点很清楚：比较题需要同时保留 Jai McDowall 和 U2，但二跳 query 只查了 Jai McDowall，丢掉了另一个候选实体。下一步如果融合 Self-RAG 风格的 evidence critique，应重点处理这类“相关但不足”的证据。

## Case 5: Mixed 数据中短答案抽取成功

- id: `triviaqa_tc_49`
- question: `Who had a 70s No 1 hit with Kiss You All Over?`
- gold: `Exile`
- SingleRAG prediction: `Exile (group)`
- GRIP-Lite prediction: `Exile`
- retrieval_count: 1

这个例子不是多跳胜利，而是答案格式胜利。SingleRAG 找到了正确实体，但输出页面名 `Exile (group)`；GRIP-Lite 输出 gold-style 短答案 `Exile`。它说明 Mixed 数据补充能增强短答案抽取，但不能单独证明检索规划更强。

## Case 6: SE-QA v2 配置排错成功

- id: `se_qa_v2_012`
- task_type: `config_debugging`
- gold: `timeout_seconds: 30`
- SingleRAG prediction: `configs/prod.yaml stores the timeout.`
- GRIP-Lite prediction: `timeout_seconds: 30`

Question card:

```text
Scenario: Production latency budget is 30 seconds.
Artifacts: configs/prod.yaml
Task: Which setting stores the timeout?
Expected answer format: short answer
```

这个例子展示了 SE-QA v2 相比一句话 QA 的进步：问题包含场景、artifact 和期望格式。GRIP-Lite 输出了更接近工程任务需要的字段和值，而不是泛泛解释。

## Case 7: 证据不足类评测的局限

- id: `se_qa_v2_054`
- gold: `insufficient evidence`
- GRIP-Lite prediction: `no, the snapshot does not include GPU utilization`

Question card:

```text
Scenario: A latency report asks for GPU utilization.
Artifacts: metrics snapshot
Task: Answer only if the snapshot includes GPU utilization.
Expected answer format: short answer
```

从语义上看，GRIP-Lite 的回答是合理拒答；但 EM/F1 会判错，因为 gold 要求精确输出 `insufficient evidence`。这暴露了两个局限：一是拒答格式还需要专门 SFT，二是评测指标应增加语义归一化或人工规则，否则会低估合理拒答。

## 总结

这些 case 支持三个结论：

1. SFT220 已经能展示 GRIP 式二跳检索规划，尤其是“桥接实体 -> 缺失属性”的问题。
2. 当前主要失败来自 query drift、比较题实体丢失、答案格式不完全匹配。
3. SE-QA v2 更像工程 artifact QA demo，但还不是现实 issue repair 或自动 patch benchmark。

