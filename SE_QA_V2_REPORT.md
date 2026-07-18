# Professional SE-QA v2 报告

## 做了什么

本轮把原来一句话式 `data/se_qa/` 升级为 `data/se_qa_v2/`。新数据集不再只是问“某个配置是什么”，而是改成软件工程任务卡格式：

```text
Scenario: ...
Artifacts: ...
Task: ...
Expected answer format: short answer
```

覆盖任务类型：

| Task Type | Count |
| --- | ---: |
| bug_localization | 8 |
| config_debugging | 8 |
| test_failure_triage | 7 |
| api_usage | 7 |
| dependency_security | 7 |
| multi_file_reasoning | 7 |
| release_ci | 5 |
| insufficient_evidence | 6 |

数据规模：

| Item | Count |
| --- | ---: |
| Eval examples | 55 |
| Corpus documents | 28 |
| SFT records | 146 |

语料包含 README、配置文件、Python 代码片段、pytest failure log、GitHub Actions、Dockerfile、requirements、安全公告、release checklist、runbook 和 metrics snapshot。

## 当前最佳主 adapter 迁移结果

使用当前主结果 adapter：

```text
runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220/adapter
```

结果：

| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 55 | 1.82 | 7.48 | 5.60 | 0.00 | 0.00 |
| SingleRAG | 55 | 32.73 | 47.59 | 42.15 | 1.00 | 63.64 |
| GRIP | 55 | 40.00 | 51.17 | 47.45 | 1.31 | 58.18 |

这说明在更像软件工程排障的文档 QA 场景里，GRIP 仍高于 Direct 和 SingleRAG，尤其能通过多轮检索处理一部分多文件推理任务。

## SE-QA v2 小 adapter 结果

我还额外训练了一个 60-step SE-QA v2 adapter，只作为 demo，不替代主结果。

结果：

| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 55 | 1.82 | 7.75 | 5.77 | 0.00 | 0.00 |
| SingleRAG | 55 | 41.82 | 57.49 | 52.18 | 1.00 | 63.64 |
| GRIP | 55 | 41.82 | 52.73 | 49.01 | 0.98 | 47.27 |

直白解释：这个小 adapter 学会了软件工程短答案格式，所以 SingleRAG 大幅提升；但它削弱了 GRIP 的检索规划行为，GRIP 反而低于 SingleRAG。因此它适合当“软件工程任务 demo”，不适合作为 GRIP 主结论。

## 代表 case

成功例子：

- task: `config_debugging`
- question: 生产延迟预算是 30 秒，问哪个配置项保存 timeout。
- gold: `timeout_seconds: 30`
- SingleRAG: `configs/prod.yaml stores the timeout.`
- GRIP: `timeout_seconds: 30`

失败例子：

- task: `config_debugging`
- question: production 应该使用多少 `max_retrievals`。
- gold: `3`
- SingleRAG: `3`
- GRIP: `10`

证据不足类的主要问题：评测要求精确输出 `insufficient evidence`，但 GRIP 经常输出语义接近但不完全相同的回答，例如 `no, the snapshot does not include GPU utilization`。这在人类看来是合理拒答，但 EM/F1 不给满分。后续可以通过更明确的拒答 SFT 或答案归一化规则改进。

## 结论

SE-QA v2 相比旧版更适合面试展示，因为它展示的是 bug triage、配置排错、测试失败分析、API schema、依赖安全和多文件推理，而不是简单事实问答。

主结论仍应写成：

> 在 Professional SE-QA v2 上，未经 SE 专门训练的主 GRIP adapter 已经能高于 SingleRAG；SE 专门小训练能提高软件工程答案格式，但会削弱 GRIP 规划，因此只作为 demo。

