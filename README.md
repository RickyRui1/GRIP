# GRIP-Lite 4060

本项目是对论文 **Retrieval as Generation: A Unified Framework with Self-Triggered Information Planning** 的轻量复现。目标不是复现论文的大规模开放域分数，而是在一张 RTX 4060 Laptop 8GB 上跑通“控制 token + 自触发检索 + query reformulation + 停止回答”的核心机制，并用 Direct / SingleRAG / GRIP-Lite 做公平对比。

最终主结果采用 **Paper-Faithful Lite SFT220**。Mixed 数据和 SE-QA v2 只作为补充实验，不替代主复现结论。

## 项目结构

```text
grip_lite/     数据构造、BM25 检索、LoRA 训练、推理、评测
scripts/       一键实验脚本和报告生成脚本
configs/       默认 Qwen2.5-1.5B LoRA 配置
tests/         单元测试与 smoke test
data/          本地构造数据，默认不提交
runs/          训练和评测产物，默认不提交
models/        本地 Hugging Face 模型，默认不提交
```

核心文档：

- `FINAL_REPORT_CN.md`：最终中文汇报。
- `EXPERIMENT_HISTORY_CN.md`：按时间线记录所有主要版本、指标、问题和改进。
- `CASE_STUDY.md`：代表性成功和失败轨迹。
- `MIXED_DATA_REPORT.md`：Mixed 训练数据补充实验。
- `SE_QA_V2_REPORT.md`：软件工程文档 QA 补充实验。

## 环境

```powershell
pip install -r requirements.txt
```

本地模型默认路径：

```text
models/Qwen2.5-1.5B-Instruct
```

如果需要重新下载模型，可使用 Hugging Face CLI：

```powershell
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
```

如需使用 DeepSeek 作为离线 Type-C query teacher：

```powershell
$env:DEEPSEEK_API_KEY="你的API_KEY"
```

## 最终主实验

主实验命令：

```powershell
python scripts/run_paper_faithful_lite_focus.py --force-data --no-external --teacher-max-records 400 --direct-max-records 800 --max-steps 220 --max-examples 100 --output-dir runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220 --data-dir data/grip_lite_paper_faithful_lite
```

保留的主结果目录：

```text
data/grip_lite_paper_faithful_lite/
runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220/
```

主结果 HotpotQA eval 100：

| Mode | EM | Token F1 | AvgScore | AvgRet | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 1.00 | 56.00 |
| GRIP-Lite | 40.00 | 48.71 | 45.81 | 1.30 | 69.00 |

关键过程指标：

| Metric | Value |
| --- | ---: |
| Control Token Validity | 100.00 |
| Retrieval Trigger Rate | 100.00 |
| Forced Answer Rate | 0.00 |
| Early Stop Proxy | 0.00 |
| Second-hop N | 30 / 100 |
| Second-hop Hit@3 | 46.67 |

这说明轻量版不仅最终答案指标高于 Direct 和 SingleRAG，也确实学到了非零多跳检索行为。

## 补充实验

Mixed 训练数据实验：

```powershell
python scripts/run_mixed_data_focus.py --force-data --max-steps 220 --max-examples 100
```

实际可用数据为 HotpotQA 600 + TriviaQA 250。Mixed50 上 GRIP-Lite AvgScore 为 58.44，SingleRAG 为 44.56，说明混合数据能增强跨分布展示，但 Hotpot100 分数低于主实验，因此不替代主结果。

Professional SE-QA v2：

```powershell
python scripts/run_se_qa.py --dataset-version professional_v2 --output-dir data/se_qa_v2 --adapter-dir runs\grip_lite_qwen25_1_5b_paper_faithful_lite_sft220\adapter --force-data
```

SE-QA v2 包含 55 条软件工程任务卡，覆盖配置排错、测试失败分析、API 使用、依赖安全、多文件推理、CI/release 和证据不足。主 adapter 迁移后 GRIP-Lite AvgScore 为 47.45，SingleRAG 为 42.15。它是软件工程文档/日志 RAG QA demo，不是现实 repo issue 自动修复 benchmark。

## 测试

```powershell
python -m unittest discover -s tests
python -m compileall grip_lite scripts tests
```

## 项目定位

可以这样介绍本项目：

> 我没有声称做出了一个新的强 RAG 方法，而是在有限算力和短时间内读懂 GRIP 的关键机制，完成低资源复现，跑通数据构造、LoRA SFT、动态检索推理、过程指标评测和多轮整改，并通过 case study 解释哪些提升来自检索规划，哪些仍受数据、teacher、模型规模和无 RL 设置限制。

