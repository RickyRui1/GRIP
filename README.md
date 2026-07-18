# GRIP-Reflect v8 on RTX 4060

**GRIP-Reflect v8 在轻量 4060 设置下，将 GRIP-Lite 从 `45.81` AvgScore 提升到 `51.76`，显著高于 SingleRAG `37.50`。**

本项目先完成论文 **Retrieval as Generation: A Unified Framework with Self-Triggered Information Planning** 的轻量复现，再引入 Self-RAG-style evidence reflection，形成最终改进版 **GRIP-Reflect v8**。

## Final Results

| Setting | EM | F1 | AvgScore | AnsHit@3 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 56.00 |
| A0 GRIP-Lite | 40.00 | 48.71 | 45.81 | 69.00 |
| **A5 GRIP-Reflect v8** | **43.00** | **56.13** | **51.76** | **75.00** |

## Core Idea

GRIP 原本让模型生成控制 token 来决定检索与回答：

```text
[INTERMEDIARY] ... [RETRIEVE] query
[ANSWER] answer [SOLVED]
```

GRIP-Reflect v8 在有 retrieved evidence 的 Type-C/Type-D 阶段加入 evidence-state tokens：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

最终动作仍由 `[RETRIEVE]` / `[ANSWER]` 控制。REL/SUP 的作用是让模型在动作前显式表达证据是否相关、是否足够，从而提升二跳规划质量。

## Key Evidence

| Metric | A0 GRIP-Lite | A5 GRIP-Reflect v8 |
| --- | ---: | ---: |
| 2ndF1@3 | 18.67 | **21.67** |
| 2nd AddSupport % | 46.67 | **54.17** |
| Oracle Action Acc % | 66.92 | **70.93** |

Counterfactual:

| Setting | AvgScore | AvgRet | Forced % |
| --- | ---: | ---: | ---: |
| A5 normal | **51.76** | 1.80 | 8.00 |
| A5 no-reflect prompt | 45.61 | 2.99 | 100.00 |

**同一个 A5 adapter 关闭 reflect prompt 后，效果回落到 A0 附近，并几乎无法正常停止检索，证明 reflection scaffold 真实参与动作决策。**

## Repository Structure

```text
grip_lite/     数据构造、BM25 检索、LoRA 训练、推理、评测
scripts/       实验脚本和汇总脚本
configs/       Qwen2.5-1.5B LoRA 配置
tests/         单元测试
docs/          最终汇总图表和指标
```

Large local artifacts are intentionally ignored:

```text
data/
runs/
models/
```

## Main Documents

- `REFLECT_ABLATION_FINAL_REPORT_CN.md`：最终展示报告
- `REFLECT_ABLATION_PRESENTATION_CN.md`：答辩材料
- `DEFENSE_3MIN_QA_CN.md`：3 分钟答辩稿和 QA
- `docs/reflect_ablation/`：最终图表、CSV、机制诊断汇总

## Environment

```powershell
pip install -r requirements.txt
```

Default local model path:

```text
models/Qwen2.5-1.5B-Instruct
```

Download model:

```powershell
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
```

Optional offline teacher:

```powershell
$env:DEEPSEEK_API_KEY="your_api_key"
```

## Reproduce A0 Main

```powershell
python scripts/run_paper_faithful_lite_focus.py --force-data --no-external --teacher-max-records 400 --direct-max-records 800 --max-steps 220 --max-examples 100 --output-dir runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220 --data-dir data/grip_lite_paper_faithful_lite
```

## Reproduce A5 GRIP-Reflect v8

```powershell
python scripts/run_paper_reflect_lite_focus.py --source-data-dir data/grip_lite_paper_faithful_lite --data-dir data/grip_lite_paper_reflect_lite_v8_abcd_reflect --output-dir runs/grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220 --ablation-mode v8_full --max-steps 220 --max-examples 100 --skip-smoke --teacher-max-records 800 --teacher-retries 2
```

## Tests

```powershell
python -m unittest discover -s tests
python -m compileall grip_lite scripts tests
```
