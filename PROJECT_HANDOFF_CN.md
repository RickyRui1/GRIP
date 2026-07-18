# GRIP-Lite / GRIP-Reflect v8 交接文档

## 当前状态

本 workspace 完成了两个层次的工作：

1. **主复现 A0：Paper-Faithful Lite SFT220**
   - 数据目录：`data/grip_lite_paper_faithful_lite/`
   - 运行目录：`runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220/`
   - 结论：GRIP-Lite AvgScore `45.81`，高于 SingleRAG `37.50`。

2. **最终改进 A5：GRIP-Reflect v8 A/B/C/D + Evidence-Only Reflection**
   - 数据目录：`data/grip_lite_paper_reflect_lite_v8_abcd_reflect/`
   - 运行目录：`runs/grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220/`
   - 结论：GRIP-Reflect AvgScore `51.76`，比 A0 提升 `5.95`。

v8 的核心设计是：保留 GRIP 原始 A/B/C/D 样本结构，只在有 retrieved evidence 的 Type-C/Type-D 阶段加入 Self-RAG-style evidence tokens：

```text
[REL_RELEVANT] / [REL_NOISY]
[SUP_FULL] / [SUP_PARTIAL] / [SUP_NONE]
```

动作仍由 GRIP 原 token 控制：

```text
[RETRIEVE] 继续检索
[ANSWER] 停止回答
```

REL/SUP 不作为 runtime guard，也不做 beam rerank；它们是训练和生成阶段的 evidence-state scaffold。

## 最终核心指标

| Setting | EM | F1 | AvgScore | AnsHit@3 | AvgRet | Forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 | 0.00 |
| SingleRAG | 28.00 | 42.24 | 37.50 | 56.00 | 1.00 | 0.00 |
| A0 GRIP-Lite | 40.00 | 48.71 | 45.81 | 69.00 | 1.30 | 0.00 |
| A5 GRIP-Reflect v8 | 43.00 | 56.13 | 51.76 | 75.00 | 1.80 | 8.00 |

关键过程指标：

| Metric | A0 | A5 |
| --- | ---: | ---: |
| 2ndF1@3 | 18.67 | 21.67 |
| 2nd AddSupport % | 46.67 | 54.17 |
| Oracle Action Acc % | 66.92 | 70.93 |
| FullOverRet % | 12.99 | 28.57 |
| CtxWrong N | 35 | 38 |

解释：

- A5 不是单纯多检索。A2 的 AvgRet 更高但效果低于 A5；A5 的二跳 F1 和新增 support 更好。
- REL/SUP token 单独不是强 evaluator。SUP probability calibration 只有 `0.53`，不适合直接做 rerank。
- Counterfactual 显示同一个 A5 adapter 关闭 reflect prompt 后 AvgScore 从 `51.76` 掉到 `45.61`，Forced 到 `100%`，说明 reflection prompt/token scaffold 确实影响 evidence 后的动作决策。

## 推荐阅读顺序

1. `README.md`
2. `FINAL_REPORT_CN.md`
3. `REFLECT_ABLATION_FINAL_REPORT_CN.md`
4. `REFLECT_ABLATION_PRESENTATION_CN.md`
5. `DEFENSE_3MIN_QA_CN.md`
6. `PAIRED_REFLECT_CASE_STUDY_CN.md`

## 关键代码文件

- `grip_lite/data.py`：A/B/C/D SFT 数据构造、v8 派生逻辑入口。
- `grip_lite/reflect.py`：GRIP-Reflect 数据派生、REL/SUP 标注、v8 ablation 配置。
- `grip_lite/deepseek_teacher.py`：离线 teacher。v8 使用 `reflect_c_v8` schema，只输出 `intermediary` 和 `search_query`。
- `grip_lite/infer.py`：Direct / SingleRAG / GRIP 推理循环。
- `grip_lite/evaluate.py`：答案指标和过程指标。
- `grip_lite/reflection_diagnostics.py`：reflection token 概率诊断。
- `scripts/run_paper_faithful_lite_focus.py`：主复现 A0。
- `scripts/run_paper_reflect_lite_focus.py`：v8 数据派生、训练、评测。
- `scripts/summarize_reflect_ablation.py`：A0-A5 ablation 汇总表和图。
- `scripts/run_reflect_mechanism_diagnostics.py`：A5 no-reflect prompt counterfactual 与 calibration。

## 本次准备推送到 GitHub 的内容

建议推送：

- 源码：`grip_lite/`
- 脚本：`scripts/`
- 配置：`configs/`
- 测试：`tests/`
- 依赖：`requirements.txt`
- 报告：`README.md`、`FINAL_REPORT_CN.md`、`EXPERIMENT_HISTORY_CN.md`、`CASE_STUDY.md`、`SELF_RAG_REFLECT_EXPERIMENT_CN.md`、`REFLECT_ABLATION_FINAL_REPORT_CN.md`、`REFLECT_ABLATION_PRESENTATION_CN.md`、`DEFENSE_3MIN_QA_CN.md`、`PAIRED_REFLECT_CASE_STUDY_CN.md`、`PROJECT_HANDOFF_CN.md`
- 轻量汇总图表：`docs/reflect_ablation/`

不建议推送：

- `data/`：包含派生数据和 teacher cache，体积较大，且 `.gitignore` 已忽略。
- `runs/`：包含 adapter、prediction、训练中间产物，体积较大，且 `.gitignore` 已忽略。
- `models/`：本地 Hugging Face 模型，不能推。

## 环境准备

```powershell
pip install -r requirements.txt
```

默认本地模型路径：

```text
models/Qwen2.5-1.5B-Instruct
```

如需重新下载：

```powershell
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
```

如需使用 DeepSeek 离线 teacher：

```powershell
$env:DEEPSEEK_API_KEY="your_api_key"
```

## 复现实验命令

主复现 A0：

```powershell
python scripts/run_paper_faithful_lite_focus.py --force-data --no-external --teacher-max-records 400 --direct-max-records 800 --max-steps 220 --max-examples 100 --output-dir runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220 --data-dir data/grip_lite_paper_faithful_lite
```

最终 v8 A5：

```powershell
python scripts/run_paper_reflect_lite_focus.py --source-data-dir data/grip_lite_paper_faithful_lite --data-dir data/grip_lite_paper_reflect_lite_v8_abcd_reflect --output-dir runs/grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220 --ablation-mode v8_full --max-steps 220 --max-examples 100 --skip-smoke --teacher-max-records 800 --teacher-retries 2
```

只做 v8 data-only audit：

```powershell
python scripts/run_paper_reflect_lite_focus.py --source-data-dir data/grip_lite_paper_faithful_lite --data-dir data/grip_lite_paper_reflect_lite_v8_abcd_reflect --output-dir runs/grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_data --ablation-mode v8_full --data-only --force-data --teacher-max-records 800 --teacher-retries 2
```

A0-A5 ablation 汇总：

```powershell
python scripts/summarize_reflect_ablation.py
```

机制诊断：

```powershell
python scripts/run_reflect_mechanism_diagnostics.py
```

验证：

```powershell
python -m unittest discover -s tests
python -m compileall grip_lite scripts tests
```

## 人工 push 流程

如果需要人工完成 push，推荐从当前 workspace 外新建 clean clone，避免误提交 `data/`、`runs/`、`models/`：

```powershell
cd C:\Users\19412\Desktop\3-2\other\rw_camp
git clone https://github.com/RickyRui1/GRIP.git GRIP_push_worktree
cd GRIP_push_worktree
```

如果仓库是空的，直接复制必要文件；如果已经有内容，先拉最新：

```powershell
git pull --rebase origin main
```

复制文件后检查：

```powershell
git status --short
git add .gitignore README.md requirements.txt configs grip_lite scripts tests *.md docs
git status --short
git commit -m "Add GRIP-Lite v8 reflect experiment"
git push origin main
```

如果默认分支不是 `main`：

```powershell
git branch -M main
git push -u origin main
```

如果 push 因认证失败：

```powershell
gh auth login
git push -u origin main
```

或者使用 GitHub Desktop / VS Code Source Control 登录后再 push。

## 注意事项

- 不要把 `models/` 推到 GitHub。
- 不要直接 `git add -f data runs`，除非只是强制添加极小的 summary 产物。
- v8 teacher 只离线辅助 Type-C 的 `intermediary/search_query`，不决定 REL/SUP label，不生成 answer，不参与推理。
- 如果答辩被问到 Self-RAG token 的定位，应强调：这里不是完整 external evaluator；REL/SUP 是轻量 evidence-state scaffold。
