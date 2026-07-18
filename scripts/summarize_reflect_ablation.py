"""Summarize GRIP-Reflect v8 ablations into tables, SVG charts, and a CN report."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "reflect_ablation_summary"
REPORT_PATH = ROOT / "REFLECT_ABLATION_FINAL_REPORT_CN.md"


RUNS = [
    {
        "id": "A0",
        "name": "Main Paper-Faithful",
        "short": "A0 Main",
        "data": "paper_faithful_lite",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_faithful_lite_sft220",
        "components": "Original GRIP-Lite; no v8 cleanup; no reflection",
    },
    {
        "id": "A1",
        "name": "v8 Hygiene Only",
        "short": "A1 Hygiene",
        "data": "v8_hygiene_only",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_hygiene_only_sft220",
        "components": "A/B/C/D cleanup + strict full evidence routing; no upsample; no teacher; no REL/SUP",
    },
    {
        "id": "A2",
        "name": "v8 Balance Only",
        "short": "A2 Balance",
        "data": "v8_balance_only",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_balance_only_sft220",
        "components": "A1 + conservative Type-C refine upsample; no teacher; no REL/SUP",
    },
    {
        "id": "A3",
        "name": "Teacher, No Reflect",
        "short": "A3 Teacher",
        "data": "v8_teacher_no_reflect",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_teacher_no_reflect_sft220",
        "components": "A2 + offline teacher for Type-C query/intermediary; no REL/SUP",
    },
    {
        "id": "A4",
        "name": "Reflect, No Teacher",
        "short": "A4 Reflect",
        "data": "v8_reflect_no_teacher",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_reflect_no_teacher_sft220",
        "components": "A2 + REL/SUP tokens and reflect prompt; no new teacher",
    },
    {
        "id": "A5",
        "name": "v8 Full",
        "short": "A5 Full",
        "data": "v8_abcd_reflect",
        "run": ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220",
        "components": "A2 + offline teacher + REL/SUP tokens and reflect prompt",
    },
]

MAIN_RESULT_IDS = ("A0", "A2", "A3", "A4", "A5")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_for(run: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(run["run"])
    focus = _read_json(run_dir / "paper_reflect_lite_focus_metrics.json")
    if focus:
        return {
            "metrics": focus.get("metrics", {}),
            "process_metrics": focus.get("process_metrics", {}),
            "data_report": focus.get("data_report", {}),
            "diag": focus.get("reflection_probability_diagnostics", {}),
        }
    return {
        "metrics": _read_json(run_dir / "eval" / "metrics.json"),
        "process_metrics": _read_json(run_dir / "eval" / "process_metrics.json"),
        "data_report": {},
        "diag": _read_json(run_dir / "eval" / "reflection_probability_diagnostics.json"),
    }


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return f"{number:.2f}"


def _row(run: dict[str, Any], payload: dict[str, Any], mode: str) -> dict[str, Any]:
    metrics = payload["metrics"].get(mode, {})
    proc = payload["process_metrics"].get(mode, {})
    return {
        "run_id": run["id"],
        "setting": run["name"],
        "mode": mode,
        "em": metrics.get("em"),
        "f1": metrics.get("token_f1"),
        "rouge_l": metrics.get("rouge_l"),
        "avg_score": metrics.get("avg_score"),
        "ans_hit_at_3": metrics.get("answer_in_context_hit_at_3"),
        "avg_retrievals": metrics.get("avg_retrieval_count"),
        "forced": proc.get("forced_answer_rate"),
        "first_hit_at_3": proc.get("first_hop_support_hit_at_3"),
        "first_precision_at_3": proc.get("first_hop_support_precision_at_3"),
        "first_recall_at_3": proc.get("first_hop_support_recall_at_3"),
        "first_f1_at_3": proc.get("first_hop_support_f1_at_3"),
        "first_n": proc.get("first_hop_attempts"),
        "second_hit_at_3": proc.get("second_hop_support_hit_at_3"),
        "second_precision_at_3": proc.get("second_hop_support_precision_at_3"),
        "second_recall_at_3": proc.get("second_hop_support_recall_at_3"),
        "second_f1_at_3": proc.get("second_hop_support_f1_at_3"),
        "second_delta_f1_at_3": proc.get("second_hop_delta_f1_at_3"),
        "second_added_support_rate": proc.get("second_hop_added_support_rate"),
        "second_unnecessary_rate": proc.get("second_hop_unnecessary_rate"),
        "second_improved_f1_rate": proc.get("second_hop_improved_f1_rate"),
        "second_n": proc.get("second_hop_attempts"),
        "query_novelty": proc.get("query_novelty_rate"),
        "refl_valid": proc.get("reflection_token_valid_rate"),
        "refl_cover": proc.get("reflection_token_attempt_rate"),
        "refl_agree": proc.get("reflection_weak_oracle_agreement_rate"),
        "refl_action": proc.get("reflection_action_consistency_rate"),
        "sup_full_answer": proc.get("sup_full_answer_rate"),
        "oracle_action_accuracy": proc.get("oracle_action_accuracy_rate"),
        "oracle_full_stop": proc.get("oracle_full_stop_rate"),
        "oracle_full_overretrieve": proc.get("oracle_full_overretrieve_rate"),
        "oracle_need_retrieve": proc.get("oracle_need_retrieve_rate"),
        "oracle_premature_answer": proc.get("oracle_premature_answer_rate"),
        "oracle_full_ret": proc.get("oracle_full_but_model_retrieved_count"),
        "ctx_answer_wrong": proc.get("answer_in_context_but_wrong_count"),
    }


def collect() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    payloads: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for run in RUNS:
        payload = _metrics_for(run)
        payloads[run["id"]] = payload
        for mode in ("direct", "single_rag", "grip"):
            if mode in payload["metrics"]:
                rows.append(_row(run, payload, mode))
    return rows, payloads


def write_csv(rows: list[dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "ablation_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (OUT_DIR / "ablation_metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _svg_bar_chart(
    path: Path,
    title: str,
    series: list[tuple[str, list[float]]],
    labels: list[str],
    ylabel: str,
    max_value: float | None = None,
) -> None:
    width, height = 980, 520
    left, right, top, bottom = 80, 30, 70, 95
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max_value or max([value for _, values in series for value in values] + [1])
    max_val = max(max_val, 1)
    colors = ["#2f80ed", "#27ae60", "#f2994a", "#9b51e0", "#eb5757"]
    group_w = plot_w / len(labels)
    bar_w = min(32, group_w / (len(series) + 1.8))

    def sx(group_idx: int, series_idx: int) -> float:
        group_left = left + group_idx * group_w + group_w * 0.18
        return group_left + series_idx * bar_w * 1.15

    def sy(value: float) -> float:
        return top + plot_h - (value / max_val) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{title}</text>',
        f'<text x="24" y="{top + plot_h/2}" transform="rotate(-90 24 {top + plot_h/2})" text-anchor="middle" font-family="Arial" font-size="13" fill="#333">{ylabel}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333" stroke-width="1"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333" stroke-width="1"/>',
    ]
    for tick in range(0, 6):
        val = max_val * tick / 5
        y = sy(val)
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#555">{val:.0f}</text>')
    for i, label in enumerate(labels):
        x = left + i * group_w + group_w / 2
        parts.append(f'<text x="{x:.1f}" y="{height-55}" text-anchor="middle" font-family="Arial" font-size="12" fill="#222">{label}</text>')
    for s_idx, (name, values) in enumerate(series):
        color = colors[s_idx % len(colors)]
        for g_idx, value in enumerate(values):
            x = sx(g_idx, s_idx)
            y = sy(value)
            h = top + plot_h - y
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}" rx="2"/>')
            parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="#333">{value:.1f}</text>')
        lx = left + s_idx * 165
        parts.append(f'<rect x="{lx}" y="{height-28}" width="14" height="14" fill="{color}"/>')
        parts.append(f'<text x="{lx+20}" y="{height-16}" font-family="Arial" font-size="12" fill="#222">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_charts(rows: list[dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chart_runs = [run for run in RUNS if run["id"] in MAIN_RESULT_IDS]

    def row_for(run_id: str, mode: str) -> dict[str, Any]:
        return next((r for r in rows if r["run_id"] == run_id and r["mode"] == mode), {})

    direct_base = row_for("A0", "direct")
    single_base = row_for("A0", "single_rag")
    answer_labels = ["Direct", "SingleRAG"] + [run["short"] for run in chart_runs]
    process_labels = ["SingleRAG"] + [run["short"] for run in chart_runs]

    def values(mode: str, key: str) -> list[float]:
        out: list[float] = []
        for run in chart_runs:
            row = row_for(run["id"], mode)
            out.append(float(row.get(key) or 0.0))
        return out

    _svg_bar_chart(
        OUT_DIR / "answer_metrics.svg",
        "Answer Metrics by Setting",
        [
            (
                "AvgScore",
                [float(direct_base.get("avg_score") or 0.0), float(single_base.get("avg_score") or 0.0)]
                + values("grip", "avg_score"),
            ),
        ],
        answer_labels,
        "AvgScore",
        max_value=60,
    )
    _svg_bar_chart(
        OUT_DIR / "grip_process_metrics.svg",
        "A_i Process Metrics",
        [
            ("AnsHit@3", [float(single_base.get("ans_hit_at_3") or 0.0)] + values("grip", "ans_hit_at_3")),
            ("Forced %", [float(single_base.get("forced") or 0.0)] + values("grip", "forced")),
            ("FullStop %", [0.0] + values("grip", "oracle_full_stop")),
            ("FullOverRet %", [0.0] + values("grip", "oracle_full_overretrieve")),
        ],
        process_labels,
        "Percent / Count",
        max_value=100,
    )
    _svg_bar_chart(
        OUT_DIR / "grip_retrieval_metrics.svg",
        "A_i Retrieval Quality: Hit and F1",
        [
            ("1st Hit@3", [float(single_base.get("first_hit_at_3") or 0.0)] + values("grip", "first_hit_at_3")),
            ("1st F1@3", [float(single_base.get("first_f1_at_3") or 0.0)] + values("grip", "first_f1_at_3")),
            ("2nd Hit@3", [0.0] + values("grip", "second_hit_at_3")),
            ("2nd F1@3", [0.0] + values("grip", "second_f1_at_3")),
        ],
        process_labels,
        "Percent / Count",
        max_value=100,
    )


def _table(headers: list[str], body: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in body:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], payloads: dict[str, dict[str, Any]]) -> None:
    def r(run_id: str, mode: str = "grip") -> dict[str, Any]:
        return next(row for row in rows if row["run_id"] == run_id and row["mode"] == mode)

    answer_rows = []
    for run in RUNS:
        direct = r(run["id"], "direct")
        single = r(run["id"], "single_rag")
        grip = r(run["id"], "grip")
        answer_rows.append(
            [
                run["id"],
                run["name"],
                _fmt(direct["avg_score"]),
                _fmt(single["avg_score"]),
                _fmt(grip["em"]),
                _fmt(grip["f1"]),
                _fmt(grip["rouge_l"]),
                _fmt(grip["avg_score"]),
                _fmt(grip["ans_hit_at_3"]),
            ]
        )

    process_rows = []
    for run in RUNS:
        grip = r(run["id"], "grip")
        process_rows.append(
            [
                run["id"],
                _fmt(grip["avg_retrievals"]),
                _fmt(grip["forced"]),
                _fmt(grip["first_hit_at_3"]),
                grip["first_n"] if grip["first_n"] is not None else "-",
                _fmt(grip["second_hit_at_3"]),
                grip["second_n"] if grip["second_n"] is not None else "-",
                _fmt(grip["query_novelty"]),
                grip["ctx_answer_wrong"] if grip["ctx_answer_wrong"] is not None else "-",
            ]
        )

    reflect_rows = []
    for run in RUNS:
        grip = r(run["id"], "grip")
        diag = payloads[run["id"]].get("diag", {}).get("summary", {})
        has_reflection = run["id"] in {"A4", "A5"}
        reflect_rows.append(
            [
                run["id"],
                _fmt(grip["refl_valid"]) if has_reflection else "-",
                _fmt(grip["refl_cover"]) if has_reflection else "-",
                _fmt(grip["refl_agree"]) if has_reflection else "-",
                _fmt(grip["sup_full_answer"]) if has_reflection else "-",
                grip["oracle_full_ret"] if has_reflection and grip["oracle_full_ret"] is not None else "-",
                _fmt(diag.get("rel_label_accuracy")) if has_reflection else "-",
                _fmt(diag.get("sup_label_accuracy")) if has_reflection else "-",
                _fmt(diag.get("sup_full_probability_on_distractor")) if has_reflection else "-",
            ]
        )

    component_rows = [[run["id"], run["name"], run["components"]] for run in RUNS]

    a0 = r("A0")
    a5 = r("A5")
    delta = float(a5["avg_score"]) - float(a0["avg_score"])
    a2 = r("A2")
    a3 = r("A3")
    a4 = r("A4")

    lines = [
        "# GRIP-Reflect v8 Full Ablation 最终报告",
        "",
        "## 一句话结论",
        "",
        f"在同为 SFT220、eval100 的设置下，最好的改进版是 **A5 v8 Full**：GRIP AvgScore `{_fmt(a5['avg_score'])}`，高于主复现 A0 Paper-Faithful GRIP `{_fmt(a0['avg_score'])}`，提升 `{delta:.2f}` 分；也高于同 run 的 SingleRAG `{_fmt(r('A5', 'single_rag')['avg_score'])}`。但 ablation 显示收益不是“只加 Self-RAG token”带来的，而是 **Type-C 分布重权 + REL/SUP evidence-only prompt/token + teacher query/intermediary** 组合后才稳定出现。",
        "",
        "## 实验设置",
        "",
        "- Backbone、LoRA、训练步数均保持当前轻量设置：Qwen2.5-1.5B-Instruct，LoRA SFT，`max_steps=220`，eval100。",
        "- 每个 setting 都重新训练一个 adapter，并在同一 adapter 下评 Direct / SingleRAG / GRIP；所以 Direct 和 SingleRAG 会随训练数据变化而变化，这是同设置对照，不是固定零样本 baseline。",
        "- A0 是主复现结果；A1-A5 都从 `data/grip_lite_paper_faithful_lite/` 派生，不重做原论文复现数据。",
        "",
        "## 组件表",
        "",
        _table(["ID", "Setting", "Components"], component_rows),
        "",
        "## 答案指标",
        "",
        _table(
            ["ID", "Setting", "Direct Avg", "SingleRAG Avg", "GRIP EM", "GRIP F1", "GRIP RougeL", "GRIP Avg", "GRIP AnsHit@3"],
            answer_rows,
        ),
        "",
        "![Answer Metrics](runs/reflect_ablation_summary/answer_metrics.svg)",
        "",
        "## 过程指标",
        "",
        _table(
            ["ID", "AvgRet", "Forced %", "1st Hit@3", "1st N", "2nd Hit@3", "2nd N", "Query Novel", "CtxAnsWrong N"],
            process_rows,
        ),
        "",
        "![GRIP Process Metrics](runs/reflect_ablation_summary/grip_process_metrics.svg)",
        "",
        "![GRIP Retrieval Quality](runs/reflect_ablation_summary/grip_retrieval_metrics.svg)",
        "",
        "## Reflection 诊断",
        "",
        _table(
            ["ID", "Refl Valid", "Refl Cover", "Weak Agree", "SUPFull->Ans", "OracleFullRet N", "P-REL Acc", "P-SUP Acc", "P(SUP_FULL|Distractor)"],
            reflect_rows,
        ),
        "",
        "## Ablation 解读",
        "",
        f"- **A1 hygiene only**：GRIP Avg `{_fmt(r('A1')['avg_score'])}`，几乎等于 A0 `{_fmt(a0['avg_score'])}`，说明 v8 的 A/B/C/D 清理、B query 清洗、strict full demotion 不是主要收益来源。",
        f"- **A2 balance only**：GRIP Avg `{_fmt(a2['avg_score'])}`，AnsHit@3 `{_fmt(a2['ans_hit_at_3'])}`，比 A1 多拿到证据，但 forced `%` 从 `{_fmt(r('A1')['forced'])}` 升到 `{_fmt(a2['forced'])}`，说明 Type-C upsample 会鼓励继续检索，能提升证据覆盖，也会制造冗余多跳。",
        f"- **A3 teacher no reflect**：GRIP Avg `{_fmt(a3['avg_score'])}`，低于 A2；teacher 单独替换/增强 Type-C query/intermediary 没有收益，可能是更自由的 query 风格改变了小模型学习分布，但没有 evidence-state token/prompt 去约束何时停、如何读证据。",
        f"- **A4 reflect no teacher**：GRIP Avg `{_fmt(a4['avg_score'])}`，也低于 A2；REL/SUP token 格式能学稳，Refl Valid `{_fmt(a4['refl_valid'])}`，但弱 oracle agreement 只有 `{_fmt(a4['refl_agree'])}`，说明 token 单独还不是可靠判别器。",
        f"- **A5 full**：GRIP Avg `{_fmt(a5['avg_score'])}`，EM `{_fmt(a5['em'])}`，F1 `{_fmt(a5['f1'])}`，第二跳命中 `{_fmt(a5['second_hit_at_3'])}`，是唯一明显超过主复现的设置。它说明 teacher 的 query/intermediary 和 REL/SUP evidence-only supervision 需要一起出现，才形成有效的检索规划分布。",
        "",
        "## Self-RAG 融合是否有用",
        "",
        "有用，但作用边界很清楚。它目前不是一个可靠的 runtime evidence 判别器，也没有直接解决所有 answer extraction 问题；它更像一个训练期 scaffold，让模型在有 evidence 时显式区分“相关但不够 / 已足够 / 噪声”，并配合 teacher 生成更自然的下一跳计划。A5 的 AnsHit@3 和二跳命中都高，说明它确实改善了找证据和二跳规划；但 CtxAnsWrong 仍有 `38`，OracleFullRet 仍有 `28`，说明找到证据后抽错答案、证据足够还继续找的问题仍未完全解决。",
        "",
        "因此最终写法建议是：**主复现结论仍用 A0 Paper-Faithful Lite；改进实验最终设置用 A5 v8 Full。** 不要把 A5 说成原论文复现结果，而是说在轻量复现基础上，一个 Self-RAG-inspired evidence reflection + teacher planning 的改进版超过了主 GRIP-Lite。",
        "",
        "## 代表性 case",
        "",
        "- `With or Without You`：A5 能生成保留候选约束的二跳 query，如 U2 / Jai McDowall release date，最后回答 U2；这说明 comparison query shaping + reflection/planning 有助于减少候选丢失。",
        "- `Blackadder / Hugh Laurie`：A5 能从 Blackadder 证据继续追 `Hugh Laurie birth year` 并答 1959；这是典型 bridge entity -> missing relation 的成功。",
        "- `Sinclair Oil`：A5 仍可能从已相关证据漂移到 Robert Holding 相关 query，最后错成 William Grove；说明 query planning 仍会被局部相关实体带偏。",
        "- `Twisted Fortune / Eddie Murphy brother`：A5 能接近正确证据，但有时抽错演员名；这类失败属于 answer-in-context-but-wrong，主要瓶颈在 evidence reading / answer grounding。",
        "",
        "## 答辩简短讲稿",
        "",
        "1. 我们先保留原 GRIP-Lite 主复现作为 A0，Direct、SingleRAG、GRIP 都是 SFT220 eval100；主结果是 GRIP Avg 45.81，高于 SingleRAG 37.50。",
        "2. 然后做 v8 ablation。A1 只做数据清理，结果 45.64，几乎等于主复现，说明清理本身不是主要收益。A2 加 Type-C upsample，Avg 到 46.48，AnsHit 到 79，但 forced 到 20，说明它让模型更会继续找证据，也更容易过检索。",
        "3. A3 单独加 teacher 下降到 43.16，A4 单独加 REL/SUP token 下降到 41.05，所以 teacher 和 token 单独都不够。",
        "4. A5 同时加 teacher 和 evidence-only reflection，GRIP Avg 达到 51.76，EM 43、F1 56.13、AnsHit 75、二跳命中 54.17，是唯一明显超过主复现的改进版。",
        "5. 结论是 Self-RAG 思想在这里有用，但不是靠原样照搬 token 或推理时 guard，而是作为训练期 evidence-state scaffold，配合离线 teacher 改善二跳规划。剩余主要问题是找到证据后仍会抽错答案，以及证据已够时偶尔继续检索。",
        "",
        "## 输出文件",
        "",
        "- `REFLECT_ABLATION_PRESENTATION_CN.md`",
        "- `runs/reflect_ablation_summary/ablation_metrics.csv`",
        "- `runs/reflect_ablation_summary/ablation_metrics.json`",
        "- `runs/reflect_ablation_summary/answer_metrics.svg`",
        "- `runs/reflect_ablation_summary/grip_process_metrics.svg`",
        "- `runs/reflect_ablation_summary/grip_retrieval_metrics.svg`",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report_v2(rows: list[dict[str, Any]], payloads: dict[str, dict[str, Any]]) -> None:
    """Write the final CN report with only answer/process result tables."""

    def r(run_id: str, mode: str = "grip") -> dict[str, Any]:
        return next(row for row in rows if row["run_id"] == run_id and row["mode"] == mode)

    def data_report(run: dict[str, Any]) -> dict[str, Any]:
        report = payloads[run["id"]].get("data_report", {})
        if report:
            return report
        if run["id"] == "A0":
            return _read_json(ROOT / "data" / "grip_lite_paper_faithful_lite" / "data_report.json")
        data_path = ROOT / "data" / str(run["data"]) / "data_report.json"
        return _read_json(data_path)

    def stage_dist(report: dict[str, Any]) -> str:
        stages = report.get("stage_counts", {}) or {}
        values = {
            "A": stages.get("type_a_answer", 0),
            "B": stages.get("type_b_retrieve", 0) + stages.get("retrieve_1", 0),
            "C": stages.get("type_c_refine", 0),
            "D": stages.get("type_d_answer", 0),
        }
        extras = []
        if stages.get("retrieve_1"):
            extras.append(f"retrieve_1={stages.get('retrieve_1')}")
        if stages.get("type_b_retrieve") and stages.get("retrieve_1"):
            extras.append(f"type_b={stages.get('type_b_retrieve')}")
        base = "/".join(str(values[key]) for key in ("A", "B", "C", "D"))
        return base + (f" ({', '.join(extras)})" if extras else "")

    data_rows = []
    for run in RUNS:
        report = data_report(run)
        data_rows.append(
            [
                run["id"],
                "主复现构造数据"
                if run["id"] == "A0"
                else ("从 A2 派生" if run["id"] in {"A3", "A4", "A5"} else "从 A0 派生"),
                report.get("sft_records", "-"),
                stage_dist(report),
                report.get("upsampled_refine_records", 0) or 0,
                report.get("c1_teacher_called", 0) or 0,
                report.get("teacher_used_count", 0) or 0,
                report.get("reflection_records", 0) or 0,
            ]
        )

    main_runs = [run for run in RUNS if run["id"] in {"A0", "A5"}]
    mechanism_runs = [run for run in RUNS if run["id"] in {"A2", "A3", "A4", "A5"}]
    answer_columns = [("Direct", r("A0", "direct")), ("SingleRAG", r("A0", "single_rag"))]
    answer_columns.extend((run["id"], r(run["id"], "grip")) for run in main_runs)
    answer_headers = ["Metric"] + [label for label, _ in answer_columns]
    answer_rows = [
        ["EM"] + [_fmt(row["em"]) for _, row in answer_columns],
        ["F1"] + [_fmt(row["f1"]) for _, row in answer_columns],
        ["AvgScore"] + [_fmt(row["avg_score"]) for _, row in answer_columns],
        ["AnsHit@3"] + [_fmt(row["ans_hit_at_3"]) for _, row in answer_columns],
    ]

    process_columns = [("Direct", r("A0", "direct")), ("SingleRAG", r("A0", "single_rag"))]
    process_columns.extend((run["id"], r(run["id"], "grip")) for run in main_runs)
    process_headers = ["Metric"] + [label for label, _ in process_columns]
    process_rows = [
        ["AvgRet"] + [_fmt(row["avg_retrievals"]) for _, row in process_columns],
        ["AnsHit@3"] + [_fmt(row["ans_hit_at_3"]) for _, row in process_columns],
        ["Forced %"] + [_fmt(row["forced"]) for _, row in process_columns],
        ["1stHit@3"] + ["-", _fmt(r("A0", "single_rag")["first_hit_at_3"])] + [_fmt(r(run["id"], "grip")["first_hit_at_3"]) for run in main_runs],
        ["1stF1@3"] + ["-", _fmt(r("A0", "single_rag")["first_f1_at_3"])] + [_fmt(r(run["id"], "grip")["first_f1_at_3"]) for run in main_runs],
        ["2ndHit@3"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["second_hit_at_3"]) for run in main_runs],
        ["2ndF1@3"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["second_f1_at_3"]) for run in main_runs],
        ["2nd DeltaF1"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["second_delta_f1_at_3"]) for run in main_runs],
        ["2nd AddSupport %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["second_added_support_rate"]) for run in main_runs],
        ["2nd Unnecessary %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["second_unnecessary_rate"]) for run in main_runs],
        ["Oracle Action Acc %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["oracle_action_accuracy"]) for run in main_runs],
        ["FullStop %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["oracle_full_stop"]) for run in main_runs],
        ["FullOverRet %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["oracle_full_overretrieve"]) for run in main_runs],
        ["NeedRet %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["oracle_need_retrieve"]) for run in main_runs],
        ["PrematureAns %"] + ["-", "-"] + [_fmt(r(run["id"], "grip")["oracle_premature_answer"]) for run in main_runs],
        ["2nd N"] + ["0", "0"] + [r(run["id"], "grip")["second_n"] if r(run["id"], "grip")["second_n"] is not None else "-" for run in main_runs],
        ["CtxWrong N"] + ["-", "-"] + [r(run["id"], "grip")["ctx_answer_wrong"] if r(run["id"], "grip")["ctx_answer_wrong"] is not None else "-" for run in main_runs],
    ]
    mechanism_rows = [
        [
            run["id"],
            run["name"],
            _fmt(r(run["id"], "grip")["avg_score"]),
            _fmt(r(run["id"], "grip")["avg_retrievals"]),
            _fmt(r(run["id"], "grip")["forced"]),
            r(run["id"], "grip")["second_n"] if r(run["id"], "grip")["second_n"] is not None else "-",
            _fmt(r(run["id"], "grip")["second_f1_at_3"]),
            _fmt(r(run["id"], "grip")["second_delta_f1_at_3"]),
            _fmt(r(run["id"], "grip")["second_added_support_rate"]),
            _fmt(r(run["id"], "grip")["second_unnecessary_rate"]),
            _fmt(r(run["id"], "grip")["oracle_action_accuracy"]),
            _fmt(r(run["id"], "grip")["oracle_full_stop"]),
            _fmt(r(run["id"], "grip")["oracle_full_overretrieve"]),
            _fmt(r(run["id"], "grip")["oracle_need_retrieve"]),
            r(run["id"], "grip")["ctx_answer_wrong"] if r(run["id"], "grip")["ctx_answer_wrong"] is not None else "-",
        ]
        for run in mechanism_runs
    ]

    a0 = r("A0")
    a1 = r("A1")
    a2 = r("A2")
    a3 = r("A3")
    a4 = r("A4")
    a5 = r("A5")
    a4_diag = payloads["A4"].get("diag", {}).get("summary", {})
    a5_diag = payloads["A5"].get("diag", {}).get("summary", {})
    delta = float(a5["avg_score"]) - float(a0["avg_score"])
    single_gap = float(a5["avg_score"]) - float(r("A5", "single_rag")["avg_score"])

    lines = [
        "# GRIP-Reflect v8 Full Ablation 最终报告",
        "",
        "## 一句话结论",
        "",
        f"同为 SFT220、eval100 时，最终改进版 **A5 v8 Full** 的 GRIP AvgScore 是 `{_fmt(a5['avg_score'])}`，高于主复现 A0 的 `{_fmt(a0['avg_score'])}`，提升 `{delta:.2f}` 分；也高于同 run 的 SingleRAG `{_fmt(r('A5', 'single_rag')['avg_score'])}`，差距 `{single_gap:.2f}` 分。Ablation 说明收益不是单独来自 teacher 或 Self-RAG token，而是 Type-C balance、evidence-only REL/SUP token、离线 teacher planning 组合后出现。",
        "",
        "## 版本差异",
        "",
        "- **A0 Main Paper-Faithful**：主复现设置，原 GRIP-Lite A/B/C/D 数据和控制 token。",
        "- **A1 Hygiene Only**：从 A0 派生，清理 A/B/C/D stage，并严格要求 support doc 中含 gold answer 才能作为 full answer；不加 upsample、teacher、REL/SUP。",
        "- **A2 Balance Only**：在 A1 上轻量 upsample Type-C refine，测试更多“证据不足继续检索”样本是否有用。",
        "- **A3 Teacher, No Reflect**：在 A2 上加入离线 teacher，只辅助 Type-C 的 intermediary/search query；不加 REL/SUP。",
        "- **A4 Reflect, No Teacher**：在 A2 上加入 evidence-only REL/SUP token 和 reflect prompt；不使用新 teacher。",
        "- **A5 v8 Full**：A2 + A3 + A4，即 Type-C balance、teacher planning、REL/SUP token/prompt 的组合版。",
        "",
        "## 数据来源与分布",
        "",
        _table(
            ["ID", "数据来源", "SFT Records", "A/B/C/D 分布", "C upsample", "v8 teacher called", "v8 teacher used", "REL/SUP records"],
            data_rows,
        ),
        "",
        "这里的 teacher/no teacher 指的是是否额外使用 **v8 reflect teacher**。A0 主复现数据本身已经可能包含原数据构造阶段的 teacher/audit 痕迹；A1/A2 从 A0 派生，A3/A4/A5 再从 A2 加组件，因此都会继承这些已有信息。A1/A2/A4 不新增 v8 teacher；A3/A5 才额外对 Type-C 调用/复用 v8 reflect teacher，用来生成更自然的 intermediary/search query。",
        "",
        "A4/A5 的 REL/SUP label 不是 teacher 决定的，而是规则 oracle 决定的：support doc 中含 gold answer 才能标 `[SUP_FULL]`；命中 support/bridge 但答案不足标 partial；answer-only distractor 不能标 full。teacher 在 v8 只负责 Type-C 的自然语言计划和 query，不负责 label。",
        "",
        "## 为什么每个版本都跑 Direct 和 SingleRAG",
        "",
        "每个 ablation 都重新训练一个 LoRA adapter。Direct、SingleRAG、GRIP 是同一个 adapter 的三种推理方式：Direct 不检索，SingleRAG 用原问题检索一次，GRIP 自己生成 `[RETRIEVE]` 或 `[ANSWER]` 控制检索。完整逐版本 Direct/SingleRAG 结果保存在 CSV；由于这些 baseline 的过程行为基本固定，报告主表把它们折叠成 A0 的统一 baseline 列，再横向比较 A0/A5；A2-A5 放在机制消融小表里。A5 同 run 中 Direct Avg `16.43`、SingleRAG Avg `38.73`、GRIP Avg `51.76`，说明主要收益来自多步控制和 evidence reflection，而不是普通单跳 RAG。",
        "",
        "## 结果表 1：答案指标",
        "",
        _table(
            answer_headers,
            answer_rows,
        ),
        "",
        "![Answer Metrics](runs/reflect_ablation_summary/answer_metrics.svg)",
        "",
        f"答案指标主表只保留复现参照 A0 和最终改进 A5：A5 `{_fmt(a5['avg_score'])}` 明显高于 A0 `{_fmt(a0['avg_score'])}`。A1 `{_fmt(a1['avg_score'])}` 几乎等于 A0，所以不单独展示；A2/A3/A4 用后面的机制消融表说明各组件作用。机制消融显示：A2 `{_fmt(a2['avg_score'])}` 小幅提升，A3 `{_fmt(a3['avg_score'])}` 和 A4 `{_fmt(a4['avg_score'])}` 单独使用都下降，A5 组合后最好。",
        "",
        "## 结果表 2：过程指标",
        "",
        _table(
            process_headers,
            process_rows,
        ),
        "",
        "## 机制消融表：二跳是否更准",
        "",
        _table(
            ["ID", "Setting", "Avg", "AvgRet", "Forced %", "2nd N", "2nd F1@3", "2nd DeltaF1", "2nd AddSupport %", "2nd Unnecessary %", "OracleAct %", "FullStop %", "FullOverRet %", "NeedRet %", "CtxWrong N"],
            mechanism_rows,
        ),
        "",
        "这个表的重点不是二跳次数，而是二跳质量和动作决策。A2 的 AvgRet 和二跳次数最高，说明 Type-C upsample 会推动模型多搜；但 A5 的 2nd F1@3 和 2nd AddSupport 更好，同时 FullStop 更高、FullOverRet 更低，说明 A5 更接近“该跳时跳、该停时停”。",
        "",
        "![GRIP Process Metrics](runs/reflect_ablation_summary/grip_process_metrics.svg)",
        "",
        "![GRIP Retrieval Quality](runs/reflect_ablation_summary/grip_retrieval_metrics.svg)",
        "",
        f"过程指标解释了为什么 A5 更好。A2 的 AvgRet `{_fmt(a2['avg_retrievals'])}`、Forced `{_fmt(a2['forced'])}`，说明它更愿意继续检索，也更容易过检索。A5 的 AvgRet `{_fmt(a5['avg_retrievals'])}`、Forced `{_fmt(a5['forced'])}` 低于 A2；同时 A5 的二跳命中 `{_fmt(a5['second_hit_at_3'])}`、二跳 F1 `{_fmt(a5['second_f1_at_3'])}` 和新增 support `{_fmt(a5['second_added_support_rate'])}` 都更强。这说明 A5 不是靠盲目多跳，而是提高了有效二跳质量。A5 的 CtxAnsWrong 仍有 `{a5['ctx_answer_wrong']}`，说明找到证据后抽错答案仍是主要剩余问题。",
        "",
        "## Self-RAG token 在这里的机制",
        "",
        "v8 使用 `[REL_RELEVANT]/[REL_NOISY]` 判断当前 evidence 是否和问题约束相关，使用 `[SUP_FULL]/[SUP_PARTIAL]/[SUP_NONE]` 判断当前 evidence 是否足够支持答案。它们只出现在 Type-C/Type-D，因为只有这两类 prompt 里有 retrieved evidence；A/B 没有 evidence，不加 token，避免 token 和动作标签耦合。",
        "",
        "动作仍由 GRIP 原 token 决定：`[RETRIEVE]` 继续检索，`[ANSWER]` 停止回答。REL/SUP 的作用不是 runtime guard，而是训练期 scaffold，让模型先表达 evidence state，再生成下一步动作。例如 partial evidence 对应 `[REL_RELEVANT] [SUP_PARTIAL] ... [RETRIEVE] Hugh Laurie birth year`；full evidence 对应 `[REL_RELEVANT] [SUP_FULL] [ANSWER] 1959 [SOLVED]`。",
        "",
        f"从诊断看，A4/A5 的 reflection format 都能稳定输出，但 A4 单独 token 只有 GRIP Avg `{_fmt(a4['avg_score'])}`；A5 才达到 `{_fmt(a5['avg_score'])}`。概率诊断也显示 SUP 维度还不是强判别器：A4 P-SUP Acc `{_fmt(a4_diag.get('sup_label_accuracy'))}`，A5 P-SUP Acc `{_fmt(a5_diag.get('sup_label_accuracy'))}`。所以当前不适合把 REL/SUP 概率直接用于 beam rerank，更适合用作训练监督和过程诊断。",
        "",
        "## 结论口径",
        "",
        "主复现结论仍然使用 A0 Paper-Faithful Lite：GRIP-Lite 45.81 > SingleRAG 37.50。改进实验最终设置使用 A5 v8 Full：GRIP-Reflect 51.76。Self-RAG 思想在这里有用，但它主要改善 evidence-state awareness 和二跳规划，不是直接解决全部 answer extraction。",
        "",
        "代表性成功 case 是 `With or Without You` 和 `Blackadder / Hugh Laurie`：A5 能保留比较候选或 bridge entity，并生成更有效的二跳 query。代表性失败 case 是 `Sinclair Oil` 和 `Twisted Fortune / Eddie Murphy brother`：前者仍有 query drift，后者体现 answer-in-context-but-wrong。",
        "",
        "## 输出文件",
        "",
        "- `REFLECT_ABLATION_PRESENTATION_CN.md`",
        "- `runs/reflect_ablation_summary/ablation_metrics.csv`",
        "- `runs/reflect_ablation_summary/ablation_metrics.json`",
        "- `runs/reflect_ablation_summary/answer_metrics.svg`",
        "- `runs/reflect_ablation_summary/grip_process_metrics.svg`",
        "- `runs/reflect_ablation_summary/grip_retrieval_metrics.svg`",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows, payloads = collect()
    write_csv(rows)
    write_charts(rows)
    write_report_v2(rows, payloads)
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
