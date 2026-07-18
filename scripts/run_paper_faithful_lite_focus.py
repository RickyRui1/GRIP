"""Run Paper-Faithful Lite data construction, audit, training, and evaluation."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_prediction_files
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import load_config, read_json, read_jsonl, write_json


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _audit_summary(data_dir: Path) -> dict:
    audit_path = data_dir / "type_audit.jsonl"
    audit = read_jsonl(audit_path) if audit_path.exists() else []
    type_b = [row for row in audit if row.get("assigned_type") == "B"]
    type_c = [row for row in audit if row.get("assigned_type") == "C"]
    called = [row for row in type_c if row.get("teacher_status") not in {"not_called", None}]
    adopted = [row for row in type_c if row.get("selected_source") == "deepseek"]
    improved = [
        row
        for row in type_c
        if float(row.get("teacher_score", -1) or -1) > float(row.get("rule_score", -1) or -1)
    ]
    bad_template = [
        row
        for row in type_c
        if "retrieve more focused evidence for" in str(row.get("teacher_intermediary", "")).lower()
    ]
    bridge_in_query = [row for row in called if row.get("bridge_entity_in_query")]
    valid_structured = [row for row in called if row.get("valid_structured_teacher")]
    semantic_improved = [row for row in called if row.get("semantic_improved")]
    type_b_quality = [
        row
        for row in type_b
        if "backbone answer suggests" in str(row.get("cleaned_intermediary", "")).lower()
        and str(row.get("cleaned_intermediary", "")).strip() != str(row.get("partial_answer", "")).strip()
    ]
    type_counts: dict[str, int] = {}
    for row in audit:
        key = str(row.get("assigned_type", row.get("event", "unknown")))
        type_counts[key] = type_counts.get(key, 0) + 1
    adopt_rate = 100.0 * len(adopted) / len(called) if called else 0.0
    better_rate = 100.0 * len(improved) / len(called) if called else 0.0
    bridge_rate = 100.0 * len(bridge_in_query) / len(called) if called else 0.0
    structured_rate = 100.0 * len(valid_structured) / len(called) if called else 0.0
    semantic_rate = 100.0 * len(semantic_improved) / len(called) if called else 0.0
    type_b_quality_rate = 100.0 * len(type_b_quality) / len(type_b) if type_b else 100.0
    summary = {
        "type_counts": type_counts,
        "type_b_count": len(type_b),
        "type_b_state_quality": len(type_b_quality),
        "type_b_state_quality_rate": round(type_b_quality_rate, 2),
        "type_c_count": len(type_c),
        "type_c_teacher_called": len(called),
        "type_c_deepseek_adopted": len(adopted),
        "type_c_deepseek_adopt_rate": round(adopt_rate, 2),
        "type_c_teacher_better": len(improved),
        "type_c_teacher_better_rate": round(better_rate, 2),
        "bridge_entity_in_query": len(bridge_in_query),
        "bridge_entity_in_query_rate": round(bridge_rate, 2),
        "valid_structured_teacher": len(valid_structured),
        "valid_structured_teacher_rate": round(structured_rate, 2),
        "semantic_improved": len(semantic_improved),
        "semantic_improved_rate": round(semantic_rate, 2),
        "bad_template_count": len(bad_template),
        "passes_recommended_checks": (
            len(type_c) >= 80
            and len(called) >= min(80, len(type_c))
            and adopt_rate >= 35.0
            and structured_rate >= 55.0
            and bridge_rate >= 65.0
            and semantic_rate >= 25.0
            and type_b_quality_rate >= 80.0
            and len(bad_template) == 0
        ),
    }
    write_json(data_dir / "audit_summary.json", summary)
    lines = [
        "# Paper-Faithful Lite Audit Summary",
        "",
        f"- Type counts: `{type_counts}`",
        f"- Type-B state quality: `{summary['type_b_state_quality']}` / `{summary['type_b_count']}` ({summary['type_b_state_quality_rate']:.2f}%)",
        f"- Type-C count: `{summary['type_c_count']}`",
        f"- Type-C teacher called: `{summary['type_c_teacher_called']}`",
        f"- DeepSeek adopted: `{summary['type_c_deepseek_adopted']}` ({summary['type_c_deepseek_adopt_rate']:.2f}%)",
        f"- DeepSeek better than rule: `{summary['type_c_teacher_better']}` ({summary['type_c_teacher_better_rate']:.2f}%)",
        f"- Bridge entity in query: `{summary['bridge_entity_in_query']}` ({summary['bridge_entity_in_query_rate']:.2f}%)",
        f"- Valid structured teacher: `{summary['valid_structured_teacher']}` ({summary['valid_structured_teacher_rate']:.2f}%)",
        f"- Semantic improved: `{summary['semantic_improved']}` ({summary['semantic_improved_rate']:.2f}%)",
        f"- Bad first-token template count: `{summary['bad_template_count']}`",
        f"- Passes recommended checks: `{summary['passes_recommended_checks']}`",
        "",
        "See `type_audit_sample.md` for representative Type-B/Type-C/Type-D cases.",
    ]
    (data_dir / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _write_summary(output_root: Path, data_paths: dict[str, str], elapsed_sec: float) -> None:
    eval_dir = output_root / "eval"
    metrics = read_json(eval_dir / "metrics.json")
    process = read_json(eval_dir / "process_metrics.json")
    report = read_json(data_paths["report"])
    rows = [
        "# Paper-Faithful Lite Focus Metrics",
        "",
        f"- Data source: `{report.get('source')}`",
        f"- SFT mode: `{report.get('sft_mode')}`",
        f"- Hotpot train examples: `{report.get('hotpot_train_examples')}`",
        f"- External train examples: `{report.get('external_train_examples')}`",
        f"- SFT records: `{report.get('sft_records')}`",
        f"- Stage counts: `{report.get('stage_counts')}`",
        f"- Teacher audit records: `{report.get('teacher_audit_records')}`",
        f"- DeepSeek model: `{report.get('deepseek_model')}`",
        f"- DeepSeek mock: `{report.get('deepseek_mock')}`",
        f"- Direct probe enabled: `{report.get('paper_direct_enabled')}`",
        f"- Direct probe mock: `{report.get('paper_direct_mock')}`",
        f"- Elapsed minutes: `{elapsed_sec / 60.0:.1f}`",
        "",
        "| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 | Trigger | EarlyStop | 2nd N | Forced |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("direct", "single_rag", "grip"):
        if mode not in metrics:
            continue
        m = metrics[mode]
        p = process.get(mode, {})
        rows.append(
            "| "
            + " | ".join(
                [
                    mode,
                    str(m.get("count", "")),
                    _fmt(m.get("em")),
                    _fmt(m.get("token_f1")),
                    _fmt(m.get("avg_score")),
                    _fmt(m.get("avg_retrieval_count")),
                    _fmt(m.get("answer_in_context_hit_at_3")),
                    _fmt(p.get("retrieval_trigger_rate")),
                    _fmt(p.get("early_stop_proxy_rate")),
                    _fmt(p.get("second_hop_attempts")),
                    _fmt(p.get("forced_answer_rate")),
                ]
            )
            + " |"
        )
    (output_root / "paper_faithful_lite_focus_metrics.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_json(
        output_root / "paper_faithful_lite_focus_metrics.json",
        {"metrics": metrics, "process_metrics": process, "data_report": report, "elapsed_sec": elapsed_sec},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Paper-Faithful Lite GRIP.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_paper_faithful_lite")
    parser.add_argument("--data-dir", default="data/grip_lite_paper_faithful_lite")
    parser.add_argument("--max-steps", type=int, default=140)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--teacher-max-records", type=int, default=400)
    parser.add_argument("--external-train-size", type=int, default=400)
    parser.add_argument("--external-min-train", type=int, default=80)
    parser.add_argument("--external-scan-train", type=int, default=2500)
    parser.add_argument("--external-time-budget-sec", type=int, default=1200)
    parser.add_argument("--deepseek-model", default="deepseek-v4-flash")
    parser.add_argument("--deepseek-concurrency", type=int, default=8)
    parser.add_argument("--deepseek-timeout", type=int, default=60)
    parser.add_argument("--deepseek-retries", type=int, default=2)
    parser.add_argument("--direct-max-records", type=int, default=800)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-examples", type=int, default=50)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-external", action="store_true")
    parser.add_argument("--mock-teacher", action="store_true")
    parser.add_argument("--mock-direct", action="store_true")
    parser.add_argument("--support-title-hint", action="store_true")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    started = time.time()
    config = load_config(args.config)
    output_root = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    run_config = copy.deepcopy(config)
    run_config.setdefault("training", {})["output_dir"] = str(output_root)
    run_config["training"]["max_steps"] = args.max_steps
    run_config.setdefault("retrieval", {})["max_retrievals"] = 3
    run_config.setdefault("inference", {})["output_dir"] = str(output_root / "predictions")
    run_config.setdefault("evaluation", {})["output_dir"] = str(output_root / "eval")

    data_cfg = run_config.setdefault("data", {})
    data_cfg["output_dir"] = str(data_dir)
    data_cfg["sft_mode"] = "paper_faithful_lite"
    data_cfg["prefer_external_qa"] = (not args.toy) and (not args.no_external)
    data_cfg["external_train_size"] = args.external_train_size
    data_cfg["external_min_train"] = args.external_min_train
    data_cfg["external_scan_train"] = args.external_scan_train
    data_cfg["external_time_budget_sec"] = args.external_time_budget_sec
    data_cfg["external_trivia_configs"] = ["rc.wikipedia", "rc.web", "unfiltered"]
    data_cfg["teacher_max_records"] = args.teacher_max_records
    data_cfg["deepseek_enabled"] = True
    data_cfg["deepseek_model"] = args.deepseek_model
    data_cfg["deepseek_base_url"] = "https://api.deepseek.com"
    data_cfg["deepseek_concurrency"] = args.deepseek_concurrency
    data_cfg["deepseek_timeout"] = args.deepseek_timeout
    data_cfg["deepseek_retries"] = args.deepseek_retries
    data_cfg["deepseek_mock"] = args.mock_teacher or args.toy
    data_cfg["paper_direct_enabled"] = True
    data_cfg["paper_direct_model"] = run_config.get("model", {}).get("name", "models/Qwen2.5-1.5B-Instruct")
    data_cfg["paper_direct_mock"] = args.mock_direct or args.mock_teacher or args.toy
    direct_max_records = args.direct_max_records
    if args.audit_only and args.toy:
        direct_max_records = min(direct_max_records, max(1, args.audit_examples // 5))
        data_cfg["hardhop_top_k"] = 1
    data_cfg["paper_direct_max_records"] = direct_max_records
    data_cfg["paper_support_title_hint"] = args.support_title_hint
    if args.audit_only and args.toy:
        data_cfg["train_size"] = max(args.audit_examples, int(data_cfg.get("train_size", 8)))

    data_paths = build_dataset(run_config, force=args.force_data, force_toy=args.toy)
    audit = _audit_summary(data_dir)
    print(f"Audit summary: {data_dir / 'audit_summary.md'}")
    print(f"Audit sample: {data_dir / 'type_audit_sample.md'}")
    if args.audit_only:
        print(f"Passes recommended checks: {audit['passes_recommended_checks']}")
        return

    adapter_dir = str(output_root / "adapter")
    if not args.skip_train:
        train_paths = train(run_config, data_paths=data_paths)
        adapter_dir = train_paths["adapter_dir"]

    prediction_paths = run_predictions(
        run_config,
        mode="all",
        data_paths=data_paths,
        adapter_dir=adapter_dir,
        max_examples=args.max_examples,
        output_dir=output_root / "predictions",
    )
    evaluate_prediction_files(run_config, prediction_paths=prediction_paths, data_paths=data_paths)
    elapsed = time.time() - started
    _write_summary(output_root, data_paths, elapsed)
    print(f"Summary: {output_root / 'paper_faithful_lite_focus_metrics.md'}")


if __name__ == "__main__":
    main()
