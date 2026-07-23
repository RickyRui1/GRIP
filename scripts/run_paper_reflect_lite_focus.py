"""Run GRIP-Reflect Lite data derivation, smoke cases, training, and evaluation."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.evaluate import evaluate_prediction_files
from grip_lite.infer import run_predictions
from grip_lite.reflection_diagnostics import write_reflection_probability_diagnostics
from grip_lite.reflect import derive_reflect_dataset, write_focus_eval
from grip_lite.train import train
from grip_lite.utils import load_config, read_json, write_json


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


ABLATION_MODES = (
    "v8_full",
    "hygiene_only",
    "balance_only",
    "teacher_no_reflect",
    "reflect_no_teacher",
)


def _stage_config(base_config: dict, output_root: Path, max_steps: int, use_reflection_tokens: bool = True) -> dict:
    run_config = copy.deepcopy(base_config)
    run_config.setdefault("training", {})["output_dir"] = str(output_root)
    run_config["training"]["max_steps"] = max_steps
    run_config.setdefault("retrieval", {})["max_retrievals"] = 3
    run_config.setdefault("inference", {})["output_dir"] = str(output_root / "predictions")
    run_config["inference"]["use_reflection_tokens"] = bool(use_reflection_tokens)
    run_config.setdefault("evaluation", {})["output_dir"] = str(output_root / "eval")
    run_config.setdefault("data", {})["sft_mode"] = "paper_reflect_lite" if use_reflection_tokens else "paper_reflect_lite_no_reflect"
    return run_config


def _run_stage(
    run_config: dict,
    data_paths: dict[str, str],
    output_root: Path,
    max_examples: int,
    skip_train: bool,
    use_reflection_tokens: bool,
) -> dict:
    adapter_dir = str(output_root / "adapter")
    if not skip_train:
        train_paths = train(run_config, data_paths=data_paths, max_steps=int(run_config["training"]["max_steps"]))
        adapter_dir = train_paths["adapter_dir"]
    prediction_paths = run_predictions(
        run_config,
        mode="all",
        data_paths=data_paths,
        adapter_dir=adapter_dir,
        max_examples=max_examples,
        output_dir=output_root / "predictions",
    )
    metrics = evaluate_prediction_files(run_config, prediction_paths=prediction_paths, data_paths=data_paths)
    diag_path = output_root / "eval" / "reflection_probability_diagnostics.json"
    try:
        if use_reflection_tokens and Path(adapter_dir).exists():
            write_reflection_probability_diagnostics(run_config, data_paths, adapter_dir, diag_path, max_records=120)
        else:
            write_json(diag_path, {"summary": {}, "skipped": "reflection tokens disabled"})
    except Exception as exc:
        write_json(diag_path, {"error": str(exc)[:500]})
    return metrics


def _write_summary(output_root: Path, data_paths: dict[str, str], elapsed_sec: float, baseline_run_dir: Path | None = None) -> None:
    eval_dir = output_root / "eval"
    metrics = read_json(eval_dir / "metrics.json")
    process = read_json(eval_dir / "process_metrics.json")
    report = read_json(data_paths["report"])
    baseline_metrics = {}
    baseline_process = {}
    if baseline_run_dir and (baseline_run_dir / "eval" / "metrics.json").exists():
        baseline_metrics = read_json(baseline_run_dir / "eval" / "metrics.json")
    if baseline_run_dir and (baseline_run_dir / "eval" / "process_metrics.json").exists():
        baseline_process = read_json(baseline_run_dir / "eval" / "process_metrics.json")
    diag_path = eval_dir / "reflection_probability_diagnostics.json"
    diag = read_json(diag_path) if diag_path.exists() else {}
    diag_summary = diag.get("summary", {}) if isinstance(diag, dict) else {}

    rows = [
        "# GRIP-Reflect Lite Focus Metrics",
        "",
        f"- Source data dir: `{report.get('source_data_dir')}`",
        f"- SFT mode: `{report.get('sft_mode')}`",
        f"- Ablation mode: `{report.get('ablation_mode')}`",
        f"- Components: reflection=`{report.get('use_reflection_tokens')}`, teacher=`{report.get('use_teacher')}`, upsample=`{report.get('upsample_refine')}`, strict-routing=`{report.get('strict_evidence_routing')}`, query-clean=`{report.get('clean_retrieval_queries')}`",
        f"- SFT records: `{report.get('sft_records')}`",
        f"- Reflection counts: `{report.get('reflection_counts')}`",
        f"- Query shaped count: `{report.get('query_shaped_count')}`",
        f"- Stage counts: `{report.get('stage_counts')}`",
        f"- Public stages: `{report.get('public_stage_names')}`",
        f"- A/B with reflection: `{report.get('ab_with_reflection_count')}`; C/D missing reflection: `{report.get('cd_missing_reflection_count')}`",
        f"- Teacher used/full fallback: `{report.get('teacher_used_count')}` / `{report.get('teacher_full_fallback_count', report.get('teacher_fallback_count'))}`",
        f"- Teacher C1 total/called/missed: `{report.get('c1_teacher_tasks')}` / `{report.get('c1_teacher_called')}` / `{report.get('c1_teacher_missed_by_cap')}`",
        f"- Reflection prob diag: `{diag_summary}`",
        f"- Elapsed minutes: `{elapsed_sec / 60.0:.1f}`",
        "",
        "| Mode | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 | Refl Valid | Refl Cover | Refl Agree | Refl Action | SUPFull Ans | OracleFull Ret | CtxAns Wrong |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
                    _fmt(p.get("reflection_token_valid_rate")),
                    _fmt(p.get("reflection_token_attempt_rate")),
                    _fmt(p.get("reflection_weak_oracle_agreement_rate")),
                    _fmt(p.get("reflection_action_consistency_rate")),
                    _fmt(p.get("sup_full_answer_rate")),
                    _fmt(p.get("oracle_full_but_model_retrieved_count")),
                    _fmt(p.get("answer_in_context_but_wrong_count")),
                ]
            )
            + " |"
        )

    if baseline_metrics:
        rows.extend(
            [
                "",
                "## Baseline Reference",
                "",
                "| Mode | AvgScore | AnsHit@3 | AvgRet | 2nd N | CtxAns Wrong |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode in ("single_rag", "grip"):
            if mode not in baseline_metrics:
                continue
            m = baseline_metrics[mode]
            p = baseline_process.get(mode, {})
            rows.append(
                "| "
                + " | ".join(
                    [
                        mode,
                        _fmt(m.get("avg_score")),
                        _fmt(m.get("answer_in_context_hit_at_3")),
                        _fmt(m.get("avg_retrieval_count")),
                        _fmt(p.get("second_hop_attempts")),
                        _fmt(p.get("answer_in_context_but_wrong_count")),
                    ]
                )
                + " |"
            )

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "paper_reflect_lite_focus_metrics.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_json(
        output_root / "paper_reflect_lite_focus_metrics.json",
        {
            "metrics": metrics,
            "process_metrics": process,
            "data_report": report,
            "baseline_metrics": baseline_metrics,
            "baseline_process_metrics": baseline_process,
            "reflection_probability_diagnostics": diag,
            "elapsed_sec": elapsed_sec,
        },
    )


def _write_cn_report_v8(report_path: Path, output_root: Path, smoke_root: Path | None) -> None:
    """Write a compact Chinese summary for the final v8 experiment."""
    full_path = output_root / "paper_reflect_lite_focus_metrics.json"
    full = read_json(full_path) if full_path.exists() else {}
    full_grip = full.get("metrics", {}).get("grip", {})
    full_proc = full.get("process_metrics", {}).get("grip", {})

    smoke_path = smoke_root / "paper_reflect_lite_focus_metrics.json" if smoke_root else None
    smoke = read_json(smoke_path) if smoke_path and smoke_path.exists() else {}
    smoke_grip = smoke.get("metrics", {}).get("grip", {})
    smoke_proc = smoke.get("process_metrics", {}).get("grip", {})

    lines = [
        "# GRIP-Reflect Lite / Self-RAG 风格改进实验",
        "",
        "v8 保留 GRIP 的 A/B/C/D 四类样本，只在已有 retrieved evidence 的 C/D 步骤加入 REL/SUP 证据判断。",
        "Teacher 只在离线数据构造时辅助 Type-C 的 intermediary 和 search_query；REL/SUP label 由规则 oracle 生成，推理时不调用 teacher，也不加 runtime guard。",
        "",
        "## 数据格式",
        "",
        "- Type-A: `[ANSWER] gold [SOLVED]`",
        "- Type-B: `[INTERMEDIARY] ... [RETRIEVE] ...`",
        "- Type-C: `[REL_*] [SUP_*] [INTERMEDIARY] ... [RETRIEVE] ...`",
        "- Type-D: `[REL_RELEVANT] [SUP_FULL] [ANSWER] gold [SOLVED]`",
        "",
    ]
    if smoke_grip:
        lines.extend(
            [
                "## Smoke 结果",
                "",
                f"- GRIP AvgScore: `{smoke_grip.get('avg_score')}`",
                f"- AnsHit@3: `{smoke_grip.get('answer_in_context_hit_at_3')}`",
                f"- Forced answer: `{smoke_proc.get('forced_answer_rate')}`",
                f"- Reflection valid/cover: `{smoke_proc.get('reflection_token_valid_rate')}` / `{smoke_proc.get('reflection_token_attempt_rate')}`",
                "",
            ]
        )
    if full_grip:
        lines.extend(
            [
                "## Full SFT220 结果",
                "",
                f"- GRIP AvgScore: `{full_grip.get('avg_score')}`",
                f"- AnsHit@3: `{full_grip.get('answer_in_context_hit_at_3')}`",
                f"- Reflection weak-oracle agreement: `{full_proc.get('reflection_weak_oracle_agreement_rate')}`",
                f"- Answer-in-context but wrong: `{full_proc.get('answer_in_context_but_wrong_count')}`",
                "",
            ]
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate GRIP-Reflect Lite.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--source-data-dir", default="data/grip_lite_paper_faithful_lite")
    parser.add_argument("--data-dir", default="data/grip_lite_paper_reflect_lite_v8_abcd_reflect")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220")
    parser.add_argument("--baseline-run-dir", default="runs/grip_lite_qwen25_1_5b_paper_faithful_lite_sft220")
    parser.add_argument("--ablation-mode", default="v8_full", choices=ABLATION_MODES)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--smoke-steps", type=int, default=80)
    parser.add_argument("--smoke-examples", type=int, default=30)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--teacher-model", default="deepseek-v4-flash")
    parser.add_argument("--teacher-base-url", default="https://api.deepseek.com")
    parser.add_argument("--teacher-max-records", type=int, default=800)
    parser.add_argument("--teacher-concurrency", type=int, default=6)
    parser.add_argument("--teacher-timeout", type=int, default=60)
    parser.add_argument("--teacher-retries", type=int, default=2)
    parser.add_argument("--teacher-mock", action="store_true")
    args = parser.parse_args()

    started = time.time()
    base_config = load_config(args.config)
    data_dir = Path(args.data_dir)
    output_root = Path(args.output_dir)
    baseline_run_dir = Path(args.baseline_run_dir) if args.baseline_run_dir else None
    data_paths = derive_reflect_dataset(
        args.source_data_dir,
        data_dir,
        force=args.force_data,
        teacher_enabled=not args.no_teacher,
        ablation_mode=args.ablation_mode,
        teacher_model=args.teacher_model,
        teacher_base_url=args.teacher_base_url,
        teacher_max_records=args.teacher_max_records,
        teacher_concurrency=args.teacher_concurrency,
        teacher_timeout=args.teacher_timeout,
        teacher_retries=args.teacher_retries,
        teacher_mock=args.teacher_mock,
        top_k=int(base_config.get("retrieval", {}).get("top_k", 3)),
    )
    data_report = read_json(data_paths["report"])
    use_reflection_tokens = bool(data_report.get("use_reflection_tokens", True))
    focus_eval_path = write_focus_eval(data_dir, baseline_pred_dir=baseline_run_dir / "predictions" if baseline_run_dir else None, max_examples=args.smoke_examples)
    if args.data_only:
        print(f"Data report: {data_paths['report']}")
        print(f"Focus eval: {focus_eval_path}")
        return
    smoke_root: Path | None = None

    if not args.skip_smoke:
        smoke_root = output_root.with_name(output_root.name + f"_smoke_sft{args.smoke_steps}")
        smoke_config = _stage_config(base_config, smoke_root, args.smoke_steps, use_reflection_tokens=use_reflection_tokens)
        smoke_paths = dict(data_paths)
        smoke_paths["eval_examples"] = focus_eval_path
        smoke_started = time.time()
        _run_stage(smoke_config, smoke_paths, smoke_root, args.smoke_examples, args.skip_train, use_reflection_tokens)
        _write_summary(smoke_root, data_paths, time.time() - smoke_started, baseline_run_dir)
        print(f"Smoke summary: {smoke_root / 'paper_reflect_lite_focus_metrics.md'}")
        if args.smoke_only:
            _write_cn_report_v8(ROOT / "SELF_RAG_REFLECT_EXPERIMENT_CN.md", output_root, smoke_root)
            return

    full_config = _stage_config(base_config, output_root, args.max_steps, use_reflection_tokens=use_reflection_tokens)
    _run_stage(full_config, data_paths, output_root, args.max_examples, args.skip_train, use_reflection_tokens)
    _write_summary(output_root, data_paths, time.time() - started, baseline_run_dir)
    _write_cn_report_v8(ROOT / "SELF_RAG_REFLECT_EXPERIMENT_CN.md", output_root, smoke_root)
    print(f"Summary: {output_root / 'paper_reflect_lite_focus_metrics.md'}")
    print(f"Report: {ROOT / 'SELF_RAG_REFLECT_EXPERIMENT_CN.md'}")


if __name__ == "__main__":
    main()


