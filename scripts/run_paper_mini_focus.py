"""Run a focused Paper-Style Mini GRIP experiment."""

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
from grip_lite.utils import load_config, read_json, write_json


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _write_summary(output_root: Path, data_paths: dict[str, str], elapsed_sec: float) -> None:
    eval_dir = output_root / "eval"
    metrics = read_json(eval_dir / "metrics.json")
    process = read_json(eval_dir / "process_metrics.json")
    report = read_json(data_paths["report"])
    rows = [
        "# Paper-Style Mini GRIP Focus Metrics",
        "",
        f"- Data source: `{report.get('source')}`",
        f"- SFT mode: `{report.get('sft_mode')}`",
        f"- SFT records: `{report.get('sft_records')}`",
        f"- Stage counts: `{report.get('stage_counts')}`",
        f"- Teacher audit records: `{report.get('teacher_audit_records')}`",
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
    (output_root / "paper_mini_focus_metrics.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_json(
        output_root / "paper_mini_focus_metrics.json",
        {"metrics": metrics, "process_metrics": process, "data_report": report, "elapsed_sec": elapsed_sec},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Paper-Style Mini GRIP.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_papermini120")
    parser.add_argument("--data-dir", default="data/grip_lite_papermini")
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--max-examples", type=int, default=60)
    parser.add_argument("--teacher-max-records", type=int, default=300)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--no-external", action="store_true")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    started = time.time()
    config = load_config(args.config)
    output_root = Path(args.output_dir)
    run_config = copy.deepcopy(config)
    run_config.setdefault("training", {})["output_dir"] = str(output_root)
    run_config["training"]["max_steps"] = args.max_steps
    run_config.setdefault("retrieval", {})["max_retrievals"] = 3
    run_config.setdefault("inference", {})["output_dir"] = str(output_root / "predictions")
    run_config.setdefault("evaluation", {})["output_dir"] = str(output_root / "eval")
    data_cfg = run_config.setdefault("data", {})
    data_cfg["output_dir"] = args.data_dir
    data_cfg["sft_mode"] = "paper_mini"
    data_cfg["prefer_external_qa"] = (not args.toy) and (not args.no_external)
    data_cfg["teacher_enabled"] = (not args.no_teacher) and (not args.toy)
    data_cfg["teacher_max_records"] = args.teacher_max_records
    data_cfg["teacher_model"] = run_config.get("model", {}).get("name", "models/Qwen2.5-1.5B-Instruct")

    data_paths = build_dataset(run_config, force=args.force_data, force_toy=args.toy)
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
    print(f"Summary: {output_root / 'paper_mini_focus_metrics.md'}")


if __name__ == "__main__":
    main()
