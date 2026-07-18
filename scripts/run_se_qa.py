"""Run the software-engineering documentation QA demo."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.evaluate import evaluate_prediction_files
from grip_lite.infer import run_predictions
from grip_lite.se_qa import build_se_qa_dataset
from grip_lite.train import train
from grip_lite.utils import exact_match, load_config, read_json, read_jsonl, rouge_l_f1, token_f1


def _write_task_type_metrics(prediction_paths, data_paths: dict[str, str], output_path: Path) -> None:
    examples = {row["id"]: row for row in read_jsonl(data_paths["eval_examples"])}
    rows = []
    for path in prediction_paths or []:
        for record in read_jsonl(path):
            example = examples.get(record.get("id"), {})
            task_type = example.get("task_type", "unknown")
            gold_answers = record.get("gold_answers") or example.get("gold_answers") or [example.get("answer", "")]
            rows.append(
                {
                    "mode": record.get("mode", "unknown"),
                    "task_type": task_type,
                    "prediction": record.get("prediction", ""),
                    "gold_answers": gold_answers,
                }
            )
    grouped = {}
    for row in rows:
        key = (row["mode"], row["task_type"])
        grouped.setdefault(key, []).append(row)
    lines = [
        "# SE-QA Task-Type Metrics",
        "",
        "| Mode | Task Type | N | EM | F1 | ROUGE-L | AvgScore |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (mode, task_type), items in sorted(grouped.items()):
        n = len(items)
        em = sum(exact_match(item["prediction"], item["gold_answers"]) for item in items) / n
        f1 = sum(token_f1(item["prediction"], item["gold_answers"]) for item in items) / n
        rouge = sum(rouge_l_f1(item["prediction"], item["gold_answers"]) for item in items) / n
        avg = (em + f1 + rouge) / 3.0
        lines.append(f"| {mode} | {task_type} | {n} | {em * 100:.2f} | {f1 * 100:.2f} | {rouge * 100:.2f} | {avg * 100:.2f} |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRIP-Lite on a tiny software-engineering QA demo.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--mode", default="all", choices=["all", "direct", "single_rag", "grip"])
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--dataset-version", default="v1", choices=["v1", "v2", "professional_v2", "professional"])
    parser.add_argument("--output-dir", default=None, help="Override SE-QA data directory.")
    parser.add_argument("--train", action="store_true", help="Train a small SE-QA adapter before evaluation.")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--skip-infer", action="store_true")
    args = parser.parse_args()

    config = copy.deepcopy(load_config(args.config))
    run_dir = Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b"))
    se_cfg = config.setdefault("se_qa", {})
    is_v2 = args.dataset_version in {"v2", "professional_v2", "professional"}
    default_data_dir = "data/se_qa_v2" if is_v2 else "data/se_qa"
    data_dir = args.output_dir or se_cfg.get("output_dir", default_data_dir)
    data_paths = build_se_qa_dataset(data_dir, force=args.force_data, version=args.dataset_version)
    pred_dir = run_dir / ("se_qa_v2_predictions" if is_v2 else "se_qa_predictions")
    eval_dir = run_dir / ("se_qa_v2_eval" if is_v2 else "se_qa_eval")
    config.setdefault("inference", {})["output_dir"] = str(pred_dir)
    config.setdefault("evaluation", {})["output_dir"] = str(eval_dir)
    adapter_dir = args.adapter_dir
    if args.train:
        se_train_cfg = copy.deepcopy(config)
        se_train_cfg.setdefault("training", {})["output_dir"] = str(run_dir / ("se_qa_v2_sft_model" if is_v2 else "se_qa_sft_model"))
        se_train_cfg["training"]["max_steps"] = args.max_steps
        adapter_path = Path(se_train_cfg["training"]["output_dir"]) / "adapter"
        if args.force_train or not (adapter_path / "adapter_config.json").exists():
            train(se_train_cfg, data_paths=data_paths)
        adapter_dir = str(adapter_path)
    if adapter_dir is None:
        adapter_dir = str(run_dir / "adapter")

    prediction_paths = None
    if not args.skip_infer:
        prediction_paths = run_predictions(
            config,
            mode=args.mode,
            data_paths=data_paths,
            adapter_dir=adapter_dir,
            max_examples=args.max_examples,
            output_dir=pred_dir,
        )
    evaluate_prediction_files(config, prediction_paths=prediction_paths, data_paths=data_paths)
    if prediction_paths:
        task_metrics_path = eval_dir / "task_type_metrics.md"
        _write_task_type_metrics(prediction_paths, data_paths, task_metrics_path)
    metrics_text = (eval_dir / "metrics.md").read_text(encoding="utf-8")
    target_metrics = run_dir / ("se_qa_v2_metrics.md" if is_v2 else "se_qa_metrics.md")
    target_metrics.write_text(metrics_text, encoding="utf-8")
    if is_v2:
        report = read_json(data_paths["report"])
        report_lines = [
            "# Professional SE-QA v2 Report",
            "",
            f"- source: `{report.get('source')}`",
            f"- examples: `{report.get('eval_examples')}`",
            f"- documents: `{report.get('documents')}`",
            f"- SFT records: `{report.get('sft_records')}`",
            f"- metrics: `{target_metrics}`",
            f"- task metrics: `{eval_dir / 'task_type_metrics.md'}`",
        ]
        (run_dir / "SE_QA_V2_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"SE-QA metrics: {target_metrics}")


if __name__ == "__main__":
    main()
