"""Run the mixed-training Paper-Faithful Lite experiment."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_prediction_files
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import load_config, read_json, save_config


def _write_summary(
    run_dir: Path,
    data_paths: dict[str, str],
    hotpot_metrics: dict[str, Any],
    mixed_metrics: dict[str, Any],
) -> None:
    data_report = read_json(data_paths["report"])
    rows = [
        "# Mixed Data Focus Metrics",
        "",
        "## Data",
        "",
        f"- source: `{data_report.get('source')}`",
        f"- train examples: `{data_report.get('train_examples')}`",
        f"- Hotpot train: `{data_report.get('hotpot_train_examples')}`",
        f"- external train: `{data_report.get('external_train_examples')}`",
        f"- Trivia train/eval: `{data_report.get('trivia_train_examples', 0)}` / `{data_report.get('trivia_eval_examples', 0)}`",
        f"- NQ-lite train/eval: `{data_report.get('nq_lite_train_examples', 0)}` / `{data_report.get('nq_lite_eval_examples', 0)}`",
        f"- SFT records: `{data_report.get('sft_records')}`",
        f"- documents: `{data_report.get('documents')}`",
        "",
        "## Hotpot100 Eval",
        "",
        "| Mode | N | EM | F1 | ROUGE-L | AvgScore | AvgRet | AnsHit@3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ["direct", "single_rag", "grip"]:
        item = hotpot_metrics.get(mode, {})
        if item:
            rows.append(
                f"| {mode} | {item['count']} | {item['em']:.2f} | {item['token_f1']:.2f} | "
                f"{item['rouge_l']:.2f} | {item['avg_score']:.2f} | "
                f"{item['avg_retrieval_count']:.2f} | {item['answer_in_context_hit_at_3']:.2f} |"
            )
    rows.extend(
        [
            "",
            "## Mixed100 Eval",
            "",
            "| Mode | N | EM | F1 | ROUGE-L | AvgScore | AvgRet | AnsHit@3 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in ["direct", "single_rag", "grip"]:
        item = mixed_metrics.get(mode, {})
        if item:
            rows.append(
                f"| {mode} | {item['count']} | {item['em']:.2f} | {item['token_f1']:.2f} | "
                f"{item['rouge_l']:.2f} | {item['avg_score']:.2f} | "
                f"{item['avg_retrieval_count']:.2f} | {item['answer_in_context_hit_at_3']:.2f} |"
            )
    rows.extend(
        [
            "",
            "## Interpretation Guardrail",
            "",
            "This run changes training/evaluation data diversity only. It keeps the same backbone, LoRA recipe, BM25 retriever, GRIP decoding loop, and no RL/guard setting.",
            "If Hotpot100 drops while Mixed100 is stronger, the honest interpretation is improved data-diversity stress testing rather than a pure leaderboard gain.",
        ]
    )
    (run_dir / "mixed_data_focus_metrics.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run_dir / "mixed_data_focus_metrics.json").write_text(
        json.dumps({"hotpot100": hotpot_metrics, "mixed100": mixed_metrics, "data_report": data_report}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mixed Paper-Faithful Lite SFT and evaluation.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_mixed_sft220")
    parser.add_argument("--data-dir", default="data/grip_lite_paper_faithful_lite_mixed")
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--teacher-max-records", type=int, default=400)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--mock-teacher", action="store_true")
    parser.add_argument("--mock-direct", action="store_true")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    config = copy.deepcopy(load_config(args.config))
    run_dir = Path(args.output_dir)
    data_cfg = config.setdefault("data", {})
    data_cfg.update(
        {
            "output_dir": args.data_dir,
            "sft_mode": "paper_faithful_lite_mixed",
            "mixed_hotpot_train_size": 600,
            "mixed_hotpot_eval_size": 100,
            "mixed_trivia_train_size": 250,
            "mixed_trivia_eval_size": 50,
            "mixed_nq_train_size": 150,
            "mixed_nq_eval_size": 50,
            "mixed_eval_size": 100,
            "external_trivia_configs": ["rc.wikipedia", "rc.web", "unfiltered"],
            "external_time_budget_sec": 1200,
            "nq_lite_time_budget_sec": 1200,
            "deepseek_enabled": not args.mock_teacher,
            "deepseek_mock": args.mock_teacher,
            "teacher_max_records": args.teacher_max_records,
            "paper_direct_enabled": True,
            "paper_direct_mock": args.mock_direct,
            "paper_direct_max_records": 1000,
            "paper_cover_f1_threshold": 0.55,
        }
    )
    config.setdefault("retrieval", {})["max_retrievals"] = 3
    config.setdefault("training", {})["output_dir"] = str(run_dir)
    config["training"]["max_steps"] = args.max_steps
    save_config(run_dir / "mixed_resolved_config.yaml", config)

    data_paths = build_dataset(config, force=args.force_data, force_toy=args.toy)
    adapter_dir = str(run_dir / "adapter")
    if not args.skip_train:
        train(config, data_paths=data_paths, max_steps=args.max_steps)

    hotpot_paths = dict(data_paths)
    hotpot_paths["eval_examples"] = data_paths.get("hotpot_eval_examples", data_paths["eval_examples"])
    mixed_paths = dict(data_paths)
    mixed_paths["eval_examples"] = data_paths.get("mixed_eval_examples", data_paths["eval_examples"])

    if not args.skip_infer:
        hotpot_pred_dir = run_dir / "predictions_hotpot100"
        mixed_pred_dir = run_dir / "predictions_mixed100"
        hotpot_predictions = run_predictions(
            config,
            mode="all",
            data_paths=hotpot_paths,
            adapter_dir=adapter_dir,
            max_examples=args.max_examples,
            output_dir=hotpot_pred_dir,
        )
        mixed_predictions = run_predictions(
            config,
            mode="all",
            data_paths=mixed_paths,
            adapter_dir=adapter_dir,
            max_examples=args.max_examples,
            output_dir=mixed_pred_dir,
        )
    else:
        hotpot_predictions = None
        mixed_predictions = None

    hotpot_config = copy.deepcopy(config)
    hotpot_config.setdefault("inference", {})["output_dir"] = str(run_dir / "predictions_hotpot100")
    hotpot_config.setdefault("evaluation", {})["output_dir"] = str(run_dir / "eval_hotpot100")
    hotpot_metrics = evaluate_prediction_files(hotpot_config, prediction_paths=hotpot_predictions, data_paths=hotpot_paths)

    mixed_config = copy.deepcopy(config)
    mixed_config.setdefault("inference", {})["output_dir"] = str(run_dir / "predictions_mixed100")
    mixed_config.setdefault("evaluation", {})["output_dir"] = str(run_dir / "eval_mixed100")
    mixed_metrics = evaluate_prediction_files(mixed_config, prediction_paths=mixed_predictions, data_paths=mixed_paths)

    _write_summary(run_dir, data_paths, hotpot_metrics, mixed_metrics)
    print(f"Mixed focus metrics: {run_dir / 'mixed_data_focus_metrics.md'}")


if __name__ == "__main__":
    main()
