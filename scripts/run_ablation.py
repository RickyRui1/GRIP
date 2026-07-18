"""Run lightweight ablations for GRIP-Lite."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import apply_quick_overrides

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_process_records, evaluate_records
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import ensure_dir, load_config, read_jsonl, write_json, write_jsonl


ORDER = [
    "base_direct",
    "base_single_rag",
    "base_two_hop_rag",
    "base_oracle_rag",
    "grip_sft_single_rag",
    "grip_sft_two_hop_rag",
    "grip_sft_oracle_rag",
    "grip_sft_grip",
    "answer_sft_single_rag",
    "grip_sft_grip_1round",
]


def _format(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _write_metrics_table(metrics: dict[str, Any], path: Path) -> None:
    rows = [
        "| Ablation | N | EM | Token F1 | ROUGE-L | AvgScore | Avg Ret. | Ans Hit@3 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in ORDER:
        if name not in metrics:
            continue
        item = metrics[name]
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    _format(item["count"]),
                    _format(item["em"]),
                    _format(item["token_f1"]),
                    _format(item["rouge_l"]),
                    _format(item["avg_score"]),
                    _format(item["avg_retrieval_count"]),
                    _format(item["answer_in_context_hit_at_3"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_process_table(metrics: dict[str, Any], path: Path) -> None:
    rows = [
        "| Ablation | Ctrl Valid | Trigger | Fallback | Forced | Early Stop | 1st Hit@3 | 1st N | 2nd Hit@3 | 2nd N | Query Novel |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in ORDER:
        if name not in metrics:
            continue
        item = metrics[name]
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    _format(item["control_token_valid_rate"]),
                    _format(item["retrieval_trigger_rate"]),
                    _format(item["fallback_rate"]),
                    _format(item["forced_answer_rate"]),
                    _format(item["early_stop_proxy_rate"]),
                    _format(item["first_hop_support_hit_at_3"]),
                    _format(item["first_hop_attempts"]),
                    _format(item["second_hop_support_hit_at_3"]),
                    _format(item["second_hop_attempts"]),
                    _format(item["query_novelty_rate"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _run_condition(
    config: dict[str, Any],
    data_paths: dict[str, str],
    condition: str,
    mode: str,
    adapter_dir: str,
    output_root: Path,
    max_examples: int | None,
) -> list[dict[str, Any]]:
    pred_dir = output_root / condition / "predictions"
    paths = run_predictions(
        config,
        mode=mode,
        data_paths=data_paths,
        adapter_dir=adapter_dir,
        max_examples=max_examples,
        output_dir=pred_dir,
    )
    records: list[dict[str, Any]] = []
    for path in paths:
        for record in read_jsonl(path):
            renamed = dict(record)
            renamed["raw_mode"] = renamed.get("mode")
            renamed["mode"] = condition
            records.append(renamed)
    write_jsonl(output_root / condition / f"{condition}.jsonl", records)
    return records


def _answer_only_config(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    answer_cfg = copy.deepcopy(config)
    answer_cfg.setdefault("data", {})["output_dir"] = str(output_root / "answer_only_data")
    answer_cfg["data"]["sft_mode"] = "answer_only"
    answer_cfg.setdefault("training", {})["output_dir"] = str(output_root / "answer_only_model")
    answer_cfg.setdefault("inference", {})["output_dir"] = str(output_root / "answer_only_predictions")
    answer_cfg.setdefault("evaluation", {})["output_dir"] = str(output_root / "answer_only_eval")
    return answer_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRIP-Lite ablations.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--skip-answer-train", action="store_true", help="Use an existing answer-only adapter if present.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.quick:
        config = apply_quick_overrides(config)
    run_dir = Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b"))
    output_root = ensure_dir(run_dir / "ablation")
    data_paths = build_dataset(config, force=args.force_data)
    grip_adapter = str(run_dir / "adapter")

    all_records: list[dict[str, Any]] = []
    all_records.extend(_run_condition(config, data_paths, "base_direct", "direct", "", output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "base_single_rag", "single_rag", "", output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "base_two_hop_rag", "two_hop_rag", "", output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "base_oracle_rag", "oracle_rag", "", output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "grip_sft_single_rag", "single_rag", grip_adapter, output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "grip_sft_two_hop_rag", "two_hop_rag", grip_adapter, output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "grip_sft_oracle_rag", "oracle_rag", grip_adapter, output_root, args.max_examples))
    all_records.extend(_run_condition(config, data_paths, "grip_sft_grip", "grip", grip_adapter, output_root, args.max_examples))

    answer_cfg = _answer_only_config(config, output_root)
    answer_data_paths = build_dataset(answer_cfg, force=args.force_data)
    answer_adapter = Path(answer_cfg["training"]["output_dir"]) / "adapter"
    if args.force_train or (not args.skip_answer_train and not (answer_adapter / "adapter_config.json").exists()):
        train(answer_cfg, data_paths=answer_data_paths)
    if (answer_adapter / "adapter_config.json").exists():
        all_records.extend(
            _run_condition(
                answer_cfg,
                data_paths,
                "answer_sft_single_rag",
                "single_rag",
                str(answer_adapter),
                output_root,
                args.max_examples,
            )
        )
    else:
        print(f"[ablation] answer-only adapter not found at {answer_adapter}; skipping answer_sft_single_rag")

    one_round_cfg = copy.deepcopy(config)
    one_round_cfg.setdefault("retrieval", {})["max_retrievals"] = 1
    all_records.extend(_run_condition(one_round_cfg, data_paths, "grip_sft_grip_1round", "grip", grip_adapter, output_root, args.max_examples))

    combined_path = output_root / "ablation_predictions.jsonl"
    write_jsonl(combined_path, all_records)
    corpus_docs = read_jsonl(data_paths["corpus"])
    examples = read_jsonl(data_paths["eval_examples"])
    metrics = evaluate_records(all_records, corpus_docs)
    process_metrics = evaluate_process_records(all_records, examples)
    write_json(output_root / "metrics.json", metrics)
    write_json(output_root / "process_metrics.json", process_metrics)
    _write_metrics_table(metrics, output_root / "metrics.md")
    _write_process_table(process_metrics, output_root / "process_metrics.md")
    print(f"Ablation metrics: {output_root / 'metrics.md'}")


if __name__ == "__main__":
    main()
