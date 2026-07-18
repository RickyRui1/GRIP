"""Run a short HardHop80 focused experiment."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_prediction_files, evaluate_process_records, evaluate_records
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import load_config, read_json, read_jsonl, write_json


def _run_grip_eval(config: dict, data_paths: dict[str, str], label: str, adapter_dir: str, root: Path, max_examples: int) -> dict:
    eval_config = copy.deepcopy(config)
    eval_config.setdefault("retrieval", {})["max_retrievals"] = 3
    pred_dir = root / label / "predictions"
    eval_dir = root / label / "eval"
    eval_config.setdefault("inference", {})["output_dir"] = str(pred_dir)
    eval_config.setdefault("evaluation", {})["output_dir"] = str(eval_dir)
    paths = run_predictions(
        eval_config,
        mode="grip",
        data_paths=data_paths,
        adapter_dir=adapter_dir,
        max_examples=max_examples,
        output_dir=pred_dir,
    )
    evaluate_prediction_files(eval_config, prediction_paths=paths, data_paths=data_paths)
    return {
        "metrics": read_json(eval_dir / "metrics.json").get("grip", {}),
        "process_metrics": read_json(eval_dir / "process_metrics.json").get("grip", {}),
        "predictions": paths,
        "eval_dir": str(eval_dir),
        "adapter_dir": adapter_dir,
    }


def _write_summary(results: dict[str, dict], output_root: Path) -> None:
    rows = [
        "| Variant | N | EM | F1 | AvgScore | AvgRet | AnsHit@3 | Trigger | EarlyStop | 2nd N | 2nd Hit@3 | Forced |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, item in results.items():
        m = item["metrics"]
        p = item["process_metrics"]
        rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(m.get("count", "")),
                    f'{m.get("em", 0.0):.2f}',
                    f'{m.get("token_f1", 0.0):.2f}',
                    f'{m.get("avg_score", 0.0):.2f}',
                    f'{m.get("avg_retrieval_count", 0.0):.2f}',
                    f'{m.get("answer_in_context_hit_at_3", 0.0):.2f}',
                    f'{p.get("retrieval_trigger_rate", 0.0):.2f}',
                    f'{p.get("early_stop_proxy_rate", 0.0):.2f}',
                    str(p.get("second_hop_attempts", 0)),
                    "-" if p.get("second_hop_support_hit_at_3") is None else f'{p.get("second_hop_support_hit_at_3", 0.0):.2f}',
                    f'{p.get("forced_answer_rate", 0.0):.2f}',
                ]
            )
            + " |"
        )
    summary = "\n".join(rows) + "\n"
    (output_root / "hardhop_focus_metrics.md").write_text(summary, encoding="utf-8")
    write_json(output_root / "hardhop_focus_metrics.json", results)


def _reuse_existing_eval(
    prediction_path: Path,
    data_paths: dict[str, str],
    max_examples: int,
    adapter_dir: str,
) -> dict | None:
    if not prediction_path.exists():
        return None
    records = read_jsonl(prediction_path)[:max_examples]
    corpus = read_jsonl(data_paths["corpus"])
    examples = read_jsonl(data_paths["eval_examples"])
    return {
        "metrics": evaluate_records(records, corpus).get("grip", {}),
        "process_metrics": evaluate_process_records(records, examples).get("grip", {}),
        "predictions": [str(prediction_path)],
        "eval_dir": str(prediction_path.parents[1] / "eval"),
        "adapter_dir": adapter_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HardHop80 and compare against SFT100.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_hardhop80")
    parser.add_argument("--data-dir", default="data/grip_lite_hardhop")
    parser.add_argument("--sft100-adapter-dir", default="runs/grip_lite_qwen25_1_5b_sft100/adapter")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-examples", type=int, default=60)
    parser.add_argument("--hardhop-max-records", type=int, default=400)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir)
    train_config = copy.deepcopy(config)
    train_config.setdefault("training", {})["output_dir"] = str(output_root)
    train_config["training"]["max_steps"] = args.max_steps
    data_cfg = train_config.setdefault("data", {})
    data_cfg["output_dir"] = args.data_dir
    data_cfg["sft_mode"] = "grip_hardhop"
    data_cfg["hardhop_max_records"] = args.hardhop_max_records

    data_paths = build_dataset(train_config, force=args.force_data)
    adapter_dir = str(output_root / "adapter")
    if not args.skip_train:
        train_paths = train(train_config, data_paths=data_paths)
        adapter_dir = train_paths["adapter_dir"]

    eval_root = output_root / "focused_eval"
    results: dict[str, dict] = {}
    if not args.skip_baseline:
        results["sft100_maxret3"] = _run_grip_eval(
            train_config,
            data_paths,
            "sft100_maxret3",
            args.sft100_adapter_dir,
            eval_root,
            args.max_examples,
        )
    else:
        reused = _reuse_existing_eval(
            eval_root / "sft100_maxret3" / "predictions" / "grip.jsonl",
            data_paths,
            args.max_examples,
            args.sft100_adapter_dir,
        )
        if reused:
            results[f"sft100_maxret3_{args.max_examples}"] = reused
    results["hardhop80_maxret3"] = _run_grip_eval(
        train_config,
        data_paths,
        "hardhop80_maxret3",
        adapter_dir,
        eval_root,
        args.max_examples,
    )
    _write_summary(results, output_root)
    print(f"Summary: {output_root / 'hardhop_focus_metrics.md'}")


if __name__ == "__main__":
    main()
