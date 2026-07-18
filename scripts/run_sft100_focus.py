"""Run the focused SFT100 + max-retrieval comparison.

This script is intentionally narrow: it trains one cleaned-query SFT adapter
and evaluates only the GRIP mode needed to compare old vs. new behavior.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_prediction_files
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import load_config, read_json, write_json


def _run_grip_eval(
    base_config: dict,
    data_paths: dict[str, str],
    label: str,
    adapter_dir: str,
    output_root: Path,
    max_examples: int,
    max_retrievals: int,
) -> dict:
    config = copy.deepcopy(base_config)
    config.setdefault("retrieval", {})["max_retrievals"] = max_retrievals
    pred_dir = output_root / label / "predictions"
    eval_dir = output_root / label / "eval"
    config.setdefault("inference", {})["output_dir"] = str(pred_dir)
    config.setdefault("evaluation", {})["output_dir"] = str(eval_dir)
    paths = run_predictions(
        config,
        mode="grip",
        data_paths=data_paths,
        adapter_dir=adapter_dir,
        max_examples=max_examples,
        output_dir=pred_dir,
    )
    evaluate_prediction_files(config, prediction_paths=paths, data_paths=data_paths)
    return {
        "metrics": read_json(eval_dir / "metrics.json").get("grip", {}),
        "process_metrics": read_json(eval_dir / "process_metrics.json").get("grip", {}),
        "predictions": paths,
        "eval_dir": str(eval_dir),
        "max_retrievals": max_retrievals,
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
    (output_root / "sft100_focus_metrics.md").write_text(summary, encoding="utf-8")
    write_json(output_root / "sft100_focus_metrics.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SFT100 and evaluate old/new GRIP variants.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default="runs/grip_lite_qwen25_1_5b_sft100")
    parser.add_argument("--old-adapter-dir", default="runs/grip_lite_qwen25_1_5b/adapter")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-old", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir)
    train_config = copy.deepcopy(config)
    train_config.setdefault("training", {})["output_dir"] = str(output_root)
    train_config["training"]["max_steps"] = args.max_steps
    train_config.setdefault("data", {})["train_size"] = int(config.get("data", {}).get("train_size", 800))
    train_config.setdefault("data", {})["eval_size"] = int(config.get("data", {}).get("eval_size", 200))

    data_paths = build_dataset(train_config, force=args.force_data)
    new_adapter_dir = str(output_root / "adapter")
    if not args.skip_train:
        train_paths = train(train_config, data_paths=data_paths)
        new_adapter_dir = train_paths["adapter_dir"]

    eval_root = output_root / "focused_eval"
    results: dict[str, dict] = {}
    if not args.skip_old:
        results["old_grip_maxret2"] = _run_grip_eval(
            train_config,
            data_paths,
            "old_grip_maxret2",
            args.old_adapter_dir,
            eval_root,
            args.max_examples,
            max_retrievals=2,
        )
    results["new_grip_maxret2"] = _run_grip_eval(
        train_config,
        data_paths,
        "new_grip_maxret2",
        new_adapter_dir,
        eval_root,
        args.max_examples,
        max_retrievals=2,
    )
    results["new_grip_maxret3"] = _run_grip_eval(
        train_config,
        data_paths,
        "new_grip_maxret3",
        new_adapter_dir,
        eval_root,
        args.max_examples,
        max_retrievals=3,
    )
    _write_summary(results, output_root)
    print(f"Summary: {output_root / 'sft100_focus_metrics.md'}")


if __name__ == "__main__":
    main()
