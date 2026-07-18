"""One-command GRIP-Lite experiment runner."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.data import build_dataset
from grip_lite.evaluate import evaluate_prediction_files, write_markdown_table
from grip_lite.infer import run_predictions
from grip_lite.train import train
from grip_lite.utils import ensure_dir, load_config


def apply_quick_overrides(config: dict) -> dict:
    config = copy.deepcopy(config)
    quick = config.get("quick", {})
    data_cfg = config.setdefault("data", {})
    train_cfg = config.setdefault("training", {})
    infer_cfg = config.setdefault("inference", {})
    data_cfg["train_size"] = int(quick.get("train_size", 64))
    data_cfg["eval_size"] = int(quick.get("eval_size", 24))
    train_cfg["max_steps"] = int(quick.get("max_steps", 20))
    infer_cfg["max_new_tokens"] = int(quick.get("max_new_tokens", 80))
    return config


def write_report(config: dict, metrics: dict, output_dir: Path, quick: bool) -> Path:
    report_path = output_dir / "report.md"
    table_path = output_dir / "metrics_table.md"
    write_markdown_table(metrics, table_path)
    table = table_path.read_text(encoding="utf-8") if table_path.exists() else ""
    eval_dir = Path(config.get("evaluation", {}).get("output_dir", output_dir / "eval"))
    process_path = eval_dir / "process_metrics.md"
    process_table = process_path.read_text(encoding="utf-8") if process_path.exists() else "Process metrics were not generated."
    mode_note = "quick smoke run" if quick else "full configured run"
    report = f"""# GRIP-Lite Reproduction Report

Run mode: {mode_note}

## What Is Reproduced

GRIP-Lite keeps the paper's central interface: the model emits `[INTERMEDIARY]`, `[RETRIEVE]`, `[ANSWER]`, and `[SOLVED]` tokens inside generation. A `[RETRIEVE]` token triggers local BM25 search, retrieved evidence is appended to the next prompt, and `[ANSWER] ... [SOLVED]` stops the loop.

## Lightweight Changes

- LLaMA3-8B full training is replaced with Qwen2.5-1.5B-Instruct LoRA SFT.
- Wikipedia plus Elasticsearch is replaced with a local HotpotQA-derived BM25 corpus.
- 40k SFT plus 5k RL is replaced with a small SFT-only run.
- Teacher trajectory generation is replaced with deterministic trajectories from HotpotQA supporting facts.
- Default GRIP retrieval budget is `{config.get("retrieval", {}).get("max_retrievals", 2)}` rounds.

These changes reduce absolute comparability with the paper, but preserve the core self-triggered retrieval planning mechanism for a local 4060-class experiment.

## Metrics

{table}

## Process Metrics

{process_table}

## Output Files

- Adapter: `{Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "adapter"}`
- Predictions: `{config.get("inference", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b/predictions")}`
- Metrics: `{config.get("evaluation", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b/eval")}`
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete GRIP-Lite experiment.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--quick", action="store_true", help="Use tiny sizes and a small step budget.")
    parser.add_argument("--toy", action="store_true", help="Force deterministic toy data instead of HotpotQA.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None, help="Override eval examples for inference.")
    parser.add_argument("--force-data", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.quick:
        config = apply_quick_overrides(config)

    data_paths = build_dataset(config, force=args.force_data, force_toy=args.toy)
    adapter_dir = str(Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "adapter")
    if not args.skip_train:
        train_paths = train(config, data_paths=data_paths)
        adapter_dir = train_paths["adapter_dir"]

    prediction_paths = None
    if not args.skip_infer:
        prediction_paths = run_predictions(
            config,
            mode="all",
            data_paths=data_paths,
            adapter_dir=adapter_dir,
            max_examples=args.max_examples,
        )

    metrics = evaluate_prediction_files(config, prediction_paths=prediction_paths, data_paths=data_paths)
    output_dir = ensure_dir(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b"))
    report_path = write_report(config, metrics, output_dir, args.quick)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
