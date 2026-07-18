"""Create a planning-upsampled copy of a GRIP-Lite data directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_stages(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        stage = str(row.get("stage", "unknown"))
        counts[stage] = counts.get(stage, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Upsample Type-B/Type-C planning records.")
    parser.add_argument("--src", default="data/grip_lite_paper_faithful_lite")
    parser.add_argument("--dst", default="data/grip_lite_paper_faithful_lite_planner_balanced")
    parser.add_argument("--type-b-copies", type=int, default=1)
    parser.add_argument("--type-c-copies", type=int, default=1)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    for name in [
        "corpus.jsonl",
        "eval_examples.jsonl",
        "type_audit.jsonl",
        "type_audit_sample.md",
        "type_distribution.json",
        "audit_summary.json",
        "audit_summary.md",
        "deepseek_teacher_cache.jsonl",
    ]:
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)

    rows = read_jsonl(src / "train_sft.jsonl")
    augmented = list(rows)
    for row in rows:
        stage = str(row.get("stage", ""))
        copies = 0
        if stage == "type_b_retrieve":
            copies = max(0, args.type_b_copies)
        elif stage == "type_c_refine":
            copies = max(0, args.type_c_copies)
        for idx in range(copies):
            extra = dict(row)
            extra["id"] = f"{row.get('id')}:planner_balance_{idx + 1}"
            extra["balanced_source_id"] = row.get("id")
            augmented.append(extra)

    write_jsonl(dst / "train_sft.jsonl", augmented)

    report_path = src / "data_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["sft_records"] = len(augmented)
    report["stage_counts"] = count_stages(augmented)
    report["planner_balanced_from"] = str(src)
    report["planner_balance_type_b_copies"] = args.type_b_copies
    report["planner_balance_type_c_copies"] = args.type_c_copies
    (dst / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {dst}")
    print(f"records: {len(rows)} -> {len(augmented)}")
    print(f"stage_counts: {report['stage_counts']}")


if __name__ == "__main__":
    main()
