"""Offline diagnostics for GRIP-Reflect evidence tokens."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from .constants import REL_TOKENS, SUPPORT_TOKENS
from .infer import Generator
from .utils import read_jsonl, write_json


def _argmax(probs: dict[str, float | None]) -> str:
    valid = {key: value for key, value in probs.items() if value is not None}
    if not valid:
        return ""
    return max(valid.items(), key=lambda item: item[1])[0]


def _avg(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return round(mean(clean), 6) if clean else None


def _sample_reflection_records(records: list[dict[str, Any]], max_records: int) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {"full": [], "partial": [], "none": [], "noisy_none": []}
    for record in records:
        if str(record.get("assigned_type", "")) not in {"C", "D"}:
            continue
        if not record.get("reflection_tokens"):
            continue
        support = str(record.get("reflection_support", ""))
        relevance = str(record.get("reflection_relevance", ""))
        if support in buckets:
            buckets[support].append(record)
        if relevance == "noisy" and support == "none":
            buckets["noisy_none"].append(record)

    selected: list[dict[str, Any]] = []
    per_bucket = max(1, max_records // 4)
    seen: set[str] = set()
    for name in ("full", "partial", "none", "noisy_none"):
        for record in buckets[name][:per_bucket]:
            record_id = str(record.get("id", ""))
            if record_id in seen:
                continue
            selected.append(record)
            seen.add(record_id)
            if len(selected) >= max_records:
                return selected
    for record in records:
        if len(selected) >= max_records:
            break
        record_id = str(record.get("id", ""))
        if record_id in seen or not record.get("reflection_tokens"):
            continue
        selected.append(record)
        seen.add(record_id)
    return selected


def write_reflection_probability_diagnostics(
    config: dict[str, Any],
    data_paths: dict[str, str],
    adapter_dir: str | Path,
    output_path: str | Path,
    max_records: int = 120,
) -> str:
    """Score REL/SUP next-token probabilities on held training prompts without changing inference."""
    records = read_jsonl(data_paths["train_sft"])
    selected = _sample_reflection_records(records, max_records=max_records)
    generator = Generator(config, adapter_dir=str(adapter_dir))

    rows: list[dict[str, Any]] = []
    for record in selected:
        prompt = str(record.get("prompt", "")).rstrip() + "\n"
        gold_rel = str(record.get("reflection_tokens", ["", ""])[0])
        gold_sup = str(record.get("reflection_tokens", ["", ""])[1])
        rel_probs = generator.next_token_probabilities(prompt, list(REL_TOKENS))
        sup_probs = generator.next_token_probabilities(prompt + gold_rel + " ", list(SUPPORT_TOKENS))
        rows.append(
            {
                "id": record.get("id", ""),
                "assigned_type": record.get("assigned_type", ""),
                "stage": record.get("stage", ""),
                "gold_rel": gold_rel,
                "gold_sup": gold_sup,
                "pred_rel": _argmax(rel_probs),
                "pred_sup": _argmax(sup_probs),
                "rel_probs": rel_probs,
                "sup_probs": sup_probs,
                "action": "answer" if "[ANSWER]" in str(record.get("response", "")) else "retrieve",
            }
        )

    rel_acc = [1.0 if row["pred_rel"] == row["gold_rel"] else 0.0 for row in rows if row["pred_rel"]]
    sup_acc = [1.0 if row["pred_sup"] == row["gold_sup"] else 0.0 for row in rows if row["pred_sup"]]

    def bucket(token: str, prob_token: str) -> list[float | None]:
        return [row["sup_probs"].get(prob_token) for row in rows if row["gold_sup"] == token]

    noisy_full_probs = [
        row["sup_probs"].get("[SUP_FULL]")
        for row in rows
        if row["gold_rel"] == "[REL_NOISY]" and row["gold_sup"] == "[SUP_NONE]"
    ]
    retrieve_full_probs = [row["sup_probs"].get("[SUP_FULL]") for row in rows if row["action"] == "retrieve"]
    answer_not_full_probs = [
        max(
            float(row["sup_probs"].get("[SUP_NONE]") or 0.0),
            float(row["sup_probs"].get("[SUP_PARTIAL]") or 0.0),
        )
        for row in rows
        if row["action"] == "answer"
    ]

    summary = {
        "records_scored": len(rows),
        "rel_label_accuracy": _avg(rel_acc),
        "sup_label_accuracy": _avg(sup_acc),
        "sup_full_probability_on_oracle_full": _avg(bucket("[SUP_FULL]", "[SUP_FULL]")),
        "sup_partial_probability_on_partial": _avg(bucket("[SUP_PARTIAL]", "[SUP_PARTIAL]")),
        "sup_none_probability_on_none": _avg(bucket("[SUP_NONE]", "[SUP_NONE]")),
        "sup_full_probability_on_distractor": _avg(noisy_full_probs),
        "p_sup_full_when_model_retrieves": _avg(retrieve_full_probs),
        "p_sup_none_or_partial_when_model_answers": _avg(answer_not_full_probs),
    }
    output = {
        "summary": summary,
        "records": rows,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, output)
    return str(output_path)
