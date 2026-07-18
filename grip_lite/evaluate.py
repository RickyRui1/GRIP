"""Evaluation for GRIP-Lite predictions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from .constants import (
    REL_NOISY,
    REL_RELEVANT,
    REL_TOKENS,
    SUP_FULL,
    SUP_NONE,
    SUP_PARTIAL,
    SUPPORT_TOKENS,
)
from .data import build_dataset
from .utils import (
    answer_in_docs,
    exact_match,
    load_config,
    normalize_answer,
    pct,
    read_jsonl,
    rouge_l_f1,
    token_f1,
    write_json,
)

CONTROL_MARKERS = ("[ANSWER]", "[RETRIEVE]")
REFLECTION_GROUPS = {
    "relevance": tuple(REL_TOKENS),
    "support": tuple(SUPPORT_TOKENS),
}


def evaluate_records(records: list[dict[str, Any]], corpus_docs: list[dict[str, Any]]) -> dict[str, Any]:
    doc_by_id = {doc["id"]: doc for doc in corpus_docs}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record.get("mode", "unknown")].append(record)

    metrics: dict[str, Any] = {}
    for mode, mode_records in sorted(grouped.items()):
        if not mode_records:
            continue
        em_total = f1_total = rouge_total = hit_total = retrieval_total = 0.0
        for record in mode_records:
            gold_answers = record.get("gold_answers") or [record.get("answer", "")]
            prediction = record.get("prediction", "")
            em_total += exact_match(prediction, gold_answers)
            f1_total += token_f1(prediction, gold_answers)
            rouge_total += rouge_l_f1(prediction, gold_answers)
            retrieval_total += float(record.get("retrieval_count", 0))
            retrieved_docs = [doc_by_id[doc_id] for doc_id in record.get("retrieved_doc_ids", []) if doc_id in doc_by_id]
            hit_total += float(any(answer_in_docs(gold, retrieved_docs) for gold in gold_answers))

        n = len(mode_records)
        em = em_total / n
        f1 = f1_total / n
        rouge = rouge_total / n
        metrics[mode] = {
            "count": n,
            "em": pct(em),
            "token_f1": pct(f1),
            "rouge_l": pct(rouge),
            "avg_score": pct((em + f1 + rouge) / 3.0),
            "avg_retrieval_count": round(retrieval_total / n, 4),
            "answer_in_context_hit_at_3": pct(hit_total / n),
        }
    return metrics


def _trajectory_outputs(record: dict[str, Any]) -> str:
    return "\n".join(str(step.get("output", "")) for step in record.get("trajectory", []))


def _retrieval_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for step in record.get("trajectory", []):
        doc_ids = step.get("retrieved_doc_ids") or step.get("doc_ids")
        if doc_ids:
            steps.append(
                {
                    "query": step.get("query", ""),
                    "doc_ids": list(doc_ids),
                    "mode": step.get("mode", ""),
                }
            )
    if not steps and record.get("retrieved_doc_ids"):
        steps.append({"query": record.get("question", ""), "doc_ids": list(record["retrieved_doc_ids"]), "mode": record.get("mode", "")})
    return steps


def _support_hit(doc_ids: list[str], support_ids: set[str]) -> bool:
    return bool(support_ids & set(doc_ids[:3]))


def _support_prf_at_3(doc_ids: list[str], support_ids: set[str]) -> tuple[float, float, float]:
    top_docs = [str(doc_id) for doc_id in doc_ids[:3]]
    if not top_docs or not support_ids:
        return 0.0, 0.0, 0.0
    hits = len(set(top_docs) & {str(doc_id) for doc_id in support_ids})
    precision = hits / len(top_docs)
    recall = hits / len(support_ids)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def _reflection_state(output: str) -> tuple[bool, bool, dict[str, str]]:
    lowered = str(output).lower()
    found: dict[str, str] = {}
    any_reflection = False
    valid = True
    for group, tokens in REFLECTION_GROUPS.items():
        present = [token for token in tokens if token.lower() in lowered]
        any_reflection = any_reflection or bool(present)
        if len(present) == 1:
            found[group] = present[0]
        else:
            valid = False
    return any_reflection, valid and len(found) == len(REFLECTION_GROUPS), found


def _requires_reflection_token(step: dict[str, Any], is_grip_record: bool) -> bool:
    return (
        is_grip_record
        and str(step.get("mode", "")) == "grip"
        and bool(str(step.get("output", "")).strip())
        and bool(step.get("evidence_doc_ids"))
    )


def _reflection_oracle(
    answer: str,
    evidence_doc_ids: list[str],
    doc_by_id: dict[str, dict[str, Any]],
    support_ids: set[str],
) -> dict[str, str] | None:
    if not evidence_doc_ids:
        return None
    docs = [doc_by_id[doc_id] for doc_id in evidence_doc_ids if doc_id in doc_by_id]
    has_support = bool(set(evidence_doc_ids) & support_ids)
    support_answer = any(str(doc.get("id", "")) in support_ids and answer_in_docs(answer, [doc]) for doc in docs)
    if support_answer:
        return {"relevance": REL_RELEVANT, "support": SUP_FULL}
    if has_support:
        return {"relevance": REL_RELEVANT, "support": SUP_PARTIAL}
    return {"relevance": REL_NOISY, "support": SUP_NONE}


def _reflection_action_consistent(output: str, state: dict[str, str]) -> bool:
    lowered = str(output).lower()
    if state.get("support") == SUP_FULL:
        return "[answer]" in lowered
    if state.get("support") in {SUP_PARTIAL, SUP_NONE}:
        return "[retrieve]" in lowered
    return False


def _likely_needs_evidence(record: dict[str, Any]) -> bool:
    question = normalize_answer(record.get("question", ""))
    answers = [normalize_answer(answer) for answer in record.get("gold_answers", [])]
    if any(answer in {"yes", "no"} for answer in answers):
        return False
    return not any(answer and answer in question for answer in answers)


def evaluate_process_records(
    records: list[dict[str, Any]],
    examples: list[dict[str, Any]] | None = None,
    corpus_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute process metrics that describe retrieval-control behavior."""
    example_by_id = {example["id"]: example for example in examples or []}
    doc_by_id = {doc["id"]: doc for doc in corpus_docs or []}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record.get("mode", "unknown")].append(record)

    metrics: dict[str, Any] = {}
    for mode, mode_records in sorted(grouped.items()):
        n = len(mode_records)
        if not n:
            continue
        group_has_grip = any(record.get("raw_mode", record.get("mode")) == "grip" for record in mode_records)
        valid = trigger = fallback = forced = early_stop = 0
        first_attempts = first_hits = second_attempts = second_hits = 0
        first_precision_total = first_recall_total = first_f1_total = 0.0
        second_precision_total = second_recall_total = second_f1_total = 0.0
        second_delta_f1_total = 0.0
        second_added_support = second_unnecessary = second_improved_f1 = 0
        query_novelty_attempts = query_novelty_hits = 0
        reflection_attempts = reflection_valid = reflection_agree_attempts = reflection_agree = 0
        reflection_required_steps = reflection_required_present = reflection_required_valid = 0
        reflection_action_attempts = reflection_action_hits = 0
        sup_full_attempts = sup_full_answer_hits = 0
        oracle_full_but_retrieved = 0
        oracle_action_steps = oracle_action_hits = 0
        oracle_full_steps = oracle_full_answer_hits = oracle_full_retrieve_hits = 0
        oracle_need_steps = oracle_need_retrieve_hits = oracle_need_answer_hits = 0
        answer_context_wrong = 0
        retrieval_total = 0.0

        for record in mode_records:
            outputs = _trajectory_outputs(record)
            lower_outputs = outputs.lower()
            has_control = any(marker.lower() in lower_outputs for marker in CONTROL_MARKERS)
            is_grip_record = record.get("raw_mode", record.get("mode")) == "grip"
            if is_grip_record:
                valid += int(has_control)
            retrieval_count = int(record.get("retrieval_count", 0))
            retrieval_total += retrieval_count
            gold_answers = record.get("gold_answers") or [record.get("answer", "")]
            retrieved_docs = [doc_by_id[doc_id] for doc_id in record.get("retrieved_doc_ids", []) if doc_id in doc_by_id]
            if (
                is_grip_record
                and doc_by_id
                and not exact_match(str(record.get("prediction", "")), gold_answers)
                and any(answer_in_docs(str(gold), retrieved_docs) for gold in gold_answers)
            ):
                answer_context_wrong += 1
            trigger += int(retrieval_count > 0)
            fallback += int(any("fallback" in str(step.get("mode", "")) for step in record.get("trajectory", [])))
            forced += int(any("forced" in str(step.get("mode", "")) for step in record.get("trajectory", [])))
            if is_grip_record and retrieval_count == 0 and _likely_needs_evidence(record):
                early_stop += 1

            example = example_by_id.get(record.get("id"), {})
            support_ids = set(example.get("supporting_doc_ids", []))
            for step in record.get("trajectory", []):
                output = str(step.get("output", ""))
                output_lower = output.lower()
                oracle = _reflection_oracle(
                    str((gold_answers or [""])[0]),
                    [str(doc_id) for doc_id in step.get("evidence_doc_ids", [])],
                    doc_by_id,
                    {str(doc_id) for doc_id in support_ids},
                )
                if is_grip_record and oracle is not None:
                    has_answer_action = "[answer]" in output_lower
                    has_retrieve_action = "[retrieve]" in output_lower
                    oracle_action_steps += 1
                    if oracle.get("support") == SUP_FULL:
                        oracle_full_steps += 1
                        oracle_full_answer_hits += int(has_answer_action)
                        oracle_full_retrieve_hits += int(has_retrieve_action)
                        oracle_action_hits += int(has_answer_action)
                    else:
                        oracle_need_steps += 1
                        oracle_need_retrieve_hits += int(has_retrieve_action)
                        oracle_need_answer_hits += int(has_answer_action)
                        oracle_action_hits += int(has_retrieve_action)
                any_reflection, reflection_is_valid, reflection_state = _reflection_state(output)
                if _requires_reflection_token(step, is_grip_record):
                    reflection_required_steps += 1
                    reflection_required_present += int(any_reflection)
                    reflection_required_valid += int(reflection_is_valid)
                if not any_reflection:
                    continue
                reflection_attempts += 1
                reflection_valid += int(reflection_is_valid)
                if reflection_is_valid:
                    reflection_action_attempts += 1
                    reflection_action_hits += int(_reflection_action_consistent(output, reflection_state))
                    if reflection_state.get("support") == SUP_FULL:
                        sup_full_attempts += 1
                        sup_full_answer_hits += int("[answer]" in output.lower())
                    if oracle is not None:
                        reflection_agree_attempts += 1
                        reflection_agree += int(all(reflection_state.get(group) == oracle[group] for group in oracle))
                        if oracle.get("support") == SUP_FULL and "[retrieve]" in output_lower:
                            oracle_full_but_retrieved += 1
            steps = _retrieval_steps(record)
            first_prf = (0.0, 0.0, 0.0)
            if steps:
                first_attempts += 1
                first_hits += int(_support_hit(steps[0]["doc_ids"], support_ids))
                first_prf = _support_prf_at_3(steps[0]["doc_ids"], {str(doc_id) for doc_id in support_ids})
                first_precision_total += first_prf[0]
                first_recall_total += first_prf[1]
                first_f1_total += first_prf[2]
            if len(steps) >= 2:
                second_attempts += 1
                second_hits += int(_support_hit(steps[1]["doc_ids"], support_ids))
                second_prf = _support_prf_at_3(steps[1]["doc_ids"], {str(doc_id) for doc_id in support_ids})
                second_precision_total += second_prf[0]
                second_recall_total += second_prf[1]
                second_f1_total += second_prf[2]
                second_delta_f1_total += second_prf[2] - first_prf[2]
                first_support = set(str(doc_id) for doc_id in steps[0]["doc_ids"][:3]) & {str(doc_id) for doc_id in support_ids}
                second_support = set(str(doc_id) for doc_id in steps[1]["doc_ids"][:3]) & {str(doc_id) for doc_id in support_ids}
                second_added_support += int(bool(second_support - first_support))
                second_unnecessary += int(bool(support_ids) and first_prf[1] >= 1.0)
                second_improved_f1 += int(second_prf[2] > first_prf[2])
                q0 = normalize_answer(steps[0].get("query", ""))
                q1 = normalize_answer(steps[1].get("query", ""))
                question = normalize_answer(record.get("question", ""))
                query_novelty_attempts += 1
                query_novelty_hits += int(bool(q1) and q1 != q0 and q1 != question)

        control_valid = pct(valid / n) if group_has_grip else None
        metrics[mode] = {
            "count": n,
            "control_token_valid_rate": control_valid,
            "retrieval_trigger_rate": pct(trigger / n),
            "fallback_rate": pct(fallback / n),
            "forced_answer_rate": pct(forced / n),
            "early_stop_proxy_rate": pct(early_stop / n) if group_has_grip else None,
            "avg_retrieval_count": round(retrieval_total / n, 4),
            "first_hop_support_hit_at_3": pct(first_hits / first_attempts) if first_attempts else None,
            "first_hop_attempts": first_attempts,
            "first_hop_support_precision_at_3": pct(first_precision_total / first_attempts) if first_attempts else None,
            "first_hop_support_recall_at_3": pct(first_recall_total / first_attempts) if first_attempts else None,
            "first_hop_support_f1_at_3": pct(first_f1_total / first_attempts) if first_attempts else None,
            "second_hop_support_hit_at_3": pct(second_hits / second_attempts) if second_attempts else None,
            "second_hop_attempts": second_attempts,
            "second_hop_support_precision_at_3": pct(second_precision_total / second_attempts) if second_attempts else None,
            "second_hop_support_recall_at_3": pct(second_recall_total / second_attempts) if second_attempts else None,
            "second_hop_support_f1_at_3": pct(second_f1_total / second_attempts) if second_attempts else None,
            "second_hop_delta_f1_at_3": pct(second_delta_f1_total / second_attempts) if second_attempts else None,
            "second_hop_added_support_rate": pct(second_added_support / second_attempts) if second_attempts else None,
            "second_hop_unnecessary_rate": pct(second_unnecessary / second_attempts) if second_attempts else None,
            "second_hop_improved_f1_rate": pct(second_improved_f1 / second_attempts) if second_attempts else None,
            "query_novelty_rate": pct(query_novelty_hits / query_novelty_attempts) if query_novelty_attempts else None,
            "query_novelty_attempts": query_novelty_attempts,
            "reflection_token_valid_rate": pct(reflection_required_valid / reflection_required_steps) if reflection_required_steps else None,
            "reflection_token_attempt_rate": pct(reflection_required_present / reflection_required_steps) if reflection_required_steps else None,
            "reflection_required_steps": reflection_required_steps,
            "reflection_attempts": reflection_attempts,
            "reflection_valid_attempts": reflection_valid,
            "reflection_weak_oracle_agreement_rate": pct(reflection_agree / reflection_agree_attempts) if reflection_agree_attempts else None,
            "reflection_weak_oracle_attempts": reflection_agree_attempts,
            "reflection_action_consistency_rate": pct(reflection_action_hits / reflection_action_attempts) if reflection_action_attempts else None,
            "reflection_action_attempts": reflection_action_attempts,
            "sup_full_answer_rate": pct(sup_full_answer_hits / sup_full_attempts) if sup_full_attempts else None,
            "sup_full_attempts": sup_full_attempts,
            "oracle_action_accuracy_rate": pct(oracle_action_hits / oracle_action_steps) if oracle_action_steps else None,
            "oracle_action_steps": oracle_action_steps if group_has_grip else None,
            "oracle_full_stop_rate": pct(oracle_full_answer_hits / oracle_full_steps) if oracle_full_steps else None,
            "oracle_full_overretrieve_rate": pct(oracle_full_retrieve_hits / oracle_full_steps) if oracle_full_steps else None,
            "oracle_full_steps": oracle_full_steps if group_has_grip else None,
            "oracle_need_retrieve_rate": pct(oracle_need_retrieve_hits / oracle_need_steps) if oracle_need_steps else None,
            "oracle_premature_answer_rate": pct(oracle_need_answer_hits / oracle_need_steps) if oracle_need_steps else None,
            "oracle_need_steps": oracle_need_steps if group_has_grip else None,
            "oracle_full_but_model_retrieved_count": oracle_full_but_retrieved if group_has_grip else None,
            "second_refine_count": second_attempts if group_has_grip else None,
            "answer_in_context_but_wrong_count": answer_context_wrong if group_has_grip else None,
            "answer_in_context_but_wrong_rate": pct(answer_context_wrong / n) if group_has_grip else None,
        }
    return metrics


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_process_markdown_table(metrics: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "Mode",
        "N",
        "Ctrl Valid",
        "Trigger",
        "Fallback",
        "Forced",
        "Early Stop",
        "Avg Ret.",
        "1st Hit@3",
        "1st F1@3",
        "1st N",
        "2nd Hit@3",
        "2nd F1@3",
        "2nd DeltaF1",
        "2nd AddSup",
        "2nd Unnec",
        "2nd N",
        "Query Novel",
        "Refl Valid",
        "Refl Cover",
        "Refl Agree",
        "Refl Action",
        "SUPFull Ans",
        "Oracle Act",
        "Full Stop",
        "Full OverRet",
        "Need Ret",
        "Prem Ans",
        "OracleFull Ret",
        "CtxAns Wrong",
    ]
    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    display_modes = ["direct", "single_rag", "two_hop_rag", "oracle_rag", "grip"]
    display_modes.extend(mode for mode in metrics if mode not in display_modes)
    for mode in display_modes:
        if mode not in metrics:
            continue
        item = metrics[mode]
        rows.append(
            "| "
            + " | ".join(
                [
                    mode,
                    _fmt_metric(item["count"]),
                    _fmt_metric(item["control_token_valid_rate"]),
                    _fmt_metric(item["retrieval_trigger_rate"]),
                    _fmt_metric(item["fallback_rate"]),
                    _fmt_metric(item["forced_answer_rate"]),
                    _fmt_metric(item["early_stop_proxy_rate"]),
                    _fmt_metric(item["avg_retrieval_count"]),
                    _fmt_metric(item["first_hop_support_hit_at_3"]),
                    _fmt_metric(item.get("first_hop_support_f1_at_3")),
                    _fmt_metric(item["first_hop_attempts"]),
                    _fmt_metric(item["second_hop_support_hit_at_3"]),
                    _fmt_metric(item.get("second_hop_support_f1_at_3")),
                    _fmt_metric(item.get("second_hop_delta_f1_at_3")),
                    _fmt_metric(item.get("second_hop_added_support_rate")),
                    _fmt_metric(item.get("second_hop_unnecessary_rate")),
                    _fmt_metric(item["second_hop_attempts"]),
                    _fmt_metric(item["query_novelty_rate"]),
                    _fmt_metric(item.get("reflection_token_valid_rate")),
                    _fmt_metric(item.get("reflection_token_attempt_rate")),
                    _fmt_metric(item.get("reflection_weak_oracle_agreement_rate")),
                    _fmt_metric(item.get("reflection_action_consistency_rate")),
                    _fmt_metric(item.get("sup_full_answer_rate")),
                    _fmt_metric(item.get("oracle_action_accuracy_rate")),
                    _fmt_metric(item.get("oracle_full_stop_rate")),
                    _fmt_metric(item.get("oracle_full_overretrieve_rate")),
                    _fmt_metric(item.get("oracle_need_retrieve_rate")),
                    _fmt_metric(item.get("oracle_premature_answer_rate")),
                    _fmt_metric(item.get("oracle_full_but_model_retrieved_count")),
                    _fmt_metric(item.get("answer_in_context_but_wrong_count")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_markdown_table(metrics: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "Mode",
        "N",
        "EM",
        "Token F1",
        "ROUGE-L",
        "AvgScore",
        "Avg Ret.",
        "Ans Hit@3",
    ]
    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    display_modes = ["direct", "single_rag", "two_hop_rag", "oracle_rag", "grip"]
    display_modes.extend(mode for mode in metrics if mode not in display_modes)
    for mode in display_modes:
        if mode not in metrics:
            continue
        item = metrics[mode]
        rows.append(
            "| "
            + " | ".join(
                [
                    mode,
                    str(item["count"]),
                    f'{item["em"]:.2f}',
                    f'{item["token_f1"]:.2f}',
                    f'{item["rouge_l"]:.2f}',
                    f'{item["avg_score"]:.2f}',
                    f'{item["avg_retrieval_count"]:.2f}',
                    f'{item["answer_in_context_hit_at_3"]:.2f}',
                ]
            )
            + " |"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def evaluate_prediction_files(
    config: dict[str, Any],
    prediction_paths: list[str | Path] | None = None,
    data_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    data_paths = data_paths or build_dataset(config)
    pred_dir = Path(config.get("inference", {}).get("output_dir", Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "predictions"))
    if prediction_paths is None:
        prediction_paths = sorted(pred_dir.glob("*.jsonl"))
    records: list[dict[str, Any]] = []
    for path in prediction_paths:
        records.extend(read_jsonl(path))
    corpus_docs = read_jsonl(data_paths["corpus"])
    examples = read_jsonl(data_paths["eval_examples"])
    metrics = evaluate_records(records, corpus_docs)
    process_metrics = evaluate_process_records(records, examples, corpus_docs)
    eval_dir = Path(config.get("evaluation", {}).get("output_dir", Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "eval"))
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_json(eval_dir / "metrics.json", metrics)
    write_markdown_table(metrics, eval_dir / "metrics.md")
    write_json(eval_dir / "process_metrics.json", process_metrics)
    write_process_markdown_table(process_metrics, eval_dir / "process_metrics.md")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GRIP-Lite predictions.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--pred", nargs="*", default=None, help="Prediction JSONL files. Defaults to all files in prediction dir.")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data_paths = build_dataset(config, force=args.force_data, force_toy=args.toy)
    metrics = evaluate_prediction_files(config, prediction_paths=args.pred, data_paths=data_paths)
    print(metrics)


if __name__ == "__main__":
    main()
