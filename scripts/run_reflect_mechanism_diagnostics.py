from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.constants import (
    REL_NOISY,
    REL_RELEVANT,
    REL_TOKENS,
    SUP_FULL,
    SUP_NONE,
    SUP_PARTIAL,
    SUPPORT_TOKENS,
    build_reflect_control_prompt,
)
from grip_lite.evaluate import evaluate_process_records, evaluate_records
from grip_lite.infer import Generator, _record_prediction, predict_grip
from grip_lite.retrieval import BM25Retriever
from grip_lite.utils import answer_in_docs, exact_match, load_config, read_jsonl, set_seed, write_json, write_jsonl


OUT_DIR = ROOT / "runs" / "reflect_mechanism_diagnostics"
A0_RUN = ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_faithful_lite_sft220"
A5_RUN = ROOT / "runs" / "grip_lite_qwen25_1_5b_paper_reflect_lite_v8_abcd_reflect_sft220"
A0_DATA = ROOT / "data" / "grip_lite_paper_faithful_lite"
A5_DATA = ROOT / "data" / "grip_lite_paper_reflect_lite_v8_abcd_reflect"


SUMMARY_FIELDS = [
    "setting",
    "mode",
    "em",
    "f1",
    "avg_score",
    "ans_hit_at_3",
    "avg_retrievals",
    "forced",
    "first_f1_at_3",
    "second_f1_at_3",
    "second_added_support_rate",
    "second_n",
    "oracle_action_accuracy",
    "oracle_full_stop",
    "oracle_full_overretrieve",
    "oracle_need_retrieve",
    "oracle_premature_answer",
    "ctx_answer_wrong",
]


def _data_paths(data_dir: Path) -> dict[str, str]:
    return {
        "corpus": str(data_dir / "corpus.jsonl"),
        "eval_examples": str(data_dir / "eval_examples.jsonl"),
        "train_sft": str(data_dir / "train_sft.jsonl"),
        "report": str(data_dir / "data_report.json"),
    }


def _load_records(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def _copy_prediction(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _ensure_a5_normal() -> Path:
    pred_dir = OUT_DIR / "a5_normal" / "predictions"
    _copy_prediction(A5_RUN / "predictions" / "grip.jsonl", pred_dir / "grip.jsonl")
    return pred_dir / "grip.jsonl"


def _run_a5_no_reflect(force: bool = False, max_examples: int = 100) -> Path:
    output_root = OUT_DIR / "a5_no_reflect_prompt"
    pred_path = output_root / "predictions" / "grip.jsonl"
    if force and pred_path.exists():
        pred_path.unlink()
    existing = _load_records(pred_path)
    if pred_path.exists() and not force and len(existing) >= max_examples:
        print(f"[diag] reuse {pred_path}")
        return pred_path

    config = load_config(A5_RUN / "resolved_config.yaml")
    set_seed(int(config.get("seed", 42)))
    config.setdefault("inference", {})["use_reflection_tokens"] = False
    config["inference"]["output_dir"] = str(output_root / "predictions")
    config.setdefault("data", {})["sft_mode"] = "paper_reflect_lite_no_reflect"
    config.setdefault("retrieval", {})["max_retrievals"] = 3
    config.setdefault("evaluation", {})["output_dir"] = str(output_root / "eval")
    config.setdefault("training", {})["output_dir"] = str(A5_RUN)
    (output_root / "predictions").mkdir(parents=True, exist_ok=True)
    write_json(output_root / "counterfactual_config.json", config)

    data_paths = _data_paths(A5_DATA)
    retriever = BM25Retriever.from_jsonl(data_paths["corpus"])
    examples = read_jsonl(data_paths["eval_examples"])[:max_examples]
    done_ids = {str(row.get("id")) for row in existing}
    generator = Generator(config, adapter_dir=str(A5_RUN / "adapter"))
    top_k = int(config.get("retrieval", {}).get("top_k", 3))
    max_retrievals = int(config.get("retrieval", {}).get("max_retrievals", 3))

    with pred_path.open("a", encoding="utf-8") as f:
        for idx, example in enumerate(examples, start=1):
            if str(example["id"]) in done_ids:
                continue
            prediction, trajectory, retrieval_count, doc_ids = predict_grip(
                generator,
                retriever,
                example["question"],
                top_k,
                max_retrievals,
                use_reflection_prompt=False,
            )
            record = _record_prediction(example, "grip", prediction, trajectory, retrieval_count, doc_ids)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if idx % 5 == 0:
                print(f"[diag] a5_no_reflect_prompt grip: {idx}/{len(examples)}")
    del generator
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return pred_path


def _metric_row(setting: str, mode: str, records: list[dict[str, Any]], data_dir: Path) -> dict[str, Any]:
    corpus = read_jsonl(data_dir / "corpus.jsonl")
    examples = read_jsonl(data_dir / "eval_examples.jsonl")[: len(records)]
    metrics = evaluate_records(records, corpus).get(mode, {})
    process = evaluate_process_records(records, examples, corpus).get(mode, {})
    return {
        "setting": setting,
        "mode": mode,
        "em": metrics.get("em"),
        "f1": metrics.get("token_f1"),
        "avg_score": metrics.get("avg_score"),
        "ans_hit_at_3": metrics.get("answer_in_context_hit_at_3"),
        "avg_retrievals": metrics.get("avg_retrieval_count"),
        "forced": process.get("forced_answer_rate"),
        "first_f1_at_3": process.get("first_hop_support_f1_at_3"),
        "second_f1_at_3": process.get("second_hop_support_f1_at_3"),
        "second_added_support_rate": process.get("second_hop_added_support_rate"),
        "second_n": process.get("second_hop_attempts"),
        "oracle_action_accuracy": process.get("oracle_action_accuracy_rate"),
        "oracle_full_stop": process.get("oracle_full_stop_rate"),
        "oracle_full_overretrieve": process.get("oracle_full_overretrieve_rate"),
        "oracle_need_retrieve": process.get("oracle_need_retrieve_rate"),
        "oracle_premature_answer": process.get("oracle_premature_answer_rate"),
        "ctx_answer_wrong": process.get("answer_in_context_but_wrong_count"),
    }


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _write_summary(rows: list[dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "summary_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT_DIR / "summary_metrics.json", rows)

    display = [[row.get(field) for field in SUMMARY_FIELDS] for row in rows]
    by_name = {row["setting"]: row for row in rows}
    a5 = by_name.get("A5 normal", {})
    no_reflect = by_name.get("A5 no-reflect prompt", {})
    delta = None
    if a5.get("avg_score") is not None and no_reflect.get("avg_score") is not None:
        delta = float(a5["avg_score"]) - float(no_reflect["avg_score"])
    conclusion = (
        f"A5 normal 比 no-reflect prompt 高 `{delta:.2f}` AvgScore，说明 inference-time reflect prompt/token scaffold 参与了推理行为。"
        if delta is not None and delta >= 1.0
        else "A5 normal 与 no-reflect prompt 接近，说明收益更可能主要来自训练数据/teacher planning/scaffold 整体，而不是单独来自 inference-time reflect prompt。"
    )
    md = [
        "# Self-RAG Mechanism Diagnostics",
        "",
        "## Summary Metrics",
        "",
        _table(SUMMARY_FIELDS, display),
        "",
        "## Counterfactual Prompt Conclusion",
        "",
        conclusion,
        "",
    ]
    (OUT_DIR / "summary_metrics.md").write_text("\n".join(md), encoding="utf-8")


def _docs_for_ids(doc_by_id: dict[str, dict[str, Any]], ids: list[str]) -> list[dict[str, Any]]:
    return [doc_by_id[doc_id] for doc_id in ids if doc_id in doc_by_id]


def _argmax(probs: dict[str, float | None]) -> str:
    clean = {key: value for key, value in probs.items() if value is not None}
    return max(clean.items(), key=lambda item: item[1])[0] if clean else ""


def _avg(values: list[float]) -> float | None:
    return round(mean(values), 6) if values else None


def _calibration_items(max_per_bucket: int = 40) -> list[dict[str, Any]]:
    examples = read_jsonl(A5_DATA / "eval_examples.jsonl")[:100]
    docs = read_jsonl(A5_DATA / "corpus.jsonl")
    doc_by_id = {doc["id"]: doc for doc in docs}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        answer = str((example.get("gold_answers") or [example.get("answer", "")])[0])
        support_ids = [str(doc_id) for doc_id in example.get("supporting_doc_ids", [])]
        support_docs = _docs_for_ids(doc_by_id, support_ids)
        if support_docs and any(answer_in_docs(answer, [doc]) for doc in support_docs):
            buckets["full"].append(
                {
                    "id": example["id"],
                    "question": example["question"],
                    "docs": support_docs,
                    "gold_rel": REL_RELEVANT,
                    "gold_sup": SUP_FULL,
                }
            )
        partial_docs = [doc for doc in support_docs if not answer_in_docs(answer, [doc])]
        if partial_docs:
            buckets["partial"].append(
                {
                    "id": example["id"],
                    "question": example["question"],
                    "docs": partial_docs[:1],
                    "gold_rel": REL_RELEVANT,
                    "gold_sup": SUP_PARTIAL,
                }
            )
        distractor_docs = [
            doc_by_id[doc_id]
            for doc_id in example.get("context_doc_ids", [])
            if doc_id in doc_by_id
            and doc_id not in support_ids
            and not answer_in_docs(answer, [doc_by_id[doc_id]])
        ][:3]
        if distractor_docs:
            buckets["none"].append(
                {
                    "id": example["id"],
                    "question": example["question"],
                    "docs": distractor_docs,
                    "gold_rel": REL_NOISY,
                    "gold_sup": SUP_NONE,
                }
            )
    selected: list[dict[str, Any]] = []
    for bucket in ("full", "partial", "none"):
        selected.extend(buckets[bucket][:max_per_bucket])
    return selected


def _write_reflection_calibration() -> None:
    output_dir = OUT_DIR / "reflection_calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(A5_RUN / "resolved_config.yaml")
    config.setdefault("inference", {})["max_input_tokens"] = min(int(config.get("inference", {}).get("max_input_tokens", 1536)), 1024)
    generator = Generator(config, adapter_dir=str(A5_RUN / "adapter"))

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(_calibration_items(max_per_bucket=10), start=1):
        prompt = build_reflect_control_prompt(item["question"], item["docs"]).rstrip() + "\n"
        rel_probs = generator.next_token_probabilities(prompt, list(REL_TOKENS))
        sup_probs = generator.next_token_probabilities(prompt + item["gold_rel"] + " ", list(SUPPORT_TOKENS))
        rows.append(
            {
                "id": item["id"],
                "gold_rel": item["gold_rel"],
                "gold_sup": item["gold_sup"],
                "pred_rel": _argmax(rel_probs),
                "pred_sup": _argmax(sup_probs),
                "p_rel_relevant": rel_probs.get(REL_RELEVANT),
                "p_rel_noisy": rel_probs.get(REL_NOISY),
                "p_sup_full": sup_probs.get(SUP_FULL),
                "p_sup_partial": sup_probs.get(SUP_PARTIAL),
                "p_sup_none": sup_probs.get(SUP_NONE),
            }
        )
        if idx % 5 == 0:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    with (output_dir / "reflection_calibration.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    write_json(output_dir / "reflection_calibration.json", rows)

    rel_acc = [1.0 if row["gold_rel"] == row["pred_rel"] else 0.0 for row in rows]
    sup_acc = [1.0 if row["gold_sup"] == row["pred_sup"] else 0.0 for row in rows]
    bucket_rows = []
    for token in (SUP_FULL, SUP_PARTIAL, SUP_NONE):
        bucket = [row for row in rows if row["gold_sup"] == token]
        bucket_rows.append(
            [
                token,
                len(bucket),
                _avg([float(row["p_sup_full"] or 0.0) for row in bucket]),
                _avg([float(row["p_sup_partial"] or 0.0) for row in bucket]),
                _avg([float(row["p_sup_none"] or 0.0) for row in bucket]),
                _avg([1.0 if row["pred_sup"] == row["gold_sup"] else 0.0 for row in bucket]),
            ]
        )
    sup_accuracy = _avg(sup_acc) or 0.0
    conclusion = (
        "SUP 概率有一定区分度，可作为 evidence-state 诊断信号，但仍不建议直接做 runtime rerank。"
        if sup_accuracy >= 0.6
        else "SUP 概率区分度较弱，不适合直接做 runtime rerank；当前更适合作为训练/生成 scaffold。"
    )
    md = [
        "# Reflection Probability Calibration",
        "",
        f"- Records: `{len(rows)}`",
        f"- REL accuracy: `{_fmt(_avg(rel_acc))}`",
        f"- SUP accuracy: `{_fmt(sup_accuracy)}`",
        "",
        _table(["Gold SUP", "N", "P(SUP_FULL)", "P(SUP_PARTIAL)", "P(SUP_NONE)", "SUP Acc"], bucket_rows),
        "",
        conclusion,
        "",
    ]
    (output_dir / "reflection_calibration.md").write_text("\n".join(md), encoding="utf-8")


def _support_titles(example: dict[str, Any]) -> set[str]:
    return {str(title) for title in example.get("supporting_titles", [])}


def _step_doc_titles(step: dict[str, Any], doc_by_id: dict[str, dict[str, Any]]) -> list[str]:
    return [str(doc_by_id[doc_id].get("title", doc_id)) for doc_id in step.get("retrieved_doc_ids", []) if doc_id in doc_by_id]


def _step_support_count(step: dict[str, Any], support_ids: set[str]) -> int:
    return len(set(str(doc_id) for doc_id in step.get("retrieved_doc_ids", [])[:3]) & support_ids)


def _has_second_added_support(record: dict[str, Any], support_ids: set[str]) -> bool:
    steps = [step for step in record.get("trajectory", []) if step.get("retrieved_doc_ids")]
    if len(steps) < 2:
        return False
    first = set(str(doc_id) for doc_id in steps[0].get("retrieved_doc_ids", [])[:3]) & support_ids
    second = set(str(doc_id) for doc_id in steps[1].get("retrieved_doc_ids", [])[:3]) & support_ids
    return bool(second - first)


def _answer_in_retrieved(record: dict[str, Any], answer: str, doc_by_id: dict[str, dict[str, Any]]) -> bool:
    docs = _docs_for_ids(doc_by_id, [str(doc_id) for doc_id in record.get("retrieved_doc_ids", [])])
    return answer_in_docs(answer, docs)


def _format_trajectory(record: dict[str, Any], doc_by_id: dict[str, dict[str, Any]], support_ids: set[str]) -> list[str]:
    lines: list[str] = []
    for step in record.get("trajectory", []):
        output = " ".join(str(step.get("output", "")).split())
        query = str(step.get("query", ""))
        titles = _step_doc_titles(step, doc_by_id)
        hit = _step_support_count(step, support_ids)
        if query or titles:
            lines.append(f"- step {step.get('step')}: query=`{query}` support_hit={hit} docs={titles}")
        if output:
            lines.append(f"  output: `{output[:240]}`")
    return lines or ["- no trajectory"]


def _write_case_study() -> None:
    a0_records = {row["id"]: row for row in read_jsonl(A0_RUN / "predictions" / "grip.jsonl")}
    a5_records = {row["id"]: row for row in read_jsonl(A5_RUN / "predictions" / "grip.jsonl")}
    examples = {row["id"]: row for row in read_jsonl(A5_DATA / "eval_examples.jsonl")[:100]}
    docs = read_jsonl(A5_DATA / "corpus.jsonl")
    doc_by_id = {doc["id"]: doc for doc in docs}

    buckets: dict[str, list[str]] = defaultdict(list)
    for ex_id, example in examples.items():
        if ex_id not in a0_records or ex_id not in a5_records:
            continue
        answer = str((example.get("gold_answers") or [example.get("answer", "")])[0])
        support_ids = {str(doc_id) for doc_id in example.get("supporting_doc_ids", [])}
        a0 = a0_records[ex_id]
        a5 = a5_records[ex_id]
        a0_ok = bool(exact_match(str(a0.get("prediction", "")), [answer]))
        a5_ok = bool(exact_match(str(a5.get("prediction", "")), [answer]))
        if a5_ok and not a0_ok and _has_second_added_support(a5, support_ids):
            buckets["有效二跳成功"].append(ex_id)
        if a5_ok and not a0_ok:
            buckets["最终答案改善"].append(ex_id)
        if not a5_ok and _answer_in_retrieved(a5, answer, doc_by_id):
            buckets["answer-in-context-but-wrong"].append(ex_id)
        for step in a5.get("trajectory", []):
            if "[RETRIEVE]" in str(step.get("output", "")) and step.get("evidence_doc_ids"):
                evidence_ids = set(str(doc_id) for doc_id in step.get("evidence_doc_ids", []))
                if evidence_ids & support_ids:
                    support_docs = _docs_for_ids(doc_by_id, list(evidence_ids & support_ids))
                    if any(answer_in_docs(answer, [doc]) for doc in support_docs):
                        buckets["over-retrieve 失败"].append(ex_id)
                        break
        if a5.get("retrieval_count", 0) >= 2:
            steps = [step for step in a5.get("trajectory", []) if step.get("retrieved_doc_ids")]
            if steps and _step_support_count(steps[-1], support_ids) == 0:
                buckets["query drift"].append(ex_id)

    selected: list[tuple[str, str]] = []
    for label in ("有效二跳成功", "最终答案改善", "answer-in-context-but-wrong", "over-retrieve 失败", "query drift"):
        for ex_id in buckets[label]:
            if ex_id not in [item[1] for item in selected]:
                selected.append((label, ex_id))
            if len([item for item in selected if item[0] == label]) >= 2:
                break
    for ex_id in examples:
        if len(selected) >= 12:
            break
        if ex_id not in [item[1] for item in selected]:
            selected.append(("补充样本", ex_id))

    lines = [
        "# Paired Reflect Case Study",
        "",
        "对比 A0 Main GRIP 与 A5 Reflect GRIP 的 eval100 轨迹。每个 case 标注机制类型、support overlap、REL/SUP 输出与最终答案。",
        "",
    ]
    for idx, (label, ex_id) in enumerate(selected[:12], start=1):
        example = examples[ex_id]
        answer = str((example.get("gold_answers") or [example.get("answer", "")])[0])
        support_ids = {str(doc_id) for doc_id in example.get("supporting_doc_ids", [])}
        a0 = a0_records[ex_id]
        a5 = a5_records[ex_id]
        lines.extend(
            [
                f"## {idx}. {label}",
                "",
                f"- ID: `{ex_id}`",
                f"- Question: {example.get('question')}",
                f"- Gold: `{answer}`",
                f"- Support titles: `{', '.join(sorted(_support_titles(example)))}`",
                f"- A0 prediction: `{a0.get('prediction')}`; retrievals: `{a0.get('retrieval_count')}`",
                f"- A5 prediction: `{a5.get('prediction')}`; retrievals: `{a5.get('retrieval_count')}`",
                "",
                "**A0 trajectory**",
                "",
                *_format_trajectory(a0, doc_by_id, support_ids),
                "",
                "**A5 trajectory**",
                "",
                *_format_trajectory(a5, doc_by_id, support_ids),
                "",
            ]
        )
    (ROOT / "PAIRED_REFLECT_CASE_STUDY_CN.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run no-train GRIP-Reflect mechanism diagnostics.")
    parser.add_argument("--force", action="store_true", help="Re-run A5 no-reflect predictions even if present.")
    parser.add_argument("--max-examples", type=int, default=100)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_a5_normal()
    no_reflect_pred = _run_a5_no_reflect(force=args.force, max_examples=args.max_examples)

    rows = [
        _metric_row("Direct", "direct", _load_records(A0_RUN / "predictions" / "direct.jsonl")[: args.max_examples], A0_DATA),
        _metric_row("SingleRAG", "single_rag", _load_records(A0_RUN / "predictions" / "single_rag.jsonl")[: args.max_examples], A0_DATA),
        _metric_row("A0 main", "grip", _load_records(A0_RUN / "predictions" / "grip.jsonl")[: args.max_examples], A0_DATA),
        _metric_row("A5 normal", "grip", _load_records(A5_RUN / "predictions" / "grip.jsonl")[: args.max_examples], A5_DATA),
        _metric_row("A5 no-reflect prompt", "grip", _load_records(no_reflect_pred), A5_DATA),
    ]
    _write_summary(rows)
    _write_reflection_calibration()
    _write_case_study()
    print(f"[diag] wrote {OUT_DIR}")
    print(f"[diag] wrote {ROOT / 'PAIRED_REFLECT_CASE_STUDY_CN.md'}")


if __name__ == "__main__":
    main()
