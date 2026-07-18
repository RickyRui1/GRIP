"""Create a readable case-study document from prediction trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grip_lite.utils import exact_match, read_jsonl, token_f1


def _load_by_id(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in read_jsonl(path)}


def _snippet(text: str, limit: int = 360) -> str:
    text = " ".join(str(text).split())
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    text = text.replace("鈥?", "-").replace("伪", "a").replace("螝", "K")
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _format_trajectory(row: dict, doc_by_id: dict[str, dict]) -> str:
    lines: list[str] = []
    for step in row.get("trajectory", []):
        mode = step.get("mode", "")
        query = step.get("query")
        output = step.get("output")
        lines.append(f"- mode: `{mode}`")
        if query:
            lines.append(f"  query: `{query}`")
        if output:
            lines.append(f"  output: `{_snippet(output, 260)}`")
        doc_ids = step.get("retrieved_doc_ids") or step.get("doc_ids") or []
        for idx, doc_id in enumerate(doc_ids[:3], start=1):
            doc = doc_by_id.get(doc_id)
            if doc:
                lines.append(f"  evidence {idx}: **{doc.get('title', doc_id)}** - {_snippet(doc.get('text', ''), 260)}")
    return "\n".join(lines) if lines else "- no trajectory"


def _score(row: dict) -> tuple[float, float]:
    gold = row.get("gold_answers") or []
    return exact_match(row.get("prediction", ""), gold), token_f1(row.get("prediction", ""), gold)


def _format_score(row: dict) -> str:
    em, f1 = _score(row)
    return f"EM={em:.2f}, F1={f1:.2f}, ret={row.get('retrieval_count', 0)}"


def _choose_cases(grip_rows: list[dict], single_by_id: dict[str, dict]) -> list[tuple[str, dict]]:
    cases: list[tuple[str, dict]] = []
    for row in grip_rows:
        single = single_by_id.get(row["id"])
        if not single:
            continue
        grip_em, _ = _score(row)
        single_em, _ = _score(single)
        if grip_em > single_em:
            cases.append(("GRIP-Lite success where SingleRAG fails", row))
            break
    if not cases:
        best = max(grip_rows, key=lambda row: _score(row)[1], default=None)
        if best:
            cases.append(("Best available GRIP-Lite answer case", best))

    triggered = next((row for row in grip_rows if int(row.get("retrieval_count", 0)) > 0), None)
    if triggered and all(existing["id"] != triggered["id"] for _, existing in cases):
        cases.append(("Retrieval-triggered trajectory", triggered))

    failure = next((row for row in grip_rows if _score(row)[0] == 0.0 and _score(row)[1] < 0.2), None)
    if failure and all(existing["id"] != failure["id"] for _, existing in cases):
        cases.append(("Failure case and limitation", failure))
    return cases[:3]


def _choose_preferred(candidates: list[dict], preferred_ids: list[str]) -> dict | None:
    by_id = {row["id"]: row for row in candidates}
    for preferred_id in preferred_ids:
        if preferred_id in by_id:
            return by_id[preferred_id]
    return candidates[0] if candidates else None


def _choose_focus_cases(old_rows: dict[str, dict], new_rows: dict[str, dict]) -> list[tuple[str, dict, str]]:
    fixed_early: list[dict] = []
    second_hop: list[dict] = []
    retrieval_failure: list[dict] = []
    for row in new_rows.values():
        old = old_rows.get(row["id"])
        if not old:
            continue
        old_em, _ = _score(old)
        new_em, new_f1 = _score(row)
        if old.get("retrieval_count", 0) == 0 and old_em == 0.0 and new_em == 1.0:
            fixed_early.append(row)
        if int(row.get("retrieval_count", 0)) >= 2:
            second_hop.append(row)
        if int(row.get("retrieval_count", 0)) > 0 and new_em == 0.0 and new_f1 < 0.25:
            retrieval_failure.append(row)

    cases: list[tuple[str, dict, str]] = []
    fixed = _choose_preferred(
        fixed_early,
        [
            "5a7133565542994082a3e65c",
            "5ade66e1554299728e26c713",
            "5ae17cd055429901ffe4aea3",
        ],
    )
    if fixed:
        cases.append(
            (
                "SFT100 fixes an early-stop error",
                fixed,
                "Old GRIP answered from model memory without retrieval. SFT100 forces a first retrieval, finds useful evidence, and returns the short gold answer.",
            )
        )

    hop = _choose_preferred(second_hop, ["5a8704f8554299211dda2ba4"])
    if hop:
        cases.append(
            (
                "Rare two-hop trajectory after SFT100",
                hop,
                "The new model performs two retrievals and answers correctly, so it is useful for showing the loop. However, the second query is still noisy, so this should be presented as a rare two-hop trajectory, not as proof of stable query reformulation.",
            )
        )

    failure = _choose_preferred(
        retrieval_failure,
        [
            "5add1d575542992c1e3a2540",
            "5ac55ea55542993e66e82377",
            "5ac3a76e554299741d48a2be",
        ],
    )
    if failure:
        cases.append(
            (
                "Retrieval triggered but answer extraction still fails",
                failure,
                "The new model retrieves instead of early-stopping, but the final answer is still wrong. This shows the remaining bottleneck is not only retrieval control; evidence reading and answer extraction are also weak.",
            )
        )
    return cases


def _format_focus_case(
    title: str,
    row: dict,
    note: str,
    old_by_id: dict[str, dict],
    new2_by_id: dict[str, dict],
    example_by_id: dict[str, dict],
    doc_by_id: dict[str, dict],
) -> list[str]:
    old = old_by_id.get(row["id"], {})
    new2 = new2_by_id.get(row["id"], {})
    example = example_by_id.get(row["id"], {})
    support_titles = example.get("supporting_titles", [])
    return [
        f"## {title}",
        "",
        f"- id: `{row['id']}`",
        f"- question: {row.get('question', '')}",
        f"- gold: {', '.join(row.get('gold_answers', []))}",
        f"- supporting titles: {', '.join(support_titles) if support_titles else '-'}",
        f"- old_grip_maxret2: `{_snippet(old.get('prediction', ''), 220)}` ({_format_score(old) if old else 'missing'})",
        f"- new_grip_maxret2: `{_snippet(new2.get('prediction', ''), 220)}` ({_format_score(new2) if new2 else 'missing'})",
        f"- new_grip_maxret3: `{_snippet(row.get('prediction', ''), 220)}` ({_format_score(row)})",
        "",
        "### Old GRIP Trajectory",
        "",
        _format_trajectory(old, doc_by_id) if old else "- missing",
        "",
        "### New GRIP MaxRet3 Trajectory",
        "",
        _format_trajectory(row, doc_by_id),
        "",
        "### Reading",
        "",
        note,
        "",
    ]


def _write_focus_case_study(args: argparse.Namespace) -> bool:
    focus_root = Path(args.focus_root)
    old_path = focus_root / "old_grip_maxret2" / "predictions" / "grip.jsonl"
    new2_path = focus_root / "new_grip_maxret2" / "predictions" / "grip.jsonl"
    new3_path = focus_root / "new_grip_maxret3" / "predictions" / "grip.jsonl"
    if not (old_path.exists() and new2_path.exists() and new3_path.exists()):
        return False

    old_by_id = _load_by_id(old_path)
    new2_by_id = _load_by_id(new2_path)
    new3_by_id = _load_by_id(new3_path)
    doc_by_id = {doc["id"]: doc for doc in read_jsonl(args.corpus)}
    example_by_id = _load_by_id(Path(args.eval_examples))
    cases = _choose_focus_cases(old_by_id, new3_by_id)

    parts = [
        "# GRIP-Lite Case Study",
        "",
        "This version focuses on the latest SFT100 + cleaned-query experiment. It compares the old quick adapter with the new SFT100 adapter and is intended for presentation and error analysis.",
        "",
        "## Why These Cases",
        "",
        "- Case 1 shows the main improvement: early-stop errors are reduced after full SFT100 training.",
        "- Case 2 shows that two-hop retrieval can happen, but it is still rare.",
        "- Case 3 shows the remaining limitation: retrieval control can improve while answer extraction remains wrong.",
        "",
    ]
    for title, row, note in cases:
        parts.extend(_format_focus_case(title, row, note, old_by_id, new2_by_id, example_by_id, doc_by_id))
    Path(args.output).write_text("\n".join(parts), encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CASE_STUDY.md from GRIP-Lite predictions.")
    parser.add_argument("--prediction-dir", default="runs/grip_lite_qwen25_1_5b/predictions")
    parser.add_argument("--focus-root", default="runs/grip_lite_qwen25_1_5b_sft100/focused_eval")
    parser.add_argument("--corpus", default="data/grip_lite/corpus.jsonl")
    parser.add_argument("--eval-examples", default="data/grip_lite/eval_examples.jsonl")
    parser.add_argument("--output", default="CASE_STUDY.md")
    args = parser.parse_args()

    if _write_focus_case_study(args):
        print(f"Case study: {args.output}")
        return

    pred_dir = Path(args.prediction_dir)
    grip_rows = read_jsonl(pred_dir / "grip.jsonl")
    single_by_id = _load_by_id(pred_dir / "single_rag.jsonl")
    direct_by_id = _load_by_id(pred_dir / "direct.jsonl")
    doc_by_id = {doc["id"]: doc for doc in read_jsonl(args.corpus)}
    cases = _choose_cases(grip_rows, single_by_id)

    parts = [
        "# GRIP-Lite Case Study",
        "",
        "This file is generated from prediction trajectories. It is intended for presentation and error analysis, not as a cherry-picked proof of general performance.",
        "",
    ]
    for title, row in cases:
        single = single_by_id.get(row["id"], {})
        direct = direct_by_id.get(row["id"], {})
        grip_em, grip_f1 = _score(row)
        single_em, single_f1 = _score(single) if single else (0.0, 0.0)
        parts.extend(
            [
                f"## {title}",
                "",
                f"- id: `{row['id']}`",
                f"- question: {row.get('question', '')}",
                f"- gold: {', '.join(row.get('gold_answers', []))}",
                f"- Direct prediction: `{direct.get('prediction', '')}`",
                f"- SingleRAG prediction: `{single.get('prediction', '')}`",
                f"- GRIP-Lite prediction: `{row.get('prediction', '')}`",
                f"- GRIP EM/F1: {grip_em:.2f} / {grip_f1:.2f}",
                f"- SingleRAG EM/F1: {single_em:.2f} / {single_f1:.2f}",
                f"- GRIP retrieval_count: {row.get('retrieval_count', 0)}",
                "",
                "### GRIP-Lite Trajectory",
                "",
                _format_trajectory(row, doc_by_id),
                "",
                "### Reading",
                "",
                "This case should be read together with process metrics. A correct final answer does not by itself prove stronger retrieval planning; the trajectory and retrieved evidence show whether the improvement came from dynamic retrieval, answer formatting, or stopping behavior.",
                "",
            ]
        )
    Path(args.output).write_text("\n".join(parts), encoding="utf-8")
    print(f"Case study: {args.output}")


if __name__ == "__main__":
    main()
