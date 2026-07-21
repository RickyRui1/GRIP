"""Dataset construction for the GRIP-Lite reproduction."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from .constants import ANSWER, INTERMEDIARY, RETRIEVE, SOLVED, build_control_prompt
from .utils import (
    answer_in_docs,
    ensure_dir,
    exact_match,
    load_config,
    normalize_answer,
    read_json,
    set_seed,
    token_f1,
    write_json,
    write_jsonl,
)

PAPER_FAITHFUL_MODE = "paper_faithful_lite"


def _flatten_sentences(sentences: Any) -> str:
    if sentences is None:
        return ""
    if isinstance(sentences, str):
        return sentences
    if isinstance(sentences, list):
        parts: list[str] = []
        for item in sentences:
            if isinstance(item, list):
                parts.append(_flatten_sentences(item))
            else:
                parts.append(str(item))
        return " ".join(part.strip() for part in parts if str(part).strip())
    return str(sentences)


def _extract_context(example: dict[str, Any]) -> list[tuple[str, str]]:
    context = example.get("context") or example.get("contexts") or []
    docs: list[tuple[str, str]] = []
    if isinstance(context, dict):
        titles = context.get("title") or context.get("titles") or []
        sentences = context.get("sentences") or context.get("sentence") or []
        for title, sent_list in zip(titles, sentences):
            docs.append((str(title), _flatten_sentences(sent_list)))
    elif isinstance(context, list):
        for item in context:
            if isinstance(item, dict):
                title = item.get("title") or item.get("name") or "Untitled"
                sentences = item.get("sentences") or item.get("text") or item.get("paragraph")
                docs.append((str(title), _flatten_sentences(sentences)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                docs.append((str(item[0]), _flatten_sentences(item[1])))
    return [(title, text) for title, text in docs if text.strip()]


def _extract_supporting_titles(example: dict[str, Any]) -> list[str]:
    facts = example.get("supporting_facts") or example.get("supporting_facts_v1") or []
    titles: list[str] = []
    if isinstance(facts, dict):
        raw_titles = facts.get("title") or facts.get("titles") or []
        titles = [str(title) for title in raw_titles]
    elif isinstance(facts, list):
        for item in facts:
            if isinstance(item, dict) and "title" in item:
                titles.append(str(item["title"]))
            elif isinstance(item, (list, tuple)) and item:
                titles.append(str(item[0]))
    seen: set[str] = set()
    deduped: list[str] = []
    for title in titles:
        key = title.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(title)
    return deduped


def _safe_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "sample"


def _example_id(example: dict[str, Any], fallback_idx: int) -> str:
    for key in ("id", "_id", "qid", "question_id"):
        if example.get(key):
            return _safe_id(str(example[key]))
    return f"sample_{fallback_idx:05d}"


def _make_record(example: dict[str, Any], idx: int, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample_id = _example_id(example, idx)
    question = str(example.get("question", "")).strip()
    answer = str(example.get("answer", "")).strip()
    context = _extract_context(example)
    supporting_titles = _extract_supporting_titles(example)
    support_keys = {title.lower() for title in supporting_titles}

    docs: list[dict[str, Any]] = []
    support_doc_ids: list[str] = []
    for doc_idx, (title, text) in enumerate(context):
        doc_id = f"{sample_id}::doc{doc_idx:02d}"
        is_supporting = title.lower() in support_keys
        doc = {
            "id": doc_id,
            "sample_id": sample_id,
            "title": title,
            "text": text,
            "is_supporting": is_supporting,
            "split": split,
        }
        docs.append(doc)
        if is_supporting:
            support_doc_ids.append(doc_id)

    if not support_doc_ids and docs:
        support_doc_ids = [docs[0]["id"]]

    record = {
        "id": sample_id,
        "question": question,
        "answer": answer,
        "gold_answers": [answer],
        "context_doc_ids": [doc["id"] for doc in docs],
        "supporting_doc_ids": support_doc_ids,
        "supporting_titles": supporting_titles,
        "level": example.get("level", ""),
        "type": example.get("type", ""),
        "split": split,
    }
    return record, docs


def _support_docs(example: dict[str, Any], doc_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [doc_by_id[doc_id] for doc_id in example.get("supporting_doc_ids", []) if doc_id in doc_by_id]


def _first_query(question: str) -> str:
    return question.strip().rstrip("?") + "?"


_QUESTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "why",
    "with",
}


def _question_focus(question: str, max_terms: int = 10) -> str:
    terms = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", question)
    focused = [term for term in terms if term.lower() not in _QUESTION_STOPWORDS]
    if not focused:
        focused = terms
    return " ".join(focused[:max_terms])


def _query_terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", str(text))


def _clean_teacher_query(text: str, answer: str = "", max_terms: int = 12) -> str:
    """Keep teacher queries short and prevent answer/evidence leakage."""
    text = re.sub(r"\[[A-Z_]+\]", " ", str(text))
    text = re.sub(r"<\|[^|]+?\|>", " ", text)
    text = text.splitlines()[0] if text.splitlines() else text
    text = re.sub(r"^(query|search query|refined query)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    text = text.strip(" \t\r\n\"'`.,;:")
    terms = _query_terms(text)
    if len(terms) < 4 or len(terms) > max_terms:
        return ""
    norm_answer = normalize_answer(answer)
    if norm_answer and norm_answer in normalize_answer(text):
        return ""
    return " ".join(terms)


def _refined_query(question: str, known_doc: dict[str, Any] | None, target_doc: dict[str, Any] | None = None) -> str:
    """Build a short second-hop query without copying evidence text into it."""
    focus = _question_focus(question)
    if target_doc:
        return " ".join(part for part in [str(target_doc.get("title", "")).strip(), focus] if part).strip()
    if known_doc:
        return " ".join(part for part in [str(known_doc.get("title", "")).strip(), focus] if part).strip()
    return _first_query(question)


def _trajectory_text(records: list[dict[str, str]]) -> str:
    return "\n".join(record["response"] for record in records)


class BackboneDirectAnswerer:
    """Direct-answer probe used to approximate GRIP Type-A/Type-B construction."""

    def __init__(self, model_name: str, max_new_tokens: int = 32, mock: bool = False):
        self.mock = mock
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.device = None
        if mock:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Backbone direct probing requires torch and transformers.") from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        device_map = {"": 0} if torch.cuda.is_available() else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            device_map=device_map,
        )
        if device_map is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device
        self.model.eval()

    def generate(self, question: str, answer: str, supports: list[dict[str, Any]]) -> str:
        if self.mock:
            if answer.lower() in {"yes", "no"} or normalize_answer(answer) in normalize_answer(question):
                return answer
            if supports:
                return f"The relevant evidence mentions {supports[0].get('title', '')}."
            return ""
        assert self.model is not None and self.tokenizer is not None and self.torch is not None
        prompt = (
            "Answer the question with the shortest correct answer.\n"
            "Return only the answer text.\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return _clean_direct_answer(self.tokenizer.decode(generated, skip_special_tokens=True))

    def close(self) -> None:
        try:
            if self.model is not None:
                del self.model
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        except Exception:
            pass


def _clean_direct_answer(text: str, max_words: int = 32) -> str:
    text = re.sub(r"\[[A-Z_]+\]", " ", str(text))
    text = re.sub(r"<\|[^|]+?\|>", " ", text)
    text = text.splitlines()[0] if text.splitlines() else text
    text = re.sub(r"^(answer|final answer)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    words = text.strip(" \t\r\n\"'`").split()
    return " ".join(words[:max_words]).strip(" \t\r\n\"'`.,;:")


def _clean_intermediary(text: str, fallback: str, max_words: int = 42) -> str:
    text = re.sub(r"\[[A-Z_]+\]", " ", str(text or ""))
    text = re.sub(r"<\|[^|]+?\|>", " ", text)
    text = " ".join(text.split())
    if not text:
        text = fallback
    words = text.split()
    text = " ".join(words[:max_words]).strip(" \t\r\n\"'`")
    if not text.endswith("."):
        text += "."
    return text


def _value_in_docs_or_titles(value: str, docs: list[dict[str, Any]], supports: list[dict[str, Any]]) -> bool:
    norm_value = normalize_answer(value)
    if not norm_value:
        return False
    haystacks = []
    for doc in docs + supports:
        haystacks.append(str(doc.get("title", "")))
        haystacks.append(str(doc.get("text", "")))
    return any(norm_value in normalize_answer(text) for text in haystacks)


def _content_terms(text: str) -> list[str]:
    return [
        term.lower()
        for term in _query_terms(text)
        if term.lower() not in _QUESTION_STOPWORDS and len(term) > 1
    ]


def _query_contains_bridge(query: str, bridge_entity: str) -> bool:
    norm_query = normalize_answer(query)
    norm_bridge = normalize_answer(bridge_entity)
    if not norm_query or not norm_bridge:
        return False
    if norm_bridge in norm_query:
        return True
    bridge_terms = _content_terms(bridge_entity)
    if not bridge_terms:
        return False
    query_terms = set(_content_terms(query))
    required = 1 if len(bridge_terms) == 1 else min(2, len(bridge_terms))
    return sum(1 for term in bridge_terms if term in query_terms) >= required


def _missing_target_valid(missing_target: str, bridge_entity: str) -> bool:
    norm_missing = normalize_answer(missing_target)
    norm_bridge = normalize_answer(bridge_entity)
    if not norm_missing:
        return False
    if norm_bridge and (norm_missing == norm_bridge or norm_missing in norm_bridge or norm_bridge in norm_missing):
        return False
    terms = _content_terms(missing_target)
    return 1 <= len(terms) <= 8


def _query_has_novel_terms(query: str, question: str, bridge_entity: str = "") -> bool:
    query_terms = set(_content_terms(query))
    known_terms = set(_content_terms(question)) | set(_content_terms(bridge_entity))
    return bool(query_terms - known_terms)


def _support_title_hit(text: str, supports: list[dict[str, Any]]) -> bool:
    norm_text = normalize_answer(text)
    if not norm_text:
        return False
    return any(normalize_answer(doc.get("title", "")) in norm_text for doc in supports if doc.get("title"))


def _type_b_query(question: str, partial_answer: str, supports: list[dict[str, Any]]) -> str:
    norm_partial = normalize_answer(partial_answer)
    known_doc = next((doc for doc in supports if normalize_answer(doc.get("title", "")) in norm_partial), None)
    target_doc = next((doc for doc in supports if doc is not known_doc), None)
    if known_doc or target_doc:
        return _refined_query(question, known_doc, target_doc)
    return _first_query(question)


def _type_b_intermediary(partial_answer: str) -> str:
    partial = _clean_direct_answer(partial_answer, max_words=18)
    if partial:
        state = f"The backbone answer suggests {partial}, but the question still needs evidence verification."
    else:
        state = "The backbone answer is incomplete, and the question still needs evidence verification."
    return _clean_intermediary(state, "The backbone answer is incomplete, and the question still needs evidence verification.", max_words=36)


def _rule_intermediary(question: str, first_docs: list[dict[str, Any]], target_doc: dict[str, Any] | None) -> str:
    known = str(first_docs[0].get("title", "the current evidence")).strip() if first_docs else "the current evidence"
    missing = str(target_doc.get("title", "")).strip() if target_doc else "the missing answer detail"
    if target_doc:
        return f"The current evidence identifies {known}, but the question still needs evidence about {missing}."
    focus = _question_focus(question, max_terms=6) or "the missing answer detail"
    return f"The current evidence is incomplete, and the question still needs {focus}."


def _answer_context(answer: str, docs: list[dict[str, Any]], window_chars: int = 220) -> str:
    norm_answer = normalize_answer(answer)
    if not norm_answer:
        return ""
    for doc in docs:
        text = " ".join(str(doc.get("text", "")).split())
        norm_text = normalize_answer(text)
        pos = norm_text.find(norm_answer)
        if pos >= 0:
            raw_pos = max(0, text.lower().find(str(answer).lower()))
            if raw_pos < 0:
                raw_pos = 0
            return text[max(0, raw_pos - window_chars // 2) : raw_pos + window_chars]
    return ""


def _support_hit(docs: list[dict[str, Any]], support_ids: set[str]) -> bool:
    return bool(support_ids & {doc.get("id") for doc in docs[:3]})


def _paper_state_label(answer: str, docs: list[dict[str, Any]], support_ids: set[str]) -> str:
    has_answer = answer_in_docs(answer, docs)
    has_support = _support_hit(docs, support_ids)
    if has_answer and has_support:
        return "sufficient"
    if has_answer or has_support:
        return "partial"
    return "insufficient"


def _score_query(
    query: str,
    retriever: Any,
    answer: str,
    support_ids: set[str],
    exclude_ids: set[str],
    top_k: int,
) -> tuple[float, list[dict[str, Any]]]:
    docs = retriever.retrieve(query, top_k=top_k, exclude_ids=exclude_ids) if query else []
    score = 0.0
    if answer_in_docs(answer, docs):
        score += 2.0
    if _support_hit(docs, support_ids):
        score += 1.0
    if docs:
        score += 0.1
    return score, docs


def _build_paper_faithful_lite_records(
    examples: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    top_k: int,
    deepseek_enabled: bool,
    deepseek_model: str,
    deepseek_base_url: str,
    deepseek_concurrency: int,
    deepseek_timeout: int,
    deepseek_retries: int,
    deepseek_mock: bool,
    teacher_max_records: int,
    deepseek_cache_path: str | Path | None,
    audit_records: list[dict[str, Any]] | None,
    direct_enabled: bool,
    direct_model: str,
    direct_mock: bool,
    direct_max_records: int,
    cover_f1_threshold: float,
    support_title_hint: bool,
) -> list[dict[str, Any]]:
    from .deepseek_teacher import DeepSeekTypeCTeacher, teacher_cache_key
    from .retrieval import BM25Retriever

    doc_by_id = {doc["id"]: doc for doc in docs}
    train_docs = [doc for doc in docs if str(doc.get("split", "train")) == "train"]
    retriever = BM25Retriever(train_docs or docs)
    sft_records: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    answerer: BackboneDirectAnswerer | None = None
    if direct_enabled:
        try:
            answerer = BackboneDirectAnswerer(direct_model, mock=direct_mock)
        except Exception as exc:
            if audit_records is not None:
                audit_records.append({"event": "direct_answerer_init_failed", "error": str(exc)[:500]})

    for idx, example in enumerate(examples):
        question = example["question"]
        answer = example["answer"]
        source_id = example["id"]
        supports = _support_docs(example, doc_by_id)
        support_ids = set(example.get("supporting_doc_ids", []))
        direct_answer = ""
        direct_em = 0.0
        direct_f1 = 0.0
        support_hit = False

        if answerer is not None and idx < direct_max_records:
            direct_answer = answerer.generate(question, answer, supports)
            direct_em = exact_match(direct_answer, [answer])
            direct_f1 = token_f1(direct_answer, [answer])
            support_hit = _support_title_hit(direct_answer, supports)
            if direct_em:
                sft_records.append(
                    {
                        "id": f"{source_id}:type_a_answer",
                        "source_id": source_id,
                        "stage": "type_a_answer",
                        "assigned_type": "A",
                        "question": question,
                        "answer": answer,
                        "prompt": build_control_prompt(question, []),
                        "response": f"{ANSWER} {answer} {SOLVED}",
                        "gold_doc_ids": example.get("supporting_doc_ids", []),
                        "backbone_direct_answer": direct_answer,
                    }
                )
                if audit_records is not None:
                    audit_records.append(
                        {
                            "source_id": source_id,
                            "assigned_type": "A",
                            "question": question,
                            "answer": answer,
                            "backbone_direct_answer": direct_answer,
                            "em": direct_em,
                            "token_f1": direct_f1,
                        }
                    )
                continue

        partial = bool(direct_answer) and (
            normalize_answer(answer) in normalize_answer(direct_answer)
            or direct_f1 >= cover_f1_threshold
            or support_hit
        )
        first_query = _first_query(question)
        if partial:
            intermediary = _type_b_intermediary(direct_answer)
            first_query = _type_b_query(question, direct_answer, supports)
            sft_records.append(
                {
                    "id": f"{source_id}:type_b_retrieve",
                    "source_id": source_id,
                    "stage": "type_b_retrieve",
                    "assigned_type": "B",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, []),
                    "response": f"{INTERMEDIARY} {intermediary} {RETRIEVE} {first_query}",
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                    "backbone_direct_answer": direct_answer,
                    "cover_score": direct_f1,
                }
            )
            if audit_records is not None:
                audit_records.append(
                    {
                        "source_id": source_id,
                        "assigned_type": "B",
                        "question": question,
                        "answer": answer,
                        "partial_answer": direct_answer,
                        "cover_score": direct_f1,
                        "support_title_hit": support_hit,
                        "cleaned_intermediary": intermediary,
                        "retrieve_query": first_query,
                    }
                )
        else:
            sft_records.append(
                {
                    "id": f"{source_id}:retrieve_1",
                    "source_id": source_id,
                    "stage": "retrieve_1",
                    "assigned_type": "seed",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, []),
                    "response": f"{INTERMEDIARY} Need evidence to answer the question. {RETRIEVE} {first_query}",
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                    "backbone_direct_answer": direct_answer,
                }
            )

        first_docs = retriever.retrieve(first_query, top_k=top_k)
        first_ids = {doc.get("id") for doc in first_docs}
        first_state = _paper_state_label(answer, first_docs, support_ids)
        if answer_in_docs(answer, first_docs):
            sft_records.append(
                {
                    "id": f"{source_id}:type_d_answer_first",
                    "source_id": source_id,
                    "stage": "type_d_answer",
                    "assigned_type": "D",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, first_docs),
                    "response": f"{ANSWER} {answer} {SOLVED}",
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                    "retrieved_doc_ids": [doc["id"] for doc in first_docs],
                }
            )
            if audit_records is not None:
                audit_records.append(
                    {
                        "source_id": source_id,
                        "assigned_type": "D",
                        "question": question,
                        "answer": answer,
                        "evidence_contains_answer": True,
                        "noisy_docs": [doc.get("id") for doc in first_docs],
                        "answer_span_context": _answer_context(answer, first_docs),
                    }
                )
            if first_state == "sufficient":
                continue

        target = next((doc for doc in supports if doc.get("id") not in first_ids), None)
        target = target or next((doc for doc in supports if answer_in_docs(answer, [doc])), None)
        rule_query = _refined_query(question, first_docs[0] if first_docs else None, target)
        rule_score, rule_docs = _score_query(rule_query, retriever, answer, support_ids, first_ids, top_k)
        candidate = {
            "source_id": source_id,
            "question": question,
            "answer": answer,
            "example": example,
            "supports": supports,
            "support_ids": support_ids,
            "supporting_titles": example.get("supporting_titles", []),
            "first_docs": first_docs,
            "first_doc_ids": [doc.get("id") for doc in first_docs],
            "first_ids": first_ids,
            "rule_query": rule_query,
            "rule_score": rule_score,
            "rule_docs": rule_docs,
            "target_doc": target,
            "target_title": str(target.get("title", "")) if target else "",
            "missing_target": str(target.get("title", "")) if target else "the missing answer detail",
            "structured": True,
            "support_title_hint": support_title_hint,
        }
        candidate["cache_key"] = teacher_cache_key(candidate)
        candidates.append(candidate)

    if answerer is not None:
        answerer.close()

    teacher_results: dict[str, dict[str, Any]] = {}
    teacher_tasks = candidates[: max(0, int(teacher_max_records))]
    if deepseek_enabled and teacher_tasks:
        teacher = DeepSeekTypeCTeacher(
            model=deepseek_model,
            base_url=deepseek_base_url,
            concurrency=deepseek_concurrency,
            timeout=deepseek_timeout,
            retries=deepseek_retries,
            mock=deepseek_mock,
        )
        teacher_results = teacher.generate_batch(teacher_tasks, cache_path=deepseek_cache_path)

    for candidate in candidates:
        example = candidate["example"]
        question = candidate["question"]
        answer = candidate["answer"]
        source_id = candidate["source_id"]
        supports = candidate["supports"]
        support_ids = candidate["support_ids"]
        first_docs = candidate["first_docs"]
        first_ids = candidate["first_ids"]
        rule_query = candidate["rule_query"]
        rule_score = candidate["rule_score"]
        rule_docs = candidate["rule_docs"]
        target = candidate["target_doc"]
        teacher_row = teacher_results.get(candidate["cache_key"], {})
        raw_teacher_query = str(teacher_row.get("refined_query", ""))
        teacher_query = _clean_teacher_query(raw_teacher_query, answer)
        bridge_entity = _clean_direct_answer(str(teacher_row.get("bridge_entity", "")), max_words=8)
        missing_target = _clean_direct_answer(str(teacher_row.get("missing_target", "")), max_words=10)
        fallback_intermediary = _rule_intermediary(question, first_docs, target)
        teacher_intermediary = _clean_intermediary(str(teacher_row.get("intermediary", "")), fallback_intermediary)
        bridge_valid = bool(bridge_entity) and _value_in_docs_or_titles(bridge_entity, first_docs, supports)
        bridge_entity_in_query = _query_contains_bridge(teacher_query, bridge_entity)
        missing_target_valid = _missing_target_valid(missing_target, bridge_entity)
        teacher_query_novel = _query_has_novel_terms(teacher_query, question, bridge_entity)
        valid_structured_teacher = (
            teacher_row.get("status") in {"ok", "mock"}
            and bool(teacher_query)
            and bool(teacher_intermediary)
            and bridge_valid
            and bridge_entity_in_query
            and missing_target_valid
        )
        teacher_score = -1.0
        teacher_docs: list[dict[str, Any]] = []
        selected = "rule"
        semantic_improved = False
        if valid_structured_teacher:
            teacher_score, teacher_docs = _score_query(teacher_query, retriever, answer, support_ids, first_ids, top_k)
            semantic_improved = teacher_score >= rule_score and teacher_score > 0 and teacher_query_novel
            if teacher_score >= rule_score and teacher_score > 0:
                selected = "deepseek"
        selected_query = teacher_query if selected == "deepseek" else rule_query
        selected_docs = teacher_docs if selected == "deepseek" else rule_docs
        selected_intermediary = teacher_intermediary if selected == "deepseek" else fallback_intermediary
        selected_score = teacher_score if selected == "deepseek" else rule_score

        sft_records.append(
            {
                "id": f"{source_id}:type_c_refine",
                "source_id": source_id,
                "stage": "type_c_refine",
                "assigned_type": "C",
                "question": question,
                "answer": answer,
                "prompt": build_control_prompt(question, first_docs),
                "response": f"{INTERMEDIARY} {selected_intermediary} {RETRIEVE} {selected_query or _first_query(question)}",
                "gold_doc_ids": example.get("supporting_doc_ids", []),
                "retrieved_doc_ids": [doc["id"] for doc in first_docs],
                "refined_query": selected_query,
                "teacher_selected": selected,
            }
        )
        if audit_records is not None:
            audit_records.append(
                {
                    "source_id": source_id,
                    "assigned_type": "C",
                    "question": question,
                    "answer": answer,
                    "teacher_intermediary": teacher_intermediary,
                    "bridge_entity": bridge_entity,
                    "bridge_valid": bridge_valid,
                    "bridge_entity_in_query": bridge_entity_in_query,
                    "missing_target": missing_target,
                    "missing_target_valid": missing_target_valid,
                    "rule_query": rule_query,
                    "rule_score": rule_score,
                    "teacher_query": teacher_query,
                    "teacher_query_novel": teacher_query_novel,
                    "teacher_score": teacher_score,
                    "valid_structured_teacher": valid_structured_teacher,
                    "semantic_improved": semantic_improved,
                    "selected_query": selected_query,
                    "selected_source": selected,
                    "selected_score": selected_score,
                    "selected_doc_ids": [doc.get("id") for doc in selected_docs],
                    "first_doc_ids": [doc.get("id") for doc in first_docs],
                    "teacher_status": teacher_row.get("status", "not_called"),
                }
            )

        combined_docs = first_docs + [doc for doc in selected_docs if doc.get("id") not in first_ids]
        if answer_in_docs(answer, combined_docs):
            sft_records.append(
                {
                    "id": f"{source_id}:type_d_answer_after_refine",
                    "source_id": source_id,
                    "stage": "type_d_answer",
                    "assigned_type": "D",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, combined_docs),
                    "response": f"{ANSWER} {answer} {SOLVED}",
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                    "retrieved_doc_ids": [doc["id"] for doc in combined_docs],
                    "refined_query": selected_query,
                }
            )
            if audit_records is not None:
                audit_records.append(
                    {
                        "source_id": source_id,
                        "assigned_type": "D",
                        "question": question,
                        "answer": answer,
                        "evidence_contains_answer": True,
                        "noisy_docs": [doc.get("id") for doc in combined_docs],
                        "answer_span_context": _answer_context(answer, combined_docs),
                    }
                )
    return sft_records


def build_sft_records(
    examples: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    sft_mode: str = "grip",
    hardhop_top_k: int = 3,
    audit_records: list[dict[str, Any]] | None = None,
    deepseek_enabled: bool = False,
    deepseek_model: str = "deepseek-v4-flash",
    deepseek_base_url: str = "https://api.deepseek.com",
    deepseek_concurrency: int = 8,
    deepseek_timeout: int = 60,
    deepseek_retries: int = 2,
    deepseek_mock: bool = False,
    deepseek_cache_path: str | Path | None = None,
    teacher_max_records: int = 300,
    paper_direct_enabled: bool = False,
    paper_direct_model: str = "models/Qwen2.5-1.5B-Instruct",
    paper_direct_mock: bool = False,
    paper_direct_max_records: int = 800,
    paper_cover_f1_threshold: float = 0.55,
    paper_support_title_hint: bool = False,
    **_: Any,
) -> list[dict[str, Any]]:
    """Build the final SFT records used by the public submission.

    Supported modes are intentionally narrow:
    - ``grip``: compact GRIP-Lite toy/default constructor.
    - ``paper_faithful_lite``: final A0 paper-faithful constructor.
    """
    if sft_mode == PAPER_FAITHFUL_MODE:
        return _build_paper_faithful_lite_records(
            examples=examples,
            docs=docs,
            top_k=hardhop_top_k,
            deepseek_enabled=deepseek_enabled,
            deepseek_model=deepseek_model,
            deepseek_base_url=deepseek_base_url,
            deepseek_concurrency=deepseek_concurrency,
            deepseek_timeout=deepseek_timeout,
            deepseek_retries=deepseek_retries,
            deepseek_mock=deepseek_mock,
            teacher_max_records=teacher_max_records,
            deepseek_cache_path=deepseek_cache_path,
            audit_records=audit_records,
            direct_enabled=paper_direct_enabled,
            direct_model=paper_direct_model,
            direct_mock=paper_direct_mock,
            direct_max_records=paper_direct_max_records,
            cover_f1_threshold=paper_cover_f1_threshold,
            support_title_hint=paper_support_title_hint,
        )
    if sft_mode != "grip":
        raise ValueError(f"Unknown sft_mode for final submission: {sft_mode}")

    doc_by_id = {doc["id"]: doc for doc in docs}
    sft_records: list[dict[str, Any]] = []
    for example in examples:
        question = example["question"]
        answer = example["answer"]
        supports = _support_docs(example, doc_by_id)
        source_id = example["id"]
        step_records: list[dict[str, str]] = []

        if answer.lower() in {"yes", "no"} or answer.lower() in question.lower():
            response = f"{ANSWER} {answer} {SOLVED}"
            step_records.append({"stage": "direct_answer", "response": response})
            sft_records.append(
                {
                    "id": f"{source_id}:direct",
                    "source_id": source_id,
                    "stage": "direct_answer",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, []),
                    "response": response,
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                }
            )

        response = f"{INTERMEDIARY} Need evidence to answer the question. {RETRIEVE} {_first_query(question)}"
        step_records.append({"stage": "retrieve_1", "response": response})
        sft_records.append(
            {
                "id": f"{source_id}:retrieve_1",
                "source_id": source_id,
                "stage": "retrieve_1",
                "question": question,
                "answer": answer,
                "prompt": build_control_prompt(question, []),
                "response": response,
                "gold_doc_ids": example.get("supporting_doc_ids", []),
            }
        )

        if len(supports) >= 2:
            known = supports[0]
            target = supports[1]
            target_title = target.get("title", "the missing supporting fact")
            response = (
                f"{INTERMEDIARY} The first evidence identifies {known.get('title', 'the topic')}, "
                f"but the question still requires {target_title}. "
                f"{RETRIEVE} {_refined_query(question, known, target)}"
            )
            step_records.append({"stage": "retrieve_2", "response": response})
            sft_records.append(
                {
                    "id": f"{source_id}:retrieve_2",
                    "source_id": source_id,
                    "stage": "retrieve_2",
                    "question": question,
                    "answer": answer,
                    "prompt": build_control_prompt(question, [known]),
                    "response": response,
                    "gold_doc_ids": example.get("supporting_doc_ids", []),
                }
            )

        response = f"{ANSWER} {answer} {SOLVED}"
        step_records.append({"stage": "answer", "response": response})
        sft_records.append(
            {
                "id": f"{source_id}:answer",
                "source_id": source_id,
                "stage": "answer",
                "question": question,
                "answer": answer,
                "prompt": build_control_prompt(question, supports if supports else []),
                "response": response,
                "gold_doc_ids": example.get("supporting_doc_ids", []),
                "trajectory": _trajectory_text(step_records),
            }
        )
    return sft_records

def _load_hotpot(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets is not installed") from exc

    data_cfg = config.get("data", {})
    name = data_cfg.get("dataset_name", "hotpotqa/hotpot_qa")
    subset = data_cfg.get("dataset_config", "distractor")
    train_split = data_cfg.get("train_split", "train")
    eval_split = data_cfg.get("eval_split", "validation")
    seed = int(config.get("seed", 42))
    train_size = int(data_cfg.get("train_size", 800))
    eval_size = int(data_cfg.get("eval_size", 200))

    candidates = [(name, subset)]
    if name != "hotpot_qa":
        candidates.append(("hotpot_qa", subset))

    last_error: Exception | None = None
    for ds_name, ds_subset in candidates:
        try:
            train_ds = load_dataset(ds_name, ds_subset, split=train_split)
            try:
                eval_ds = load_dataset(ds_name, ds_subset, split=eval_split)
            except Exception:
                eval_ds = None
            train_items = list(train_ds.shuffle(seed=seed).select(range(min(train_size, len(train_ds)))))
            if eval_ds is not None:
                eval_items = list(eval_ds.shuffle(seed=seed).select(range(min(eval_size, len(eval_ds)))))
            else:
                shuffled = train_ds.shuffle(seed=seed)
                start = min(train_size, len(shuffled))
                end = min(start + eval_size, len(shuffled))
                eval_items = list(shuffled.select(range(start, end)))
            return train_items, eval_items
        except Exception as exc:
            last_error = exc

    assert last_error is not None
    raise last_error


def _toy_examples(total: int, seed: int) -> list[dict[str, Any]]:
    architects = [
        ("Aurelia Station", "Marina Vale", "Lisbon"),
        ("Borealis Archive", "Owen Hartley", "Dublin"),
        ("Cinder Observatory", "Priya Raman", "Chennai"),
        ("Dahlia Museum", "Lena Kovic", "Zagreb"),
        ("Eldora Bridge", "Noah Mercer", "Calgary"),
        ("Frostline Library", "Mira Okafor", "Lagos"),
        ("Galen Theater", "Theo Bernard", "Lyon"),
        ("Harborlight Dome", "Iris Novak", "Prague"),
    ]
    examples: list[dict[str, Any]] = []
    for idx in range(total):
        base_building, base_person, city = architects[idx % len(architects)]
        distractor_base_building, distractor_base_person, distractor_city = architects[(idx + 3) % len(architects)]
        building = f"{base_building} {idx:02d}"
        person = f"{base_person} {idx:02d}"
        distractor_building = f"{distractor_base_building} distractor {idx:02d}"
        distractor_person = f"{distractor_base_person} distractor {idx:02d}"
        examples.append(
            {
                "id": f"toy_{idx:04d}",
                "question": f"What city was the designer of {building} born in?",
                "answer": city,
                "level": "toy",
                "type": "bridge",
                "supporting_facts": {"title": [building, person], "sent_id": [0, 0]},
                "context": {
                    "title": [building, person, distractor_building, distractor_person],
                    "sentences": [
                        [f"{building} was designed by {person}.", f"{building} opened after a winter exhibition."],
                        [f"{person} was born in {city}.", f"{person} later taught urban history."],
                        [f"{distractor_building} was designed by {distractor_person}."],
                        [f"{distractor_person} was born in {distractor_city}."],
                    ],
                },
            }
        )
    return examples


def load_or_create_examples(config: dict[str, Any], force_toy: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    data_cfg = config.get("data", {})
    seed = int(config.get("seed", 42))
    train_size = int(data_cfg.get("train_size", 800))
    eval_size = int(data_cfg.get("eval_size", 200))
    if not force_toy:
        try:
            train_items, eval_items = _load_hotpot(config)
            return train_items, eval_items, "hotpotqa"
        except Exception as exc:
            if not data_cfg.get("fallback_to_toy", True):
                raise
            print(f"[data] HotpotQA load failed; falling back to toy corpus: {exc}")

    all_items = _toy_examples(train_size + eval_size, seed)
    return all_items[:train_size], all_items[train_size:], "toy"


def build_dataset(config: dict[str, Any], force: bool = False, force_toy: bool = False) -> dict[str, str]:
    """Build the final local dataset files.

    The public submission keeps only HotpotQA/toy data construction plus the final
    ``paper_faithful_lite`` SFT constructor used by A0/A5.
    """
    data_cfg = config.get("data", {})
    output_dir = ensure_dir(data_cfg.get("output_dir", "data/grip_lite"))
    train_path = output_dir / "train_sft.jsonl"
    eval_path = output_dir / "eval_examples.jsonl"
    corpus_path = output_dir / "corpus.jsonl"
    report_path = output_dir / "data_report.json"
    sft_mode = str(data_cfg.get("sft_mode", "grip"))

    if sft_mode not in {"grip", PAPER_FAITHFUL_MODE}:
        raise ValueError(f"Unsupported final data mode: {sft_mode}")

    if not force and train_path.exists() and eval_path.exists() and corpus_path.exists():
        try:
            report = read_json(report_path)
            expected_sources = {"toy"} if force_toy else {"hotpotqa"}
            sizes_match = (
                int(report.get("train_examples", -1)) == int(data_cfg.get("train_size", 800))
                and int(report.get("eval_examples", -1)) == int(data_cfg.get("eval_size", 200))
            )
            if sizes_match and report.get("source") in expected_sources and report.get("sft_mode", "grip") == sft_mode:
                return {
                    "train_sft": str(train_path),
                    "eval_examples": str(eval_path),
                    "corpus": str(corpus_path),
                    "report": str(report_path),
                }
        except Exception:
            pass

    set_seed(int(config.get("seed", 42)))
    if sft_mode == PAPER_FAITHFUL_MODE and not force_toy:
        try:
            train_items, eval_items = _load_hotpot(config)
            source = "hotpotqa"
        except Exception as exc:
            if not data_cfg.get("fallback_to_toy", True):
                raise
            print(f"[data] HotpotQA load failed; falling back to toy corpus: {exc}")
            total = int(data_cfg.get("train_size", 800)) + int(data_cfg.get("eval_size", 200))
            all_items = _toy_examples(total, int(config.get("seed", 42)))
            train_items = all_items[: int(data_cfg.get("train_size", 800))]
            eval_items = all_items[int(data_cfg.get("train_size", 800)) :]
            source = "toy"
    else:
        train_items, eval_items, source = load_or_create_examples(config, force_toy=force_toy)

    docs: list[dict[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    eval_examples: list[dict[str, Any]] = []

    for idx, item in enumerate(train_items):
        record, item_docs = _make_record(item, idx, "train")
        if record["question"] and record["answer"] and item_docs:
            train_examples.append(record)
            docs.extend(item_docs)

    for idx, item in enumerate(eval_items):
        record, item_docs = _make_record(item, idx, "eval")
        if record["question"] and record["answer"] and item_docs:
            eval_examples.append(record)
            docs.extend(item_docs)

    audit_records: list[dict[str, Any]] = []
    deepseek_cache_path = output_dir / "deepseek_teacher_cache.jsonl"
    train_sft = build_sft_records(
        train_examples,
        docs,
        sft_mode=sft_mode,
        hardhop_top_k=int(data_cfg.get("hardhop_top_k", 3)),
        audit_records=audit_records if sft_mode == PAPER_FAITHFUL_MODE else None,
        deepseek_enabled=bool(data_cfg.get("deepseek_enabled", False)),
        deepseek_model=str(data_cfg.get("deepseek_model", "deepseek-v4-flash")),
        deepseek_base_url=str(data_cfg.get("deepseek_base_url", "https://api.deepseek.com")),
        deepseek_concurrency=int(data_cfg.get("deepseek_concurrency", 8)),
        deepseek_timeout=int(data_cfg.get("deepseek_timeout", 60)),
        deepseek_retries=int(data_cfg.get("deepseek_retries", 2)),
        deepseek_mock=bool(data_cfg.get("deepseek_mock", False)),
        deepseek_cache_path=deepseek_cache_path,
        teacher_max_records=int(data_cfg.get("teacher_max_records", 300)),
        paper_direct_enabled=bool(data_cfg.get("paper_direct_enabled", False)),
        paper_direct_model=str(data_cfg.get("paper_direct_model", config.get("model", {}).get("name", "models/Qwen2.5-1.5B-Instruct"))),
        paper_direct_mock=bool(data_cfg.get("paper_direct_mock", False)),
        paper_direct_max_records=int(data_cfg.get("paper_direct_max_records", 800)),
        paper_cover_f1_threshold=float(data_cfg.get("paper_cover_f1_threshold", 0.55)),
        paper_support_title_hint=bool(data_cfg.get("paper_support_title_hint", False)),
    )

    stage_counts: dict[str, int] = {}
    for record in train_sft:
        stage = str(record.get("stage", "unknown"))
        stage_counts[stage] = stage_counts.get(stage, 0) + 1

    write_jsonl(train_path, train_sft)
    write_jsonl(eval_path, eval_examples)
    write_jsonl(corpus_path, docs)
    report = {
        "source": source,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "sft_records": len(train_sft),
        "documents": len(docs),
        "sft_mode": sft_mode,
        "stage_counts": stage_counts,
        "teacher_audit_records": len(audit_records),
        "deepseek_enabled": bool(data_cfg.get("deepseek_enabled", False)),
        "deepseek_model": str(data_cfg.get("deepseek_model", "deepseek-v4-flash")),
        "deepseek_mock": bool(data_cfg.get("deepseek_mock", False)),
        "paper_direct_enabled": bool(data_cfg.get("paper_direct_enabled", False)),
        "paper_direct_mock": bool(data_cfg.get("paper_direct_mock", False)),
        "paper_direct_max_records": int(data_cfg.get("paper_direct_max_records", 800)),
        "control_tokens": ["[RETRIEVE]", "[INTERMEDIARY]", "[ANSWER]", "[SOLVED]"],
    }
    write_json(report_path, report)

    if sft_mode == PAPER_FAITHFUL_MODE:
        audit_path = output_dir / "type_audit.jsonl"
        sample_path = output_dir / "type_audit_sample.md"
        distribution_path = output_dir / "type_distribution.json"
        write_jsonl(audit_path, audit_records)
        type_counts: dict[str, int] = {}
        selected_counts: dict[str, int] = {}
        for item in audit_records:
            assigned = str(item.get("assigned_type", item.get("event", "unknown")))
            type_counts[assigned] = type_counts.get(assigned, 0) + 1
            if assigned == "C":
                selected = str(item.get("selected_source", "unknown"))
                selected_counts[selected] = selected_counts.get(selected, 0) + 1
        write_json(
            distribution_path,
            {
                "type_counts": type_counts,
                "type_c_selected_counts": selected_counts,
                "stage_counts": stage_counts,
                "audit_records": len(audit_records),
            },
        )
        rows = ["# Paper-Faithful Lite Type Audit Sample", "", "## Type-B Partial States", ""]
        for item in [row for row in audit_records if row.get("assigned_type") == "B"][:10]:
            rows.extend(
                [
                    f"- id: `{item.get('source_id')}`",
                    f"  - question: {item.get('question')}",
                    f"  - partial: `{item.get('partial_answer')}`",
                    f"  - intermediary: `{item.get('cleaned_intermediary')}`",
                    f"  - retrieve: `{item.get('retrieve_query')}`",
                    "",
                ]
            )
        rows.extend(["## Type-C Refined Queries", ""])
        for item in [row for row in audit_records if row.get("assigned_type") == "C"][:10]:
            rows.extend(
                [
                    f"- id: `{item.get('source_id')}`",
                    f"  - question: {item.get('question')}",
                    f"  - teacher intermediary: `{item.get('teacher_intermediary')}`",
                    f"  - selected: `{item.get('selected_query')}` source={item.get('selected_source')}",
                    "",
                ]
            )
        sample_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    return {
        "train_sft": str(train_path),
        "eval_examples": str(eval_path),
        "corpus": str(corpus_path),
        "report": str(report_path),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Build GRIP-Lite data files.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--toy", action="store_true", help="Force the deterministic toy corpus.")
    args = parser.parse_args()
    paths = build_dataset(load_config(args.config), force=args.force, force_toy=args.toy)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()


