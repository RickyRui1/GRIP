"""Dataset derivation helpers for GRIP-Reflect Lite."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .constants import (
    CONTROL_INSTRUCTION,
    LEGACY_REFLECTION_TOKENS,
    REFLECT_CONTROL_INSTRUCTION,
    REL_NOISY,
    REL_RELEVANT,
    REL_TOKENS,
    RETRIEVE,
    SUP_FULL,
    SUP_NONE,
    SUP_PARTIAL,
    SUPPORT_TOKENS,
    build_reflect_control_prompt,
)
from .retrieval import BM25Retriever
from .utils import answer_in_docs, exact_match, normalize_answer, read_json, read_jsonl, token_f1, write_json, write_jsonl

REFLECTION_GROUPS = {
    "relevance": list(REL_TOKENS),
    "support": list(SUPPORT_TOKENS),
}
ALL_REFLECTION_TOKENS = list(REL_TOKENS) + list(SUPPORT_TOKENS) + list(LEGACY_REFLECTION_TOKENS)

_RETRIEVE_QUERY_RE = re.compile(
    r"(\[RETRIEVE\]\s*)(.*?)(?=\n|\[INTERMEDIARY\]|\[ANSWER\]|\[SOLVED\]|$)",
    re.IGNORECASE | re.DOTALL,
)
_COMPARISON_TERMS = {
    "first",
    "earlier",
    "earliest",
    "before",
    "after",
    "later",
    "older",
    "younger",
    "released",
    "release",
    "occurred",
    "occured",
    "came",
}
MAX_STOP_CORRECTIONS = 100
ANSWER_READER_CAP = 160
DEFAULT_TEACHER_C2_RESERVE = 200


def _reflect_prompt(prompt: str) -> str:
    if CONTROL_INSTRUCTION in prompt:
        return prompt.replace(CONTROL_INSTRUCTION, REFLECT_CONTROL_INSTRUCTION)
    return prompt


def _docs_for_ids(doc_by_id: dict[str, dict[str, Any]], doc_ids: list[str]) -> list[dict[str, Any]]:
    return [doc_by_id[doc_id] for doc_id in doc_ids if doc_id in doc_by_id]


def _support_answer_docs(answer: str, docs: list[dict[str, Any]], support_ids: set[str]) -> list[dict[str, Any]]:
    return [doc for doc in docs if str(doc.get("id", "")) in support_ids and answer_in_docs(answer, [doc])]


def _comparison_evidence_ready(question: str, docs: list[dict[str, Any]]) -> bool:
    candidates = _comparison_candidates(question)
    if not candidates:
        return True
    blob = _docs_text(docs)
    return all(normalize_answer(candidate) in blob for candidate in candidates)


def _full_support_ready(question: str, answer: str, docs: list[dict[str, Any]], support_ids: set[str]) -> bool:
    return bool(_support_answer_docs(answer, docs, support_ids)) and _comparison_evidence_ready(question, docs)


def _doc_ids(docs: list[dict[str, Any]]) -> list[str]:
    return [str(doc.get("id", "")) for doc in docs if str(doc.get("id", ""))]


def _dedupe_docs(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for doc in docs:
        doc_id = str(doc.get("id", ""))
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        deduped.append(doc)
    return deduped


def _support_hit(docs: list[dict[str, Any]], support_ids: set[str]) -> bool:
    return bool(set(_doc_ids(docs)) & support_ids)


def _answer_only_distractor(answer: str, docs: list[dict[str, Any]], support_ids: set[str]) -> bool:
    return answer_in_docs(answer, docs) and not _support_answer_docs(answer, docs, support_ids)


def _docs_text(docs: list[dict[str, Any]]) -> str:
    return normalize_answer(
        " ".join(f"{doc.get('title', '')} {doc.get('text', '')}" for doc in docs)
    )


def _question_relevant_evidence(question: str, docs: list[dict[str, Any]]) -> bool:
    if not docs:
        return False
    blob = _docs_text(docs)
    candidates = _comparison_candidates(question)
    if candidates and any(normalize_answer(candidate) in blob for candidate in candidates):
        return True
    terms = [normalize_answer(term) for term in _question_content_terms(question, max_terms=10)]
    terms = [term for term in terms if len(term) > 2]
    hits = sum(1 for term in terms if term and term in blob)
    return hits >= 2


def _reflection_tokens(relevance: str, support: str) -> list[str]:
    rel = REL_RELEVANT if relevance == "relevant" else REL_NOISY
    sup = {"full": SUP_FULL, "partial": SUP_PARTIAL, "none": SUP_NONE}.get(support, SUP_NONE)
    return [rel, sup]


def _evidence_label(
    question: str,
    answer: str,
    docs: list[dict[str, Any]],
    support_ids: set[str],
    bridge_valid: bool = False,
) -> tuple[str, str, list[str]]:
    doc_ids = {str(doc.get("id", "")) for doc in docs}
    has_support = bool(doc_ids & support_ids)
    if _full_support_ready(question, answer, docs, support_ids):
        return "relevant", "full", _reflection_tokens("relevant", "full")
    if has_support:
        return "relevant", "partial", _reflection_tokens("relevant", "partial")
    if _answer_only_distractor(answer, docs, support_ids):
        return "noisy", "none", _reflection_tokens("noisy", "none")
    if bridge_valid or _question_relevant_evidence(question, docs):
        return "relevant", "none", _reflection_tokens("relevant", "none")
    return "noisy", "none", _reflection_tokens("noisy", "none")


def _strip_reflection_tokens(response: str) -> str:
    text = str(response)
    for token in ALL_REFLECTION_TOKENS:
        text = re.sub(re.escape(token), " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def _prepend_reflection(response: str, tokens: list[str]) -> str:
    return f"{' '.join(tokens)} {_strip_reflection_tokens(response)}".strip()


def _trim_words(text: str, max_words: int = 34) -> str:
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(" ,;:") + "..."


def _support_sentence(answer: str, support_doc: dict[str, Any]) -> str:
    text = " ".join(str(support_doc.get("text", "")).split())
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if answer_in_docs(answer, [{"text": sentence}]):
            return _trim_words(sentence)
    return _trim_words(text)


def _grounded_answer_response(
    answer: str,
    docs: list[dict[str, Any]],
    support_ids: set[str],
    use_reflection_tokens: bool = True,
) -> str:
    prefix = f"{REL_RELEVANT} {SUP_FULL} " if use_reflection_tokens else ""
    return f"{prefix}[ANSWER] {answer} [SOLVED]"


def _direct_answer_response(answer: str) -> str:
    return f"[ANSWER] {answer} [SOLVED]"


def _retrieve_response(tokens: list[str], intermediary: str, query: str) -> str:
    cleaned = " ".join(str(intermediary).split()).strip()
    if not cleaned:
        cleaned = "Need evidence to answer the question."
    if not cleaned.endswith("."):
        cleaned += "."
    query = " ".join(str(query).split()).strip()
    prefix = " ".join(tokens).strip()
    body = f"[INTERMEDIARY] {cleaned} [RETRIEVE] {query}"
    return f"{prefix} {body}".strip()


def _clean_teacher_text(text: str, max_words: int = 44) -> str:
    cleaned = _strip_reflection_tokens(text)
    for token in ("[ANSWER]", "[RETRIEVE]", "[INTERMEDIARY]", "[SOLVED]"):
        cleaned = re.sub(re.escape(token), " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n\"'")
    return _trim_words(cleaned, max_words=max_words)


def _answer_allowed_in_question(answer: str, question: str) -> bool:
    norm_answer = normalize_answer(answer)
    if not norm_answer:
        return False
    if norm_answer in normalize_answer(question):
        return True
    candidates = _comparison_candidates(question)
    return bool(candidates and any(norm_answer == normalize_answer(candidate) for candidate in candidates))


def _field_leaks_answer(text: str, answer: str, question: str) -> bool:
    norm_answer = normalize_answer(answer)
    if not norm_answer or _answer_allowed_in_question(answer, question):
        return False
    return norm_answer in normalize_answer(text)


def _query_usable(query: str, answer: str, question: str) -> bool:
    query = _clean_teacher_text(query, max_words=18)
    if len(query.split()) < 3:
        return False
    if _field_leaks_answer(query, answer, question):
        return False
    return True


def _answer_candidate_supported(candidate: str, answer: str, docs: list[dict[str, Any]], support_ids: set[str]) -> bool:
    if not candidate:
        return False
    if not (exact_match(candidate, [answer]) or token_f1(candidate, [answer]) >= 0.85):
        return False
    return bool(_support_answer_docs(candidate, docs, support_ids))


def _extract_retrieve_query(response: str) -> str:
    match = _RETRIEVE_QUERY_RE.search(response)
    return " ".join(match.group(2).split()) if match else ""


def _replace_retrieve_query(response: str, query: str) -> str:
    if not query:
        return response
    return _RETRIEVE_QUERY_RE.sub(lambda match: f"{match.group(1)}{query}", response, count=1)


def _fallback_query(question: str) -> str:
    question = " ".join(str(question).split()).strip()
    return question if question.endswith("?") else f"{question}?"


def _remove_phrase(text: str, phrase: str) -> str:
    phrase = " ".join(str(phrase).split()).strip()
    if len(phrase.split()) < 2:
        return text
    return re.sub(rf"\b{re.escape(phrase)}\b", " ", text, flags=re.IGNORECASE)


def _clean_retrieval_query(
    question: str,
    query: str,
    answer: str = "",
    remove_phrases: list[str] | None = None,
    max_terms: int = 14,
) -> str:
    cleaned = _clean_teacher_text(query, max_words=24)
    for phrase in remove_phrases or []:
        if phrase and normalize_answer(phrase) != normalize_answer(answer):
            cleaned = _remove_phrase(cleaned, phrase)
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'.-]*", cleaned)
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = normalize_answer(token)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(token.strip(".-'"))
        if len(deduped) >= max_terms:
            break
    result = " ".join(token for token in deduped if token).strip()
    shaped, _ = shape_comparison_query(question, result)
    return shaped or result or cleaned or _fallback_query(question)


def _audit_bridge_plan(audit_row: dict[str, Any]) -> tuple[str, str, str]:
    bridge = str(audit_row.get("bridge_entity") or "").strip()
    missing = str(audit_row.get("missing_target") or "").strip()
    query = str(audit_row.get("selected_query") or audit_row.get("teacher_query") or audit_row.get("rule_query") or "").strip()
    return bridge, missing, query


def _reflection_label(relevance: str, support: str) -> str:
    return f"{relevance}_{support}"


def _set_reflection_fields(item: dict[str, Any], relevance: str, support: str, tokens: list[str]) -> None:
    item["reflection_relevance"] = relevance
    item["reflection_support"] = support
    item["reflection_label"] = _reflection_label(relevance, support)
    item["reflection_tokens"] = list(tokens)


def _teacher_intermediary_usable(text: str, bridge: str, missing: str) -> bool:
    cleaned = " ".join(str(text).split()).strip()
    if not cleaned:
        return False
    norm_text = normalize_answer(cleaned)
    if bridge and normalize_answer(bridge) not in norm_text:
        return False
    missing_terms = [term for term in normalize_answer(missing).split() if len(term) > 2]
    return not missing_terms or any(term in norm_text for term in missing_terms)


def _type_c_intermediary(
    audit_row: dict[str, Any],
    bridge: str,
    missing: str,
    relevance: str,
    support: str,
) -> str:
    teacher_text = str(audit_row.get("teacher_intermediary") or "").strip()
    if _teacher_intermediary_usable(teacher_text, bridge, missing):
        return teacher_text
    if bridge and missing and audit_row.get("bridge_valid"):
        return f"Evidence identifies {bridge}, but still needs {missing}."
    if relevance == "relevant" and support == "partial":
        return "Current evidence is relevant but still misses the answer-supporting fact."
    return "Current evidence is not reliable enough; retrieve stronger supporting evidence for the question."


def _audit_as_teacher_plan(audit_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": audit_row.get("teacher_status", "audit"),
        "relevance_label": "",
        "support_label": "",
        "should_stop": "",
        "critique": "",
        "intermediary": audit_row.get("teacher_intermediary", ""),
        "bridge_entity": audit_row.get("bridge_entity", ""),
        "missing_target": audit_row.get("missing_target", ""),
        "missing_relation": audit_row.get("missing_target", ""),
        "refined_query": audit_row.get("selected_query") or audit_row.get("teacher_query") or audit_row.get("rule_query") or "",
        "search_query": audit_row.get("selected_query") or audit_row.get("teacher_query") or audit_row.get("rule_query") or "",
        "support_doc_title": "",
        "answer_candidate": "",
        "answer_span": "",
        "source": "audit",
    }


def _candidate_plan(
    plan: dict[str, Any],
    answer: str,
    question: str,
    docs: list[dict[str, Any]],
    support_ids: set[str],
    fallback_relevance: str,
    fallback_support: str,
    fallback_intermediary: str,
    fallback_query: str,
) -> dict[str, Any]:
    status = str(plan.get("status", "") or "")
    plan_ok = status in {"ok", "mock", "audit"}
    generated_teacher_ok = status in {"ok", "mock"}
    raw_relevance = str(plan.get("relevance_label", "")).strip().lower()
    raw_support = str(plan.get("support_label", "")).strip().lower()
    relevance = raw_relevance
    support = raw_support
    label_fallback = False
    if relevance not in {"relevant", "noisy"}:
        relevance = fallback_relevance
        label_fallback = True
    if support not in {"full", "partial", "none"}:
        support = fallback_support
        label_fallback = True

    strict_full = _full_support_ready(question, answer, docs, support_ids)
    if support == "full" and not strict_full:
        support = "partial" if fallback_support == "partial" else "none"
        label_fallback = True
    if strict_full:
        relevance, support = "relevant", "full"
    elif _answer_only_distractor(answer, docs, support_ids) and not _support_hit(docs, support_ids):
        relevance, support = "noisy", "none"
    if support in {"full", "partial"}:
        relevance = "relevant"

    bridge = _clean_teacher_text(plan.get("bridge_entity", ""), max_words=8)
    missing = _clean_teacher_text(plan.get("missing_relation") or plan.get("missing_target", ""), max_words=10)
    raw_query = _clean_teacher_text(plan.get("search_query") or plan.get("refined_query", ""), max_words=24)
    query_leaked = _field_leaks_answer(raw_query, answer, question)
    query_usable = plan_ok and support != "full" and _query_usable(raw_query, answer, question)
    query = raw_query
    if not query_usable:
        query = fallback_query

    raw_intermediary = _clean_teacher_text(plan.get("intermediary", ""), max_words=42)
    raw_critique = _clean_teacher_text(plan.get("critique", ""), max_words=42)
    intermediary_leaked = _field_leaks_answer(raw_intermediary, answer, question)
    critique_leaked = _field_leaks_answer(raw_critique, answer, question)
    if raw_intermediary and not intermediary_leaked:
        intermediary = raw_intermediary
        text_used = generated_teacher_ok
    elif raw_critique and not critique_leaked:
        intermediary = raw_critique
        text_used = generated_teacher_ok
    else:
        intermediary = fallback_intermediary
        text_used = False
    text_leaked = intermediary_leaked or critique_leaked

    answer_span = _clean_teacher_text(plan.get("answer_span") or plan.get("answer_candidate", ""), max_words=12)
    answer_span_supported = support == "full" and _answer_candidate_supported(answer_span, answer, docs, support_ids)
    if support == "full" and answer_span_supported:
        intermediary = intermediary or "Current support evidence fully supports the answer."
    should_stop_raw = str(plan.get("should_stop", "")).strip().lower()
    should_stop = should_stop_raw in {"true", "yes", "1", "stop", "answer"}

    query_used = generated_teacher_ok and query_usable and not query_leaked
    label_used = generated_teacher_ok and not label_fallback and raw_relevance in {"relevant", "noisy"} and raw_support in {"full", "partial", "none"}
    answer_used = generated_teacher_ok and answer_span_supported
    teacher_used = generated_teacher_ok and (query_used or text_used or label_used or answer_used)

    return {
        "relevance": relevance,
        "support": support,
        "tokens": _reflection_tokens(relevance, support),
        "intermediary": intermediary,
        "query": query,
        "bridge_entity": bridge,
        "missing_target": missing,
        "should_stop": should_stop,
        "answer_span": answer_span,
        "answer_span_supported": answer_span_supported,
        "teacher_used": teacher_used,
        "teacher_full_fallback": generated_teacher_ok and not teacher_used,
        "teacher_label_fallback": label_fallback,
        "teacher_query_fallback": not query_used,
        "teacher_text_fallback": not text_used,
        "teacher_status": status,
        "teacher_query_leaked": query_leaked,
        "teacher_text_leaked": text_leaked,
    }


def _question_content_terms(question: str, max_terms: int = 8) -> list[str]:
    stop = {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "was",
        "were",
        "is",
        "are",
        "did",
        "does",
        "the",
        "this",
        "that",
        "with",
        "from",
        "into",
        "about",
        "both",
        "these",
        "those",
    }
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9'.-]*", question):
        low = token.lower().strip(".-'")
        if len(low) < 3 or low in stop:
            continue
        if low not in {t.lower() for t in terms}:
            terms.append(token.strip(".-'"))
        if len(terms) >= max_terms:
            break
    return terms


def _missing_relation_from_question(question: str) -> str:
    lower = question.lower()
    if "birth year" in lower or ("what year" in lower and ("born" in lower or "birth" in lower)):
        return "birth year"
    if "born" in lower or "birthplace" in lower or "birth place" in lower:
        if any(term in lower for term in ("city", "where", "come from")):
            return "birthplace city"
        return "birth date"
    if "founded" in lower or "founder" in lower or "founded by" in lower:
        return "founder"
    if "released" in lower or "release" in lower:
        return "release date"
    if "brother" in lower or "sibling" in lower:
        return "actor brother"
    if "spouse" in lower or "married" in lower or "husband" in lower or "wife" in lower:
        return "spouse"
    if "county" in lower:
        return "county"
    if "nationality" in lower:
        return "nationality"
    if "fifth studio album" in lower:
        return "fifth studio album"
    if "album" in lower:
        return "album"
    if "cast" in lower or "starred" in lower or "played" in lower:
        return "cast actor"
    if "located" in lower or "location" in lower:
        return "location"
    return ""


def _constraint_terms(question: str, max_terms: int = 6) -> list[str]:
    quoted = [term for term in re.findall(r'"([^"]{2,80})"', question) if term.strip()]
    candidates = _comparison_candidates(question)
    parts: list[str] = []
    parts.extend(quoted[:2])
    if candidates:
        parts.extend(candidates)
    for term in _question_content_terms(question, max_terms=max_terms):
        if all(normalize_answer(term) not in normalize_answer(part) for part in parts):
            parts.append(term)
    return parts[:max_terms]


def _target_support_doc(support_docs: list[dict[str, Any]], seen_ids: set[str], answer: str) -> dict[str, Any] | None:
    for doc in support_docs:
        if str(doc.get("id", "")) not in seen_ids and answer_in_docs(answer, [doc]):
            return doc
    for doc in support_docs:
        if str(doc.get("id", "")) not in seen_ids:
            return doc
    for doc in support_docs:
        if answer_in_docs(answer, [doc]):
            return doc
    return support_docs[0] if support_docs else None


def _rule_next_query(
    question: str,
    support_docs: list[dict[str, Any]],
    current_docs: list[dict[str, Any]],
    answer: str,
    fallback_query: str = "",
) -> str:
    seen = set(_doc_ids(current_docs))
    target = _target_support_doc(support_docs, seen, answer)
    parts: list[str] = []
    if target:
        title = str(target.get("title", "")).strip()
        if title:
            parts.append(title)
    relation = _missing_relation_from_question(question)
    if relation:
        parts.append(relation)
    parts.extend(_constraint_terms(question))
    query = " ".join(parts).strip() or fallback_query or _fallback_query(question)
    shaped, _ = shape_comparison_query(question, query)
    return shaped or query


def _make_reflect_teacher_task(
    source_id: str,
    stage: str,
    question: str,
    answer: str,
    current_docs: list[dict[str, Any]],
    support_titles: list[str],
    rule_query: str,
    target_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    missing_relation = _missing_relation_from_question(question)
    return {
        "source_id": source_id,
        "stage": stage,
        "question": question,
        "answer": answer,
        "current_docs": current_docs,
        "current_doc_ids": _doc_ids(current_docs),
        "first_docs": current_docs,
        "first_doc_ids": _doc_ids(current_docs),
        "supporting_titles": support_titles,
        "rule_query": rule_query,
        "target_title": str(target_doc.get("title", "")) if target_doc else "",
        "missing_target": str(target_doc.get("title", "")) if target_doc else "the missing answer detail",
        "missing_relation": missing_relation or (str(target_doc.get("title", "")) if target_doc else "the missing answer detail"),
        "reflect_c_v8": True,
        "support_title_hint": True,
    }


def _clean_candidate(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip(" \t\r\n?.,;:\"'")
    text = re.split(r"\s*\(|\s+about\s+", text, maxsplit=1, flags=re.IGNORECASE)[0]
    text = text.replace('"', "").replace("'", "").strip(" \t\r\n?.,;:")
    text = re.sub(r"^(and|or|the|a|an)\s+", "", text, flags=re.IGNORECASE).strip()
    return text


def _comparison_candidates(question: str) -> tuple[str, str] | None:
    lower = question.lower()
    if " or " not in lower or not any(term in lower for term in _COMPARISON_TERMS):
        return None
    tail = question.rsplit(",", 1)[-1] if "," in question else question
    match = re.search(r"(.+?)\s+or\s+(.+?)(?:\?|$)", tail, flags=re.IGNORECASE)
    if not match:
        return None
    left = _clean_candidate(match.group(1))
    right = _clean_candidate(match.group(2))
    if not left or not right:
        return None
    if len(left.split()) > 8 or len(right.split()) > 8:
        return None
    wh_terms = {"who", "what", "which", "when", "where", "why", "how"}
    if set(normalize_answer(left).split()) & wh_terms:
        return None
    return left, right


def _comparison_attribute(question: str) -> str:
    lower = question.lower()
    if "release" in lower or "released" in lower or "song" in lower:
        return "release date"
    if "born" in lower or "birth" in lower:
        return "birth date"
    if "occurred" in lower or "occured" in lower:
        return "date"
    return "date"


def shape_comparison_query(question: str, query: str) -> tuple[str, bool]:
    """Keep both candidates in comparison-style Type-C follow-up queries."""
    candidates = _comparison_candidates(question)
    if not candidates:
        return query, False
    left, right = candidates
    norm_query = normalize_answer(query)
    quoted = re.findall(r'"([^"]{2,80})"', question)
    parts = quoted[:1] + [left, right, _comparison_attribute(question)]
    shaped = " ".join(part for part in parts if part).strip()
    already_has_both = normalize_answer(left) in norm_query and normalize_answer(right) in norm_query
    query_words = query.split()
    if already_has_both and len(query_words) <= 12 and "?" not in query:
        return query, False
    return shaped or query, bool(shaped and shaped != query)


def _abcd_type(row: dict[str, Any]) -> str:
    assigned = str(row.get("assigned_type", "")).upper()
    stage = str(row.get("stage", ""))
    if assigned in {"A", "B", "C", "D"}:
        return assigned
    if stage == "type_a_answer":
        return "A"
    if stage in {"type_b_retrieve", "retrieve_1"} or assigned == "SEED":
        return "B"
    if stage == "type_c_refine":
        return "C"
    if stage == "type_d_answer":
        return "D"
    if "[ANSWER]" in str(row.get("response", "")):
        return "A"
    return "B"


def _stage_for_type(abcd_type: str) -> str:
    return {
        "A": "type_a_answer",
        "B": "type_b_retrieve",
        "C": "type_c_refine",
        "D": "type_d_answer",
    }.get(abcd_type, "type_b_retrieve")


def _has_reflection_fields(row: dict[str, Any]) -> bool:
    return bool(row.get("reflection_tokens"))


def _derive_reflect_dataset_v8(
    source_dir: str | Path,
    output_dir: str | Path,
    force: bool = False,
    teacher_enabled: bool = False,
    ablation_mode: str = "v8_full",
    teacher_model: str = "deepseek-v4-flash",
    teacher_base_url: str = "https://api.deepseek.com",
    teacher_max_records: int = 800,
    teacher_c2_reserve: int = DEFAULT_TEACHER_C2_RESERVE,
    teacher_concurrency: int = 6,
    teacher_timeout: int = 60,
    teacher_retries: int = 2,
    teacher_mock: bool = False,
    top_k: int = 3,
) -> dict[str, str]:
    """Derive v8 data: original GRIP A/B/C/D with reflection only for evidence steps."""
    presets = {
        "v8_full": {
            "use_reflection_tokens": True,
            "use_teacher": True,
            "upsample_refine": True,
            "strict_evidence_routing": True,
            "clean_retrieval_queries": True,
        },
        "hygiene_only": {
            "use_reflection_tokens": False,
            "use_teacher": False,
            "upsample_refine": False,
            "strict_evidence_routing": True,
            "clean_retrieval_queries": True,
        },
        "balance_only": {
            "use_reflection_tokens": False,
            "use_teacher": False,
            "upsample_refine": True,
            "strict_evidence_routing": True,
            "clean_retrieval_queries": True,
        },
        "teacher_no_reflect": {
            "use_reflection_tokens": False,
            "use_teacher": True,
            "upsample_refine": True,
            "strict_evidence_routing": True,
            "clean_retrieval_queries": True,
        },
        "reflect_no_teacher": {
            "use_reflection_tokens": True,
            "use_teacher": False,
            "upsample_refine": True,
            "strict_evidence_routing": True,
            "clean_retrieval_queries": True,
        },
    }
    if ablation_mode not in presets:
        raise ValueError(f"Unknown ablation_mode: {ablation_mode}")
    mode_cfg = presets[ablation_mode]
    use_reflection_tokens = bool(mode_cfg["use_reflection_tokens"])
    use_teacher = bool(teacher_enabled and mode_cfg["use_teacher"])
    upsample_refine = bool(mode_cfg["upsample_refine"])
    strict_evidence_routing = bool(mode_cfg["strict_evidence_routing"])
    clean_retrieval_queries = bool(mode_cfg["clean_retrieval_queries"])

    source = Path(source_dir)
    output = Path(output_dir)
    train_path = output / "train_sft.jsonl"
    eval_path = output / "eval_examples.jsonl"
    corpus_path = output / "corpus.jsonl"
    report_path = output / "data_report.json"
    if train_path.exists() and eval_path.exists() and corpus_path.exists() and not force:
        return {
            "train_sft": str(train_path),
            "eval_examples": str(eval_path),
            "corpus": str(corpus_path),
            "report": str(report_path),
        }

    train = read_jsonl(source / "train_sft.jsonl")
    eval_examples = read_jsonl(source / "eval_examples.jsonl")
    corpus = read_jsonl(source / "corpus.jsonl")
    doc_by_id = {str(doc["id"]): doc for doc in corpus}
    retriever = BM25Retriever(corpus)

    type_c_audit: dict[str, dict[str, Any]] = {}
    audit_path = source / "type_audit.jsonl"
    if audit_path.exists():
        for audit_row in read_jsonl(audit_path):
            if audit_row.get("assigned_type") == "C" and audit_row.get("source_id"):
                type_c_audit[str(audit_row["source_id"])] = audit_row

    transformed: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    query_shaped_count = 0
    upsampled_count = 0
    demoted_d_count = 0
    type_c_full_to_d_count = 0
    teacher_used_count = 0
    teacher_fallback_count = 0
    teacher_full_fallback_count = 0
    teacher_query_field_fallback_count = 0
    teacher_text_field_fallback_count = 0
    c1_teacher_tasks: list[dict[str, Any]] = []
    c1_teacher_keys: dict[str, str] = {}
    c1_teacher_results: dict[str, dict[str, Any]] = {}
    teacher_c1_called = 0
    teacher_c1_missed_by_cap = 0

    if use_teacher and teacher_max_records > 0:
        for row in train:
            if _abcd_type(row) != "C":
                continue
            question = str(row.get("question", ""))
            answer = str(row.get("answer", ""))
            retrieved_ids = [str(doc_id) for doc_id in row.get("retrieved_doc_ids", [])]
            docs = _docs_for_ids(doc_by_id, retrieved_ids)
            support_ids = {str(doc_id) for doc_id in row.get("gold_doc_ids", [])}
            support_docs = _docs_for_ids(doc_by_id, list(support_ids))
            audit_row = type_c_audit.get(str(row.get("source_id", "")), {})
            _, support, _ = _evidence_label(
                question,
                answer,
                docs,
                support_ids,
                bridge_valid=bool(audit_row.get("bridge_valid")),
            )
            if support == "full":
                continue
            _, _, audit_query = _audit_bridge_plan(audit_row)
            source_query = str(row.get("refined_query") or _extract_retrieve_query(str(row.get("response", ""))))
            target_doc = _target_support_doc(support_docs, set(_doc_ids(docs)), answer)
            rule_query = _rule_next_query(
                question,
                support_docs,
                docs,
                answer,
                fallback_query=str(audit_query or source_query),
            )
            c1_teacher_tasks.append(
                _make_reflect_teacher_task(
                    source_id=str(row.get("source_id", "")),
                    stage="type_c_refine",
                    question=question,
                    answer=answer,
                    current_docs=docs,
                    support_titles=[str(doc.get("title", "")) for doc in support_docs if str(doc.get("title", "")).strip()],
                    rule_query=rule_query,
                    target_doc=target_doc,
                )
            )
        if c1_teacher_tasks:
            from .deepseek_teacher import DeepSeekTypeCTeacher, teacher_cache_key

            teacher = DeepSeekTypeCTeacher(
                model=teacher_model,
                base_url=teacher_base_url,
                concurrency=teacher_concurrency,
                timeout=teacher_timeout,
                retries=teacher_retries,
                mock=teacher_mock,
            )
            capped_tasks = c1_teacher_tasks[: max(0, int(teacher_max_records))]
            c1_teacher_results = teacher.generate_batch(capped_tasks, cache_path=output / "reflect_teacher_cache.jsonl")
            teacher_c1_called = len(capped_tasks)
            teacher_c1_missed_by_cap = max(0, len(c1_teacher_tasks) - teacher_c1_called)
            for task in c1_teacher_tasks:
                key = teacher_cache_key(task)
                task["cache_key"] = key
                if task.get("source_id"):
                    c1_teacher_keys[str(task["source_id"])] = key

    for row in train:
        original_type = _abcd_type(row)
        item = dict(row)
        item["source_stage"] = row.get("stage", "")
        item["source_assigned_type"] = row.get("assigned_type", "")
        item["assigned_type"] = original_type
        item["stage"] = _stage_for_type(original_type)
        item.pop("reflection_relevance", None)
        item.pop("reflection_support", None)
        item.pop("reflection_label", None)
        item.pop("reflection_tokens", None)
        question = str(item.get("question", ""))
        answer = str(item.get("answer", ""))
        response = str(item.get("response", ""))

        if original_type == "A":
            item["prompt"] = str(row.get("prompt", ""))
            item["response"] = _direct_answer_response(answer)
            item["requires_reflection"] = False
            item["query_shaped"] = False

        elif original_type == "B":
            item["prompt"] = str(row.get("prompt", ""))
            query = _extract_retrieve_query(response) or question
            if clean_retrieval_queries:
                cleaned_query = _clean_retrieval_query(
                    question,
                    query,
                    answer,
                    remove_phrases=[str(item.get("backbone_direct_answer", ""))],
                )
            else:
                cleaned_query = query
            shaped_query, shaped = shape_comparison_query(question, cleaned_query)
            if shaped:
                query_shaped_count += 1
                item["original_refined_query"] = cleaned_query
            query = shaped_query if shaped else cleaned_query
            intermediary = "Need evidence to answer the question."
            if original_type == "B" and str(row.get("stage", "")) == "type_b_retrieve":
                raw_intermediary = re.sub(r"\[RETRIEVE\].*$", "", response, flags=re.IGNORECASE | re.DOTALL)
                raw_intermediary = _clean_teacher_text(raw_intermediary.replace("[INTERMEDIARY]", ""), max_words=28)
                if raw_intermediary:
                    intermediary = raw_intermediary
            item["response"] = _retrieve_response([], intermediary, query)
            item["refined_query"] = query
            item["query_shaped"] = shaped
            item["requires_reflection"] = False

        else:
            retrieved_ids = [str(doc_id) for doc_id in item.get("retrieved_doc_ids", [])]
            docs = _docs_for_ids(doc_by_id, retrieved_ids)
            support_ids = {str(doc_id) for doc_id in item.get("gold_doc_ids", [])}
            support_docs = _docs_for_ids(doc_by_id, list(support_ids))
            audit_row = type_c_audit.get(str(item.get("source_id", "")), {})
            bridge_entity, missing_target, audit_query = _audit_bridge_plan(audit_row)
            relevance, support, tokens = _evidence_label(
                question,
                answer,
                docs,
                support_ids,
                bridge_valid=bool(audit_row.get("bridge_valid")),
            )
            item["prompt"] = _reflect_prompt(str(row.get("prompt", ""))) if use_reflection_tokens else str(row.get("prompt", ""))
            item["requires_reflection"] = use_reflection_tokens
            item["strict_full"] = support == "full"

            if strict_evidence_routing and original_type == "D" and support != "full":
                original_type = "C"
                item["assigned_type"] = "C"
                item["stage"] = "type_c_refine"
                item["demoted_from_d"] = True
                demoted_d_count += 1
            elif strict_evidence_routing and original_type == "C" and support == "full":
                original_type = "D"
                item["assigned_type"] = "D"
                item["stage"] = "type_d_answer"
                item["promoted_from_c_full"] = True
                type_c_full_to_d_count += 1

            if original_type == "D":
                item["response"] = _grounded_answer_response(answer, docs, support_ids, use_reflection_tokens=use_reflection_tokens)
                item["query_shaped"] = False
                if use_reflection_tokens:
                    _set_reflection_fields(item, "relevant", "full", _reflection_tokens("relevant", "full"))
            else:
                source_query = str(item.get("refined_query") or _extract_retrieve_query(response))
                target_doc = _target_support_doc(support_docs, set(_doc_ids(docs)), answer)
                rule_query = _rule_next_query(
                    question,
                    support_docs,
                    docs,
                    answer,
                    fallback_query=str(audit_query or source_query),
                )
                fallback_intermediary = _type_c_intermediary(audit_row, bridge_entity, missing_target, relevance, support)
                c1_teacher_key = c1_teacher_keys.get(str(item.get("source_id", "")), "")
                teacher_plan = c1_teacher_results.get(c1_teacher_key, {})
                plan = _candidate_plan(
                    teacher_plan or _audit_as_teacher_plan(audit_row),
                    answer,
                    question,
                    docs,
                    support_ids,
                    relevance,
                    support,
                    fallback_intermediary,
                    str(audit_query or rule_query or source_query),
                )
                relevance, support, tokens = str(plan["relevance"]), str(plan["support"]), list(plan["tokens"])
                if support == "full":
                    item["assigned_type"] = "D"
                    item["stage"] = "type_d_answer"
                    item["promoted_from_c_full"] = True
                    item["response"] = _grounded_answer_response(answer, docs, support_ids, use_reflection_tokens=use_reflection_tokens)
                    if use_reflection_tokens:
                        _set_reflection_fields(item, "relevant", "full", _reflection_tokens("relevant", "full"))
                    type_c_full_to_d_count += 1
                    item["query_shaped"] = False
                else:
                    query = _clean_retrieval_query(question, str(plan["query"]), answer)
                    shaped_query, shaped = shape_comparison_query(question, query)
                    if shaped:
                        query_shaped_count += 1
                        item["original_refined_query"] = query
                    query = shaped_query if shaped else query
                    response_tokens = tokens if use_reflection_tokens else []
                    item["response"] = _retrieve_response(response_tokens, str(plan["intermediary"]), query)
                    item["refined_query"] = query
                    item["query_shaped"] = shaped
                    if use_reflection_tokens:
                        _set_reflection_fields(item, relevance, support, tokens)
                item["teacher_used"] = bool(plan["teacher_used"])
                if teacher_plan:
                    if plan["teacher_used"]:
                        teacher_used_count += 1
                    else:
                        teacher_fallback_count += 1
                        if plan.get("teacher_full_fallback"):
                            teacher_full_fallback_count += 1
                    if plan.get("teacher_query_fallback"):
                        teacher_query_field_fallback_count += 1
                    if plan.get("teacher_text_fallback"):
                        teacher_text_field_fallback_count += 1

            audit.append(
                {
                    "id": item.get("id"),
                    "source_id": item.get("source_id"),
                    "assigned_type": item.get("assigned_type"),
                    "stage": item.get("stage"),
                    "source_stage": item.get("source_stage"),
                    "reflection_relevance": item.get("reflection_relevance"),
                    "reflection_support": item.get("reflection_support"),
                    "reflection_label": item.get("reflection_label"),
                    "reflection_tokens": item.get("reflection_tokens", []),
                    "strict_full": item.get("strict_full", False),
                    "demoted_from_d": item.get("demoted_from_d", False),
                    "promoted_from_c_full": item.get("promoted_from_c_full", False),
                    "query": item.get("refined_query", ""),
                    "query_shaped": item.get("query_shaped", False),
                    "teacher_used": item.get("teacher_used", False),
                    "retrieved_doc_ids": retrieved_ids,
                    "gold_doc_ids": list(support_ids),
                }
            )

        transformed.append(item)
        if upsample_refine and item.get("assigned_type") == "C" and item.get("reflection_support") != "full":
            extra = dict(item)
            extra["id"] = f"{item.get('id')}:reflect_extra1"
            extra["upsampled"] = True
            transformed.append(extra)
            upsampled_count += 1

    stage_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    reflection_counts: dict[str, int] = {}
    relevance_counts: dict[str, int] = {}
    support_counts: dict[str, int] = {}
    reflection_records = 0
    ab_with_reflection = 0
    cd_missing_reflection = 0
    for item in transformed:
        stage = str(item.get("stage", "unknown"))
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        assigned = str(item.get("assigned_type", "unknown"))
        type_counts[assigned] = type_counts.get(assigned, 0) + 1
        has_reflection = _has_reflection_fields(item)
        if assigned in {"A", "B"} and has_reflection:
            ab_with_reflection += 1
        if assigned in {"C", "D"} and not has_reflection:
            cd_missing_reflection += 1
        if has_reflection:
            reflection_records += 1
            relevance = str(item.get("reflection_relevance", ""))
            support = str(item.get("reflection_support", ""))
            label = _reflection_label(relevance, support)
            reflection_counts[label] = reflection_counts.get(label, 0) + 1
            relevance_counts[relevance] = relevance_counts.get(relevance, 0) + 1
            support_counts[support] = support_counts.get(support, 0) + 1

    write_jsonl(train_path, transformed)
    write_jsonl(eval_path, eval_examples)
    write_jsonl(corpus_path, corpus)
    write_jsonl(output / "reflect_audit.jsonl", audit)

    source_report = read_json(source / "data_report.json") if (source / "data_report.json").exists() else {}
    report = dict(source_report)
    report.update(
        {
            "sft_mode": "paper_reflect_lite",
            "reflect_version": "v8_abcd_reflect",
            "ablation_mode": ablation_mode,
            "use_reflection_tokens": use_reflection_tokens,
            "use_teacher": use_teacher,
            "upsample_refine": upsample_refine,
            "strict_evidence_routing": strict_evidence_routing,
            "clean_retrieval_queries": clean_retrieval_queries,
            "source_sft_mode": source_report.get("sft_mode", "paper_faithful_lite"),
            "source_data_dir": str(source),
            "output_dir": str(output),
            "sft_records": len(transformed),
            "eval_examples": len(eval_examples),
            "documents": len(corpus),
            "stage_counts": stage_counts,
            "type_counts": type_counts,
            "public_stage_names": sorted(stage_counts),
            "reflection_counts": reflection_counts,
            "relevance_counts": relevance_counts,
            "support_counts": support_counts,
            "reflection_records": reflection_records,
            "non_none_evidence_records": reflection_records - support_counts.get("none", 0),
            "ab_with_reflection_count": ab_with_reflection,
            "cd_missing_reflection_count": cd_missing_reflection,
            "query_shaped_count": query_shaped_count,
            "upsampled_refine_records": upsampled_count,
            "demoted_d_to_c_count": demoted_d_count,
            "type_c_full_to_d_count": type_c_full_to_d_count,
            "answer_reader_records": 0,
            "type_c2_records": 0,
            "type_c2_answer_records": 0,
            "stop_extra_records": 0,
            "teacher_enabled": bool(use_teacher),
            "teacher_model": teacher_model,
            "teacher_max_records": int(teacher_max_records),
            "teacher_c2_reserve": int(teacher_c2_reserve),
            "c1_teacher_tasks": len(c1_teacher_tasks),
            "c1_teacher_called": teacher_c1_called,
            "c1_teacher_missed_by_cap": teacher_c1_missed_by_cap,
            "c2_teacher_budget": 0,
            "c2_teacher_tasks": 0,
            "c2_teacher_called": 0,
            "c2_teacher_missed_by_cap": 0,
            "teacher_used_count": teacher_used_count,
            "teacher_fallback_count": teacher_fallback_count,
            "teacher_full_fallback_count": teacher_full_fallback_count,
            "teacher_query_field_fallback_count": teacher_query_field_fallback_count,
            "teacher_text_field_fallback_count": teacher_text_field_fallback_count,
            "teacher_label_field_fallback_count": 0,
            "reflection_tokens": [
                REL_RELEVANT,
                REL_NOISY,
                SUP_FULL,
                SUP_PARTIAL,
                SUP_NONE,
            ]
            if use_reflection_tokens
            else [],
        }
    )
    write_json(report_path, report)
    write_json(
        output / "reflect_distribution.json",
        {
            "stage_counts": stage_counts,
            "type_counts": type_counts,
            "ablation_mode": ablation_mode,
            "use_reflection_tokens": use_reflection_tokens,
            "use_teacher": use_teacher,
            "upsample_refine": upsample_refine,
            "strict_evidence_routing": strict_evidence_routing,
            "clean_retrieval_queries": clean_retrieval_queries,
            "reflection_counts": reflection_counts,
            "relevance_counts": relevance_counts,
            "support_counts": support_counts,
            "reflection_records": reflection_records,
            "ab_with_reflection_count": ab_with_reflection,
            "cd_missing_reflection_count": cd_missing_reflection,
            "query_shaped_count": query_shaped_count,
            "upsampled_refine_records": upsampled_count,
            "demoted_d_to_c_count": demoted_d_count,
            "type_c_full_to_d_count": type_c_full_to_d_count,
            "teacher_used_count": teacher_used_count,
            "teacher_fallback_count": teacher_fallback_count,
            "teacher_full_fallback_count": teacher_full_fallback_count,
            "teacher_query_field_fallback_count": teacher_query_field_fallback_count,
            "teacher_text_field_fallback_count": teacher_text_field_fallback_count,
            "c1_teacher_tasks": len(c1_teacher_tasks),
            "c1_teacher_called": teacher_c1_called,
            "c1_teacher_missed_by_cap": teacher_c1_missed_by_cap,
            "audit_records": len(audit),
        },
    )
    _write_reflect_sample(audit, output / "reflect_audit_sample.md")
    return {
        "train_sft": str(train_path),
        "eval_examples": str(eval_path),
        "corpus": str(corpus_path),
        "report": str(report_path),
    }


def derive_reflect_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    force: bool = False,
    teacher_enabled: bool = False,
    ablation_mode: str = "v8_full",
    teacher_model: str = "deepseek-v4-flash",
    teacher_base_url: str = "https://api.deepseek.com",
    teacher_max_records: int = 800,
    teacher_c2_reserve: int = DEFAULT_TEACHER_C2_RESERVE,
    teacher_concurrency: int = 6,
    teacher_timeout: int = 60,
    teacher_retries: int = 2,
    teacher_mock: bool = False,
    top_k: int = 3,
) -> dict[str, str]:
    """Derive GRIP-Reflect Lite SFT data from Paper-Faithful Lite artifacts."""
    return _derive_reflect_dataset_v8(
        source_dir=source_dir,
        output_dir=output_dir,
        force=force,
        teacher_enabled=teacher_enabled,
        ablation_mode=ablation_mode,
        teacher_model=teacher_model,
        teacher_base_url=teacher_base_url,
        teacher_max_records=teacher_max_records,
        teacher_c2_reserve=teacher_c2_reserve,
        teacher_concurrency=teacher_concurrency,
        teacher_timeout=teacher_timeout,
        teacher_retries=teacher_retries,
        teacher_mock=teacher_mock,
        top_k=top_k,
    )
    source = Path(source_dir)
    output = Path(output_dir)
    train_path = output / "train_sft.jsonl"
    eval_path = output / "eval_examples.jsonl"
    corpus_path = output / "corpus.jsonl"
    report_path = output / "data_report.json"
    if train_path.exists() and eval_path.exists() and corpus_path.exists() and not force:
        return {
            "train_sft": str(train_path),
            "eval_examples": str(eval_path),
            "corpus": str(corpus_path),
            "report": str(report_path),
        }

    train = read_jsonl(source / "train_sft.jsonl")
    eval_examples = read_jsonl(source / "eval_examples.jsonl")
    corpus = read_jsonl(source / "corpus.jsonl")
    doc_by_id = {str(doc["id"]): doc for doc in corpus}
    retriever = BM25Retriever(corpus)
    type_c_audit: dict[str, dict[str, Any]] = {}
    audit_path = source / "type_audit.jsonl"
    if audit_path.exists():
        for audit_row in read_jsonl(audit_path):
            if audit_row.get("assigned_type") == "C" and audit_row.get("source_id"):
                type_c_audit[str(audit_row["source_id"])] = audit_row

    transformed: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    c2_candidates: list[dict[str, Any]] = []
    query_shaped_count = 0
    upsampled_count = 0
    stop_extra_count = 0
    answer_reader_count = 0
    c2_count = 0
    c2_answer_count = 0
    teacher_used_count = 0
    teacher_fallback_count = 0
    teacher_full_fallback_count = 0
    teacher_query_field_fallback_count = 0
    teacher_text_field_fallback_count = 0
    teacher_label_field_fallback_count = 0
    c1_teacher_tasks: list[dict[str, Any]] = []
    c1_teacher_keys: dict[str, str] = {}
    c1_teacher_results: dict[str, dict[str, Any]] = {}
    teacher_budget_used = 0
    teacher_c1_called = 0
    teacher_c1_missed_by_cap = 0
    teacher_c2_called = 0
    teacher_c2_missed_by_cap = 0

    if teacher_enabled and teacher_max_records > 0:
        for row in train:
            assigned_type = str(row.get("assigned_type", ""))
            stage = str(row.get("stage", ""))
            if assigned_type != "C" and stage != "type_c_refine":
                continue
            question = str(row.get("question", ""))
            answer = str(row.get("answer", ""))
            retrieved_ids = [str(doc_id) for doc_id in row.get("retrieved_doc_ids", [])]
            docs = _docs_for_ids(doc_by_id, retrieved_ids)
            support_ids = {str(doc_id) for doc_id in row.get("gold_doc_ids", [])}
            support_docs = _docs_for_ids(doc_by_id, list(support_ids))
            audit_row = type_c_audit.get(str(row.get("source_id", "")), {})
            _, _, audit_query = _audit_bridge_plan(audit_row)
            _, support, _ = _evidence_label(
                question,
                answer,
                docs,
                support_ids,
                bridge_valid=bool(audit_row.get("bridge_valid")),
            )
            if support == "full":
                continue
            fallback_query = str(audit_query or row.get("refined_query") or _extract_retrieve_query(str(row.get("response", ""))))
            seen_ids = set(_doc_ids(docs))
            target_doc = _target_support_doc(support_docs, seen_ids, answer)
            rule_query = _rule_next_query(question, support_docs, docs, answer, fallback_query=fallback_query)
            task = _make_reflect_teacher_task(
                source_id=str(row.get("source_id", "")),
                stage="type_c_refine",
                question=question,
                answer=answer,
                current_docs=docs,
                support_titles=[str(doc.get("title", "")) for doc in support_docs if str(doc.get("title", "")).strip()],
                rule_query=rule_query,
                target_doc=target_doc,
            )
            c1_teacher_tasks.append(task)
        if c1_teacher_tasks:
            from .deepseek_teacher import DeepSeekTypeCTeacher, teacher_cache_key

            teacher = DeepSeekTypeCTeacher(
                model=teacher_model,
                base_url=teacher_base_url,
                concurrency=teacher_concurrency,
                timeout=teacher_timeout,
                retries=teacher_retries,
                mock=teacher_mock,
            )
            c1_budget = max(0, int(teacher_max_records) - max(0, int(teacher_c2_reserve)))
            capped_tasks = c1_teacher_tasks[:c1_budget]
            c1_teacher_results = teacher.generate_batch(capped_tasks, cache_path=output / "reflect_teacher_cache.jsonl")
            teacher_budget_used = len(capped_tasks)
            teacher_c1_called = len(capped_tasks)
            teacher_c1_missed_by_cap = max(0, len(c1_teacher_tasks) - teacher_c1_called)
            for task in c1_teacher_tasks:
                key = teacher_cache_key(task)
                task["cache_key"] = key
                if task.get("source_id"):
                    c1_teacher_keys[str(task["source_id"])] = key

    for row in train:
        item = dict(row)
        item["prompt"] = _reflect_prompt(str(item.get("prompt", "")))
        assigned_type = str(item.get("assigned_type", ""))
        stage = str(item.get("stage", ""))
        response = str(item.get("response", ""))

        if assigned_type == "D" or stage == "type_d_answer":
            retrieved_ids = [str(doc_id) for doc_id in item.get("retrieved_doc_ids", [])]
            docs = _docs_for_ids(doc_by_id, retrieved_ids)
            support_ids = {str(doc_id) for doc_id in item.get("gold_doc_ids", [])}
            relevance, support, tokens = _evidence_label(
                str(item.get("question", "")),
                str(item.get("answer", "")),
                docs,
                support_ids,
            )
            if support == "full":
                item["response"] = _grounded_answer_response(str(item.get("answer", "")), docs, support_ids)
            else:
                query = str(item.get("refined_query") or _fallback_query(str(item.get("question", ""))))
                item["response"] = _retrieve_response(
                    tokens,
                    "Current evidence is not enough supporting evidence for the answer; retrieve stronger support.",
                    query,
                )
            _set_reflection_fields(item, relevance, support, tokens)
            item["strict_full"] = support == "full"
            audit.append(
                {
                    "id": item.get("id"),
                    "source_id": item.get("source_id"),
                    "assigned_type": assigned_type,
                    "reflection_relevance": relevance,
                    "reflection_support": support,
                    "reflection_label": item["reflection_label"],
                    "reflection_tokens": tokens,
                    "query_shaped": False,
                    "strict_full": support == "full",
                }
            )
        elif assigned_type == "C" or stage == "type_c_refine":
            retrieved_ids = [str(doc_id) for doc_id in item.get("retrieved_doc_ids", [])]
            docs = _docs_for_ids(doc_by_id, retrieved_ids)
            support_ids = {str(doc_id) for doc_id in item.get("gold_doc_ids", [])}
            support_docs = _docs_for_ids(doc_by_id, list(support_ids))
            audit_row = type_c_audit.get(str(item.get("source_id", "")), {})
            bridge_entity, missing_target, audit_query = _audit_bridge_plan(audit_row)
            relevance, support, tokens = _evidence_label(
                str(item.get("question", "")),
                str(item.get("answer", "")),
                docs,
                support_ids,
                bridge_valid=bool(audit_row.get("bridge_valid")),
            )
            source_query = str(item.get("refined_query") or _extract_retrieve_query(str(item.get("response", ""))))
            seen_ids = set(_doc_ids(docs))
            target_doc = _target_support_doc(support_docs, seen_ids, str(item.get("answer", "")))
            rule_query = _rule_next_query(
                str(item.get("question", "")),
                support_docs,
                docs,
                str(item.get("answer", "")),
                fallback_query=source_query,
            )
            query = str(audit_query or rule_query or source_query)
            fallback_intermediary = _type_c_intermediary(audit_row, bridge_entity, missing_target, relevance, support)
            c1_teacher_key = c1_teacher_keys.get(str(item.get("source_id", "")), "")
            teacher_plan = c1_teacher_results.get(c1_teacher_key, {})
            plan = _candidate_plan(
                teacher_plan or _audit_as_teacher_plan(audit_row),
                str(item.get("answer", "")),
                str(item.get("question", "")),
                docs,
                support_ids,
                relevance,
                support,
                fallback_intermediary,
                query,
            )
            relevance, support, tokens = plan["relevance"], plan["support"], plan["tokens"]
            type_c_full_stop = support == "full"
            query = ""
            shaped_query = ""
            shaped = False
            if type_c_full_stop:
                item["stage"] = "type_d_answer_from_type_c_full"
                item["assigned_type"] = "D"
                item["response"] = _grounded_answer_response(str(item.get("answer", "")), docs, support_ids)
                item["strict_full"] = True
                item["stop_from_type_c_full"] = True
            else:
                query = _clean_retrieval_query(str(item.get("question", "")), str(plan["query"]), str(item.get("answer", "")))
                shaped_query, shaped = shape_comparison_query(str(item.get("question", "")), query)
                if shaped:
                    item["original_refined_query"] = query
                    item["refined_query"] = shaped_query
                    query_shaped_count += 1
                else:
                    item["refined_query"] = query
                intermediary = plan["intermediary"]
                item["response"] = _retrieve_response(tokens, intermediary, shaped_query if shaped else query)
            _set_reflection_fields(item, relevance, support, tokens)
            item["query_shaped"] = shaped
            item["teacher_used"] = plan["teacher_used"]
            if teacher_plan:
                if plan["teacher_used"]:
                    teacher_used_count += 1
                else:
                    teacher_fallback_count += 1
                    if plan.get("teacher_full_fallback"):
                        teacher_full_fallback_count += 1
                if plan.get("teacher_query_fallback"):
                    teacher_query_field_fallback_count += 1
                if plan.get("teacher_text_fallback"):
                    teacher_text_field_fallback_count += 1
                if plan.get("teacher_label_fallback"):
                    teacher_label_field_fallback_count += 1
            audit.append(
                {
                    "id": item.get("id"),
                    "source_id": item.get("source_id"),
                    "assigned_type": assigned_type,
                    "reflection_relevance": relevance,
                    "reflection_support": support,
                    "reflection_label": item["reflection_label"],
                    "reflection_tokens": tokens,
                    "bridge_entity": bridge_entity,
                    "missing_target": missing_target,
                    "teacher_intermediary": audit_row.get("teacher_intermediary", ""),
                    "teacher_used": plan["teacher_used"],
                    "teacher_status": plan["teacher_status"],
                    "teacher_query_leaked": plan["teacher_query_leaked"],
                    "teacher_text_leaked": plan["teacher_text_leaked"],
                    "query": shaped_query if shaped else query,
                    "original_query": query,
                    "query_shaped": shaped,
                    "retrieved_doc_ids": retrieved_ids,
                    "gold_doc_ids": list(support_ids),
                }
            )
            if type_c_full_stop:
                selected_query = ""
                combined_docs = docs
            else:
                selected_query = shaped_query if shaped else query
                first_ids = set(retrieved_ids)
                selected_docs = retriever.retrieve(selected_query, top_k=top_k, exclude_ids=first_ids) if selected_query else []
                combined_docs = _dedupe_docs(docs + selected_docs)
            if (not type_c_full_stop) and _full_support_ready(str(item.get("question", "")), str(item.get("answer", "")), combined_docs, support_ids):
                stop_item = {
                    "id": f"{item.get('source_id')}:type_d_answer_after_c1_stop",
                    "source_id": item.get("source_id"),
                    "stage": "type_d_answer_after_c1",
                    "assigned_type": "D",
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "prompt": build_reflect_control_prompt(str(item.get("question", "")), combined_docs),
                    "response": _grounded_answer_response(str(item.get("answer", "")), combined_docs, support_ids),
                    "gold_doc_ids": list(support_ids),
                    "retrieved_doc_ids": _doc_ids(combined_docs),
                    "refined_query": selected_query,
                    "reflection_relevance": "relevant",
                    "reflection_support": "full",
                    "reflection_label": "relevant_full",
                    "reflection_tokens": _reflection_tokens("relevant", "full"),
                    "strict_full": True,
                    "stop_correction": True,
                }
                if stop_extra_count < MAX_STOP_CORRECTIONS:
                    transformed.append(stop_item)
                    stop_extra_count += 1
                    audit.append(
                        {
                            "id": stop_item["id"],
                            "source_id": item.get("source_id"),
                            "assigned_type": "D",
                            "reflection_label": "relevant_full",
                            "reflection_tokens": stop_item["reflection_tokens"],
                            "strict_full": True,
                            "stop_correction": True,
                            "retrieved_doc_ids": _doc_ids(combined_docs),
                        }
                    )
            elif (not type_c_full_stop) and combined_docs:
                seen_ids = set(_doc_ids(combined_docs))
                target_doc = _target_support_doc(support_docs, seen_ids, str(item.get("answer", "")))
                rule_c2_query = _rule_next_query(
                    str(item.get("question", "")),
                    support_docs,
                    combined_docs,
                    str(item.get("answer", "")),
                    fallback_query=selected_query,
                )
                c2_candidates.append(
                    {
                        "base_item": item,
                        "current_docs": combined_docs,
                        "support_docs": support_docs,
                        "support_ids": support_ids,
                        "support_titles": [str(doc.get("title", "")) for doc in support_docs if str(doc.get("title", "")).strip()],
                        "target_doc": target_doc,
                        "rule_query": rule_c2_query,
                        "c1_query": selected_query,
                    }
                )
        elif "[ANSWER]" in response:
            relevance, support, tokens = "noisy", "none", [REL_NOISY, SUP_NONE]
            if assigned_type == "A" or stage == "type_a_answer":
                item["response"] = _direct_answer_response(str(item.get("answer", "")))
                item["direct_answer_preserved"] = True
            else:
                item["response"] = _retrieve_response(
                    tokens,
                    "Need evidence before answering the question.",
                    _fallback_query(str(item.get("question", ""))),
                )
            _set_reflection_fields(item, relevance, support, tokens)
            item["query_shaped"] = False
            audit.append(
                {
                    "id": item.get("id"),
                    "source_id": item.get("source_id"),
                    "assigned_type": assigned_type,
                    "reflection_relevance": relevance,
                    "reflection_support": support,
                    "reflection_label": item["reflection_label"],
                    "reflection_tokens": tokens,
                    "query_shaped": False,
                }
            )
        elif "[RETRIEVE]" in response:
            relevance, support, tokens = "noisy", "none", [REL_NOISY, SUP_NONE]
            cleaned_response = response
            if assigned_type == "B" or stage == "type_b_retrieve":
                query = _extract_retrieve_query(response)
                cleaned_query = _clean_retrieval_query(
                    str(item.get("question", "")),
                    query,
                    str(item.get("answer", "")),
                    remove_phrases=[str(item.get("backbone_direct_answer", ""))],
                )
                cleaned_response = _replace_retrieve_query(response, cleaned_query)
                item["refined_query"] = cleaned_query
            elif assigned_type == "seed" or stage == "retrieve_1":
                query = _extract_retrieve_query(response)
                shaped_query, shaped = shape_comparison_query(str(item.get("question", "")), query)
                if shaped:
                    cleaned_response = _replace_retrieve_query(response, shaped_query)
                    item["refined_query"] = shaped_query
                    item["query_shaped"] = True
                    query_shaped_count += 1
            item["response"] = _prepend_reflection(cleaned_response, tokens)
            _set_reflection_fields(item, relevance, support, tokens)
            item.setdefault("query_shaped", False)
            audit.append(
                {
                    "id": item.get("id"),
                    "source_id": item.get("source_id"),
                    "assigned_type": assigned_type,
                    "reflection_relevance": relevance,
                    "reflection_support": support,
                    "reflection_label": item["reflection_label"],
                    "reflection_tokens": tokens,
                    "query_shaped": False,
                }
            )
        else:
            relevance, support, tokens = "noisy", "none", [REL_NOISY, SUP_NONE]
            item["response"] = _prepend_reflection(response, tokens)
            _set_reflection_fields(item, relevance, support, tokens)
            item["query_shaped"] = False

        transformed.append(item)
        extra_copies = 0
        if assigned_type == "B" or stage == "type_b_retrieve":
            extra_copies = 1
        elif (assigned_type == "C" or stage == "type_c_refine") and item.get("reflection_support") != "full":
            extra_copies = 1
        for copy_idx in range(extra_copies):
            extra = dict(item)
            extra["id"] = f"{item.get('id')}:reflect_extra{copy_idx + 1}"
            extra["upsampled"] = True
            transformed.append(extra)
            upsampled_count += 1

    answer_reader_seen: set[str] = set()
    for row in train:
        if answer_reader_count >= ANSWER_READER_CAP:
            break
        source_id = str(row.get("source_id") or row.get("id") or "")
        if not source_id or source_id in answer_reader_seen:
            continue
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        support_ids = {str(doc_id) for doc_id in row.get("gold_doc_ids", [])}
        if not question or not answer or not support_ids:
            continue
        support_docs = _docs_for_ids(doc_by_id, list(support_ids))
        if not _full_support_ready(question, answer, support_docs, support_ids):
            continue
        answer_reader_seen.add(source_id)
        reader_item = {
            "id": f"{source_id}:answer_reader",
            "source_id": source_id,
            "stage": "answer_reader",
            "assigned_type": "D",
            "question": question,
            "answer": answer,
            "prompt": build_reflect_control_prompt(question, support_docs),
            "response": _grounded_answer_response(answer, support_docs, support_ids),
            "gold_doc_ids": list(support_ids),
            "retrieved_doc_ids": _doc_ids(support_docs),
            "reflection_relevance": "relevant",
            "reflection_support": "full",
            "reflection_label": "relevant_full",
            "reflection_tokens": _reflection_tokens("relevant", "full"),
            "strict_full": True,
            "answer_reader": True,
        }
        transformed.append(reader_item)
        answer_reader_count += 1
        audit.append(
            {
                "id": reader_item["id"],
                "source_id": source_id,
                "assigned_type": "D",
                "reflection_label": "relevant_full",
                "reflection_tokens": reader_item["reflection_tokens"],
                "strict_full": True,
                "answer_reader": True,
                "retrieved_doc_ids": _doc_ids(support_docs),
            }
        )

    c2_tasks: list[dict[str, Any]] = []
    for candidate in c2_candidates:
        base = candidate["base_item"]
        c2_tasks.append(
            _make_reflect_teacher_task(
                source_id=str(base.get("source_id", "")),
                stage="type_c2_refine",
                question=str(base.get("question", "")),
                answer=str(base.get("answer", "")),
                current_docs=candidate["current_docs"],
                support_titles=candidate["support_titles"],
                rule_query=str(candidate["rule_query"]),
                target_doc=candidate["target_doc"],
            )
        )

    c2_teacher_results: dict[str, dict[str, Any]] = {}
    remaining_teacher_budget = max(0, int(teacher_max_records) - teacher_budget_used)
    if teacher_enabled and c2_tasks and remaining_teacher_budget > 0:
        from .deepseek_teacher import DeepSeekTypeCTeacher, teacher_cache_key

        teacher = DeepSeekTypeCTeacher(
            model=teacher_model,
            base_url=teacher_base_url,
            concurrency=teacher_concurrency,
            timeout=teacher_timeout,
            retries=teacher_retries,
            mock=teacher_mock,
        )
        capped_tasks = c2_tasks[:remaining_teacher_budget]
        c2_teacher_results = teacher.generate_batch(capped_tasks, cache_path=output / "reflect_teacher_cache.jsonl")
        teacher_c2_called = len(capped_tasks)
        for task in c2_tasks:
            task["cache_key"] = teacher_cache_key(task)
    elif c2_tasks:
        teacher_c2_called = 0
    teacher_c2_missed_by_cap = max(0, len(c2_tasks) - teacher_c2_called) if teacher_enabled else 0

    for candidate, task in zip(c2_candidates, c2_tasks):
        base = candidate["base_item"]
        question = str(base.get("question", ""))
        answer = str(base.get("answer", ""))
        current_docs = candidate["current_docs"]
        support_ids = candidate["support_ids"]
        relevance, support, tokens = _evidence_label(question, answer, current_docs, support_ids)
        fallback_intermediary = (
            "Current evidence is relevant but still misses the answer-supporting fact."
            if support == "partial"
            else "Current evidence is not reliable enough; retrieve stronger supporting evidence for the question."
        )
        teacher_row = c2_teacher_results.get(str(task.get("cache_key", "")), {})
        plan = _candidate_plan(
            teacher_row,
            answer,
            question,
            current_docs,
            support_ids,
            relevance,
            support,
            fallback_intermediary,
            str(candidate["rule_query"]),
        )
        c2_full_stop = str(plan["support"]) == "full"
        selected_query = ""
        shaped = False
        if not c2_full_stop:
            selected_query = _clean_retrieval_query(
                question,
                str(plan["query"] or candidate["rule_query"] or _fallback_query(question)),
                answer,
            )
            if normalize_answer(selected_query) == normalize_answer(str(candidate.get("c1_query", ""))):
                selected_query = _rule_next_query(
                    question,
                    candidate["support_docs"],
                    current_docs,
                    answer,
                    fallback_query=selected_query,
                )
            shaped_query, shaped = shape_comparison_query(question, selected_query)
            selected_query = shaped_query if shaped else selected_query
        c2_item = {
            "id": f"{base.get('source_id')}:type_c2_refine",
            "source_id": base.get("source_id"),
            "stage": "type_d_answer_from_c2_full" if c2_full_stop else "type_c2_refine",
            "assigned_type": "D" if c2_full_stop else "C2",
            "question": question,
            "answer": answer,
            "prompt": build_reflect_control_prompt(question, current_docs),
            "response": _grounded_answer_response(answer, current_docs, support_ids)
            if c2_full_stop
            else _retrieve_response(plan["tokens"], plan["intermediary"], selected_query),
            "gold_doc_ids": list(support_ids),
            "retrieved_doc_ids": _doc_ids(current_docs),
            "refined_query": selected_query,
            "c1_query": candidate.get("c1_query", ""),
            "teacher_used": bool(plan["teacher_used"]),
            "teacher_status": plan["teacher_status"],
            "query_shaped": shaped,
            "strict_full": c2_full_stop,
        }
        _set_reflection_fields(c2_item, str(plan["relevance"]), str(plan["support"]), list(plan["tokens"]))
        transformed.append(c2_item)
        if c2_full_stop:
            c2_answer_count += 1
        else:
            c2_count += 1
        if c2_item.get("reflection_support") != "full":
            extra = dict(c2_item)
            extra["id"] = f"{c2_item.get('id')}:reflect_extra1"
            extra["upsampled"] = True
            transformed.append(extra)
            upsampled_count += 1
        if teacher_row:
            if plan["teacher_used"]:
                teacher_used_count += 1
            else:
                teacher_fallback_count += 1
                if plan.get("teacher_full_fallback"):
                    teacher_full_fallback_count += 1
            if plan.get("teacher_query_fallback"):
                teacher_query_field_fallback_count += 1
            if plan.get("teacher_text_fallback"):
                teacher_text_field_fallback_count += 1
            if plan.get("teacher_label_fallback"):
                teacher_label_field_fallback_count += 1
        audit.append(
            {
                "id": c2_item["id"],
                "source_id": base.get("source_id"),
                "assigned_type": c2_item["assigned_type"],
                "reflection_relevance": c2_item["reflection_relevance"],
                "reflection_support": c2_item["reflection_support"],
                "reflection_label": c2_item["reflection_label"],
                "reflection_tokens": c2_item["reflection_tokens"],
                "query": selected_query,
                "c1_query": candidate.get("c1_query", ""),
                "teacher_used": plan["teacher_used"],
                "teacher_status": plan["teacher_status"],
                "teacher_query_leaked": plan["teacher_query_leaked"],
                "teacher_text_leaked": plan["teacher_text_leaked"],
                "retrieved_doc_ids": _doc_ids(current_docs),
                "gold_doc_ids": list(support_ids),
            }
        )

        exclude_ids = set(_doc_ids(current_docs))
        c2_docs = [] if c2_full_stop else (retriever.retrieve(selected_query, top_k=top_k, exclude_ids=exclude_ids) if selected_query else [])
        combined2_docs = _dedupe_docs(current_docs + c2_docs)
        if (not c2_full_stop) and _full_support_ready(question, answer, combined2_docs, support_ids):
            answer_item = {
                "id": f"{base.get('source_id')}:type_d_answer_after_c2",
                "source_id": base.get("source_id"),
                "stage": "type_d_answer_after_c2",
                "assigned_type": "D",
                "question": question,
                "answer": answer,
                "prompt": build_reflect_control_prompt(question, combined2_docs),
                "response": _grounded_answer_response(answer, combined2_docs, support_ids),
                "gold_doc_ids": list(support_ids),
                "retrieved_doc_ids": _doc_ids(combined2_docs),
                "refined_query": selected_query,
                "c1_query": candidate.get("c1_query", ""),
                "reflection_relevance": "relevant",
                "reflection_support": "full",
                "reflection_label": "relevant_full",
                "reflection_tokens": _reflection_tokens("relevant", "full"),
                "strict_full": True,
                "stop_correction": True,
            }
            if stop_extra_count < MAX_STOP_CORRECTIONS:
                transformed.append(answer_item)
                c2_answer_count += 1
                stop_extra_count += 1
                audit.append(
                    {
                        "id": answer_item["id"],
                        "source_id": base.get("source_id"),
                        "assigned_type": "D",
                        "reflection_label": "relevant_full",
                        "reflection_tokens": answer_item["reflection_tokens"],
                        "strict_full": True,
                        "stop_correction": True,
                        "retrieved_doc_ids": _doc_ids(combined2_docs),
                        "from_c2": True,
                    }
                )

    stage_counts: dict[str, int] = {}
    reflection_counts: dict[str, int] = {}
    relevance_counts: dict[str, int] = {}
    support_counts: dict[str, int] = {}
    for item in transformed:
        stage = str(item.get("stage", "unknown"))
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        relevance = str(item.get("reflection_relevance", "noisy"))
        support = str(item.get("reflection_support", "none"))
        label = _reflection_label(relevance, support)
        reflection_counts[label] = reflection_counts.get(label, 0) + 1
        relevance_counts[relevance] = relevance_counts.get(relevance, 0) + 1
        support_counts[support] = support_counts.get(support, 0) + 1
    training_reflection_records = len(transformed)
    non_none_evidence_records = training_reflection_records - support_counts.get("none", 0)

    write_jsonl(train_path, transformed)
    write_jsonl(eval_path, eval_examples)
    write_jsonl(corpus_path, corpus)
    write_jsonl(output / "reflect_audit.jsonl", audit)

    source_report = read_json(source / "data_report.json") if (source / "data_report.json").exists() else {}
    report = dict(source_report)
    report.update(
        {
            "sft_mode": "paper_reflect_lite",
            "reflect_version": "v7_answer_grounded",
            "source_sft_mode": source_report.get("sft_mode", "paper_faithful_lite"),
            "source_data_dir": str(source),
            "output_dir": str(output),
            "sft_records": len(transformed),
            "eval_examples": len(eval_examples),
            "documents": len(corpus),
            "stage_counts": stage_counts,
            "reflection_counts": reflection_counts,
            "relevance_counts": relevance_counts,
            "support_counts": support_counts,
            "reflection_records": training_reflection_records,
            "non_none_evidence_records": non_none_evidence_records,
            "source_reflection_audit_records": len(audit),
            "query_shaped_count": query_shaped_count,
            "upsampled_refine_records": upsampled_count,
            "stop_extra_records": stop_extra_count,
            "max_stop_corrections": MAX_STOP_CORRECTIONS,
            "answer_reader_records": answer_reader_count,
            "answer_reader_cap": ANSWER_READER_CAP,
            "type_c2_records": c2_count,
            "type_c2_answer_records": c2_answer_count,
            "teacher_enabled": bool(teacher_enabled),
            "teacher_model": teacher_model,
            "teacher_max_records": int(teacher_max_records),
            "teacher_c2_reserve": int(teacher_c2_reserve),
            "c1_teacher_tasks": len(c1_teacher_tasks),
            "c1_teacher_called": teacher_c1_called,
            "c1_teacher_missed_by_cap": teacher_c1_missed_by_cap,
            "c2_teacher_budget": remaining_teacher_budget,
            "c2_teacher_tasks": len(c2_tasks),
            "c2_teacher_called": teacher_c2_called,
            "c2_teacher_missed_by_cap": teacher_c2_missed_by_cap,
            "teacher_used_count": teacher_used_count,
            "teacher_fallback_count": teacher_fallback_count,
            "teacher_full_fallback_count": teacher_full_fallback_count,
            "teacher_query_field_fallback_count": teacher_query_field_fallback_count,
            "teacher_text_field_fallback_count": teacher_text_field_fallback_count,
            "teacher_label_field_fallback_count": teacher_label_field_fallback_count,
            "reflection_tokens": [
                REL_RELEVANT,
                REL_NOISY,
                SUP_FULL,
                SUP_PARTIAL,
                SUP_NONE,
            ],
        }
    )
    write_json(report_path, report)
    write_json(
        output / "reflect_distribution.json",
        {
            "reflection_counts": reflection_counts,
            "relevance_counts": relevance_counts,
            "support_counts": support_counts,
            "stage_counts": stage_counts,
            "query_shaped_count": query_shaped_count,
            "upsampled_refine_records": upsampled_count,
            "stop_extra_records": stop_extra_count,
            "max_stop_corrections": MAX_STOP_CORRECTIONS,
            "answer_reader_records": answer_reader_count,
            "type_c2_records": c2_count,
            "type_c2_answer_records": c2_answer_count,
            "c1_teacher_tasks": len(c1_teacher_tasks),
            "c1_teacher_called": teacher_c1_called,
            "c1_teacher_missed_by_cap": teacher_c1_missed_by_cap,
            "c2_teacher_budget": remaining_teacher_budget,
            "c2_teacher_tasks": len(c2_tasks),
            "c2_teacher_called": teacher_c2_called,
            "c2_teacher_missed_by_cap": teacher_c2_missed_by_cap,
            "teacher_used_count": teacher_used_count,
            "teacher_fallback_count": teacher_fallback_count,
            "teacher_full_fallback_count": teacher_full_fallback_count,
            "teacher_query_field_fallback_count": teacher_query_field_fallback_count,
            "teacher_text_field_fallback_count": teacher_text_field_fallback_count,
            "teacher_label_field_fallback_count": teacher_label_field_fallback_count,
            "reflection_records": training_reflection_records,
            "non_none_evidence_records": non_none_evidence_records,
            "audit_records": len(audit),
        },
    )
    _write_reflect_sample(audit, output / "reflect_audit_sample.md")
    return {
        "train_sft": str(train_path),
        "eval_examples": str(eval_path),
        "corpus": str(corpus_path),
        "report": str(report_path),
    }


def _write_reflect_sample(audit: list[dict[str, Any]], path: str | Path) -> None:
    rows = [
        "# GRIP-Reflect Lite Audit Sample",
        "",
        "| Label | Tokens | Query Shaped | Query |",
        "| --- | --- | ---: | --- |",
    ]
    for item in audit[:40]:
        rows.append(
            "| "
            + " | ".join(
                [
                    str(item.get("reflection_label", "")),
                    " ".join(str(token) for token in item.get("reflection_tokens", [])),
                    str(bool(item.get("query_shaped", False))),
                    str(item.get("query", "")).replace("|", "/")[:140],
                ]
            )
            + " |"
        )
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_focus_eval(
    data_dir: str | Path,
    baseline_pred_dir: str | Path | None = None,
    max_examples: int = 30,
) -> str:
    """Write a small focus eval file for smoke case studies."""
    data = Path(data_dir)
    eval_examples = read_jsonl(data / "eval_examples.jsonl")
    corpus = read_jsonl(data / "corpus.jsonl")
    doc_by_id = {str(doc["id"]): doc for doc in corpus}
    examples_by_id = {str(example["id"]): example for example in eval_examples}
    priority_ids = [
        "5ac3a76e554299741d48a2be",
        "5adc597d55429947ff17392f",
        "5ac39f7b554299218029dbe7",
        "5ae70ed7554299572ea546a1",
        "5a7cb94f554299683c1c6353",
        "5add1d575542992c1e3a2540",
    ]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(example_id: str) -> None:
        if example_id in examples_by_id and example_id not in seen and len(selected) < max_examples:
            selected.append(examples_by_id[example_id])
            seen.add(example_id)

    for example_id in priority_ids:
        add(example_id)

    pred_dir = Path(baseline_pred_dir) if baseline_pred_dir else None
    grip_path = pred_dir / "grip.jsonl" if pred_dir else None
    if grip_path and grip_path.exists():
        for record in read_jsonl(grip_path):
            if len(selected) >= max_examples:
                break
            gold_answers = record.get("gold_answers") or [record.get("answer", "")]
            if exact_match(str(record.get("prediction", "")), gold_answers):
                continue
            retrieved_docs = _docs_for_ids(doc_by_id, [str(doc_id) for doc_id in record.get("retrieved_doc_ids", [])])
            hit = any(answer_in_docs(str(answer), retrieved_docs) for answer in gold_answers)
            if hit or int(record.get("retrieval_count", 0)) >= 2:
                add(str(record.get("id", "")))

    for example in eval_examples:
        if len(selected) >= max_examples:
            break
        add(str(example["id"]))

    focus_path = data / "eval_focus_examples.jsonl"
    write_jsonl(focus_path, selected)
    return str(focus_path)
