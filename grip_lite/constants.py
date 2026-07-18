"""Shared prompts and control tokens for GRIP-Lite."""

CONTROL_TOKENS = ["[RETRIEVE]", "[INTERMEDIARY]", "[ANSWER]", "[SOLVED]"]
RETRIEVE, INTERMEDIARY, ANSWER, SOLVED = CONTROL_TOKENS
REL_TOKENS = [
    "[REL_RELEVANT]",
    "[REL_NOISY]",
]
REL_RELEVANT, REL_NOISY = REL_TOKENS
SUPPORT_TOKENS = [
    "[SUP_FULL]",
    "[SUP_PARTIAL]",
    "[SUP_NONE]",
]
SUP_FULL, SUP_PARTIAL, SUP_NONE = SUPPORT_TOKENS
REFLECTION_TOKENS = REL_TOKENS + SUPPORT_TOKENS
LEGACY_REFLECTION_TOKENS = [
    "[EVIDENCE_FULL]",
    "[EVIDENCE_PARTIAL]",
    "[EVIDENCE_NONE]",
]
EVIDENCE_FULL, EVIDENCE_PARTIAL, EVIDENCE_NONE = LEGACY_REFLECTION_TOKENS
ALL_CONTROL_TOKENS = CONTROL_TOKENS + REFLECTION_TOKENS + LEGACY_REFLECTION_TOKENS

CONTROL_INSTRUCTION = """You are GRIP-Lite, a question-answering model with self-triggered retrieval planning.
Use these control tokens exactly:
[INTERMEDIARY] brief reasoning state
[RETRIEVE] a concise search query
[ANSWER] the shortest correct answer
[SOLVED] after the final answer

If the evidence is insufficient, output one [INTERMEDIARY] state followed by one [RETRIEVE] query.
If the evidence is sufficient, output [ANSWER] answer [SOLVED]."""

REFLECT_CONTROL_INSTRUCTION = """You are GRIP-Reflect Lite, a question-answering model with self-triggered retrieval planning and evidence reflection.
Use these control tokens exactly:
[INTERMEDIARY] brief reasoning state
[RETRIEVE] a concise search query
[ANSWER] the shortest correct answer
[SOLVED] after the final answer

When retrieved evidence is provided and the next step must refine retrieval or answer from that evidence, start with exactly one relevance token and exactly one support token:
[REL_RELEVANT] the current evidence is on-topic for the question
[REL_NOISY] the current evidence is missing, off-topic, or dominated by distractors
[SUP_FULL] supporting evidence fully proves the final answer
[SUP_PARTIAL] evidence contains a bridge entity, candidate, or useful support fact but still misses key information
[SUP_NONE] evidence does not yet support the final answer

Relevance and support are separate evidence judgments. For example, on-topic evidence can still be [SUP_NONE] if it does not support the final answer yet.
The reflection tokens evaluate evidence only. Use [RETRIEVE] to request more evidence and [ANSWER] to stop with a final answer.
Never output more than one relevance token or more than one support token.
If Evidence is None, do not output reflection tokens; either answer directly if certain or output one [INTERMEDIARY] state followed by one [RETRIEVE] query.
If retrieved evidence is on-topic but does not yet support the final answer, output [REL_RELEVANT] with [SUP_NONE] or [SUP_PARTIAL], then [INTERMEDIARY] and [RETRIEVE].
If retrieved evidence is noisy or distractor-dominated, output [REL_NOISY] [SUP_NONE], then [INTERMEDIARY] and a corrected [RETRIEVE] query.
If retrieved supporting evidence fully supports the answer, output [REL_RELEVANT] [SUP_FULL] [ANSWER] answer [SOLVED]."""

DIRECT_INSTRUCTION = """Answer the question with the shortest correct answer.
Return only the answer text."""

RAG_INSTRUCTION = """Answer the question using the evidence.
Return only the shortest correct answer."""


def format_evidence(docs: list[dict], max_chars_per_doc: int = 600) -> str:
    """Format retrieved documents for prompts."""
    if not docs:
        return "None"
    lines = []
    for idx, doc in enumerate(docs, start=1):
        title = doc.get("title", "Untitled")
        text = " ".join(str(doc.get("text", "")).split())
        if len(text) > max_chars_per_doc:
            text = text[: max_chars_per_doc - 3].rstrip() + "..."
        lines.append(f"[{idx}] {title}: {text}")
    return "\n".join(lines)


def build_control_prompt(question: str, evidence_docs: list[dict] | None = None) -> str:
    evidence = format_evidence(evidence_docs or [])
    return (
        f"{CONTROL_INSTRUCTION}\n\n"
        f"Question: {question}\n"
        f"Evidence:\n{evidence}\n\n"
        f"Next output:"
    )


def build_reflect_control_prompt(question: str, evidence_docs: list[dict] | None = None) -> str:
    evidence = format_evidence(evidence_docs or [])
    return (
        f"{REFLECT_CONTROL_INSTRUCTION}\n\n"
        f"Question: {question}\n"
        f"Evidence:\n{evidence}\n\n"
        f"Next output:"
    )


def build_direct_prompt(question: str) -> str:
    return f"{DIRECT_INSTRUCTION}\n\nQuestion: {question}\nAnswer:"


def build_rag_prompt(question: str, evidence_docs: list[dict]) -> str:
    evidence = format_evidence(evidence_docs)
    return f"{RAG_INSTRUCTION}\n\nEvidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
