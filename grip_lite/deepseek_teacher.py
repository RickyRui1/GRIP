"""DeepSeek query teacher for PaperMini-V2 data construction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .utils import ensure_dir, read_jsonl, write_jsonl


def teacher_cache_key(task: dict[str, Any]) -> str:
    schema = (
        "reflect_c_v8"
        if task.get("reflect_c_v8")
        else ("reflect_free_v7" if task.get("reflect_free") else ("structured_v3" if task.get("structured") else "query_v1"))
    )
    payload = {
        "source_id": task.get("source_id", ""),
        "stage": task.get("stage", ""),
        "question": task.get("question", ""),
        "answer": task.get("answer", ""),
        "first_doc_ids": task.get("first_doc_ids", []),
        "current_doc_ids": task.get("current_doc_ids", []),
        "rule_query": task.get("rule_query", ""),
        "schema": schema,
        "support_title_hint": bool(task.get("support_title_hint", False)),
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_refined_query(content: str) -> str:
    content = str(content).strip()
    if not content:
        return ""
    try:
        data = json.loads(content)
        query = data.get("search_query") or data.get("refined_query") or data.get("query") or ""
        return str(query).strip()
    except Exception:
        pass
    match = re.search(r'"refined_query"\s*:\s*"([^"]+)"', content)
    if match:
        return match.group(1).strip()
    match = re.search(r'"search_query"\s*:\s*"([^"]+)"', content)
    if match:
        return match.group(1).strip()
    match = re.search(r"refined_query\s*[:=]\s*(.+)", content, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    lines = content.splitlines()
    return lines[0].strip(" \t\r\n`\"'") if lines else ""


def extract_teacher_plan(content: str) -> dict[str, str]:
    content = str(content).strip()
    if not content:
        return {"intermediary": "", "bridge_entity": "", "missing_target": "", "refined_query": ""}
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            return {
                "intermediary": str(data.get("intermediary") or data.get("state") or "").strip(),
                "bridge_entity": str(data.get("bridge_entity") or data.get("entity") or "").strip(),
                "missing_target": str(data.get("missing_target") or data.get("target") or "").strip(),
                "refined_query": str(data.get("refined_query") or data.get("query") or "").strip(),
            }
    except Exception:
        pass
    return {
        "intermediary": "",
        "bridge_entity": "",
        "missing_target": "",
        "refined_query": extract_refined_query(content),
    }


def extract_reflect_teacher_plan(content: str) -> dict[str, str]:
    content = str(content).strip()
    empty = {
        "relevance_label": "",
        "support_label": "",
        "should_stop": "",
        "critique": "",
        "intermediary": "",
        "bridge_entity": "",
        "missing_target": "",
        "missing_relation": "",
        "refined_query": "",
        "search_query": "",
        "support_doc_title": "",
        "answer_candidate": "",
        "answer_span": "",
    }
    if not content:
        return empty
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            return {
                "relevance_label": str(data.get("relevance_label") or data.get("relevance") or "").strip(),
                "support_label": str(data.get("support_label") or data.get("support") or "").strip(),
                "should_stop": str(data.get("should_stop") or "").strip(),
                "critique": str(data.get("critique") or data.get("evidence_critique") or "").strip(),
                "intermediary": str(data.get("intermediary") or data.get("state") or "").strip(),
                "bridge_entity": str(data.get("bridge_entity") or data.get("entity") or "").strip(),
                "missing_target": str(data.get("missing_target") or data.get("target") or "").strip(),
                "missing_relation": str(data.get("missing_relation") or data.get("missing_target") or data.get("target") or "").strip(),
                "refined_query": str(data.get("refined_query") or data.get("query") or data.get("search_query") or "").strip(),
                "search_query": str(data.get("search_query") or data.get("refined_query") or data.get("query") or "").strip(),
                "support_doc_title": str(data.get("support_doc_title") or data.get("support_title") or "").strip(),
                "answer_candidate": str(data.get("answer_candidate") or data.get("answer") or "").strip(),
                "answer_span": str(data.get("answer_span") or data.get("answer_candidate") or data.get("answer") or "").strip(),
            }
    except Exception:
        pass
    empty["refined_query"] = extract_refined_query(content)
    empty["search_query"] = empty["refined_query"]
    return empty


def extract_reflect_c_plan(content: str) -> dict[str, str]:
    content = str(content).strip()
    empty = {"intermediary": "", "search_query": "", "refined_query": ""}
    if not content:
        return empty
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            query = str(data.get("search_query") or data.get("refined_query") or data.get("query") or "").strip()
            return {
                "intermediary": str(data.get("intermediary") or data.get("state") or "").strip(),
                "search_query": query,
                "refined_query": query,
            }
    except Exception:
        pass
    query = extract_refined_query(content)
    return {"intermediary": "", "search_query": query, "refined_query": query}


class DeepSeekTypeCTeacher:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-v4-flash",
        concurrency: int = 8,
        timeout: int = 60,
        retries: int = 2,
        mock: bool = False,
    ):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or ""
        self.base_url = (os.getenv("DEEPSEEK_BASE_URL") or base_url).rstrip("/")
        self.model = model
        self.concurrency = max(1, int(concurrency))
        self.timeout = int(timeout)
        self.retries = max(0, int(retries))
        self.mock = mock

    def generate_batch(self, tasks: list[dict[str, Any]], cache_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
        cache: dict[str, dict[str, Any]] = {}
        cache_file = Path(cache_path) if cache_path else None
        if cache_file and cache_file.exists():
            for row in read_jsonl(cache_file):
                key = str(row.get("cache_key", ""))
                if key and row.get("status") in {"ok", "mock"}:
                    cache[key] = row

        pending: list[dict[str, Any]] = []
        for task in tasks:
            key = teacher_cache_key(task)
            task["cache_key"] = key
            if key not in cache:
                pending.append(task)

        if pending:
            if cache_file:
                ensure_dir(cache_file.parent)
            lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                futures = {executor.submit(self._generate_one, task): task for task in pending}
                for future in as_completed(futures):
                    task = futures[future]
                    key = str(task["cache_key"])
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = {
                            "cache_key": key,
                            "source_id": task.get("source_id", ""),
                            "refined_query": "",
                            "raw": "",
                            "status": "error",
                            "error": str(exc)[:500],
                        }
                    cache[key] = row
                    if cache_file and row.get("status") in {"ok", "mock"}:
                        with lock:
                            with cache_file.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return cache

    def _generate_one(self, task: dict[str, Any]) -> dict[str, Any]:
        if self.mock:
            query = str(task.get("mock_query") or task.get("rule_query") or task.get("question", ""))
            if task.get("reflect_c_v8"):
                bridge = str(task.get("target_title") or task.get("bridge_entity") or (query.split()[0] if query else "the current evidence"))
                missing = str(task.get("missing_relation") or task.get("missing_target") or "the missing answer detail")
                raw = json.dumps(
                    {
                        "intermediary": f"The current evidence identifies {bridge}, but still needs {missing}.",
                        "search_query": query,
                    },
                    ensure_ascii=False,
                )
                plan = extract_reflect_c_plan(raw)
                return {
                    "cache_key": task["cache_key"],
                    "source_id": task.get("source_id", ""),
                    **plan,
                    "raw": raw,
                    "status": "mock",
                }
            if task.get("reflect_free"):
                bridge = str(task.get("target_title") or task.get("bridge_entity") or (query.split()[0] if query else "the bridge entity"))
                missing = str(task.get("missing_relation") or task.get("missing_target") or "the missing answer detail")
                raw = json.dumps(
                    {
                        "relevance_label": "relevant",
                        "support_label": "partial",
                        "should_stop": "false",
                        "critique": f"The evidence identifies {bridge}, but it does not yet support the final answer.",
                        "intermediary": f"Evidence identifies {bridge}, but still needs {missing}.",
                        "bridge_entity": bridge,
                        "missing_relation": missing,
                        "search_query": query,
                        "support_doc_title": "",
                        "answer_candidate": "",
                        "answer_span": "",
                    },
                    ensure_ascii=False,
                )
                return {
                    "cache_key": task["cache_key"],
                    "source_id": task.get("source_id", ""),
                    **extract_reflect_teacher_plan(raw),
                    "raw": raw,
                    "status": "mock",
                }
            if task.get("structured"):
                bridge = str(task.get("target_title") or task.get("bridge_entity") or (query.split()[0] if query else "the bridge entity"))
                missing = str(task.get("missing_target") or "the missing answer detail")
                intermediary = (
                    f"The current evidence identifies {bridge}, but the question still requires {missing}."
                )
                raw = json.dumps(
                    {
                        "intermediary": intermediary,
                        "bridge_entity": bridge,
                        "missing_target": missing,
                        "refined_query": query,
                    },
                    ensure_ascii=False,
                )
                return {
                    "cache_key": task["cache_key"],
                    "source_id": task.get("source_id", ""),
                    "intermediary": intermediary,
                    "bridge_entity": bridge,
                    "missing_target": missing,
                    "refined_query": query,
                    "raw": raw,
                    "status": "mock",
                }
            return {
                "cache_key": task["cache_key"],
                "source_id": task.get("source_id", ""),
                "refined_query": query,
                "raw": json.dumps({"refined_query": query}, ensure_ascii=False),
                "status": "mock",
            }
        if not self.api_key:
            return {
                "cache_key": task["cache_key"],
                "source_id": task.get("source_id", ""),
                "refined_query": "",
                "raw": "",
                "status": "missing_api_key",
            }
        last_error = ""
        for attempt in range(self.retries + 1):
            try:
                raw = self._call_api(task)
                if task.get("reflect_c_v8"):
                    plan = extract_reflect_c_plan(raw)
                    return {
                        "cache_key": task["cache_key"],
                        "source_id": task.get("source_id", ""),
                        "intermediary": plan["intermediary"],
                        "search_query": plan["search_query"],
                        "refined_query": plan["refined_query"],
                        "raw": raw,
                        "status": "ok",
                    }
                if task.get("reflect_free"):
                    plan = extract_reflect_teacher_plan(raw)
                    return {
                        "cache_key": task["cache_key"],
                        "source_id": task.get("source_id", ""),
                        **plan,
                        "raw": raw,
                        "status": "ok",
                    }
                if task.get("structured"):
                    plan = extract_teacher_plan(raw)
                    return {
                        "cache_key": task["cache_key"],
                        "source_id": task.get("source_id", ""),
                        "intermediary": plan["intermediary"],
                        "bridge_entity": plan["bridge_entity"],
                        "missing_target": plan["missing_target"],
                        "refined_query": plan["refined_query"],
                        "raw": raw,
                        "status": "ok",
                    }
                return {
                    "cache_key": task["cache_key"],
                    "source_id": task.get("source_id", ""),
                    "refined_query": extract_refined_query(raw),
                    "raw": raw,
                    "status": "ok",
                }
            except Exception as exc:
                last_error = str(exc)
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        return {
            "cache_key": task["cache_key"],
            "source_id": task.get("source_id", ""),
            "refined_query": "",
            "raw": "",
            "status": "error",
            "error": last_error[:500],
        }

    def _call_api(self, task: dict[str, Any]) -> str:
        if task.get("reflect_c_v8"):
            schema = '{"intermediary":"one sentence about known evidence and missing evidence","search_query":"natural English search query for missing evidence"}'
            system_content = (
                "Output only valid JSON. No markdown. Do not emit GRIP control tokens or reflection tokens. "
                "Do not answer the final question and do not include the gold answer unless that text already appears in the question. "
                f"Use schema {schema}."
            )
        elif task.get("reflect_free"):
            schema = (
                '{"relevance_label":"relevant or noisy",'
                '"support_label":"full, partial, or none",'
                '"should_stop":"true or false",'
                '"critique":"one sentence explaining what the evidence proves and what it lacks",'
                '"intermediary":"one GRIP planning sentence for the student model",'
                '"bridge_entity":"entity/candidate explicitly found in current evidence",'
                '"missing_relation":"missing attribute/relation needed next",'
                '"search_query":"natural English search query for missing evidence",'
                '"support_doc_title":"title of the document that supports the answer if full",'
                '"answer_span":"only if current evidence fully supports an answer"}'
            )
            system_content = (
                "Output only valid JSON. No markdown. Do not emit GRIP control tokens or reflection tokens. "
                "Judge relevance and support independently. "
                f"Use schema {schema}."
            )
        elif task.get("structured"):
            schema = (
                '{"intermediary":"one sentence stating known evidence and missing information",'
                '"bridge_entity":"entity found in current evidence",'
                '"missing_target":"missing attribute or relation, not the bridge entity",'
                '"refined_query":"4 to 12 English words including the bridge_entity"}'
            )
            system_content = f"Output only valid JSON. No reasoning. Use schema {schema}."
        else:
            system_content = (
                "Output only valid JSON. No reasoning. "
                "Use schema {\"refined_query\":\"4 to 12 English words\"}."
            )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_content,
                },
                {"role": "user", "content": self._prompt(task)},
            ],
            "temperature": 0,
            "max_tokens": 384 if task.get("reflect_c_v8") else (900 if task.get("reflect_free") else (512 if task.get("structured") else 256)),
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {exc.code}: {detail[:500]}") from exc
        obj = json.loads(body)
        choices = obj.get("choices") or []
        if not choices:
            raise RuntimeError(f"Unexpected DeepSeek response: {body[:500]}")
        message = choices[0].get("message", {})
        content = str(message.get("content") or "").strip()
        if content:
            return content
        raise RuntimeError("DeepSeek returned empty content")

    def _prompt(self, task: dict[str, Any]) -> str:
        snippets: list[str] = []
        current_docs = task.get("current_docs") or task.get("first_docs", [])
        for doc in current_docs[:5]:
            text = " ".join(str(doc.get("text", "")).split())
            snippets.append(f"- {doc.get('title', '')}: {' '.join(text.split()[:40])}")
        if task.get("reflect_c_v8"):
            support_hint = ""
            if task.get("support_title_hint"):
                titles = [str(title) for title in task.get("supporting_titles", []) if str(title).strip()]
                if titles:
                    support_hint = f"\nPossible support titles: {', '.join(titles[:4])}"
            return (
                "Return a GRIP Type-C planning JSON for training the next retrieval step of a small retrieval-planning model.\n"
                "Do not answer the question. Do not output [ANSWER], [RETRIEVE], [INTERMEDIARY], [SOLVED], or reflection tokens. "
                "Do not include the gold answer in either field unless that answer text already appears in the question. "
                "The intermediary should be one natural sentence saying what the current evidence identifies and what evidence is still missing. "
                "The search_query should be a concise natural English query for the missing evidence, preserving important entities and constraints. "
                "For comparison questions, keep both compared candidates and the comparison attribute.\n"
                f"Question: {task.get('question', '')}\n"
                f"Current evidence:\n{chr(10).join(snippets) if snippets else 'None'}"
                f"{support_hint}\n"
                f"Baseline query: {task.get('rule_query', '')}\n"
                'JSON schema: {"intermediary":"...", "search_query":"..."}'
            )
        if task.get("reflect_free"):
            support_hint = ""
            if task.get("support_title_hint"):
                titles = [str(title) for title in task.get("supporting_titles", []) if str(title).strip()]
                if titles:
                    support_hint = f"\nPossible support titles: {', '.join(titles[:4])}"
            return (
                "Return a GRIP-Reflect evidence critique JSON for training the next step of a small retrieval-planning model.\n"
                "Do not output [ANSWER], [RETRIEVE], [INTERMEDIARY], [SOLVED], or reflection tokens. "
                "Do not include the gold answer in critique, intermediary, missing_relation, or search_query unless that answer text already appears in the question. "
                "relevance_label asks only whether the current evidence is on-topic for the question: use relevant for an on-topic entity/candidate/fact, and noisy for missing, off-topic, or distractor-dominated evidence. "
                "support_label asks whether the current evidence supports the final answer: full only when the evidence itself states enough to answer, partial when it contains a useful bridge/candidate/support fact but still lacks a key fact, and none when it does not support the answer yet. "
                "The labels are independent: relevant+none is valid when evidence is on-topic but does not yet support the answer. "
                "should_stop is true only when support_label is full and answer_span is directly grounded in the current evidence. "
                "critique should name the useful evidence and the missing piece. "
                "intermediary should be a short natural sentence the student can emit before retrieving or answering. "
                "search_query should be a natural, precise query that preserves the original constraint, for example 'Twisted Fortune actor who is Eddie Murphy's brother'. "
                "answer_span is allowed only if current evidence clearly supports that exact answer; otherwise leave it empty.\n"
                f"Question: {task.get('question', '')}\n"
                f"Current evidence:\n{chr(10).join(snippets) if snippets else 'None'}"
                f"{support_hint}\n"
                f"Baseline query: {task.get('rule_query', '')}\n"
                'JSON schema: {"relevance_label":"relevant|noisy","support_label":"full|partial|none",'
                '"should_stop":"true|false","critique":"...","intermediary":"...","bridge_entity":"...",'
                '"missing_relation":"...","search_query":"...","support_doc_title":"...","answer_span":"..."}'
            )
        if task.get("structured"):
            support_hint = ""
            if task.get("support_title_hint"):
                titles = [str(title) for title in task.get("supporting_titles", []) if str(title).strip()]
                if titles:
                    support_hint = f"\nPossible support titles: {', '.join(titles[:4])}"
            return (
                "Return a GRIP Type-C planning JSON for the next retrieval.\n"
                "Do not answer the question. Do not include the gold answer. "
                "The intermediary must say what the evidence already identifies and what is still missing.\n"
                "The bridge_entity must be an entity explicitly present in the current evidence. "
                "The missing_target must be an attribute or relation to look up, not a repeat of the bridge_entity. "
                "The refined_query must include the bridge_entity and one concise missing attribute/relation term. "
                "Prefer a natural search query such as '<bridge entity> spouse actor' or '<bridge entity> release year'.\n"
                f"Question: {task.get('question', '')}\n"
                f"Current evidence:\n{chr(10).join(snippets) if snippets else 'None'}"
                f"{support_hint}\n"
                f"Baseline query: {task.get('rule_query', '')}\n"
                'JSON schema: {"intermediary":"...", "bridge_entity":"...", '
                '"missing_target":"attribute or relation", "refined_query":"4 to 12 English words including bridge_entity"}'
            )
        return (
            "Return a follow-up search query JSON for missing evidence.\n"
            f"Question: {task.get('question', '')}\n"
            f"Current evidence:\n{chr(10).join(snippets) if snippets else 'None'}\n"
            f"Baseline query: {task.get('rule_query', '')}\n"
            'JSON schema: {"refined_query":"4 to 12 English words"}'
        )


def write_teacher_sample(audit_records: list[dict[str, Any]], path: str | Path, title: str = "DeepSeek Teacher Audit Sample") -> None:
    rows = [
        f"# {title}",
        "",
        "| Selected | Rule Query | Teacher Query | Selected Query | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in audit_records[:30]:
        if "selected_query" not in item:
            continue
        rows.append(
            "| "
            + " | ".join(
                str(item.get(key, "")).replace("|", "/").replace("\n", " ")[:140]
                for key in ("selected", "rule_query", "teacher_query", "selected_query", "teacher_status")
            )
            + " |"
        )
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")
