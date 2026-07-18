"""A tiny software-engineering documentation QA demo dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .constants import ANSWER, INTERMEDIARY, RETRIEVE, SOLVED, build_control_prompt
from .utils import ensure_dir, load_config, read_json, write_json, write_jsonl


def _docs() -> list[dict[str, Any]]:
    raw_docs = [
        (
            "se_doc_00",
            "GRIP-Lite quick run",
            "Run the quick GRIP-Lite experiment with `python scripts/run_all.py --quick --force-data`. It rebuilds the quick HotpotQA subset, trains LoRA, runs inference, and evaluates metrics.",
        ),
        (
            "se_doc_01",
            "GRIP-Lite model config",
            "The default local backbone is `models/Qwen2.5-1.5B-Instruct`. The model uses FP16 and does not add control tokens to the tokenizer in the lightweight setting.",
        ),
        (
            "se_doc_02",
            "GRIP-Lite retrieval config",
            "The retriever uses local BM25 with top_k set to 3. GRIP-Lite allows at most 2 retrieval rounds in the default configuration.",
        ),
        (
            "se_doc_03",
            "LoRA training config",
            "LoRA uses rank 8, alpha 16, dropout 0.05, batch size 1, gradient accumulation 8, and gradient checkpointing to fit on an RTX 4060 Laptop GPU.",
        ),
        (
            "se_doc_04",
            "Evaluation metrics",
            "Evaluation reports EM, token F1, ROUGE-L, AvgScore, average retrieval count, answer-in-context hit@3, and process metrics.",
        ),
        (
            "se_doc_05",
            "Control tokens",
            "GRIP-Lite uses `[INTERMEDIARY]`, `[RETRIEVE]`, `[ANSWER]`, and `[SOLVED]` as textual control markers for planning and stopping.",
        ),
        (
            "se_doc_06",
            "Python virtual environments",
            "A Python virtual environment isolates dependencies. Create one with `python -m venv .venv` and activate it before installing packages.",
        ),
        (
            "se_doc_07",
            "Git branch workflow",
            "Create a new branch with `git switch -c feature-name`. Commit focused changes and open a pull request for review.",
        ),
        (
            "se_doc_08",
            "Flask routes",
            "In Flask, a route is registered with `@app.route('/path')` above a view function. The function returns the HTTP response body.",
        ),
        (
            "se_doc_09",
            "PyTorch checkpointing",
            "Gradient checkpointing trades extra compute for lower activation memory. It is useful when training large models on limited GPU memory.",
        ),
        (
            "se_doc_10",
            "BM25 background",
            "BM25 is a sparse lexical retrieval method. It scores documents by term matching and inverse document frequency.",
        ),
        (
            "se_doc_11",
            "One-shot RAG baseline",
            "SingleRAG retrieves documents once using the original question, then asks the model to answer from the retrieved evidence.",
        ),
    ]
    return [{"id": doc_id, "title": title, "text": text, "split": "se_qa", "is_supporting": False} for doc_id, title, text in raw_docs]


def _examples() -> list[dict[str, Any]]:
    return [
        {
            "id": "se_qa_00",
            "question": "Which marker tells GRIP-Lite to stop after a final answer?",
            "answer": "[SOLVED]",
            "gold_answers": ["[SOLVED]"],
            "supporting_doc_ids": ["se_doc_05"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_01",
            "question": "What command runs the quick GRIP-Lite experiment and rebuilds data?",
            "answer": "python scripts/run_all.py --quick --force-data",
            "gold_answers": ["python scripts/run_all.py --quick --force-data"],
            "supporting_doc_ids": ["se_doc_00"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_02",
            "question": "What local model path is used by default?",
            "answer": "models/Qwen2.5-1.5B-Instruct",
            "gold_answers": ["models/Qwen2.5-1.5B-Instruct"],
            "supporting_doc_ids": ["se_doc_01"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_03",
            "question": "What top_k value does the local BM25 retriever use?",
            "answer": "3",
            "gold_answers": ["3"],
            "supporting_doc_ids": ["se_doc_02"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_04",
            "question": "Why is gradient checkpointing useful for this project?",
            "answer": "It lowers activation memory by trading extra compute.",
            "gold_answers": ["lowers activation memory", "trades extra compute for lower activation memory"],
            "supporting_doc_ids": ["se_doc_03", "se_doc_09"],
            "task_type": "multi_hop",
        },
        {
            "id": "se_qa_05",
            "question": "Which setting avoids random new control-token embeddings in the lightweight model?",
            "answer": "does not add control tokens to the tokenizer",
            "gold_answers": ["does not add control tokens to the tokenizer", "add_control_tokens false"],
            "supporting_doc_ids": ["se_doc_01", "se_doc_05"],
            "task_type": "multi_hop",
        },
        {
            "id": "se_qa_06",
            "question": "What is SingleRAG in this project?",
            "answer": "It retrieves once using the original question, then answers from evidence.",
            "gold_answers": ["retrieves documents once using the original question", "one-shot RAG baseline"],
            "supporting_doc_ids": ["se_doc_11"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_07",
            "question": "What does BM25 score documents by?",
            "answer": "term matching and inverse document frequency",
            "gold_answers": ["term matching and inverse document frequency"],
            "supporting_doc_ids": ["se_doc_10"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_08",
            "question": "What Python command creates a virtual environment?",
            "answer": "python -m venv .venv",
            "gold_answers": ["python -m venv .venv"],
            "supporting_doc_ids": ["se_doc_06"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_09",
            "question": "How do you create a new Git branch named feature-name?",
            "answer": "git switch -c feature-name",
            "gold_answers": ["git switch -c feature-name"],
            "supporting_doc_ids": ["se_doc_07"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_10",
            "question": "What decorator registers a Flask route?",
            "answer": "@app.route('/path')",
            "gold_answers": ["@app.route('/path')", "@app.route"],
            "supporting_doc_ids": ["se_doc_08"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_11",
            "question": "What metric averages EM, token F1, and ROUGE-L?",
            "answer": "AvgScore",
            "gold_answers": ["AvgScore"],
            "supporting_doc_ids": ["se_doc_04"],
            "task_type": "single_hop",
        },
        {
            "id": "se_qa_12",
            "question": "Which two pieces explain why LoRA plus checkpointing fits on a 4060?",
            "answer": "LoRA trains few parameters, and checkpointing lowers activation memory.",
            "gold_answers": ["LoRA trains few parameters and checkpointing lowers activation memory"],
            "supporting_doc_ids": ["se_doc_03", "se_doc_09"],
            "task_type": "multi_hop",
        },
        {
            "id": "se_qa_13",
            "question": "What is the database password for this project?",
            "answer": "insufficient evidence",
            "gold_answers": ["insufficient evidence"],
            "supporting_doc_ids": [],
            "task_type": "insufficient",
        },
        {
            "id": "se_qa_14",
            "question": "Is `[ANSWER]` the marker that begins the final answer?",
            "answer": "yes",
            "gold_answers": ["yes"],
            "supporting_doc_ids": ["se_doc_05"],
            "task_type": "direct",
        },
        {
            "id": "se_qa_15",
            "question": "Does SingleRAG dynamically decide the number of retrieval rounds?",
            "answer": "no",
            "gold_answers": ["no"],
            "supporting_doc_ids": ["se_doc_11"],
            "task_type": "direct",
        },
    ]


def _docs_v2() -> list[dict[str, Any]]:
    raw_docs = [
        ("se2_doc_00", "README service overview", "The service exposes /ask, /health, and /metrics. /ask calls Retriever.search, then Answerer.generate. The production command is `python -m app.server --config configs/prod.yaml`."),
        ("se2_doc_01", "configs/prod.yaml", "PROD uses bm25_top_k: 3, max_retrievals: 3, cache_enabled: true, and timeout_seconds: 30. The env var APP_ENV must be set to production."),
        ("se2_doc_02", "configs/test.yaml", "TEST uses bm25_top_k: 2, max_retrievals: 1, cache_enabled: false, and timeout_seconds: 5. The env var APP_ENV should be test for pytest."),
        ("se2_doc_03", "app/settings.py", "Settings are loaded from APP_CONFIG_PATH. If APP_CONFIG_PATH is missing, the app silently uses configs/dev.yaml. The loader validates bm25_top_k and max_retrievals."),
        ("se2_doc_04", "app/retrieval.py", "Retriever.search(query, top_k) returns ranked Document objects. It raises ValueError when top_k is less than 1. It does not fetch remote documents."),
        ("se2_doc_05", "app/planner.py", "Planner emits [INTERMEDIARY], [RETRIEVE], [ANSWER], and [SOLVED]. It stops when [ANSWER] is followed by [SOLVED] or when max_retrievals is reached."),
        ("se2_doc_06", "app/cache.py", "Cache keys include normalized query, top_k, and corpus_version. Cache invalidation requires bumping corpus_version after corpus.jsonl changes."),
        ("se2_doc_07", "tests/test_retrieval.py", "test_retriever_rejects_zero_top_k expects Retriever.search('x', top_k=0) to raise ValueError. test_retriever_uses_top_k expects exactly top_k documents."),
        ("se2_doc_08", "pytest failure log A", "FAILED tests/test_retrieval.py::test_retriever_rejects_zero_top_k - AssertionError: ValueError not raised. The observed call returned an empty list for top_k=0."),
        ("se2_doc_09", "pytest failure log B", "FAILED tests/test_settings.py::test_prod_config_loaded - AssertionError: expected APP_ENV production but got dev. APP_CONFIG_PATH was not set in the CI job."),
        ("se2_doc_10", "tests/test_settings.py", "test_prod_config_loaded sets APP_ENV=production and requires APP_CONFIG_PATH=configs/prod.yaml. It verifies max_retrievals equals 3."),
        ("se2_doc_11", ".github/workflows/ci.yml", "The CI job runs on windows-latest, installs requirements.txt, sets APP_ENV=production, then runs pytest. It currently does not set APP_CONFIG_PATH."),
        ("se2_doc_12", "Dockerfile", "The runtime image copies app/, configs/, and requirements.txt. It sets APP_CONFIG_PATH=/app/configs/prod.yaml and exposes port 8080."),
        ("se2_doc_13", "requirements.txt", "fastapi==0.110.0, uvicorn==0.29.0, pydantic==2.6.4, requests==2.31.0, torch==2.5.1, transformers==4.48.0."),
        ("se2_doc_14", "security advisory", "requests versions below 2.32.0 are flagged by the internal scanner for CVE-style urllib3 redirect handling risk. Upgrade requests to at least 2.32.0."),
        ("se2_doc_15", "api client docs", "Client.ask(question, mode='grip') sends POST /ask with JSON fields question, mode, and max_retrievals. mode must be one of direct, single_rag, grip."),
        ("se2_doc_16", "api error guide", "HTTP 422 usually means the request JSON failed validation. The most common cause is using retrieval_mode instead of mode."),
        ("se2_doc_17", "migration 004 add corpus version", "Migration 004 adds the corpus_version column to retrieval_runs. It must run before cache invalidation metrics are enabled."),
        ("se2_doc_18", "release checklist", "Before release: run unit tests, run smoke RAG eval, bump corpus_version if corpus changed, update CHANGELOG.md, and tag the adapter artifact."),
        ("se2_doc_19", "CHANGELOG.md", "Version 0.4.0 changes corpus.jsonl and retriever tokenization. It requires bumping corpus_version from 7 to 8."),
        ("se2_doc_20", "bug report 148", "Users report stale answers after deploying a new corpus. Logs show cache hits for old query keys even though corpus.jsonl was replaced."),
        ("se2_doc_21", "bug report 152", "POST /ask returns 422 when the frontend sends retrieval_mode='grip'. The backend schema expects mode, not retrieval_mode."),
        ("se2_doc_22", "frontend/api.ts", "askQuestion sends { question, retrieval_mode, max_retrievals } to /ask. It maps the UI dropdown value into retrieval_mode."),
        ("se2_doc_23", "backend/schema.py", "AskRequest requires question: str, mode: Literal['direct','single_rag','grip'], and optional max_retrievals: int = 3."),
        ("se2_doc_24", "observability runbook", "If latency spikes, compare Retriever.search time, Answerer.generate time, and cache hit rate. Retrieval latency usually grows with corpus size."),
        ("se2_doc_25", "metrics snapshot", "The latest incident shows Answerer.generate p95 at 18s, Retriever.search p95 at 120ms, and cache hit rate at 79 percent."),
        ("se2_doc_26", "developer onboarding", "Use `python -m venv .venv`, install requirements.txt, set APP_CONFIG_PATH=configs/test.yaml, then run pytest."),
        ("se2_doc_27", "insufficient evidence policy", "When required artifact evidence is missing, answer exactly `insufficient evidence` instead of guessing from general knowledge."),
    ]
    return [{"id": doc_id, "title": title, "text": text, "split": "se_qa_v2", "is_supporting": False} for doc_id, title, text in raw_docs]


def _task_card(scenario: str, artifacts: list[str], task: str, expected_format: str = "short answer") -> str:
    return "\n".join(
        [
            f"Scenario: {scenario}",
            f"Artifacts: {', '.join(artifacts)}",
            f"Task: {task}",
            f"Expected answer format: {expected_format}",
        ]
    )


def _example_v2(
    idx: int,
    task_type: str,
    scenario: str,
    artifacts: list[str],
    task: str,
    answer: str,
    supporting_doc_ids: list[str],
    difficulty: str,
    artifact_types: list[str],
    expected_evidence: list[str],
) -> dict[str, Any]:
    return {
        "id": f"se_qa_v2_{idx:03d}",
        "question": _task_card(scenario, artifacts, task),
        "answer": answer,
        "gold_answers": [answer],
        "supporting_doc_ids": supporting_doc_ids,
        "task_type": task_type,
        "task_family": task_type,
        "difficulty": difficulty,
        "artifact_types": artifact_types,
        "expected_evidence": expected_evidence,
    }


def _examples_v2() -> list[dict[str, Any]]:
    specs = [
        ("bug_localization", "Stale answers appear after replacing corpus.jsonl.", ["bug report 148", "app/cache.py", "CHANGELOG.md"], "Identify the most likely faulty area and the missing release action.", "cache invalidation; bump corpus_version from 7 to 8", ["se2_doc_20", "se2_doc_06", "se2_doc_19"], "hard", ["bug_report", "code", "changelog"], ["bug report", "cache key design", "version change"]),
        ("bug_localization", "Frontend /ask requests return HTTP 422.", ["bug report 152", "frontend/api.ts", "backend/schema.py"], "Name the field mismatch causing the failure.", "frontend sends retrieval_mode but backend expects mode", ["se2_doc_21", "se2_doc_22", "se2_doc_23"], "medium", ["bug_report", "frontend_code", "schema"], ["request field", "schema field"]),
        ("bug_localization", "A retrieval test expected an exception but got an empty list.", ["pytest failure log A", "app/retrieval.py", "tests/test_retrieval.py"], "Which behavior should Retriever.search implement for top_k=0?", "raise ValueError when top_k is less than 1", ["se2_doc_08", "se2_doc_04", "se2_doc_07"], "medium", ["test_log", "code", "test"], ["failure", "expected behavior"]),
        ("bug_localization", "The CI settings test loads dev settings during a production job.", ["pytest failure log B", ".github/workflows/ci.yml", "app/settings.py"], "What CI variable is missing?", "APP_CONFIG_PATH=configs/prod.yaml", ["se2_doc_09", "se2_doc_11", "se2_doc_03"], "hard", ["test_log", "ci", "code"], ["observed env", "workflow env", "loader default"]),
        ("bug_localization", "Planner keeps retrieving after a final answer in one trace.", ["app/planner.py"], "Which token pair should stop the planner?", "[ANSWER] followed by [SOLVED]", ["se2_doc_05"], "easy", ["code_doc"], ["planner stop condition"]),
        ("bug_localization", "A local developer runs pytest and unknowingly uses dev config.", ["developer onboarding", "app/settings.py"], "What setup value should they set before pytest?", "APP_CONFIG_PATH=configs/test.yaml", ["se2_doc_26", "se2_doc_03"], "medium", ["runbook", "code"], ["onboarding command", "loader behavior"]),
        ("bug_localization", "A user reports slow search, but traces show generation is slow.", ["observability runbook", "metrics snapshot"], "Which component is the bottleneck?", "Answerer.generate", ["se2_doc_24", "se2_doc_25"], "medium", ["runbook", "metrics"], ["latency breakdown"]),
        ("bug_localization", "A runtime image cannot find production config.", ["Dockerfile", "app/settings.py"], "Which path should APP_CONFIG_PATH point to in the container?", "/app/configs/prod.yaml", ["se2_doc_12", "se2_doc_03"], "easy", ["dockerfile", "code"], ["container env", "loader env"]),
        ("config_debugging", "Production retrieves too few rounds compared with the GRIP eval setting.", ["configs/prod.yaml", "README service overview"], "What max_retrievals value should production use?", "3", ["se2_doc_01", "se2_doc_00"], "easy", ["config", "readme"], ["prod setting"]),
        ("config_debugging", "Pytest should avoid persistent cache state.", ["configs/test.yaml"], "Which config value disables cache during tests?", "cache_enabled: false", ["se2_doc_02"], "easy", ["config"], ["test config"]),
        ("config_debugging", "The app falls back to dev config unexpectedly.", ["app/settings.py"], "Which environment variable controls config path selection?", "APP_CONFIG_PATH", ["se2_doc_03"], "easy", ["code"], ["loader variable"]),
        ("config_debugging", "A smoke test expects only one retrieval round.", ["configs/test.yaml"], "Which test config value enforces this?", "max_retrievals: 1", ["se2_doc_02"], "easy", ["config"], ["test retrieval budget"]),
        ("config_debugging", "Production latency budget is 30 seconds.", ["configs/prod.yaml"], "Which setting stores the timeout?", "timeout_seconds: 30", ["se2_doc_01"], "easy", ["config"], ["timeout setting"]),
        ("config_debugging", "The Docker image should use the production config path.", ["Dockerfile", "configs/prod.yaml"], "Which env var path should be present?", "APP_CONFIG_PATH=/app/configs/prod.yaml", ["se2_doc_12", "se2_doc_01"], "medium", ["dockerfile", "config"], ["docker env", "prod config"]),
        ("config_debugging", "CI is meant to run production config tests.", [".github/workflows/ci.yml", "tests/test_settings.py"], "Which missing CI entry makes the test fail?", "APP_CONFIG_PATH=configs/prod.yaml", ["se2_doc_11", "se2_doc_10"], "medium", ["ci", "test"], ["workflow env", "test expectation"]),
        ("config_debugging", "Retrieval returns zero documents for invalid top_k.", ["app/retrieval.py", "tests/test_retrieval.py"], "What validation rule should be enforced?", "top_k must be at least 1", ["se2_doc_04", "se2_doc_07"], "medium", ["code", "test"], ["validation rule"]),
        ("test_failure_triage", "A unit test says ValueError was not raised.", ["pytest failure log A", "tests/test_retrieval.py", "app/retrieval.py"], "Classify the likely fix.", "add top_k < 1 validation in Retriever.search", ["se2_doc_08", "se2_doc_07", "se2_doc_04"], "medium", ["test_log", "test", "code"], ["failure", "assertion", "implementation"]),
        ("test_failure_triage", "A CI test expected production config but observed dev.", ["pytest failure log B", "tests/test_settings.py", ".github/workflows/ci.yml"], "What should be changed in CI?", "set APP_CONFIG_PATH=configs/prod.yaml", ["se2_doc_09", "se2_doc_10", "se2_doc_11"], "medium", ["test_log", "test", "ci"], ["failure", "test expectation", "workflow"]),
        ("test_failure_triage", "A test expects exactly top_k documents.", ["tests/test_retrieval.py", "app/retrieval.py"], "Which API parameter controls the expected count?", "top_k", ["se2_doc_07", "se2_doc_04"], "easy", ["test", "code"], ["test expectation"]),
        ("test_failure_triage", "Settings tests fail only on CI.", [".github/workflows/ci.yml", "app/settings.py"], "Why does the app use dev config?", "APP_CONFIG_PATH is missing so settings.py defaults to configs/dev.yaml", ["se2_doc_11", "se2_doc_03"], "medium", ["ci", "code"], ["workflow env", "default behavior"]),
        ("test_failure_triage", "A release smoke run gets stale retrieval cache.", ["release checklist", "app/cache.py", "CHANGELOG.md"], "Which checklist item prevents this?", "bump corpus_version if corpus changed", ["se2_doc_18", "se2_doc_06", "se2_doc_19"], "hard", ["runbook", "code", "changelog"], ["release checklist", "cache invalidation"]),
        ("test_failure_triage", "An API integration test gets 422 for a valid question.", ["api error guide", "frontend/api.ts", "backend/schema.py"], "What field name should the test send?", "mode", ["se2_doc_16", "se2_doc_22", "se2_doc_23"], "medium", ["api_doc", "frontend_code", "schema"], ["error guide", "payload field"]),
        ("test_failure_triage", "Latency alert fires during answer generation.", ["observability runbook", "metrics snapshot"], "Which metric should be inspected first?", "Answerer.generate p95", ["se2_doc_24", "se2_doc_25"], "medium", ["runbook", "metrics"], ["p95 breakdown"]),
        ("api_usage", "A client wants GRIP mode with two retrieval rounds.", ["api client docs"], "What JSON fields must be sent besides question?", "mode and max_retrievals", ["se2_doc_15"], "easy", ["api_doc"], ["request schema"]),
        ("api_usage", "Frontend currently sends retrieval_mode.", ["api error guide", "backend/schema.py"], "Which accepted field should replace retrieval_mode?", "mode", ["se2_doc_16", "se2_doc_23"], "easy", ["api_doc", "schema"], ["validation error", "schema"]),
        ("api_usage", "The client needs a valid mode value.", ["api client docs", "backend/schema.py"], "List the supported modes.", "direct, single_rag, grip", ["se2_doc_15", "se2_doc_23"], "easy", ["api_doc", "schema"], ["mode enum"]),
        ("api_usage", "A health check should not invoke retrieval.", ["README service overview"], "Which endpoint should be used?", "/health", ["se2_doc_00"], "easy", ["readme"], ["endpoint list"]),
        ("api_usage", "A monitoring scraper needs service metrics.", ["README service overview"], "Which endpoint exposes metrics?", "/metrics", ["se2_doc_00"], "easy", ["readme"], ["endpoint list"]),
        ("api_usage", "An API request fails validation.", ["api error guide", "backend/schema.py"], "What HTTP status indicates request JSON validation failure?", "422", ["se2_doc_16", "se2_doc_23"], "easy", ["api_doc", "schema"], ["error code"]),
        ("api_usage", "A CLI run should start production service.", ["README service overview", "configs/prod.yaml"], "What command should be used?", "python -m app.server --config configs/prod.yaml", ["se2_doc_00", "se2_doc_01"], "medium", ["readme", "config"], ["production command"]),
        ("dependency_security", "The scanner flags requests.", ["requirements.txt", "security advisory"], "What dependency change is required?", "upgrade requests to at least 2.32.0", ["se2_doc_13", "se2_doc_14"], "easy", ["requirements", "security"], ["current version", "advisory"]),
        ("dependency_security", "A dependency review asks whether torch is the flagged package.", ["requirements.txt", "security advisory"], "Which package is actually flagged?", "requests", ["se2_doc_13", "se2_doc_14"], "easy", ["requirements", "security"], ["package list", "advisory"]),
        ("dependency_security", "A release must address the internal scanner warning.", ["security advisory", "release checklist"], "What security action belongs in the release?", "upgrade requests to at least 2.32.0", ["se2_doc_14", "se2_doc_18"], "medium", ["security", "runbook"], ["advisory", "release action"]),
        ("dependency_security", "The project uses requests 2.31.0.", ["requirements.txt", "security advisory"], "Is the version sufficient according to the advisory?", "no", ["se2_doc_13", "se2_doc_14"], "easy", ["requirements", "security"], ["current version", "minimum version"]),
        ("dependency_security", "A developer asks why requests needs upgrading.", ["security advisory"], "What risk category is mentioned?", "urllib3 redirect handling risk", ["se2_doc_14"], "medium", ["security"], ["risk wording"]),
        ("dependency_security", "A patch PR only updates transformers.", ["requirements.txt", "security advisory"], "Will that address the scanner finding?", "no, the finding is for requests", ["se2_doc_13", "se2_doc_14"], "easy", ["requirements", "security"], ["package mismatch"]),
        ("dependency_security", "A release note should mention the fixed package.", ["requirements.txt", "security advisory"], "Which package and minimum version should be named?", "requests 2.32.0", ["se2_doc_13", "se2_doc_14"], "easy", ["requirements", "security"], ["package", "minimum version"]),
        ("multi_file_reasoning", "A corpus change was merged before release.", ["CHANGELOG.md", "app/cache.py", "release checklist"], "What two steps protect against stale cache?", "bump corpus_version and run smoke RAG eval", ["se2_doc_19", "se2_doc_06", "se2_doc_18"], "hard", ["changelog", "code", "runbook"], ["corpus change", "cache key", "release checklist"]),
        ("multi_file_reasoning", "Frontend and backend disagree on request fields.", ["frontend/api.ts", "backend/schema.py", "api error guide"], "What exact rename fixes the integration?", "rename retrieval_mode to mode", ["se2_doc_22", "se2_doc_23", "se2_doc_16"], "medium", ["frontend_code", "schema", "api_doc"], ["frontend field", "backend field"]),
        ("multi_file_reasoning", "A Docker deployment should match production config.", ["Dockerfile", "configs/prod.yaml", "app/settings.py"], "Which environment variable bridges the files?", "APP_CONFIG_PATH=/app/configs/prod.yaml", ["se2_doc_12", "se2_doc_01", "se2_doc_03"], "medium", ["dockerfile", "config", "code"], ["env path", "loader"]),
        ("multi_file_reasoning", "An incident shows slow answers, not slow retrieval.", ["observability runbook", "metrics snapshot", "README service overview"], "Which pipeline stage should be optimized first?", "Answerer.generate", ["se2_doc_24", "se2_doc_25", "se2_doc_00"], "medium", ["runbook", "metrics", "readme"], ["pipeline stage", "metrics"]),
        ("multi_file_reasoning", "A test config run should be isolated from cache.", ["configs/test.yaml", "app/cache.py"], "Why should cache not persist across pytest?", "test config sets cache_enabled false", ["se2_doc_02", "se2_doc_06"], "medium", ["config", "code"], ["test setting", "cache behavior"]),
        ("multi_file_reasoning", "A planner trace has [ANSWER] but no [SOLVED].", ["app/planner.py"], "Should the planner stop immediately?", "no, it stops when [ANSWER] is followed by [SOLVED]", ["se2_doc_05"], "easy", ["code_doc"], ["stop condition"]),
        ("multi_file_reasoning", "A local developer needs reproducible test setup.", ["developer onboarding", "configs/test.yaml", "app/settings.py"], "What config path should be set?", "APP_CONFIG_PATH=configs/test.yaml", ["se2_doc_26", "se2_doc_02", "se2_doc_03"], "medium", ["runbook", "config", "code"], ["setup step", "test config"]),
        ("release_ci", "A release includes retriever tokenization changes.", ["CHANGELOG.md", "release checklist"], "Which versioning action is required?", "bump corpus_version from 7 to 8", ["se2_doc_19", "se2_doc_18"], "medium", ["changelog", "runbook"], ["corpus change", "release action"]),
        ("release_ci", "CI runs production settings tests.", [".github/workflows/ci.yml", "tests/test_settings.py"], "What config path should CI export?", "configs/prod.yaml", ["se2_doc_11", "se2_doc_10"], "medium", ["ci", "test"], ["workflow", "test expectation"]),
        ("release_ci", "A release manager asks what must run before tagging.", ["release checklist"], "Name two required checks.", "unit tests and smoke RAG eval", ["se2_doc_18"], "easy", ["runbook"], ["release checks"]),
        ("release_ci", "The Docker runtime exposes one port.", ["Dockerfile"], "Which port is exposed?", "8080", ["se2_doc_12"], "easy", ["dockerfile"], ["runtime port"]),
        ("release_ci", "A CI job installs dependencies before tests.", [".github/workflows/ci.yml"], "Which dependency file does it install?", "requirements.txt", ["se2_doc_11"], "easy", ["ci"], ["install step"]),
        ("insufficient_evidence", "A manager asks for the production database password.", ["README service overview"], "Answer only if the artifacts provide it.", "insufficient evidence", [], "easy", ["readme"], []),
        ("insufficient_evidence", "A user asks who approved bug report 148.", ["bug report 148"], "Answer only if the artifact names an approver.", "insufficient evidence", [], "easy", ["bug_report"], []),
        ("insufficient_evidence", "A security reviewer asks for the CVE identifier.", ["security advisory"], "Answer only if the advisory gives a CVE ID.", "insufficient evidence", [], "easy", ["security"], []),
        ("insufficient_evidence", "A developer asks for the private API token.", ["api client docs"], "Answer only if the artifacts contain the token.", "insufficient evidence", [], "easy", ["api_doc"], []),
        ("insufficient_evidence", "A release auditor asks for the Git commit hash.", ["release checklist", "CHANGELOG.md"], "Answer only if the artifacts contain the hash.", "insufficient evidence", [], "easy", ["runbook", "changelog"], []),
        ("insufficient_evidence", "A latency report asks for GPU utilization.", ["metrics snapshot"], "Answer only if the snapshot includes GPU utilization.", "insufficient evidence", [], "easy", ["metrics"], []),
    ]
    return [
        _example_v2(
            idx,
            task_type,
            scenario,
            artifacts,
            task,
            answer,
            supporting_doc_ids,
            difficulty,
            artifact_types,
            expected_evidence,
        )
        for idx, (task_type, scenario, artifacts, task, answer, supporting_doc_ids, difficulty, artifact_types, expected_evidence) in enumerate(specs)
    ]


def _sft_records(examples: list[dict[str, Any]], docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_by_id = {doc["id"]: doc for doc in docs}
    records: list[dict[str, Any]] = []
    for example in examples:
        support_docs = [doc_by_id[doc_id] for doc_id in example["supporting_doc_ids"] if doc_id in doc_by_id]
        if example["task_type"] == "direct":
            records.append(
                {
                    "id": f"{example['id']}:direct_answer",
                    "source_id": example["id"],
                    "stage": "se_direct_answer",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], support_docs),
                    "response": f"{ANSWER} {example['answer']} {SOLVED}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
            continue
        elif example["task_type"] == "insufficient":
            records.append(
                {
                    "id": f"{example['id']}:insufficient_retrieve",
                    "source_id": example["id"],
                    "stage": "se_insufficient_retrieve",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], []),
                    "response": f"{INTERMEDIARY} Check the software documentation before refusing. {RETRIEVE} {example['question']}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
            records.append(
                {
                    "id": f"{example['id']}:insufficient_answer",
                    "source_id": example["id"],
                    "stage": "se_insufficient_answer",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], []),
                    "response": f"{ANSWER} insufficient evidence {SOLVED}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
            continue
        elif example["task_type"] == "multi_hop" or len(support_docs) >= 2:
            first_doc = support_docs[0] if support_docs else None
            records.append(
                {
                    "id": f"{example['id']}:retrieve_1",
                    "source_id": example["id"],
                    "stage": "se_multi_retrieve_1",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], []),
                    "response": f"{INTERMEDIARY} Need the first software documentation fact. {RETRIEVE} {example['question']}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
            records.append(
                {
                    "id": f"{example['id']}:retrieve_2",
                    "source_id": example["id"],
                    "stage": "se_multi_retrieve_2",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], [first_doc] if first_doc else []),
                    "response": f"{INTERMEDIARY} Need the linked implementation detail. {RETRIEVE} {example['question']} {first_doc['title'] if first_doc else ''}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
        else:
            records.append(
                {
                    "id": f"{example['id']}:retrieve_1",
                    "source_id": example["id"],
                    "stage": "se_single_retrieve",
                    "question": example["question"],
                    "answer": example["answer"],
                    "prompt": build_control_prompt(example["question"], []),
                    "response": f"{INTERMEDIARY} Need software documentation evidence. {RETRIEVE} {example['question']}",
                    "gold_doc_ids": example["supporting_doc_ids"],
                }
            )
        records.append(
            {
                "id": f"{example['id']}:answer",
                "source_id": example["id"],
                "stage": f"se_{example['task_type']}_answer",
                "question": example["question"],
                "answer": example["answer"],
                "prompt": build_control_prompt(example["question"], support_docs),
                "response": f"{ANSWER} {example['answer']} {SOLVED}",
                "gold_doc_ids": example["supporting_doc_ids"],
            }
        )
    return records


def build_se_qa_dataset(
    output_dir: str | Path = "data/se_qa",
    force: bool = False,
    version: str = "v1",
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    corpus_path = output_dir / "corpus.jsonl"
    eval_path = output_dir / "eval_examples.jsonl"
    train_path = output_dir / "train_sft.jsonl"
    report_path = output_dir / "data_report.json"
    if not force and corpus_path.exists() and eval_path.exists() and train_path.exists():
        try:
            report = read_json(report_path)
            normalized_version = str(version).lower()
            expected_source = "software_engineering_professional_v2" if normalized_version in {"v2", "professional_v2", "professional"} else "software_engineering_docs_demo"
            if report.get("source") == expected_source:
                return {"corpus": str(corpus_path), "eval_examples": str(eval_path), "train_sft": str(train_path), "report": str(report_path)}
        except Exception:
            pass

    normalized_version = str(version).lower()
    if normalized_version in {"v2", "professional_v2", "professional"}:
        docs = _docs_v2()
        examples = _examples_v2()
        source = "software_engineering_professional_v2"
    else:
        docs = _docs()
        examples = _examples()
        source = "software_engineering_docs_demo"
    sft_records = _sft_records(examples, docs)
    task_types: dict[str, int] = {}
    difficulties: dict[str, int] = {}
    artifact_types: dict[str, int] = {}
    for example in examples:
        task_types[example["task_type"]] = task_types.get(example["task_type"], 0) + 1
        if example.get("difficulty"):
            difficulties[str(example["difficulty"])] = difficulties.get(str(example["difficulty"]), 0) + 1
        for artifact_type in example.get("artifact_types", []):
            artifact_types[str(artifact_type)] = artifact_types.get(str(artifact_type), 0) + 1
    write_jsonl(corpus_path, docs)
    write_jsonl(eval_path, examples)
    write_jsonl(train_path, sft_records)
    write_json(
        report_path,
        {
            "source": source,
            "version": normalized_version,
            "eval_examples": len(examples),
            "sft_records": len(sft_records),
            "documents": len(docs),
            "task_types": task_types,
            "difficulty_counts": difficulties,
            "artifact_type_counts": artifact_types,
        },
    )
    return {"corpus": str(corpus_path), "eval_examples": str(eval_path), "train_sft": str(train_path), "report": str(report_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the software-engineering QA demo dataset.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--version", default="v1", choices=["v1", "v2", "professional_v2", "professional"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    default_dir = "data/se_qa_v2" if args.version in {"v2", "professional_v2", "professional"} else "data/se_qa"
    output_dir = args.output_dir or config.get("se_qa", {}).get("output_dir", default_dir)
    paths = build_se_qa_dataset(output_dir, force=args.force, version=args.version)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
