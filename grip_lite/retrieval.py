"""Local BM25 retrieval for GRIP-Lite."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .utils import load_config, read_jsonl

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(str(text))]


class BM25Retriever:
    """A tiny retriever wrapper with a term-overlap fallback."""

    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self.doc_tokens = [tokenize(f"{doc.get('title', '')} {doc.get('text', '')}") for doc in docs]
        self._bm25 = None
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self.doc_tokens)
        except Exception:
            self._bm25 = None
            self._doc_freq = Counter(token for toks in self.doc_tokens for token in set(toks))

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "BM25Retriever":
        return cls(read_jsonl(path))

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        exclude_ids = exclude_ids or set()
        if not self.docs:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
        else:
            scores = self._overlap_scores(query_tokens)

        ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)
        results: list[dict[str, Any]] = []
        for idx, score in ranked:
            doc = self.docs[idx]
            if doc.get("id") in exclude_ids:
                continue
            result = dict(doc)
            result["score"] = float(score)
            results.append(result)
            if len(results) >= top_k:
                break
        return results

    def _overlap_scores(self, query_tokens: list[str]) -> list[float]:
        total_docs = max(1, len(self.doc_tokens))
        query_counts = Counter(query_tokens)
        scores: list[float] = []
        for doc_tokens in self.doc_tokens:
            doc_counts = Counter(doc_tokens)
            score = 0.0
            for token, q_count in query_counts.items():
                if token not in doc_counts:
                    continue
                df = self._doc_freq.get(token, 1)
                idf = math.log((total_docs + 1) / df)
                score += min(q_count, doc_counts[token]) * idf
            scores.append(score)
        return scores


def supporting_hit_at_k(results: list[dict[str, Any]], supporting_doc_ids: list[str]) -> float:
    support = set(supporting_doc_ids)
    if not support:
        return 0.0
    retrieved = {doc.get("id") for doc in results}
    return float(bool(support & retrieved))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect BM25 retrieval.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    config = load_config(args.config)
    corpus_path = config.get("data", {}).get("corpus_path") or Path(config.get("data", {}).get("output_dir", "data/grip_lite")) / "corpus.jsonl"
    retriever = BM25Retriever.from_jsonl(corpus_path)
    for doc in retriever.retrieve(args.query, top_k=args.top_k):
        print(f"{doc['score']:.3f}\t{doc['id']}\t{doc.get('title', '')}")


if __name__ == "__main__":
    main()

