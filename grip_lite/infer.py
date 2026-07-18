"""Inference modes for Direct, SingleRAG, and GRIP-Lite."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from .constants import (
    ALL_CONTROL_TOKENS,
    ANSWER,
    build_control_prompt,
    build_direct_prompt,
    build_rag_prompt,
    build_reflect_control_prompt,
)
from .data import build_dataset
from .retrieval import BM25Retriever
from .utils import ensure_dir, load_config, read_jsonl, set_seed, write_jsonl

_ANSWER_RE = re.compile(r"\[ANSWER\]\s*(.*?)(?:\[SOLVED\]|$)", re.IGNORECASE | re.DOTALL)
_RETRIEVE_RE = re.compile(
    r"\[RETRIEVE\]\s*(.*?)(?:\n|\[INTERMEDIARY\]|\[ANSWER\]|\[SOLVED\]|$)",
    re.IGNORECASE | re.DOTALL,
)


def parse_answer(text: str) -> str:
    match = _ANSWER_RE.search(text)
    if match:
        return _clean_answer(match.group(1))
    return _clean_answer(text)


def parse_retrieval_query(text: str, fallback_question: str) -> str | None:
    match = _RETRIEVE_RE.search(text)
    if not match:
        return None
    query = match.group(1).strip()
    query = _strip_control_tokens(query)
    return query or fallback_question


def _strip_control_tokens(text: str) -> str:
    for token in ALL_CONTROL_TOKENS:
        text = re.sub(re.escape(token), " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\|[^|]+?\|>", " ", text)
    return " ".join(text.split())


def _clean_answer(text: str) -> str:
    text = _strip_control_tokens(text)
    text = text.splitlines()[0] if text.splitlines() else text
    prefixes = ("answer:", "final answer:")
    lowered = text.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    return text.strip(" \t\n\r\"'")


class Generator:
    def __init__(self, config: dict[str, Any], adapter_dir: str | None = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Inference requires torch and transformers.") from exc

        self.torch = torch
        model_cfg = config.get("model", {})
        infer_cfg = config.get("inference", {})
        model_name = model_cfg.get("name", "Qwen/Qwen2.5-1.5B-Instruct")
        adapter_path = Path(adapter_dir) if adapter_dir else None
        tokenizer_source = str(adapter_path) if adapter_path and adapter_path.exists() else model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        dtype = self._torch_dtype(model_cfg.get("torch_dtype", "float16"))
        device_map = model_cfg.get("device_map")
        if device_map is None and torch.cuda.is_available():
            device_map = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
            device_map=device_map,
        )
        if bool(model_cfg.get("add_control_tokens", False)):
            self.tokenizer.add_special_tokens({"additional_special_tokens": ALL_CONTROL_TOKENS})
            if self.model.get_input_embeddings().weight.shape[0] != len(self.tokenizer):
                self.model.resize_token_embeddings(len(self.tokenizer))

        if adapter_path and (adapter_path / "adapter_config.json").exists():
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Loading the LoRA adapter requires peft.") from exc
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        elif adapter_path:
            print(f"[infer] Adapter not found at {adapter_path}; using base model.")

        if device_map is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device
        self.model.eval()
        self.max_input_tokens = int(infer_cfg.get("max_input_tokens", 1536))
        self.default_generation_kwargs = {
            "max_new_tokens": int(infer_cfg.get("max_new_tokens", 96)),
            "do_sample": bool(infer_cfg.get("do_sample", False)),
            "temperature": float(infer_cfg.get("temperature", 0.0)) if infer_cfg.get("do_sample", False) else None,
            "top_p": float(infer_cfg.get("top_p", 1.0)) if infer_cfg.get("do_sample", False) else None,
        }

    def _torch_dtype(self, dtype_name: str):
        dtype_name = str(dtype_name).lower()
        if dtype_name in {"bf16", "bfloat16"}:
            return self.torch.bfloat16
        if dtype_name in {"fp16", "float16", "half"}:
            return self.torch.float16
        return self.torch.float32

    def generate(self, prompt: str, max_new_tokens: int | None = None) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        kwargs = {key: value for key, value in self.default_generation_kwargs.items() if value is not None}
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        kwargs.setdefault("pad_token_id", self.tokenizer.pad_token_id)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        generated_ids = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=False).strip()

    def next_token_probabilities(self, prompt: str, candidate_tokens: list[str]) -> dict[str, float | None]:
        prompt_ids = self.tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_input_tokens,
        ).input_ids
        scores: list[Any] = []
        for token in candidate_tokens:
            candidate_ids = self.tokenizer(token, add_special_tokens=False).input_ids
            if not candidate_ids:
                scores.append(None)
                continue
            input_ids = prompt_ids + candidate_ids
            if len(input_ids) > self.max_input_tokens:
                overflow = len(input_ids) - self.max_input_tokens
                prompt_slice = prompt_ids[overflow:] if overflow < len(prompt_ids) else []
                input_ids = prompt_slice + candidate_ids
            prompt_len = len(input_ids) - len(candidate_ids)
            tensor = self.torch.tensor([input_ids], dtype=self.torch.long, device=self.device)
            with self.torch.inference_mode():
                logits = self.model(input_ids=tensor).logits[0].float()
                log_probs = self.torch.log_softmax(logits, dim=-1)
            token_log_probs = []
            for idx, candidate_id in enumerate(candidate_ids):
                logit_pos = prompt_len + idx - 1
                if logit_pos < 0:
                    continue
                token_log_probs.append(log_probs[logit_pos, candidate_id])
            if token_log_probs:
                scores.append(self.torch.stack(token_log_probs).mean())
            else:
                scores.append(None)
        valid_scores = [score for score in scores if score is not None]
        if not valid_scores:
            return {token: None for token in candidate_tokens}
        normalized = self.torch.softmax(self.torch.stack(valid_scores), dim=0)
        result: dict[str, float | None] = {}
        valid_idx = 0
        for token, score in zip(candidate_tokens, scores):
            if score is None:
                result[token] = None
            else:
                result[token] = float(normalized[valid_idx].detach().cpu())
                valid_idx += 1
        return result


def predict_direct(generator: Generator, question: str) -> tuple[str, list[dict[str, Any]], int, list[str]]:
    output = generator.generate(build_direct_prompt(question), max_new_tokens=48)
    trajectory = [{"step": 0, "mode": "direct", "output": output}]
    return _clean_answer(output), trajectory, 0, []


def predict_single_rag(
    generator: Generator,
    retriever: BM25Retriever,
    question: str,
    top_k: int,
) -> tuple[str, list[dict[str, Any]], int, list[str]]:
    docs = retriever.retrieve(question, top_k=top_k)
    output = generator.generate(build_rag_prompt(question, docs), max_new_tokens=64)
    trajectory = [{"step": 0, "mode": "single_rag", "query": question, "output": output, "doc_ids": [doc["id"] for doc in docs]}]
    return _clean_answer(output), trajectory, 1 if docs else 0, [doc["id"] for doc in docs]


def predict_oracle_rag(
    generator: Generator,
    doc_by_id: dict[str, dict[str, Any]],
    example: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], int, list[str]]:
    doc_ids = list(example.get("supporting_doc_ids", []))
    docs = [doc_by_id[doc_id] for doc_id in doc_ids if doc_id in doc_by_id]
    output = generator.generate(build_rag_prompt(example["question"], docs), max_new_tokens=64)
    trajectory = [{"step": 0, "mode": "oracle_rag", "query": "gold_supporting_docs", "output": output, "doc_ids": [doc["id"] for doc in docs]}]
    return _clean_answer(output), trajectory, 0, [doc["id"] for doc in docs]


def _second_hop_query(question: str, first_docs: list[dict[str, Any]]) -> str:
    if not first_docs:
        return question
    first = first_docs[0]
    title = first.get("title", "")
    text = " ".join(str(first.get("text", "")).split())
    snippet = " ".join(text.split()[:24])
    return f"{question} {title} {snippet}"


def predict_two_hop_rag(
    generator: Generator,
    retriever: BM25Retriever,
    question: str,
    top_k: int,
) -> tuple[str, list[dict[str, Any]], int, list[str]]:
    first_docs = retriever.retrieve(question, top_k=top_k)
    first_ids = [doc["id"] for doc in first_docs]
    second_query = _second_hop_query(question, first_docs)
    second_docs = retriever.retrieve(second_query, top_k=top_k, exclude_ids=set(first_ids))
    docs = first_docs + second_docs
    output = generator.generate(build_rag_prompt(question, docs), max_new_tokens=64)
    trajectory = [
        {"step": 0, "mode": "two_hop_rag", "query": question, "retrieved_doc_ids": first_ids},
        {"step": 1, "mode": "two_hop_rag", "query": second_query, "retrieved_doc_ids": [doc["id"] for doc in second_docs]},
        {"step": "final", "mode": "two_hop_rag", "output": output},
    ]
    return _clean_answer(output), trajectory, int(bool(first_docs)) + int(bool(second_docs)), [doc["id"] for doc in docs]


def predict_grip(
    generator: Generator,
    retriever: BM25Retriever,
    question: str,
    top_k: int,
    max_retrievals: int,
    use_reflection_prompt: bool = False,
) -> tuple[str, list[dict[str, Any]], int, list[str]]:
    evidence_docs: list[dict[str, Any]] = []
    retrieved_ids: list[str] = []
    trajectory: list[dict[str, Any]] = []
    seen_doc_ids: set[str] = set()
    retrieval_calls = 0

    for step in range(max_retrievals + 1):
        prompt_builder = build_reflect_control_prompt if use_reflection_prompt and evidence_docs else build_control_prompt
        output = generator.generate(prompt_builder(question, evidence_docs), max_new_tokens=96)
        step_record: dict[str, Any] = {
            "step": step,
            "mode": "grip",
            "evidence_doc_ids": list(retrieved_ids),
            "output": output,
        }
        trajectory.append(step_record)

        if ANSWER.lower() in output.lower():
            return parse_answer(output), trajectory, retrieval_calls, retrieved_ids

        query = parse_retrieval_query(output, question)
        if query and retrieval_calls < max_retrievals:
            docs = retriever.retrieve(query, top_k=top_k, exclude_ids=seen_doc_ids)
            retrieval_calls += 1
            for doc in docs:
                seen_doc_ids.add(doc["id"])
                evidence_docs.append(doc)
                retrieved_ids.append(doc["id"])
            step_record["query"] = query
            step_record["retrieved_doc_ids"] = [doc["id"] for doc in docs]
            if docs and retrieval_calls < max_retrievals:
                continue

        if len(retrieved_ids) == 0:
            docs = retriever.retrieve(question, top_k=top_k)
            retrieval_calls += 1
            for doc in docs:
                seen_doc_ids.add(doc["id"])
                evidence_docs.append(doc)
                retrieved_ids.append(doc["id"])
            trajectory.append(
                {
                    "step": step,
                    "mode": "grip_fallback_retrieve",
                    "query": question,
                    "retrieved_doc_ids": [doc["id"] for doc in docs],
                    "warning": "malformed_or_no_retrieve_token",
                }
            )
            if docs:
                continue
        break

    final_output = generator.generate(build_rag_prompt(question, evidence_docs), max_new_tokens=64)
    trajectory.append({"step": "final", "mode": "grip_forced_answer", "output": final_output})
    return _clean_answer(final_output), trajectory, retrieval_calls, retrieved_ids


def _record_prediction(
    example: dict[str, Any],
    mode: str,
    prediction: str,
    trajectory: list[dict[str, Any]],
    retrieval_count: int,
    retrieved_doc_ids: list[str],
) -> dict[str, Any]:
    return {
        "id": example["id"],
        "question": example["question"],
        "gold_answers": example.get("gold_answers") or [example.get("answer", "")],
        "prediction": prediction,
        "mode": mode,
        "trajectory": trajectory,
        "retrieval_count": retrieval_count,
        "retrieved_doc_ids": retrieved_doc_ids,
    }


def run_predictions(
    config: dict[str, Any],
    mode: str,
    data_paths: dict[str, str] | None = None,
    adapter_dir: str | None = None,
    max_examples: int | None = None,
    output_dir: str | Path | None = None,
) -> list[str]:
    set_seed(int(config.get("seed", 42)))
    data_paths = data_paths or build_dataset(config)
    retriever = BM25Retriever.from_jsonl(data_paths["corpus"])
    examples = read_jsonl(data_paths["eval_examples"])
    if max_examples is not None:
        examples = examples[:max_examples]

    modes = ["direct", "single_rag", "grip"] if mode == "all" else [mode]
    infer_cfg = config.get("inference", {})
    top_k = int(config.get("retrieval", {}).get("top_k", 3))
    max_retrievals = int(config.get("retrieval", {}).get("max_retrievals", 2))
    use_reflection_prompt = bool(infer_cfg.get("use_reflection_tokens", False)) or str(config.get("data", {}).get("sft_mode", "")) == "paper_reflect_lite"
    output_dir = ensure_dir(output_dir or infer_cfg.get("output_dir", Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "predictions"))
    if adapter_dir is None:
        adapter_dir = str(Path(config.get("training", {}).get("output_dir", "runs/grip_lite_qwen25_1_5b")) / "adapter")
    generator = Generator(config, adapter_dir=adapter_dir)
    doc_by_id = {doc["id"]: doc for doc in retriever.docs}

    output_paths: list[str] = []
    for current_mode in modes:
        records: list[dict[str, Any]] = []
        for idx, example in enumerate(examples, start=1):
            if current_mode == "direct":
                prediction, trajectory, retrieval_count, doc_ids = predict_direct(generator, example["question"])
            elif current_mode == "single_rag":
                prediction, trajectory, retrieval_count, doc_ids = predict_single_rag(generator, retriever, example["question"], top_k)
            elif current_mode == "oracle_rag":
                prediction, trajectory, retrieval_count, doc_ids = predict_oracle_rag(generator, doc_by_id, example)
            elif current_mode == "two_hop_rag":
                prediction, trajectory, retrieval_count, doc_ids = predict_two_hop_rag(generator, retriever, example["question"], top_k)
            elif current_mode == "grip":
                prediction, trajectory, retrieval_count, doc_ids = predict_grip(
                    generator,
                    retriever,
                    example["question"],
                    top_k,
                    max_retrievals,
                    use_reflection_prompt=use_reflection_prompt,
                )
            else:
                raise ValueError(f"Unknown mode: {current_mode}")
            records.append(_record_prediction(example, current_mode, prediction, trajectory, retrieval_count, doc_ids))
            if idx % int(infer_cfg.get("log_every", 20)) == 0:
                print(f"[infer] {current_mode}: {idx}/{len(examples)}")
        path = output_dir / f"{current_mode}.jsonl"
        write_jsonl(path, records)
        output_paths.append(str(path))
        print(f"[infer] wrote {path}")
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRIP-Lite inference.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--mode", default="all", choices=["all", "direct", "single_rag", "oracle_rag", "two_hop_rag", "grip"])
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data_paths = build_dataset(config, force=args.force_data, force_toy=args.toy)
    run_predictions(config, args.mode, data_paths=data_paths, adapter_dir=args.adapter_dir, max_examples=args.max_examples)


if __name__ == "__main__":
    main()
