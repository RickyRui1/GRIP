"""LoRA SFT training for GRIP-Lite."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .constants import ALL_CONTROL_TOKENS
from .data import build_dataset
from .utils import ensure_dir, load_config, read_jsonl, save_config, set_seed, write_json


class SupervisedDataset:
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        prompt = record["prompt"].rstrip() + "\n"
        response = record["response"].strip()
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        response_ids = self.tokenizer(response, add_special_tokens=False).input_ids
        if self.tokenizer.eos_token_id is not None:
            response_ids = response_ids + [self.tokenizer.eos_token_id]

        if len(prompt_ids) + len(response_ids) > self.max_length:
            response_budget = min(len(response_ids), max(32, self.max_length // 4))
            response_ids = response_ids[:response_budget]
            prompt_budget = self.max_length - len(response_ids)
            prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []

        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


class CausalCollator:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(feature["input_ids"]) for feature in features)
        pad_id = self.tokenizer.pad_token_id
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [pad_id] * pad_len)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)
            batch["labels"].append(feature["labels"] + [-100] * pad_len)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def _torch_dtype(dtype_name: str):
    import torch

    dtype_name = str(dtype_name).lower()
    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16
    return torch.float32


def _filter_lora_targets(model: Any, candidates: list[str]) -> list[str]:
    import torch

    available = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    selected = [name for name in candidates if name in available]
    if selected:
        return selected
    return candidates


def _ensure_embedding_size(model: Any, tokenizer: Any) -> None:
    current = model.get_input_embeddings().weight.shape[0]
    expected = len(tokenizer)
    if current != expected:
        model.resize_token_embeddings(expected)


def train(config: dict[str, Any], data_paths: dict[str, str] | None = None, max_steps: int | None = None) -> dict[str, str]:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError("Training requires transformers and peft. Install requirements.txt first.") from exc

    set_seed(int(config.get("seed", 42)))
    data_paths = data_paths or build_dataset(config)
    records = read_jsonl(data_paths["train_sft"])
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    output_dir = ensure_dir(train_cfg.get("output_dir", "runs/grip_lite_qwen25_1_5b"))
    adapter_dir = output_dir / "adapter"

    model_name = model_cfg.get("name", "Qwen/Qwen2.5-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=bool(model_cfg.get("trust_remote_code", True)))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=_torch_dtype(model_cfg.get("torch_dtype", "float16")),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
        device_map=model_cfg.get("device_map", None),
    )
    if bool(model_cfg.get("add_control_tokens", False)):
        tokenizer.add_special_tokens({"additional_special_tokens": ALL_CONTROL_TOKENS})
        _ensure_embedding_size(model, tokenizer)

    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.config.use_cache = False

    target_modules = _filter_lora_targets(model, list(train_cfg.get("lora_target_modules", [])))
    lora_cfg = LoraConfig(
        r=int(train_cfg.get("lora_r", 8)),
        lora_alpha=int(train_cfg.get("lora_alpha", 16)),
        lora_dropout=float(train_cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = SupervisedDataset(records, tokenizer, max_length=int(train_cfg.get("max_seq_len", 1024)))
    collator = CausalCollator(tokenizer)
    steps = max_steps if max_steps is not None else int(train_cfg.get("max_steps", -1))
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 1)),
        max_steps=steps,
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.03)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 200)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        fp16=bool(train_cfg.get("fp16", torch.cuda.is_available())) and torch.cuda.is_available(),
        bf16=bool(train_cfg.get("bf16", False)) and torch.cuda.is_available(),
        report_to=[],
        optim=str(train_cfg.get("optim", "adamw_torch")),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    save_config(output_dir / "resolved_config.yaml", config)
    write_json(
        output_dir / "train_meta.json",
        {
            "model_name": model_name,
            "adapter_dir": str(adapter_dir),
            "sft_records": len(records),
            "lora_target_modules": target_modules,
            "max_steps": steps,
        },
    )
    return {"adapter_dir": str(adapter_dir), "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GRIP-Lite LoRA adapter.")
    parser.add_argument("--config", default="configs/qwen25_1_5b_lora.yaml")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps for smoke tests.")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--toy", action="store_true", help="Use the deterministic toy corpus.")
    args = parser.parse_args()
    config = load_config(args.config)
    data_paths = build_dataset(config, force=args.force_data, force_toy=args.toy)
    paths = train(config, data_paths=data_paths, max_steps=args.max_steps)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
