#!/usr/bin/env python3
"""
LoRA SFT training script for GradCI compact controllers (Vast.ai GPU ready).

Improvements over naive SFT:
  - Uses prompt/completion split + completion-only loss (never wastes gradient on system/user JSON prompt).
  - Auto-adapts SFTConfig/SFTTrainer parameter names across trl 0.11 - 0.18+ via signature inspection.
  - Selects best checkpoint by validation loss (`load_best_model_at_end=True`).
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tcfg = cfg["training"]
    lcfg = cfg["lora"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    val_ds = load_dataset("json", data_files=cfg["val_file"], split="train")

    # Build explicit prompt + completion columns so TRL computes completion-only loss cleanly
    def to_prompt_completion(example):
        msgs = example["messages"]
        prompt_str = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        completion_str = msgs[-1]["content"] + tokenizer.eos_token
        return {"prompt": prompt_str, "completion": completion_str}

    train_ds = train_ds.map(to_prompt_completion, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(to_prompt_completion, remove_columns=val_ds.column_names)

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        torch_dtype=torch.bfloat16 if tcfg.get("bf16", True) else torch.float16,
        device_map="auto",
    )
    if tcfg.get("gradient_checkpointing", False):
        model.config.use_cache = False

    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    max_len = tcfg.get("max_seq_length", 1536)
    raw_sft_kwargs = {
        "output_dir": cfg["output_dir"],
        "num_train_epochs": tcfg["num_train_epochs"],
        "per_device_train_batch_size": tcfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": tcfg.get("per_device_eval_batch_size", 4),
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "learning_rate": float(tcfg["learning_rate"]),
        "warmup_ratio": tcfg.get("warmup_ratio", 0.05),
        "lr_scheduler_type": tcfg.get("lr_scheduler_type", "cosine"),
        "max_length": max_len,
        "max_seq_length": max_len,
        "completion_only_loss": True,
        "bf16": tcfg.get("bf16", True),
        "gradient_checkpointing": tcfg.get("gradient_checkpointing", False),
        "logging_steps": tcfg.get("logging_steps", 10),
        "eval_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "save_strategy": tcfg.get("save_strategy", "epoch"),
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": 2,
        "seed": tcfg.get("seed", 42),
        "report_to": "none",
    }
    sft_args = SFTConfig(**_filter_kwargs(SFTConfig, raw_sft_kwargs))

    trainer_kwargs = {
        "model": model,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
        "args": sft_args,
    }
    # Prefer processing_class over deprecated tokenizer when available
    sig = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in sig.parameters:
        trainer_kwargs.pop("tokenizer", None)
    else:
        trainer_kwargs.pop("processing_class", None)

    trainer = SFTTrainer(**_filter_kwargs(SFTTrainer, trainer_kwargs))
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"Saved best GradCI SFT LoRA adapter to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
