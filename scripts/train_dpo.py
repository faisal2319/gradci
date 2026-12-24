#!/usr/bin/env python3
"""
LoRA DPO preference training on privacy-leak vs. over-blocking pairs (Vast.ai GPU ready).

Critical correctness detail:
  Merges the SFT LoRA adapter into the base model FIRST (`merge_and_unload()`), then attaches a
  fresh DPO LoRA `peft_config`. That way, TRL's implicit `ref_model=None` (disabling the active
  DPO adapter) uses the EXACT SFT policy as pi_ref (NOT the un-fine-tuned base model!) with zero
  extra VRAM overhead.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    dcfg = cfg["dpo"]
    lcfg = cfg.get(
        "lora",
        {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    val_ds = load_dataset("json", data_files=cfg["val_file"], split="train")

    def format_dpo(example):
        return {
            "prompt": tokenizer.apply_chat_template(
                example["prompt"], tokenize=False, add_generation_prompt=True
            ),
            "chosen": example["chosen"][0]["content"] + tokenizer.eos_token,
            "rejected": example["rejected"][0]["content"] + tokenizer.eos_token,
        }

    train_ds = train_ds.map(format_dpo, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(format_dpo, remove_columns=val_ds.column_names)

    # 1. Load base model and MERGE SFT adapter so the merged model IS pi_ref!
    base = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        torch_dtype=torch.bfloat16 if dcfg.get("bf16", True) else torch.float16,
        device_map="auto",
    )
    sft_merged = PeftModel.from_pretrained(base, cfg["sft_adapter_dir"]).merge_and_unload()
    if dcfg.get("gradient_checkpointing", False):
        sft_merged.config.use_cache = False

    # 2. Fresh LoRA for DPO updates on top of merged SFT model
    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    raw_dpo_kwargs = {
        "output_dir": cfg["output_dir"],
        "beta": dcfg.get("beta", 0.1),
        "num_train_epochs": dcfg["num_train_epochs"],
        "per_device_train_batch_size": dcfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": dcfg.get("per_device_eval_batch_size", 2),
        "gradient_accumulation_steps": dcfg["gradient_accumulation_steps"],
        "learning_rate": float(dcfg["learning_rate"]),
        "warmup_ratio": dcfg.get("warmup_ratio", 0.1),
        "lr_scheduler_type": dcfg.get("lr_scheduler_type", "cosine"),
        "max_length": dcfg.get("max_length", 1536),
        "max_prompt_length": dcfg.get("max_prompt_length", 1152),
        "bf16": dcfg.get("bf16", True),
        "gradient_checkpointing": dcfg.get("gradient_checkpointing", False),
        "logging_steps": dcfg.get("logging_steps", 10),
        "eval_strategy": dcfg.get("eval_strategy", "epoch"),
        "evaluation_strategy": dcfg.get("eval_strategy", "epoch"),
        "eval_steps": dcfg.get("eval_steps", 100),
        "save_strategy": dcfg.get("save_strategy", "epoch"),
        "save_steps": dcfg.get("save_steps", 100),
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": 2,
        "seed": dcfg.get("seed", 42),
        "report_to": "none",
    }
    dpo_args = DPOConfig(**_filter_kwargs(DPOConfig, raw_dpo_kwargs))

    trainer_kwargs = {
        "model": sft_merged,
        "ref_model": None,  # implicit reference = sft_merged (DPO adapter disabled)
        "peft_config": peft_config,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": dpo_args,
    }
    sig = inspect.signature(DPOTrainer.__init__)
    if "processing_class" in sig.parameters:
        trainer_kwargs.pop("tokenizer", None)
    else:
        trainer_kwargs.pop("processing_class", None)

    trainer = DPOTrainer(**_filter_kwargs(DPOTrainer, trainer_kwargs))
    trainer.train()

    # Save compact DPO adapter (~165 MB) — LocalHFJudge chains base + sft + dpo in memory (zero 15 GB disk spike!).
    # Set `save_merged: true` in config only if you have >20 GB free disk and want a standalone merged dir.
    out_dir = Path(cfg["output_dir"])
    adapter_dir = out_dir / "dpo_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if dcfg.get("save_merged", False):
        merged_dir = out_dir / "merged"
        merged_final = trainer.model.merge_and_unload()
        merged_final.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Saved DPO adapter to {adapter_dir} and merged model to {merged_dir}")
    else:
        print(f"Saved compact DPO adapter to {adapter_dir} (skipped 15 GB merged copy; chain sft+dpo at eval)")


if __name__ == "__main__":
    main()
