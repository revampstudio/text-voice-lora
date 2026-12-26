#!/usr/bin/env python3
"""Provider-agnostic CUDA LoRA trainer (local Windows/Linux NVIDIA GPU, RunPod, Vast.ai, Modal, Colab).

Trains a completion-only LoRA adapter on bare `Intent:` -> natural text pairs.
Defaults to google/gemma-4-E4B-it in bf16 (fits on 24–40 GB GPUs); pass `--qlora` for 12–16 GB GPUs.
"""
import argparse
import json
import os
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEM_PROMPT = (
    "Turn the user's bare Intent notes into a single casual text message written in the user's exact natural texting voice. "
    "Preserve every fact, name, date, time, and detail without adding new facts. "
    "Output only the text message."
)


def build_prompt(tok, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class CompletionSFTDataset(Dataset):
    def __init__(self, pairs, tok, max_length=256):
        self.samples = []
        skipped = 0
        turn_end_ids = tok.encode("<turn|>\n", add_special_tokens=False)
        if not turn_end_ids or tok.eos_token_id is not None and "gemma-4" not in (tok.name_or_path or "").lower():
            turn_end_ids = [tok.eos_token_id]
        for p in pairs:
            prompt_str = build_prompt(tok, p["intent"])
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            target_ids = tok.encode(p["target"], add_special_tokens=False) + turn_end_ids
            if len(prompt_ids) + len(target_ids) > max_length:
                if len(target_ids) >= max_length - 32:
                    skipped += 1
                    continue
                prompt_ids = prompt_ids[-(max_length - len(target_ids)) :]
            input_ids = prompt_ids + target_ids
            labels = ([-100] * len(prompt_ids)) + target_ids
            self.samples.append({"input_ids": input_ids, "labels": labels})
        print(f"Built SFT dataset: {len(self.samples)} samples (skipped={skipped})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            attention_mask.append([1] * n + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_model(model_id: str, qlora: bool):
    kwargs = {"device_map": "auto"}
    if qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    if "gemma-4" in model_id.lower():
        from transformers import Gemma4ForConditionalGeneration
        model = Gemma4ForConditionalGeneration.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if qlora:
        model = prepare_model_for_kbit_training(model)
    return model


def main():
    parser = argparse.ArgumentParser(description="Provider-agnostic CUDA LoRA training for text-voice-lora.")
    parser.add_argument("--model", default="google/gemma-4-E4B-it", help="Base HF model ID")
    parser.add_argument("--train", default="data/train.jsonl", help="Training JSONL path")
    parser.add_argument("--val", default="data/val.jsonl", help="Validation JSONL path")
    parser.add_argument("--out", default="lora_adapter", help="Output directory for saved PEFT LoRA adapter")
    parser.add_argument("--qlora", action="store_true", help="Use 4-bit NF4 QLoRA (for 12–16 GB GPUs)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_pairs = [json.loads(l) for l in Path(args.train).open("r", encoding="utf-8") if l.strip()]
    val_pairs = [json.loads(l) for l in Path(args.val).open("r", encoding="utf-8") if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = load_model(args.model, args.qlora)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = (
        r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
        if "gemma-4" in args.model.lower()
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    peft_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    train_ds = CompletionSFTDataset(train_pairs, tok, max_length=args.max_length)
    val_ds = CompletionSFTDataset(val_pairs, tok, max_length=args.max_length)

    ckpt_dir = Path(args.out).parent / (Path(args.out).name + "_ckpts")
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        weight_decay=0.01,
        bf16=True,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tok.pad_token_id),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    tok.save_pretrained(str(out_path))
    print(f"Saved best LoRA adapter to {out_path}")


if __name__ == "__main__":
    main()
