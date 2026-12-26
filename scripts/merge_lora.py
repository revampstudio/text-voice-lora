#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into the base Hugging Face model for GGUF / llama.cpp / Ollama export (Windows/Linux)."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA into base model for GGUF/Ollama conversion.")
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it", help="Base Hugging Face model ID")
    parser.add_argument("--adapter", default="lora_adapter", help="Path to trained PEFT LoRA adapter")
    parser.add_argument("--out", default="merged_model", help="Output directory for merged HF weights")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if "gemma-4" in args.base_model.lower():
        from transformers import Gemma4ForConditionalGeneration
        base = Gemma4ForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    else:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")

    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    print(f"Merged model saved to {out_dir}. Next: convert to GGUF with llama.cpp and load into Ollama.")


if __name__ == "__main__":
    main()
