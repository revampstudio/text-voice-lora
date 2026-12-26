#!/usr/bin/env python3
"""Zero-idle-RAM local macOS (Apple Silicon / MLX) CLI to turn bare Intent notes into your texting voice."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEM_PROMPT = (
    "Turn the user's bare Intent notes into a single casual text message written in the user's exact natural texting voice. "
    "Preserve every fact, name, date, time, and detail without adding new facts. "
    "Output only the text message."
)


def main():
    parser = argparse.ArgumentParser(description="Turn bare 'Intent: ...' notes into your casual texting voice (macOS MLX).")
    parser.add_argument("intent", nargs="*", help="Bare 'Intent: ...' notes (or pipe via stdin).")
    parser.add_argument("--model", default="models/gemma4-e4b-mlx-4bit", help="Path to local MLX model directory.")
    parser.add_argument("--adapter", default=None, help="Optional override path to MLX adapter directory.")
    parser.add_argument("--temp", type=float, default=0.5, help="Sampling temperature (default: 0.5).")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max generated tokens (default: 128).")
    args = parser.parse_args()

    text = " ".join(args.intent).strip()
    if not text and not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    if not text:
        parser.error("Provide an Intent string or pipe text via stdin.")

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model_path = Path(args.model)
    adapter_dir = Path(args.adapter) if args.adapter else (model_path / "adapters")
    load_kwargs = {"adapter_path": str(adapter_dir)} if adapter_dir.exists() else {}
    model, tokenizer = load(str(model_path), **load_kwargs)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    try:
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    out = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, sampler=make_sampler(temp=args.temp, top_p=0.9), verbose=False)
    print(out.split("<turn|>")[0].strip())


if __name__ == "__main__":
    main()
