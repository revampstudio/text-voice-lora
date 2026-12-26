#!/usr/bin/env python3
"""Provider-agnostic dataset prep for personal text-voice LoRA fine-tuning.

Takes a JSONL of your real outbound text messages (one JSON object per line with a "text" field):
  {"text": "hey are you free sunday arvo for coffee"}

Runs two stages using any OpenAI-compatible LLM endpoint (Gemini, OpenAI, OpenRouter, local vLLM, etc.):
  1. Filter: drops AI-drafted, formal/work, pasted, or automated messages so only your real casual voice stays.
  2. Reverse-Intent pair gen: converts each real message into bare `Intent: ...` notes (1st/2nd person, no prose),
     producing `train.jsonl` + `val.jsonl` (for CUDA/PEFT) and `mlx_data/{train,valid}.jsonl` (for macOS mlx_lm.lora).

Why bare `Intent:` pairs with 0% identity pairs?
  Training on AI-draft -> real-text pairs causes the small model to anchor on stiff AI phrasing and barely edit.
  Training on bare `Intent: <facts>` -> real-text forces the model to generate your natural phrasing from scratch.
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from openai import OpenAI

SYSTEM_PROMPT = (
    "Turn the user's bare Intent notes into a single casual text message written in the user's exact natural texting voice. "
    "Preserve every fact, name, date, time, and detail without adding new facts. "
    "Output only the text message."
)

FILTER_PROMPT = (
    "Classify whether an outbound text message is a genuine, casual personal text message written directly by a human (KEEP) "
    "or if it should be excluded (DROP) because it is: AI-assistant drafted, formal/business/customer-support prose, "
    "copy-pasted reference text/URLs/codes, automated verification/opt-in, or garbled dictation.\n"
    "Reply with a single word: KEEP or DROP."
)

INTENT_PROMPT = (
    "Convert the following casual text message into a short, bare `Intent:` note listing ONLY the core facts, "
    "intent, names, dates, and times. Use 1st/2nd person (e.g. 'I'm back...', 'ask if free...'), NOT 3rd person ('if she...'). "
    "Strip all slang, greetings, filler, and personal style so it reads like telegraphic bullet notes separated by semicolons. "
    "Start with `Intent: `. Output ONLY the single-line Intent note, nothing else."
)


def call_llm(client: OpenAI, model: str, system: str, user: str, max_tokens: int = 120, temp: float = 0.0) -> str:
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=temp,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            if attempt == 3:
                print(f"  [warn] API error after retries: {exc}", file=sys.stderr)
                return ""
            time.sleep(1.5 * (attempt + 1))
    return ""


def clean_intent(raw: str) -> str:
    s = raw.strip().strip('"').strip("'").strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return ""
    if not s.lower().startswith("intent:"):
        s = "Intent: " + s
    return s


def main():
    parser = argparse.ArgumentParser(description="Filter outbound texts and generate bare Intent -> text LoRA pairs.")
    parser.add_argument("--input", required=True, help="Path to messages.jsonl (each line: {\"text\": \"...\"})")
    parser.add_argument("--out-dir", default="data", help="Output directory (default: data)")
    parser.add_argument("--model", required=True, help="Frontier model ID (e.g. gemini-2.5-pro, gpt-4.1, etc.)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL (omit for OpenAI default)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key (default: OPENAI_API_KEY)")
    parser.add_argument("--max-pairs", type=int, default=4500, help="Max pairs to generate (default: 4500)")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation split fraction (default: 0.10)")
    parser.add_argument("--min-words", type=int, default=4, help="Skip ultra-short texts under N words (default: 4)")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent API requests (default: 16)")
    parser.add_argument("--skip-filter", action="store_true", help="Skip Stage 1 LLM filtering if already curated")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"Environment variable {args.api_key_env} is not set.")

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    random.seed(args.seed)

    raw_rows = []
    seen = set()
    with Path(args.input).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = (obj.get("text") or "").strip()
            if not txt or len(txt.split()) < args.min_words or len(txt) > 500:
                continue
            if txt.lower() in seen:
                continue
            seen.add(txt.lower())
            raw_rows.append(txt)

    print(f"Loaded {len(raw_rows)} unique candidate messages (min_words={args.min_words}).")

    # Stage 1: Filter
    if args.skip_filter:
        kept = raw_rows
    else:
        print(f"Stage 1: Filtering {len(raw_rows)} messages with {args.model}...")
        kept = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(call_llm, client, args.model, FILTER_PROMPT, f"Message: {t}", 8, 0.0) for t in raw_rows]
            for i, (txt, fut) in enumerate(zip(raw_rows, futs), 1):
                verdict = fut.result().upper()
                if verdict.startswith("KEEP"):
                    kept.append(txt)
                if i % 250 == 0 or i == len(raw_rows):
                    print(f"  [filter] {i}/{len(raw_rows)} -> kept {len(kept)}")

    random.shuffle(kept)
    selected = kept[: args.max_pairs]
    print(f"Stage 2: Generating bare Intent: specs for {len(selected)} messages...")

    pairs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(call_llm, client, args.model, INTENT_PROMPT, f"Text: {t}", 120, 0.2) for t in selected]
        for i, (txt, fut) in enumerate(zip(selected, futs), 1):
            intent = clean_intent(fut.result())
            if intent and len(intent) >= 12:
                pairs.append({"intent": intent, "target": txt})
            if i % 250 == 0 or i == len(selected):
                print(f"  [intent] {i}/{len(selected)} -> valid {len(pairs)}")

    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    out_dir = Path(args.out_dir)
    mlx_dir = out_dir / "mlx_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    mlx_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in train_pairs) + "\n", encoding="utf-8"
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in val_pairs) + "\n", encoding="utf-8"
    )

    def to_mlx_chat(p):
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": p["intent"]},
                {"role": "assistant", "content": p["target"]},
            ]
        }

    (mlx_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(to_mlx_chat(p), ensure_ascii=False) for p in train_pairs) + "\n", encoding="utf-8"
    )
    (mlx_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(to_mlx_chat(p), ensure_ascii=False) for p in val_pairs) + "\n", encoding="utf-8"
    )
    print(f"Done! Saved {len(train_pairs)} train / {len(val_pairs)} val pairs to {out_dir}/ and {mlx_dir}/.")


if __name__ == "__main__":
    main()
