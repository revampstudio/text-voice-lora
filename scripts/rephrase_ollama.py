#!/usr/bin/env python3
"""Cross-platform (Windows / Linux / macOS) CLI calling a local Ollama model with zero external Python dependencies."""
import argparse
import json
import sys
import urllib.request

SYSTEM_PROMPT = (
    "Turn the user's bare Intent notes into a single casual text message written in the user's exact natural texting voice. "
    "Preserve every fact, name, date, time, and detail without adding new facts. "
    "Output only the text message."
)


def main():
    parser = argparse.ArgumentParser(description="Turn bare 'Intent: ...' notes into your casual texting voice (Ollama).")
    parser.add_argument("intent", nargs="*", help="Bare 'Intent: ...' notes (or pipe via stdin).")
    parser.add_argument("--model", default="my-text-voice", help="Local Ollama model name (default: my-text-voice).")
    parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama host URL.")
    parser.add_argument("--temp", type=float, default=0.5, help="Sampling temperature (default: 0.5).")
    parser.add_argument("--keep-alive", default="0", help="Ollama keep_alive (default: '0' for zero idle RAM).")
    args = parser.parse_args()

    text = " ".join(args.intent).strip()
    if not text and not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    if not text:
        parser.error("Provide an Intent string or pipe text via stdin.")

    payload = json.dumps({
        "model": args.model,
        "stream": False,
        "keep_alive": args.keep_alive,
        "options": {"temperature": args.temp, "top_p": 0.9, "num_predict": 128},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{args.host.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    print((data.get("message", {}).get("content") or "").strip())


if __name__ == "__main__":
    main()
