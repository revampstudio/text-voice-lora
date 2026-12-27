# text-voice-lora

This repo trains a small local Gemma 4 E4B model to write messages in your own voice, runs locally on Mac MLX or Windows/Linux with Ollama, 0 MB idle RAM.

No personal data or weights in here, you just bring your own messages and train your own adapter in like 15 min.

## Why It Works

1. **Train on bare `Intent:` notes instead of rewriting full AI sentences.** If a frontier model writes a full sentence first and Gemma just translates it, Gemma sticks to the AI structure and still sounds like AI, but if you train it on bare intent notes it can actually sound like you.
2. **Use pre-AI messages.** Gather all the messages you actually wrote yourself before you started using AI to write stuff, then a frontier model filters out formal or pasted text and turns each real message into an intent pair.
3. **Sample at `--temp 0.5`.** Use temp 0.5 instead of 0, 0 sounds like a robot but 0.5 keeps the facts right while sounding natural.

## How It Works

1. **Gather pre-AI messages** -> `data/messages.jsonl`
2. **Filter & build `Intent:` pairs** -> `scripts/prep_dataset.py` (any OpenAI-compatible API)
3. **Train the LoRA** -> `scripts/train_cuda.py` (NVIDIA GPU) or `mlx_lm.lora` (Apple Silicon)
4. **Run locally** -> `scripts/rephrase_mlx.py` (Mac) or `scripts/rephrase_ollama.py` (Win/Linux/Mac)

---

## Step 1: Gather Your Pre-AI Messages

Collect about 2000 to 6000 real sent messages you wrote yourself, ideally pre-AI so AI drafts stay out, save one per line in `data/messages.jsonl` (git-ignored):

```jsonl
{"text": "hey are you free sunday afternoon for coffee"}
{"text": "running about 10 mins late sorry"}
```

Where to pull them from:
- **WhatsApp:** Open a chat -> *Export Chat (Without Media)* -> keep your own lines.
- **iMessage (Mac):** Query `~/Library/Messages/chat.db` (`is_from_me = 1`).
- **Android SMS:** Export with *SMS Backup & Restore* -> keep `type="2"` (sent).
- **Email / Slack:** Export your own sent messages from before AI drafting.

## Step 2: Filter & Generate `Intent:` Pairs

Run `scripts/prep_dataset.py` with any OpenAI-compatible API like Gemini, OpenAI, or OpenRouter to drop non-casual stuff and build the bare intent training pairs:

```bash
pip install -r requirements-prep.txt

# OpenAI example (pass --base-url and --api-key-env for Gemini or OpenRouter)
export OPENAI_API_KEY="your-key"
python scripts/prep_dataset.py --input data/messages.jsonl --out-dir data --model gpt-4.1
```

This creates `data/train.jsonl`, `data/val.jsonl`, and `data/mlx_data/`.

## Step 3: Train the LoRA

Train the LoRA on any NVIDIA GPU or locally on an Apple Silicon Mac.

**NVIDIA GPU (local, RunPod, Vast.ai, Modal, Colab):**
```bash
pip install -r requirements-cuda.txt
python scripts/train_cuda.py --model google/gemma-4-E4B-it --train data/train.jsonl --val data/val.jsonl --out lora_adapter
# 12–16 GB GPU? Add: --qlora --batch-size 4 --grad-accum 8
```

**Apple Silicon Mac (local):**
```bash
pip install -r requirements-mlx.txt
python -m mlx_lm lora --model mlx-community/gemma-4-e4b-it-4bit --train --data data/mlx_data --iters 600 --batch-size 4 --learning-rate 1e-4 --adapter-path models/gemma4-e4b-mlx-4bit/adapters
```

## Step 4: Run Locally (0 MB Idle RAM)

Run the trained adapter locally on Mac with 0 MB idle RAM using MLX or on Windows/Linux with GGUF and Ollama.

**macOS (MLX):**
```bash
# Only needed if you trained on CUDA:
python scripts/export_mlx.py --peft-adapter lora_adapter --out-dir models/gemma4-e4b-mlx-4bit

python scripts/rephrase_mlx.py "Intent: ask Sam how the trip was; I'm back Sunday; ask if free for coffee"
```

**Windows / Linux / macOS (GGUF + Ollama):**
```bash
python scripts/merge_lora.py --base-model google/gemma-4-E4B-it --adapter lora_adapter --out merged_model
# Convert & quantize merged_model to my-text-voice-q4_k_m.gguf with llama.cpp, then:
ollama create my-text-voice -f Modelfile.example
python scripts/rephrase_ollama.py --model my-text-voice "Intent: ask Sam how the trip was; I'm back Sunday; ask if free for coffee"
```

## Using With AI Agents

My AI agent has one rule: pass bare intent notes in 1st and 2nd person to the local script instead of writing AI prose directly.

## License

MIT
