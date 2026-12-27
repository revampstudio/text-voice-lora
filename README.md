# text-voice-lora

Train a small local model (**Gemma 4 E4B**) to write messages in your own voice. It runs locally on Mac (MLX) or Windows/Linux (GGUF/Ollama) with **0 MB idle RAM**.

No personal data or model weights are in this repo. You bring your own messages and train your own adapter in ~15 minutes.

## Why It Works

1. **Train on bare `Intent:` notes, not AI drafts.** If a frontier model writes a full sentence and Gemma just rewrites it, Gemma sticks to the AI's structure and still sounds robotic. Training directly from bare `Intent:` notes lets Gemma compose from scratch in your real voice.
2. **Use pre-AI messages.** Gather messages you actually wrote yourself, ideally before you started using AI to draft texts. A frontier model then filters out formal or pasted text and turns each real message into an `Intent:` pair.
3. **Sample at `--temp 0.5`.** Greedy decoding (`0.0`) sounds stiff. `0.5` keeps your facts intact while sounding natural.

## How It Works

1. **Gather pre-AI messages** -> `data/messages.jsonl`
2. **Filter & build `Intent:` pairs** -> `scripts/prep_dataset.py` (any OpenAI-compatible API)
3. **Train the LoRA** -> `scripts/train_cuda.py` (NVIDIA GPU) or `mlx_lm.lora` (Apple Silicon)
4. **Run locally** -> `scripts/rephrase_mlx.py` (Mac) or `scripts/rephrase_ollama.py` (Win/Linux/Mac)

---

## Step 1: Gather Your Pre-AI Messages

Collect **2,000–6,000** real outbound messages you wrote yourself (4+ words each). Pull from before you started using AI to write messages, or filter by date so AI-assisted texts stay out.

Save one sent message per line in `data/messages.jsonl` (git-ignored):

```jsonl
{"text": "hey are you free sunday afternoon for coffee"}
{"text": "running about 10 mins late sorry"}
```

Common sources:
- **WhatsApp:** Open a chat -> *Export Chat (Without Media)* -> keep your own lines.
- **iMessage (Mac):** Query `~/Library/Messages/chat.db` (`is_from_me = 1`).
- **Android SMS:** Export with *SMS Backup & Restore* -> keep `type="2"` (sent).
- **Email / Slack:** Export your own sent messages from before AI drafting.

## Step 2: Filter & Generate `Intent:` Pairs

`scripts/prep_dataset.py` drops non-casual/AI-like text and generates bare `Intent:` specs using any OpenAI-compatible API (Gemini, OpenAI, OpenRouter, etc.).

```bash
pip install -r requirements-prep.txt

# OpenAI example (pass --base-url and --api-key-env for Gemini or OpenRouter)
export OPENAI_API_KEY="your-key"
python scripts/prep_dataset.py --input data/messages.jsonl --out-dir data --model gpt-4.1
```

This creates `data/train.jsonl`, `data/val.jsonl`, and `data/mlx_data/`.

## Step 3: Train the LoRA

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

Add one rule to your agent:
> Before sending a message for me, pass bare `Intent: <facts in 1st/2nd person>` notes to `rephrase_mlx.py` (or `rephrase_ollama.py`) instead of writing AI prose directly.

## License

MIT
