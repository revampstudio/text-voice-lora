# text-voice-lora

Fine-tune a small local LLM (default: **Gemma 4 E4B**) to write text messages in **your own natural texting voice**, running locally with **0 MB idle RAM** on **macOS (Apple Silicon MLX)** or **Windows / Linux (GGUF / Ollama)**.

No personal data or model weights are included in this repo — only the generic, provider-agnostic pipeline so you (or your coding agent) can train your own adapter in ~15–20 minutes.

---

## Why This Pipeline Works (3 Lessons Learned)

Most naive "rewrite my AI draft into my style" LoRAs sound stiff because of three traps:

1. **Don't feed pre-written AI prose at train or inference time.** If you train on `AI draft -> human text` (or include identity pairs), a 4B model anchors on the AI phrasing and barely edits it. Instead, train on **bare `Intent:` notes -> your real text** with **0% identity pairs**, using 1st/2nd person (`"Intent: ask Sam how the trip was; I'm back Sunday; ask if free for coffee"`).
2. **Filter your message history with a frontier model first.** Small local models misclassify casual human texts vs. formal work/AI-drafted/pasted texts. Use a frontier model (Gemini, OpenAI, OpenRouter, etc.) to drop non-casual noise and generate the reverse `Intent:` specs.
3. **Sample at `--temp 0.5` (not `0.0`).** Greedy decoding (`0.0`) sounds wooden; `0.4–0.6` unlocks natural casual phrasing without dropping facts, names, dates, or times.

---

## Quick Overview

| Stage | Script / Tool | Runs On |
|---|---|---|
| **1. Export texts** | Export your own sent messages to `data/messages.jsonl` | macOS / Windows / Linux / Android / iOS |
| **2. Filter + `Intent:` pairs** | `scripts/prep_dataset.py` (OpenAI-compatible API) | Any OS (Gemini, OpenAI, OpenRouter, etc.) |
| **3. Train LoRA** | `scripts/train_cuda.py` (any CUDA GPU) **or** `mlx_lm.lora` (Mac) | Local NVIDIA GPU, RunPod, Vast.ai, Modal, Colab, or Apple Silicon |
| **4. Run locally** | `scripts/rephrase_mlx.py` (Mac) **or** `scripts/rephrase_ollama.py` (Win/Linux/Mac) | 0 MB idle RAM (`keep_alive=0` / one-shot CLI) |

---

## Step 1: Export Your Sent Messages

Create `data/messages.jsonl` with **one sent message per line**:

```jsonl
{"text": "hey are you free sunday afternoon for coffee"}
{"text": "running about 10 mins late sorry"}
{"text": "all good no rush, just lmk when you're around"}
```

Where to pull your own outbound texts (keep `data/` local — it is in `.gitignore`):
- **WhatsApp (iOS / Android / Windows / Mac):** Open a chat -> *Export Chat (Without Media)* -> parse lines starting with your own name into `{"text": "..."}`.
- **iMessage (macOS):** Query `~/Library/Messages/chat.db` where `is_from_me = 1` and `text IS NOT NULL`.
- **Android SMS:** Export with *SMS Backup & Restore* (XML) and keep `<sms type="2" body="..." />` (type `2` = sent).

Aim for **2,000–6,000** casual outbound texts (4+ words each).

---

## Step 2: Filter & Generate Bare `Intent:` Pairs

`scripts/prep_dataset.py` uses any **OpenAI-compatible API** (`--base-url` + `--model` + `--api-key-env`).

```bash
pip install -r requirements-prep.txt

# Example with Gemini (OpenAI-compatible endpoint):
export GEMINI_API_KEY="your-key"
python scripts/prep_dataset.py \
  --input data/messages.jsonl \
  --out-dir data \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --api-key-env GEMINI_API_KEY \
  --model gemini-2.5-pro

# Example with OpenAI:
export OPENAI_API_KEY="your-key"
python scripts/prep_dataset.py --input data/messages.jsonl --out-dir data --model gpt-4.1

# Example with OpenRouter:
export OPENROUTER_API_KEY="your-key"
python scripts/prep_dataset.py \
  --input data/messages.jsonl \
  --out-dir data \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --model openai/gpt-4.1
```

Outputs:
- `data/train.jsonl` and `data/val.jsonl` (for `train_cuda.py`)
- `data/mlx_data/train.jsonl` and `data/mlx_data/valid.jsonl` (for macOS `mlx_lm.lora`)

---

## Step 3: Train the LoRA Adapter (Provider-Agnostic)

### Option A — Any CUDA GPU (Local Windows/Linux NVIDIA, RunPod, Vast.ai, Modal, Colab)

```bash
pip install -r requirements-cuda.txt

# 24–40 GB GPU (A100, L4, 3090/4090) — exact bf16 LoRA (~12–15 min on A100):
python scripts/train_cuda.py \
  --model google/gemma-4-E4B-it \
  --train data/train.jsonl \
  --val data/val.jsonl \
  --out lora_adapter

# 12–16 GB GPU (3060/4060 Ti/T4) — add --qlora and lower batch size:
python scripts/train_cuda.py \
  --model google/gemma-4-E4B-it \
  --train data/train.jsonl \
  --val data/val.jsonl \
  --out lora_adapter \
  --qlora --batch-size 4 --grad-accum 8
```

Uses completion-only loss (`labels = -100` on prompt tokens), cosine LR (`2e-4`), `r=16`, `alpha=32`, and early stopping on validation loss. Saves a ~70 MB PEFT adapter to `lora_adapter/`.

### Option B — Apple Silicon Mac (Local, No Cloud GPU)

```bash
pip install -r requirements-mlx.txt

python -m mlx_lm lora \
  --model mlx-community/gemma-4-e4b-it-4bit \
  --train \
  --data data/mlx_data \
  --iters 600 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --adapter-path models/gemma4-e4b-mlx-4bit/adapters
```

---

## Step 4: Run Locally (Zero Idle RAM)

### macOS (Apple Silicon / MLX)

If you trained on CUDA (Option A), first convert your PEFT adapter into an exact bf16 MLX adapter paired with a text-only 4-bit Gemma 4 E4B base (~3.9 GB disk, ~2.9 GB peak RAM during a call, **0 MB idle RAM**):

```bash
pip install -r requirements-mlx.txt
python scripts/export_mlx.py \
  --peft-adapter lora_adapter \
  --out-dir models/gemma4-e4b-mlx-4bit
```

Run the CLI:

```bash
python scripts/rephrase_mlx.py \
  "Intent: ask Sam how the trip was; I'm back Sunday; ask if free for coffee Monday or Tuesday"
```

### Windows / Linux / macOS (GGUF + Ollama)

Merge your PEFT LoRA into the base model, quantize to GGUF (`Q4_K_M`) with `llama.cpp`, and load it in Ollama:

```bash
# 1. Merge LoRA into full Hugging Face weights
python scripts/merge_lora.py --base-model google/gemma-4-E4B-it --adapter lora_adapter --out merged_model

# 2. Convert & quantize with llama.cpp (see https://github.com/ggml-org/llama.cpp)
python /path/to/llama.cpp/convert_hf_to_gguf.py merged_model --outfile my-text-voice-f16.gguf --outtype f16
/path/to/llama.cpp/build/bin/llama-quantize my-text-voice-f16.gguf my-text-voice-q4_k_m.gguf Q4_K_M

# 3. Create the local Ollama model
ollama create my-text-voice -f Modelfile.example

# 4. Run from CLI (zero external Python dependencies, keep_alive=0 -> 0 MB idle RAM)
python scripts/rephrase_ollama.py --model my-text-voice \
  "Intent: ask Sam how the trip was; I'm back Sunday; ask if free for coffee Monday or Tuesday"
```

---

## Using It With AI Agents

Give your agent a one-line rule:

> Before sending a casual message on my behalf, pass bare `Intent: <facts in 1st/2nd person>` notes to `rephrase_mlx.py` (or `rephrase_ollama.py`) and send the output for approval instead of writing AI prose directly.

## License

MIT
