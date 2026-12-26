#!/usr/bin/env python3
"""Convert a CUDA PEFT LoRA adapter + Gemma 4 E4B 4-bit MLX base into a compact Apple Silicon bundle.

Strips vision/audio towers (~3.9 GB text-only 4-bit base) and keeps the ~70 MB LoRA adapter in exact bf16
to avoid 4-bit re-quantization loss on LoRA deltas.
"""
import argparse
import json
import re
import shutil
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

DROP_PREFIXES = (
    "vision_tower",
    "multi_modal_projector",
    "audio_tower",
    "embed_audio",
    "embed_vision",
    "vision_embedder",
    "model.vision_tower",
    "model.multi_modal_projector",
    "model.audio_tower",
    "model.embed_audio",
    "model.embed_vision",
    "model.vision_embedder",
)


def main():
    parser = argparse.ArgumentParser(description="Export PEFT LoRA + 4-bit MLX Gemma 4 E4B for Apple Silicon.")
    parser.add_argument("--peft-adapter", default="lora_adapter", help="Path to PEFT adapter directory")
    parser.add_argument("--base-repo", default="mlx-community/gemma-4-e4b-it-4bit", help="HF MLX 4-bit base repo")
    parser.add_argument("--out-dir", default="models/gemma4-e4b-mlx-4bit", help="Output MLX bundle directory")
    args = parser.parse_args()

    t0 = time.monotonic()
    base_dir = Path(snapshot_download(args.base_repo))
    cfg = json.loads((base_dir / "config.json").read_text())
    num_layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])

    peft_dir = Path(args.peft_adapter)
    acfg = json.loads((peft_dir / "adapter_config.json").read_text())
    rank = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    scale = alpha / rank

    base_weights = mx.load(str(base_dir / "model.safetensors"))
    out_weights = {k: v for k, v in base_weights.items() if not k.startswith(DROP_PREFIXES)}
    dropped = len(base_weights) - len(out_weights)

    out_dir = Path(args.out_dir)
    mlx_adapter_dir = out_dir / "adapters"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    mlx_adapter_dir.mkdir(parents=True, exist_ok=True)

    out_sf = out_dir / "model.safetensors"
    mx.save_safetensors(str(out_sf), out_weights)

    for fn in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        src = base_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    index = {
        "metadata": {"total_size": out_sf.stat().st_size},
        "weight_map": {k: "model.safetensors" for k in sorted(out_weights.keys())},
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    peft_w = mx.load(str(peft_dir / "adapter_model.safetensors"))
    mlx_adapter = {}
    proj_keys = set()
    for k, v in peft_w.items():
        m = re.search(r"language_model\.layers\.(\d+)\.((?:self_attn|mlp)\.[a-z]+_proj)\.lora_(A|B)\.", k)
        if not m:
            continue
        layer_idx, proj, ab = m.group(1), m.group(2), m.group(3)
        proj_keys.add(proj)
        mlx_k = f"language_model.model.layers.{layer_idx}.{proj}.lora_{ab.lower()}"
        mlx_adapter[mlx_k] = v.T.astype(mx.bfloat16)

    ad_sf = mlx_adapter_dir / "adapters.safetensors"
    mx.save_safetensors(str(ad_sf), mlx_adapter)
    mlx_ad_cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(proj_keys),
        },
    }
    (mlx_adapter_dir / "adapter_config.json").write_text(json.dumps(mlx_ad_cfg, indent=2))
    print(
        f"Done in {time.monotonic() - t0:.1f}s | Base: {out_sf.stat().st_size / 1e9:.2f} GB "
        f"(dropped {dropped} non-text tensors) | MLX bf16 LoRA: {ad_sf.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
