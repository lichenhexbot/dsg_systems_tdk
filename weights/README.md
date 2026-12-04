# Pre-Trained Organic Ternary Checkpoint (`ternary_swe_lora.tdk`)

This directory contains the verified **TDK v1.3 (`V3` / `tdk-gemma4-v13-e4b`)** 1.58-bit balanced-ternary LoRA adapter trained on **`gemma-4-e4b-it`** across **314 native tool-calling SWE trajectories** (`128` Kaggle public dev tasks + `186` filtered `SWE-bench_Lite` tasks) — verified Kaggle Leaderboard scores: **`0.03` Public → `0.05` Final Private (+67% lift on unseen repositories)** (E2B/E4B Small-Model Prize track).

## Artifact Specs
* **File:** `weights/ternary_swe_lora.tdk` (**`6,917.9 KB` / `6.9 MB`**)
* **Parameters:** `34,881,536` trainable trits across `258` language-model projections (`42` layers, `148` vision/audio projections frozen)
* **Compression:** **`~10×` smaller (`89.9%` reduction)** vs. `68.2 MB` `bfloat16` safetensors; **`~20×` smaller (`94.9%` reduction)** vs. `136.4 MB` `FP32` (`94.92%` radix-3 byte-packing efficiency at `243/256` states)
* **Zero-Skipping Sparsity:** `28.6%` (`lora_B`) / `26.8%` overall

## Quick Start: Unpack, Verify & Reconstruct PEFT `.safetensors`

```python
from pathlib import Path
import json
from safetensors.torch import save_file
from trit_packer import load_tdk_checkpoint

# 1. Load & verify the 5-to-1 packed balanced-ternary checkpoint
manifest, tensors = load_tdk_checkpoint("weights/ternary_swe_lora.tdk", dequantize=True)
print("Format:", manifest["format"], "v" + manifest["version"], "| Tensors:", len(tensors))

# 2. Optional: Reconstruct a Kaggle / vLLM / PEFT-ready adapter directory
out_dir = Path("adapters/ternary_swe_lora")
out_dir.mkdir(parents=True, exist_ok=True)
save_file({k: v.bfloat16().contiguous() for k, v in tensors.items()}, str(out_dir / "adapter_model.safetensors"))

meta = manifest["metadata"]
adapter_cfg = {
    "base_model_name_or_path": meta["base_model"],
    "bias": "none",
    "exclude_modules": r".*(vision_tower|audio_tower|embed_vision|embed_audio|multi_modal).*",
    "fan_in_fan_out": False,
    "inference_mode": True,
    "lora_alpha": meta["lora_alpha"],
    "lora_dropout": 0.05,
    "peft_type": "LORA",
    "r": meta["r"],
    "target_modules": meta["target_modules"],
    "task_type": "CAUSAL_LM",
}
(out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n")
print("✅ Reconstructed PEFT adapter at:", out_dir)
```

## Loading Directly onto Gemma 4 E4B for Live Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tdk_gemma_trainer import load_ternary_lora

model_id = "google/gemma-4-e4b-it"  # or local Kaggle model path
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

# Binds all 516/516 ternary LoRA tensors cleanly (0 missing, 0 unexpected)
load_ternary_lora(model, "adapters/ternary_swe_lora", verify_ternary=True)
```
