# DSG Systems TDK v1.2 — Training & Dataset Playbook

This guide outlines the recommended, high-signal training workflows for **TDK v1.2** across two intentionally separated tracks:

1. **Track A — Kaggle Competition (`gemma-4-developer-agent`)**: Maximizing real Python SWE Resolution Rate on Kaggle's hidden evaluation suite with a clean **Gemma 4 Ternary-QAT LoRA** (`tdk_gemma_trainer.py`).
2. **Track B — Open-Source Dobrya Ecosystem**: Generating organic, verifiable ternary checkpoints and cross-modal visual-semantic datasets (`rex_gemma_bridge.py` + deterministic T++ synthesis).

> [!IMPORTANT]
> **Keep Track A and Track B adapters separate!**
> Kaggle's SWE harness grades purely on hermetic `pytest` pass rates under tight `thinking_budget` and `max_tool_calls` caps. Mixing non-SWE prose (such as hardware "Compute Tax" commentary or T++ ASCII-encoding exercises) into your Kaggle SWE adapter consumes output tokens and hurts patch accuracy. Because Kaggle's ADK harness supports **multi-LoRA**, always train a pure SWE adapter for the leaderboard and keep domain/vision adapters modular.

---

## Track A: Kaggle Gemma 4 Ternary-LoRA (`tdk_gemma_trainer.py`)

### 1. Recommended Data Mix (Regular Text/Code SWE — Not Multimodal)
Regular text/code SWE tasks are the right fit for Gemma 4's coding adapter because:
* Kaggle's private test set evaluates pure Python repository debugging via terminal tools (`read_file`, `edit_file`, `run_command`, `submit_patch`) and AST code-graph tools (`search_similar_code`, `get_code_neighbors`, `get_code_subgraph`).
* Multimodal SWE benchmarks focus on web CSS/GUI layout debugging, which adds noise without improving Python logic or systems code.

**Practical dataset recipe (fast & high-signal):**
* **Core Anchor (zero extra download on Kaggle):** Kaggle's built-in `tasks.jsonl` (**129 verified Python tasks** from `fastapi`, `rich`, `requests`, `httpx` with exact gold `patch` diffs). `tdk_gemma_trainer.py` ingests this directly and formats concise `edit_file` → verify → `submit_patch` trajectories.
* **Optional Scale-Up (300–1,000 examples):** If you want more diversity beyond the 129 competition training tasks, filter `SWE-bench/SWE-bench_Lite` or `SWE-bench/SWE-bench_Verified` programmatically for **core Python logic/math/library repos** (excluding large HTML/template-heavy patches), keeping diffs under ~80 lines so the model learns tight, incremental `edit_file` calls.

### 2. Recommended Hyperparameters (Gemma 4 E4B on Kaggle GPU)
Attach **`gemma-4-e4b-it`** (for smooth `bfloat16`/`nf4` backward passes) and set `--base-model-name gemma-4-e4b-it-qat-w4a16-ct` (exact same linear projection names and shapes as the quantized vLLM model served on Kaggle's 4×L4 harness):

| Parameter | Recommended Start | Why |
| :--- | :--- | :--- |
| `--rank` | `16` (or `32`) | Fast convergence, ~30–65 MB safetensors (well under Kaggle's `3 GiB` / `r <= 128` limits). |
| `--lora-alpha` | `32` (`2 × rank`) | Stable scaling with ternary STE. |
| `--deadzone` | `0.5` (try `0.65` for ablation) | `0.5` matches BitNet b1.58 `absmean` (~30–35% zeros); `0.65` pushes ~45–55% zero-skipping sparsity. |
| `--lr` | `2e-4` (cosine decay) | Standard sweet spot for STE LoRA without destabilizing pretrained tool-calling. |
| `--epochs` | `2`–`3` | Prevents memorizing the 129 public repos while locking in concise `edit_file` formatting. |
| `--max-length` | `2048` | Fits comfortably in 16 GB Kaggle GPU VRAM with `--load-in-4bit --gradient-checkpointing`. |

### 3. Training & Packaging Commands
```bash
# 1. Verify entire TDK v1.2 toolkit before spending GPU hours
python3 verify_tdk.py

# 2. Train Gemma 4 E4B 1.58-Bit Ternary-QAT LoRA + Dual Export (PEFT safetensors + .tdk)
python3 tdk_gemma_trainer.py \
  --model-path /kaggle/input/gemma-4/transformers/gemma-4-e4b-it/1 \
  --base-model-name gemma-4-e4b-it-qat-w4a16-ct \
  --tasks-jsonl /kaggle/input/gemma-4-developer-agent/tasks.jsonl \
  --adapter-name ternary_swe_lora \
  --output-dir /kaggle/working/tdk_outputs \
  --rank 16 --lora-alpha 32 --deadzone 0.5 \
  --epochs 3 --lr 2e-4 --batch-size 1 --grad-accum 4 \
  --load-in-4bit --gradient-checkpointing

# 3. Package & pre-flight validate submission.zip against HARNESS_README.md
python3 package_submission.py \
  --template-dir kaggle_submission \
  --output /kaggle/working/submission.zip \
  --model gemma-4-e4b-it-qat-w4a16-ct \
  --adapter /kaggle/working/tdk_outputs/ternary_swe_lora \
  --verify-ternary
```

### 4. Leaderboard Strategy (Dual Submission)
1. **First submission:** Submit **`gemma-4-e4b-it-qat-w4a16-ct` + `ternary_swe_lora`** using [TDK_Gemma4_Ternary_Trainer.ipynb](TDK_Gemma4_Ternary_Trainer.ipynb) to lock in a verified end-to-end Ternary-LoRA score early.
2. **Comparison baseline:** You can also build a base-model comparison archive on **`gemma-4-31b-it-qat-w4a16-ct`** (or train an E4B vs. 12B/31B ablation) using the exact same verified ADK scaffold (`agent.yaml` + `code_analyzer` + `skills/swe_triage`):
   ```bash
   python3 package_submission.py --model gemma-4-31b-it-qat-w4a16-ct --output submission_31b.zip
   ```

---

## Track B: Community Ternary Datasets & REX Vision Bridge

### 1. Visual-Semantic Alignment with Frozen EmbeddingGemma / EmbeddingGemma 2 (`rex_gemma_bridge.py`)
Instead of manually managing spreadsheets, store visual-semantic training pairs in **JSONL** (`.jsonl`) — native to Hugging Face `datasets` and PyTorch:

```json
{"image_id": "001", "label": "orbital_debris", "rex_trits": [-1, 0, 1, ...], "gemma_embedding": [0.021, -0.104, ...]}
```

**Recommended workflow for contributors (runs on CPU or GPU):**
1. **Pick a clean image set** (e.g., 300–2,000 images from CIFAR-10, Tiny-ImageNet, EuroSAT satellite imagery, or your own edge camera frames).
2. **Cache frozen text tag vectors once** using **EmbeddingGemma** or **EmbeddingGemma 2** truncated to its **256-dim MRL slice** (L2-normalized). Because the teacher stays frozen, you only compute each label's vector once.
3. **Extract 7,680-trit Retinex canvases** (`64 × 40 × 3`) with `vision_transformer_color.py` and train **jointly** (`--joint-encoder`) so the `[256, 128]` ternary REX encoder learns real visual features instead of relying on fixed random weights:
   ```bash
   # Quick local convergence test (synthetic 16-class MRL benchmark)
   python3 rex_gemma_bridge.py --epochs 20 --output-dir outputs/rex_bridge --export-weights-h outputs/rex_bridge/learned_weights.h

   # Real JSONL dataset run (CPU or GPU, FP32 master weights -> FP16 safetensors + .tdk export)
   python3 rex_gemma_bridge.py \
     --dataset-jsonl data/rex_visual_pairs.jsonl \
     --gemma-dim 256 --epochs 30 --batch-size 64 --lr 3e-3 \
     --output-dir outputs/rex_bridge \
     --export-weights-h outputs/rex_bridge/learned_weights.h
   ```
   *Pass `--ternary-bridge` to quantize both the REX encoder and the 2-layer MLP bridge to 1.58-bit ternary (~20 KB total `.tdk` footprint for ESP32-S3 / Raspberry Pi edge nodes).*

### 2. Deterministic T++ Codebook & Systems Datasets (No LLM Guessing)
When generating T++ Tritcode training examples for a standalone TDK assistant adapter:
* **Never ask an LLM to manually compute balanced-ternary strings** (LLMs routinely drop or add trits).
* **Generate ground-truth pairs deterministically** by reading [T_Plus_Plus_Spec_1.1.CSV](T_Plus_Plus_Spec_1.1.CSV) in Python:
  * **Forward encoding tasks:** Exact ASCII snippet → 6-Trit T++ sequence.
  * **Error-correction tasks:** Programmatically flip 1 trit or inject an illegal length/dead-zone byte (`>= 243`) and train the model to detect and repair the exact position.
* **Hardware efficiency ("Compute Tax") annotations:** Keep deterministic hardware calculators (zero-sparsity `%`, 5-to-1 packed footprint vs. FP32, L1/L3 cache fit) as a **Python tool/script** rather than memorized prose — deterministic math is always more accurate than free-text estimation.
