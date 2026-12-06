# Dobrya Classroom (`TDK v1.4`) — Local Ternary Multi-Agent Console

A lightweight, local-first Discord-style multi-agent console built for experimenting with hot-swappable 1.58-bit `.tdk` LoRA cartridges, bare-metal C++ ternary filters, Retinex vision encoders, and live GPU wattage telemetry on a single RTX 3090 (or any CUDA / CPU machine).

## Features

- **Live Colored RTX 3090 Watt Meter** (right under the VRAM pill): polls `nvidia-smi` every 1.5s, renders a color-graded wattage bar + rolling 60-sample HTML5 Canvas sparkline, and optionally logs `timestamp,gpu_name,watts,vram_used_gb,temp_c,util_pct` to `classroom/data/classroom_power_log.csv` so you can plot runs with your FlamingoTangoStudios `matplotlib` wattage script without adding matplotlib rendering overhead to the live GPU loop.
- **Drag-and-Drop Ternary Dot-Bots**: drag any cartridge from the left roster into the active room bar (or click `×` to unplug it):
  - **GemmaBun-SWE** (`weights/ternary_swe_lora.tdk`, `6.9 MB`, `34.88M` trits, `28.6%` `lora_B` zeros) — SWE-bench code analyst cartridge.
  - **Cordial-Host** (`3.5 MB` `.tdk` slot) — warm conversational orchestrator.
  - **REX-Vision** (`vision_transformer_color.py`) — live Retinex 128-trit extractor returning real PNG thumbnails and hardware zero-skip percentages.
  - **TriHoleGuard** (`g++ -O3 tri_hole_guard.cpp`) — compiled bare-metal C++ ternary firewall running in microseconds per message.
  - **T++-Auditor** (`T_Plus_Plus_Spec_1.1.CSV`) — deterministic 6-trit balanced ternary encoder & neutral-zero analyzer.
- **Rooms & `@mentions`**: switch between `# swe-debugging`, `# rex-satellite-lab`, and `# mesh-sandbox`. Address all active bots at once or target a specific bot with `@triholeguard`, `@rex-vision`, `@tpp-auditor`, `@gemmabun-swe`, or `@cordial-host`.
- **Organic Dataset Recorder**: click **`★ Save to JSONL Dataset`** in the composer to snapshot the active room conversation + live GPU wattage into `classroom/data/classroom_organic_v1.jsonl` for future Ternary-LoRA fine-tuning.

## Quick Start

From the root of `dsg_systems_tdk`:

```bash
python3 classroom/server.py
```

Then open your browser to:

```text
http://127.0.0.1:8080
```

> **Note:** `REX-Vision`, `TriHoleGuard`, `T++-Auditor`, the `TDK1` manifest telemetry, the live RTX 3090 Watt Meter, and JSONL capture all run locally out of the box—even before you connect a local LLM server.

## Connecting a Local Gemma 4 Server (vLLM / Ollama / llama.cpp)

To wake up `GemmaBun-SWE` and `Cordial-Host` with live local LLM inference (and hot-swap multiple `.tdk` cartridges over one shared base model in VRAM):

1. Start any OpenAI-compatible server on your machine, e.g. **vLLM** with LoRA hot-swapping:
   ```bash
   vllm serve google/gemma-4-e4b-it --enable-lora --port 8000
   ```
   *(Or Ollama at `http://127.0.0.1:11434/v1` or `llama-server` at `http://127.0.0.1:8081/v1`.)*
2. Enter the **Endpoint URL** and **Base Model** in the right-hand **Shared Base Engine** panel and click **Save Engine**.

## Plotting Power Telemetry with `matplotlib`

Toggle **`Log GPU Watts to CSV`** in the right-hand panel. Every poll appends a row to:

```text
classroom/data/classroom_power_log.csv
```

Columns: `timestamp,gpu_name,watts,vram_used_gb,temp_c,util_pct`.
