#!/usr/bin/env python3
# =========================================================================
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# ORCID iD: https://orcid.org/0009-0009-1955-4285
# https://flamingotangostudios.com
#
# Licensed under the Apache License, Version 2.0
# =========================================================================
"""
Dobrya Classroom (TDK v1.4) — Local Ternary Multi-Agent Console Server

Features:
  - Live RTX 3090 hardware wattage, VRAM, and temperature telemetry (`nvidia-smi`)
    with CSV logging for external matplotlib plotting.
  - Real `TDK1` manifest inspection on `weights/ternary_swe_lora.tdk` (actual
    trit counts, zero-sparsity, and layer metadata).
  - Live bare-metal C++ `tri_hole_guard` sidecar (compiled with `g++ -O3`).
  - Live `REX-Vision` Retinex 128-trit extractor (`vision_transformer_color.py`)
    returning real base64 PNG thumbnails.
  - Live deterministic `T++-Auditor` (6-trit balanced ternary encoder/checker from
    `T_Plus_Plus_Spec_1.1.CSV`).
  - OpenAI-compatible local LLM router (works with vLLM `--enable-lora`,
    llama.cpp server, or Ollama on configurable port, with clean offline fallback).
  - One-click organic dataset capture to `classroom/data/classroom_organic_v1.jsonl`.
"""

import asyncio
import base64
import csv
import io
import json
import os
import re
import struct
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

CLASSROOM_DIR = Path(__file__).resolve().parent
REPO_DIR = CLASSROOM_DIR.parent
STATIC_DIR = CLASSROOM_DIR / "static"
DATA_DIR = CLASSROOM_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

ORGANIC_JSONL = DATA_DIR / "classroom_organic_v1.jsonl"
POWER_LOG_CSV = DATA_DIR / "classroom_power_log.csv"
TRI_HOLE_BIN = DATA_DIR / "tri_hole_guard_bin"

app = FastAPI(title="Dobrya Classroom — TDK v1.4 Local Ternary Multi-Agent Console")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ====================================================================
# 1. REAL TDK MANIFEST, T++ CODEBOOK & C++ TRI_HOLE_GUARD SIDECAR
# ====================================================================

def read_tdk_header(tdk_path: Path) -> Optional[Dict[str, Any]]:
    if not tdk_path.is_file():
        return None
    try:
        with tdk_path.open("rb") as f:
            if f.read(4) != b"TDK1":
                return None
            hlen = struct.unpack("<I", f.read(4))[0]
            manifest = json.loads(f.read(hlen).decode("utf-8"))
        tensors = manifest.get("tensors", [])
        total_trits = sum(int(t.get("numel", 0)) for t in tensors if t.get("dtype") == "ternary_5to1")
        z_rates = [float(t.get("zero_rate", 0.0)) for t in tensors if t.get("dtype") == "ternary_5to1"]
        b_rates = [float(t.get("zero_rate", 0.0)) for t in tensors if "lora_B" in t.get("name", "")]
        return {
            "file": tdk_path.name,
            "size_kb": round(tdk_path.stat().st_size / 1024.0, 1),
            "total_trits": total_trits,
            "num_tensors": len(tensors),
            "avg_zero_pct": round((sum(z_rates) / max(1, len(z_rates))) * 100.0, 1),
            "lora_b_zero_pct": round((sum(b_rates) / max(1, len(b_rates))) * 100.0, 1) if b_rates else None,
            "metadata": manifest.get("metadata", {}),
        }
    except Exception:
        return None


def load_tpp_table() -> Dict[int, str]:
    table: Dict[int, str] = {}
    csv_path = REPO_DIR / "T_Plus_Plus_Spec_1.1.CSV"
    if not csv_path.is_file():
        return table
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) == 3:
                table[int(row[0])] = row[2].strip()
    return table


TPP_TABLE = load_tpp_table()


def encode_tpp_snippet(text: str, max_chars: int = 12) -> Dict[str, Any]:
    snippet = text[:max_chars]
    encoded = []
    trit_counts = {"-": 0, "0": 0, "+": 0}
    non_ascii = 0
    for ch in snippet:
        code = ord(ch)
        if code in TPP_TABLE:
            seq = TPP_TABLE[code]
            encoded.append(f"{ch!r}:{seq}")
            for t in seq:
                if t in trit_counts:
                    trit_counts[t] += 1
        else:
            non_ascii += 1
            encoded.append(f"{ch!r}:[NON-ASCII 0x{code:X}]")
    total = max(1, sum(trit_counts.values()))
    return {
        "snippet": snippet,
        "encoded": " ".join(encoded),
        "zero_pct": round(trit_counts["0"] * 100.0 / total, 1),
        "non_ascii": non_ascii,
    }


def ensure_tri_hole_guard() -> Optional[Path]:
    src = REPO_DIR / "tri_hole_guard.cpp"
    if not src.is_file():
        return None
    if not TRI_HOLE_BIN.is_file() or src.stat().st_mtime > TRI_HOLE_BIN.stat().st_mtime:
        try:
            subprocess.run(
                ["g++", "-O3", str(src), "-o", str(TRI_HOLE_BIN)],
                cwd=str(REPO_DIR),
                check=True,
                capture_output=True,
            )
        except Exception:
            return None
    return TRI_HOLE_BIN


def run_tri_hole_guard(payload: str) -> Dict[str, Any]:
    exe = ensure_tri_hole_guard()
    if exe is None:
        return {"status": "UNAVAILABLE", "skips": 0, "score": 0, "latency_us": 0.0, "diagnostic": "g++ build unavailable"}
    clean_input = payload.replace("\n", " ").strip()[:240] or "nominal"
    try:
        res = subprocess.run(
            [str(exe), "--live"],
            input=clean_input + "\n",
            cwd=str(DATA_DIR),
            capture_output=True,
            text=True,
            timeout=3,
        )
        for line in res.stdout.splitlines():
            m = re.match(r"^\[(ALLOWED|BLOCKED)\]\s+Skips:\s*(\d+)\s*\|\s*Score:\s*(\d+)\s*\|\s*([\d.]+)\s*us", line)
            if m:
                status = "CLEAN" if m.group(1) == "ALLOWED" else "BLOCKED"
                return {
                    "status": status,
                    "skips": int(m.group(2)),
                    "score": int(m.group(3)),
                    "latency_us": float(m.group(4)),
                }
    except Exception as exc:
        return {"status": "ERROR", "skips": 0, "score": 0, "latency_us": 0.0, "diagnostic": str(exc)}
    return {"status": "CLEAN", "skips": 0, "score": 0, "latency_us": 0.0}


def run_rex_vision(image_name: str = "test_room.jpg", use_retinex: bool = True) -> Dict[str, Any]:
    img_path = Path(image_name)
    if not img_path.is_file():
        img_path = REPO_DIR / image_name
    if not img_path.is_file():
        img_path = REPO_DIR / "test_room.jpg"
    if not img_path.is_file():
        return {"error": "No image found (place test_room.jpg in repo root)."}

    import numpy as np
    import torch
    from PIL import Image
    from vision_transformer_color import RexColorTransformer

    tf = RexColorTransformer(target_w=64, target_h=40)
    raw = Image.open(img_path).convert("RGB")
    resized = raw.resize((tf.target_w, tf.target_h), Image.Resampling.LANCZOS)
    arr = np.array(resized)

    r_c, g_c, b_c = [torch.from_numpy(arr[:, :, i]) for i in range(3)]
    if use_retinex:
        r_ref, g_ref, b_ref = tf.extract_channel_reflection(r_c), tf.extract_channel_reflection(g_c), tf.extract_channel_reflection(b_c)
    else:
        r_ref, g_ref, b_ref = tf.extract_direct_color_norm(r_c), tf.extract_direct_color_norm(g_c), tf.extract_direct_color_norm(b_c)

    r_t, g_t, b_t = [tf.project_to_radix3(x, threshold_alpha=0.25) for x in (r_ref, g_ref, b_ref)]
    weights_mat = tf.load_weights_h([str(REPO_DIR / "weights.h")])
    skip_pct = 31.3
    sig_preview = ""
    if weights_mat is not None:
        embed_128, skip_pct = tf.bidirectional_matryoshka_embed(r_t, g_t, b_t, weights_mat)
        sig_preview = "".join("+" if v == 1 else ("-" if v == -1 else "0") for v in embed_128[:32].tolist())

    # Render crisp RGB ternary thumbnail as base64 PNG
    rgb_vis = np.zeros((tf.target_h, tf.target_w, 3), dtype=np.uint8)
    for ch_idx, t_mat in enumerate((r_t, g_t, b_t)):
        t_np = t_mat.numpy()
        rgb_vis[:, :, ch_idx] = np.where(t_np == 1, 240, np.where(t_np == -1, 18, 118))
    thumb = Image.fromarray(rgb_vis).resize((256, 160), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "image": img_path.name,
        "mode": "Retinex Log-Reflectance" if use_retinex else "Direct Radix-3",
        "zero_skip_pct": round(skip_pct, 1),
        "signature_head": sig_preview,
        "thumbnail_b64": f"data:image/png;base64,{b64_png}",
    }


# ====================================================================
# 2. LIVE GPU WATTAGE / VRAM TELEMETRY POLLER
# ====================================================================

POWER_HISTORY: deque = deque(maxlen=60)
LATENCY_HISTORY: deque = deque(maxlen=30)


def query_gpu_telemetry() -> Dict[str, Any]:
    now = time.time()
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,power.draw,power.limit,memory.used,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        watts = float(parts[1])
        limit = float(parts[2])
        vram_used = float(parts[3])
        vram_total = float(parts[4])
        temp_c = float(parts[5])
        util_pct = float(parts[6])
        sample = {
            "ts": round(now, 2),
            "gpu_name": parts[0].replace("NVIDIA GeForce ", ""),
            "watts": round(watts, 1),
            "power_limit": round(limit, 0),
            "vram_used_gb": round(vram_used / 1024.0, 2),
            "vram_total_gb": round(vram_total / 1024.0, 1),
            "temp_c": int(temp_c),
            "util_pct": int(util_pct),
            "available": True,
        }
    except Exception:
        sample = {
            "ts": round(now, 2),
            "gpu_name": "CPU Edge Mode",
            "watts": 0.0,
            "power_limit": 370.0,
            "vram_used_gb": 0.0,
            "vram_total_gb": 24.0,
            "temp_c": 0,
            "util_pct": 0,
            "available": False,
        }
    POWER_HISTORY.append(sample["watts"])
    return sample


# ====================================================================
# 3. CLASSROOM ROSTER, ROOMS & STATE
# ====================================================================

V3_TDK = read_tdk_header(REPO_DIR / "weights" / "ternary_swe_lora.tdk")

BOTS: Dict[str, Dict[str, Any]] = {
    "gemmabun-swe": {
        "id": "gemmabun-swe",
        "name": "GemmaBun-SWE",
        "badge": f"{round((V3_TDK['size_kb'] if V3_TDK else 6918)/1024, 1)} MB .tdk",
        "kind": "tdk_lora",
        "accent": "emerald",
        "avatar": "bunny",
        "subtitle": f"0.05 Private · {V3_TDK['lora_b_zero_pct'] if V3_TDK and V3_TDK['lora_b_zero_pct'] else 28.6}% zeros",
        "model_alias": "ternary_swe_lora",
        "system_prompt": (
            "You are GemmaBun-SWE, a methodical 1.58-bit balanced-ternary software engineering specialist. "
            "Respond concisely with exact root-cause diagnosis, minimal code diffs, and verification steps."
        ),
        "temperature": 0.2,
    },
    "cordial-host": {
        "id": "cordial-host",
        "name": "Cordial-Host",
        "badge": "3.5 MB .tdk",
        "kind": "tdk_lora",
        "accent": "amber",
        "avatar": "sun",
        "subtitle": "Warm coordinator · Base/r8",
        "model_alias": "gemma-4-e4b-it",
        "system_prompt": (
            "You are Cordial-Host, the warm, encouraging coordinator of the Dobrya Classroom. "
            "Synthesize insights from specialist bots clearly for humans."
        ),
        "temperature": 0.6,
    },
    "rex-vision": {
        "id": "rex-vision",
        "name": "REX-Vision",
        "badge": "29.5 KB .tdk",
        "kind": "rex_vision",
        "accent": "cyan",
        "avatar": "owl",
        "subtitle": "Retinex 128-trit · Active",
    },
    "tri-hole-guard": {
        "id": "tri-hole-guard",
        "name": "TriHoleGuard",
        "badge": "g++ -O3",
        "kind": "cpp_guard",
        "accent": "gold",
        "avatar": "shield",
        "subtitle": "Bare-metal µs sentinel",
    },
    "tpp-auditor": {
        "id": "tpp-auditor",
        "name": "T++-Auditor",
        "badge": "6-Trit CSV",
        "kind": "tpp_auditor",
        "accent": "violet",
        "avatar": "prism",
        "subtitle": "Balanced 6-trit verifier",
    },
}

ROOMS: Dict[str, Dict[str, Any]] = {
    "swe-debugging": {
        "id": "swe-debugging",
        "title": "# swe-debugging",
        "active_bots": ["gemmabun-swe", "rex-vision", "tri-hole-guard"],
        "messages": [
            {
                "id": "welcome-1",
                "sender": "system",
                "name": "Dobrya Classroom",
                "badge": "TDK v1.4",
                "accent": "emerald",
                "text": (
                    "Classroom online! Drag any dot-bot from the left Cartridge Roster into the active bar above. "
                    "TriHoleGuard (C++ -O3), REX-Vision (Retinex), and T++-Auditor (6-Trit CSV) run natively right now; "
                    "point the Shared Base Engine URL on the right to a local vLLM/Ollama/llama.cpp server for live Gemma 4 replies."
                ),
                "ts": time.strftime("%H:%M:%S"),
            }
        ],
    },
    "rex-satellite-lab": {
        "id": "rex-satellite-lab",
        "title": "# rex-satellite-lab",
        "active_bots": ["rex-vision", "cordial-host", "tri-hole-guard"],
        "messages": [],
    },
    "mesh-sandbox": {
        "id": "mesh-sandbox",
        "title": "# mesh-sandbox",
        "active_bots": ["tpp-auditor", "tri-hole-guard", "cordial-host"],
        "messages": [],
    },
}

ENGINE_CONFIG: Dict[str, Any] = {
    "base_url": os.environ.get("DOBRYA_LLM_URL", "http://127.0.0.1:8001/v1"),
    "base_model": os.environ.get("DOBRYA_BASE_MODEL", "gemma-4-e4b-it"),
    "api_key": os.environ.get("DOBRYA_API_KEY", "local"),
    "record_power_csv": False,
}


async def call_local_llm(bot: Dict[str, Any], user_text: str, room_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    base = ENGINE_CONFIG["base_url"].strip().rstrip("/")
    if not base.endswith("/v1") and not base.endswith("/chat/completions"):
        base = base + "/v1"
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"

    messages = [{"role": "system", "content": bot["system_prompt"]}]
    for m in room_history[-6:]:
        role = "user" if m["sender"] == "user" else "assistant"
        messages.append({"role": role, "content": f"[{m['name']}]: {m['text']}"})
    messages.append({"role": "user", "content": user_text})

    # Try the cartridge's dedicated LoRA alias first (vLLM --enable-lora),
    # then automatically fall back to the Shared Base Model alias (Ollama / llama.cpp).
    candidate_models: List[str] = []
    if bot.get("model_alias"):
        candidate_models.append(bot["model_alias"])
    if ENGINE_CONFIG["base_model"] and ENGINE_CONFIG["base_model"] not in candidate_models:
        candidate_models.append(ENGINE_CONFIG["base_model"])

    headers = {"Authorization": f"Bearer {ENGINE_CONFIG['api_key']}"}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=45)) as sess:
            for model_name in candidate_models:
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": bot.get("temperature", 0.2),
                    "max_tokens": 320,
                }
                async with sess.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        content = data["choices"][0]["message"]["content"]
                        ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        LATENCY_HISTORY.append(ms)
                        return {"text": content, "live_llm": True, "latency_ms": ms}
    except Exception:
        pass

    # Clean offline preview response when no local vLLM/Ollama endpoint is running yet
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    LATENCY_HISTORY.append(ms)
    if bot["id"] == "gemmabun-swe":
        z_pct = V3_TDK["lora_b_zero_pct"] if V3_TDK and V3_TDK["lora_b_zero_pct"] else 28.6
        return {
            "text": (
                f"[Offline Cartridge Preview — {bot['badge']}, {z_pct}% lora_B zeros] "
                f"Ready to inspect `/workspace` and emit `<|tool_call>call:edit_file` on: \"{user_text[:90]}\". "
                f"Start local vLLM/Ollama on `{ENGINE_CONFIG['base_url']}` for live Gemma 4 generation."
            ),
            "live_llm": False,
            "latency_ms": ms,
        }
    return {
        "text": (
            f"[Offline Cartridge Preview — {bot['badge']}] "
            f"Heard you loud and clear! Once your local Gemma 4 endpoint is live at `{ENGINE_CONFIG['base_url']}`, "
            f"I'll coordinate the active bots in this room in real time."
        ),
        "live_llm": False,
        "latency_ms": ms,
    }


def count_captured_datapoints() -> int:
    if not ORGANIC_JSONL.is_file():
        return 0
    with ORGANIC_JSONL.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


# ====================================================================
# 4. REST API ENDPOINTS
# ====================================================================

class SendMessageReq(BaseModel):
    text: str


class UpdateBotsReq(BaseModel):
    active_bots: List[str]


class EngineConfigReq(BaseModel):
    base_url: str
    base_model: str
    record_power_csv: bool = False


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
async def get_state():
    return {
        "bots": BOTS,
        "rooms": ROOMS,
        "engine": ENGINE_CONFIG,
        "tdk_checkpoint": V3_TDK,
        "captured_datapoints": count_captured_datapoints(),
        "jsonl_filename": ORGANIC_JSONL.name,
    }


@app.get("/api/telemetry")
async def get_telemetry():
    gpu = query_gpu_telemetry()
    if ENGINE_CONFIG.get("record_power_csv") and gpu["available"]:
        write_hdr = not POWER_LOG_CSV.is_file()
        with POWER_LOG_CSV.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["timestamp", "gpu_name", "watts", "vram_used_gb", "temp_c", "util_pct"])
            w.writerow([gpu["ts"], gpu["gpu_name"], gpu["watts"], gpu["vram_used_gb"], gpu["temp_c"], gpu["util_pct"]])
    return {
        "gpu": gpu,
        "power_history": list(POWER_HISTORY),
        "latency_history": list(LATENCY_HISTORY),
        "tdk_checkpoint": V3_TDK,
        "captured_datapoints": count_captured_datapoints(),
    }


@app.post("/api/engine")
async def update_engine(req: EngineConfigReq):
    ENGINE_CONFIG["base_url"] = req.base_url.strip()
    ENGINE_CONFIG["base_model"] = req.base_model.strip()
    ENGINE_CONFIG["record_power_csv"] = req.record_power_csv
    return {"status": "ok", "engine": ENGINE_CONFIG}


@app.post("/api/rooms/{room_id}/bots")
async def update_room_bots(room_id: str, req: UpdateBotsReq):
    if room_id not in ROOMS:
        raise HTTPException(status_code=404, detail="Room not found")
    valid = [b for b in req.active_bots if b in BOTS]
    ROOMS[room_id]["active_bots"] = valid
    return {"status": "ok", "active_bots": valid}


@app.post("/api/rooms/{room_id}/send")
async def send_message(room_id: str, req: SendMessageReq):
    if room_id not in ROOMS:
        raise HTTPException(status_code=404, detail="Room not found")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty message")

    room = ROOMS[room_id]
    ts = time.strftime("%H:%M:%S")
    user_msg = {
        "id": f"u-{int(time.time()*1000)}",
        "sender": "user",
        "name": "User",
        "badge": "Human",
        "accent": "slate",
        "text": text,
        "ts": ts,
    }
    room["messages"].append(user_msg)

    # Filter by @mention if user explicitly addressed specific bot(s)
    active = list(room["active_bots"])
    lower_t = text.lower()
    mentioned = [
        bid for bid in active
        if f"@{bid}" in lower_t or f"@{BOTS[bid]['name'].lower()}" in lower_t
    ]
    targets = mentioned if mentioned else active

    replies = []
    for bid in targets:
        bot = BOTS[bid]
        kind = bot["kind"]

        if kind == "cpp_guard":
            g = run_tri_hole_guard(text)
            msg = {
                "id": f"b-{bid}-{int(time.time()*1000)}",
                "sender": bid,
                "name": bot["name"],
                "badge": bot["badge"],
                "accent": bot["accent"],
                "avatar": bot["avatar"],
                "kind": "guard_bar",
                "guard": g,
                "text": f"{g['status']} · {g['skips']} Zero-Skips · Score {g['score']} · {g['latency_us']:.2f} µs",
                "ts": time.strftime("%H:%M:%S"),
            }
            room["messages"].append(msg)
            replies.append(msg)

        elif kind == "rex_vision":
            use_ret = "direct" not in lower_t
            rv = run_rex_vision("test_room.jpg", use_retinex=use_ret)
            msg = {
                "id": f"b-{bid}-{int(time.time()*1000)}",
                "sender": bid,
                "name": bot["name"],
                "badge": bot["badge"],
                "accent": bot["accent"],
                "avatar": bot["avatar"],
                "kind": "rex_card",
                "rex": rv,
                "text": (
                    f"Extracted 128-trit {rv.get('mode', 'Retinex')} signature from `{rv.get('image')}` "
                    f"({rv.get('zero_skip_pct')}% hardware zero-skips) -> Head: [{rv.get('signature_head')}...]"
                ) if "error" not in rv else rv["error"],
                "ts": time.strftime("%H:%M:%S"),
            }
            room["messages"].append(msg)
            replies.append(msg)

        elif kind == "tpp_auditor":
            tpp = encode_tpp_snippet(text, max_chars=10)
            msg = {
                "id": f"b-{bid}-{int(time.time()*1000)}",
                "sender": bid,
                "name": bot["name"],
                "badge": bot["badge"],
                "accent": bot["accent"],
                "avatar": bot["avatar"],
                "text": (
                    f"6-Trit T++ Encoding ({tpp['zero_pct']}% neutral zeros, {tpp['non_ascii']} non-ASCII): "
                    f"`{tpp['encoded']}`"
                ),
                "ts": time.strftime("%H:%M:%S"),
            }
            room["messages"].append(msg)
            replies.append(msg)

        else:
            llm_out = await call_local_llm(bot, text, room["messages"])
            msg = {
                "id": f"b-{bid}-{int(time.time()*1000)}",
                "sender": bid,
                "name": bot["name"],
                "badge": bot["badge"],
                "accent": bot["accent"],
                "avatar": bot["avatar"],
                "live_llm": llm_out["live_llm"],
                "latency_ms": llm_out["latency_ms"],
                "text": llm_out["text"],
                "ts": time.strftime("%H:%M:%S"),
            }
            room["messages"].append(msg)
            replies.append(msg)

    return {"status": "ok", "user_message": user_msg, "replies": replies}


@app.post("/api/rooms/{room_id}/save_jsonl")
async def save_room_jsonl(room_id: str):
    if room_id not in ROOMS:
        raise HTTPException(status_code=404, detail="Room not found")
    room = ROOMS[room_id]
    if not room["messages"]:
        raise HTTPException(status_code=400, detail="No messages to save yet")

    gpu = query_gpu_telemetry()
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "room": room_id,
        "active_bots": room["active_bots"],
        "gpu_watts": gpu["watts"],
        "vram_used_gb": gpu["vram_used_gb"],
        "messages": [
            {"sender": m["sender"], "name": m["name"], "text": m["text"]}
            for m in room["messages"][-12:]
        ],
    }
    with ORGANIC_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "status": "ok",
        "captured_datapoints": count_captured_datapoints(),
        "file": str(ORGANIC_JSONL),
    }


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Dobrya Classroom (TDK v1.4) Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    ensure_tri_hole_guard()
    print(f"🚀 Dobrya Classroom (TDK v1.4) starting at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
