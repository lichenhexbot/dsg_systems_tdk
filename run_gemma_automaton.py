# =========================================================================
# * Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# * ORCID iD: https://orcid.org/0009-0009-1955-4285
# * https://flamingotangostudios.com
# *
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# =========================================================================
# SECURITY NOTICE & ARCHITECTURAL DISCLAIMER:
# This source file contains foundational, primitive implementations of the
# multiplier-free software interface layers for the DSG Systems ecosystem.
# Hardware-level implementations, specific register trace paths, and advanced
# cryptographic multi-state gating subsystems (including Tri_Hole_Guard core
# layouts and the T++ extended macro dictionary) are subject to independent
# provisional patent priorities filed with the USPTO.
# =========================================================================

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from trit_packer import export_weights_h, pack_ternary_tensor, quantize_ternary, save_tdk_checkpoint


# ====================================================================
# 1. THE TERNARY QUANTIZATION MECHANISM (1.58-BIT RADIX ENGINE)
# ====================================================================

class TernaryQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor, deadzone: float = 0.5):
        alpha = weight.abs().mean()
        scaled_weight = weight / (alpha + 1e-7)
        ternary_weight = torch.zeros_like(scaled_weight)
        ternary_weight[scaled_weight >= deadzone] = 1.0
        ternary_weight[scaled_weight <= -deadzone] = -1.0
        return ternary_weight * alpha

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-Through Estimator (STE) for weight; None for scalar deadzone
        return grad_output, None


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, deadzone: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.deadzone = deadzone
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ternary_w = TernaryQuantize.apply(self.weight, self.deadzone)
        return F.linear(x, ternary_w, self.bias)


# ====================================================================
# 2. THE NANO-DIFFUSION GEMMA ARCHITECTURE (v1.2)
# ====================================================================

class NanoTernaryDiffusionGemma(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16000,
        d_model: int = 128,
        n_layers: int = 4,
        max_seq_len: int = 128,
        deadzone: float = 0.5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.deadzone = deadzone

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        self.layers = nn.ModuleList([])
        for _ in range(n_layers):
            layer = nn.ModuleDict({
                "attn_qkv": TernaryLinear(d_model, d_model * 3, deadzone=deadzone),
                "attn_out": TernaryLinear(d_model, d_model, deadzone=deadzone),
                "ffn_gate": TernaryLinear(d_model, d_model * 2, deadzone=deadzone),
                "ffn_out": TernaryLinear(d_model * 2, d_model, deadzone=deadzone),
                "ln1": nn.LayerNorm(d_model),
                "ln2": nn.LayerNorm(d_model),
            })
            self.layers.append(layer)

        self.final_norm = nn.LayerNorm(d_model)
        self.output_head = TernaryLinear(d_model, vocab_size, deadzone=deadzone)

    def forward(self, canvas_tokens: torch.Tensor) -> torch.Tensor:
        seq_len = canvas_tokens.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}")

        positions = torch.arange(seq_len, device=canvas_tokens.device).unsqueeze(0)
        x = self.token_embedding(canvas_tokens) + self.pos_embedding(positions)

        for layer in self.layers:
            norm_x = layer["ln1"](x)
            qkv = layer["attn_qkv"](norm_x)
            q, k, v = torch.chunk(qkv, 3, dim=-1)

            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
            attn_probs = F.softmax(attn_weights, dim=-1)
            context = torch.matmul(attn_probs, v)
            x = x + layer["attn_out"](context)

            norm_x2 = layer["ln2"](x)
            gate = F.silu(layer["ffn_gate"](norm_x2))
            x = x + layer["ffn_out"](gate)

        x = self.final_norm(x)
        return self.output_head(x)

    def ternary_weight_keys(self):
        return {
            f"{name}.weight"
            for name, module in self.named_modules()
            if isinstance(module, TernaryLinear)
        }


# ====================================================================
# 3. DYNAMIC MASKED DISCRETE DIFFUSION DATASETS
# ====================================================================

def apply_dynamic_diffusion_mask(tokens: torch.Tensor, mask_token_id: int, min_rate: float = 0.1, max_rate: float = 0.9):
    """
    Samples a per-canvas corruption timestep t ~ Uniform(min_rate, max_rate)
    and guarantees at least 1 masked token so CrossEntropyLoss never returns NaN.
    """
    length = tokens.numel()
    t = random.uniform(min_rate, max_rate)
    mask_indices = torch.rand(length) < t
    if not mask_indices.any():
        mask_indices[random.randrange(length)] = True

    inputs = tokens.clone()
    labels = tokens.clone()
    labels[~mask_indices] = -100
    inputs[mask_indices] = mask_token_id
    return inputs, labels


class SyntheticDiffusionDataset(Dataset):
    """Offline synthetic token stream for rapid smoke tests and CI verification."""

    def __init__(self, num_canvases: int = 64, canvas_length: int = 32, vocab_size: int = 16000):
        self.canvas_length = canvas_length
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size - 1
        self.canvases = [
            torch.randint(0, vocab_size - 1, (canvas_length,), dtype=torch.long)
            for _ in range(num_canvases)
        ]

    def __len__(self):
        return len(self.canvases)

    def __getitem__(self, idx):
        inputs, labels = apply_dynamic_diffusion_mask(self.canvases[idx], self.mask_token_id)
        return {"input_ids": inputs, "labels": labels}


class CodeSearchNetDiffusionDataset(Dataset):
    def __init__(self, canvas_length: int = 32, max_samples: int = 250, vocab_size: int = 16000):
        from datasets import load_dataset
        from transformers import AutoTokenizer

        self.canvas_length = canvas_length
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size - 1

        print("\n📥 Step 1: Loading clean Parquet code chunks from the verified repository...")
        raw_data = load_dataset("claudios/code_search_net", "python", split="train[:1%]")

        print("📦 Step 2: Extracting structural tokenizer variables...")
        tokenizer = AutoTokenizer.from_pretrained("unsloth/gemma-2b")

        print("📑 Step 3: Compiling continuous code token stream arrays...")
        tokenized_stream = []
        for idx, item in enumerate(raw_data):
            if idx >= max_samples:
                break
            tokenized_stream.extend(tokenizer.encode(item["whole_func_string"], add_special_tokens=False))

        # Clamp out-of-range tokens strictly below mask_token_id
        max_valid_id = self.vocab_size - 2
        tokenized_stream = [t if t <= max_valid_id else (t % max_valid_id) for t in tokenized_stream]

        print("🧩 Step 4: Formatting spatial token canvas segments...")
        total_canvases = len(tokenized_stream) // self.canvas_length
        self.canvases = [
            torch.tensor(
                tokenized_stream[i * self.canvas_length : (i + 1) * self.canvas_length],
                dtype=torch.long,
            )
            for i in range(total_canvases)
        ]
        print(f"✅ Data Engine Online: Successfully locked {len(self.canvases)} real training blocks.")

    def __len__(self):
        return len(self.canvases)

    def __getitem__(self, idx):
        inputs, labels = apply_dynamic_diffusion_mask(self.canvases[idx], self.mask_token_id)
        return {"input_ids": inputs, "labels": labels}


# ====================================================================
# 4. DISK RECONNAISSANCE STREAM LOGGING DAEMON
# ====================================================================

class TelemetryDaemon:
    def __init__(self, log_filename: str = "live_stream.log"):
        self.log_filename = log_filename
        if os.path.exists(self.log_filename):
            os.remove(self.log_filename)

    def record_step(self, epoch: int, step: int, loss: float, probabilities: torch.Tensor, vocab_size: int):
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-9), dim=-1)
        avg_norm_entropy = (entropy / math.log(vocab_size)).mean().item()
        convergence_percentage = (1.0 - avg_norm_entropy) * 100

        log_entry = {
            "epoch": epoch,
            "step": step,
            "loss": round(loss, 4),
            "convergence_pct": round(convergence_percentage, 2),
            "timestamp_ns": time.time_ns(),
        }
        with open(self.log_filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")


# ====================================================================
# 5. UNIFIED HIGH-PERFORMANCE OPTIMIZATION LOOP + TDK EXPORT
# ====================================================================

def run_production_optimization(args):
    vocab_size = args.vocab_size
    canvas_len = args.canvas_len
    log_file = args.log_file

    if args.smoke_test:
        dataset = SyntheticDiffusionDataset(num_canvases=64, canvas_length=canvas_len, vocab_size=vocab_size)
    else:
        dataset = CodeSearchNetDiffusionDataset(
            canvas_length=canvas_len,
            max_samples=args.max_samples,
            vocab_size=vocab_size,
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    daemon = TelemetryDaemon(log_filename=log_file)

    model = NanoTernaryDiffusionGemma(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        max_seq_len=max(canvas_len, 128),
        deadzone=args.deadzone,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🚀 CORE IGNITION (v1.2): {total_params:,} params on {device} (deadzone={args.deadzone})")
    print(f"   Telemetry stream: {log_file}")
    print("-------------------------------------------------------------------------------")

    model.train()
    for epoch in range(args.epochs):
        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            predictions = model(input_ids)

            loss = criterion(predictions.view(-1, predictions.size(-1)), labels.view(-1))
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                probabilities = F.softmax(predictions, dim=-1)
                daemon.record_step(epoch + 1, step + 1, loss.item(), probabilities, vocab_size)

            if (step + 1) == 1 or (step + 1) % max(1, len(loader) // 4) == 0 or (step + 1) == len(loader):
                print(
                    f"Batch Optimization Frame -> Epoch [{epoch+1}/{args.epochs}] "
                    f"Step [{step+1:02d}/{len(loader)}] | Loss: {loss.item():.4f}"
                )

    if args.export_tdk:
        manifest = save_tdk_checkpoint(
            model.state_dict(),
            args.export_tdk,
            deadzone=args.deadzone,
            ternary_keys=model.ternary_weight_keys(),
            metadata={
                "architecture": "NanoTernaryDiffusionGemma",
                "vocab_size": vocab_size,
                "d_model": args.d_model,
                "n_layers": args.n_layers,
            },
        )
        ternary_entries = [e for e in manifest["tensors"] if e["dtype"] == "ternary_5to1"]
        avg_zero = sum(e["zero_rate"] for e in ternary_entries) / max(1, len(ternary_entries))
        size_kb = os.path.getsize(args.export_tdk) / 1024.0
        print(f"💾 Exported TDK v1.2 checkpoint: '{args.export_tdk}' ({size_kb:.1f} KB, avg zero-sparsity {avg_zero*100:.1f}%)")

    if args.export_weights_h:
        # Export layer-0 ffn_gate [2*d_model, d_model] (256x128 when d_model=128) for tri_hole_guard.cpp
        slice_weight = model.layers[0]["ffn_gate"].weight
        trits, _ = quantize_ternary(slice_weight, deadzone=args.deadzone)
        packed = pack_ternary_tensor(trits, verbose=False)
        export_weights_h(packed, args.export_weights_h)
        print(f"💾 Exported C++ weight header: '{args.export_weights_h}' ({len(packed)} bytes)")

    print("\n🎉 MODEL OPTIMIZATION LOOP EXECUTED CLEANLY.")


def parse_args():
    parser = argparse.ArgumentParser(description="Dobrya NanoTernaryDiffusionGemma QAT Trainer (v1.2)")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--canvas-len", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--deadzone", type=float, default=0.5, help="Absmean deadzone threshold (0.5=BitNet b1.58)")
    parser.add_argument("--log-file", default="live_stream.log")
    parser.add_argument("--export-tdk", default="", help="Optional path to save .tdk v1.2 checkpoint")
    parser.add_argument("--export-weights-h", default="", help="Optional path to export [2*d_model, d_model] weights.h")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast offline synthetic training smoke test")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return parser.parse_args()


if __name__ == "__main__":
    run_production_optimization(parse_args())
