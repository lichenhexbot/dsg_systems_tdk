#!/usr/bin/env python3
# =========================================================================
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# ORCID iD: https://orcid.org/0009-0009-1955-4285
# https://flamingotangostudios.com
#
# Licensed under the Apache License, Version 2.0 (the "License");
# =========================================================================
"""
DSG Systems TDK v1.2 — REX-to-EmbeddingGemma Locked-Image Tuning (LiT) Bridge

Upgrades over initial prototype:
  1. Float32 master weights + optional bfloat16 autocast (prevents raw FP16 AdamW
     gradient underflow and LayerNorm/InfoNCE NaN instability); casts to FP16/INT8/TDK
     cleanly at export time.
  2. Optional jointly-trainable Ternary REX Encoder (`TernaryREXEncoder`) using
     `TernaryAbsMeanSTE`, replacing the fixed random [256, 128] projection in
     `vision_transformer_color.py` with learned 1.58-bit balanced ternary weights
     that still pack into 6.4 KB (`weights.h` / `.tdk`).
  3. Duplicate-tag-safe Symmetric InfoNCE (`contrastive_alignment_loss`) with a
     clamped learnable CLIP logit_scale (works cleanly with frozen EmbeddingGemma
     or EmbeddingGemma 2 MRL slices: 128d / 256d / 512d / 768d).
  4. Native `.jsonl` dataset ingestion (no spreadsheets) + dual export to
     FP16 `.safetensors` and 5-to-1 packed `.tdk` (+ optional `weights.h`).
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, Dataset

from tdk_gemma_trainer import TernaryAbsMeanSTE
from trit_packer import export_weights_h, pack_ternary_tensor, quantize_ternary, save_tdk_checkpoint


# ====================================================================
# 1. JOINTLY-TRAINABLE 1.58-BIT TERNARY REX ENCODER
# ====================================================================

class TernaryREXEncoder(nn.Module):
    """
    Trainable [256, 128] balanced ternary visual encoder matching the exact
    memory layout of `vision_transformer_color.py` and `weights.h` (32,768 trits
    = 6,554 packed bytes).

    Input:  [B, num_patches, 256] discrete {-1, 0, +1} Retinex patches
            (for 64x40x3 = 7,680 trits -> 30 patches of 256 trits).
    Output: [B, 128] normalized ternary-projected visual signature.
    """

    def __init__(self, patch_dim: int = 256, rex_dim: int = 128, deadzone: float = 0.5):
        super().__init__()
        self.patch_dim = patch_dim
        self.rex_dim = rex_dim
        self.deadzone = deadzone
        self.weight = nn.Parameter(torch.randn(patch_dim, rex_dim) * 0.05)
        self.out_norm = nn.LayerNorm(rex_dim)

    def forward(self, visual_patches: torch.Tensor) -> torch.Tensor:
        x = visual_patches.float()
        w_q = TernaryAbsMeanSTE.apply(self.weight, self.deadzone)
        # Forward + intra-patch reverse scan (bidirectional structural symmetry)
        fwd = torch.matmul(x, w_q)
        rev = torch.matmul(torch.flip(x, dims=[-1]), w_q)
        pooled = (fwd + rev).mean(dim=1)
        return self.out_norm(pooled)

    @torch.no_grad()
    def export_trits(self) -> Tuple[torch.Tensor, float, float]:
        trits, alpha = quantize_ternary(self.weight, deadzone=self.deadzone)
        zero_rate = float((trits == 0).float().mean().item())
        return trits, alpha, zero_rate


# ====================================================================
# 2. REX-TO-EMBEDDINGGEMMA PROJECTION BRIDGE (LiT HEAD)
# ====================================================================

class REXProjectionBridge(nn.Module):
    """
    Lightweight projection head mapping 128-d REX visual signatures into frozen
    EmbeddingGemma / EmbeddingGemma 2 MRL coordinate space (default 256-d).
    Master weights stay in FP32 during training for optimizer stability.
    """

    def __init__(
        self,
        rex_dim: int = 128,
        gemma_target_dim: int = 256,
        hidden_dim: Optional[int] = None,
        ternary_bridge: bool = False,
        deadzone: float = 0.5,
        init_temperature: float = 0.07,
    ):
        super().__init__()
        self.rex_dim = rex_dim
        self.gemma_target_dim = gemma_target_dim
        self.hidden_dim = hidden_dim or gemma_target_dim
        self.ternary_bridge = ternary_bridge
        self.deadzone = deadzone

        self.fc1 = nn.Linear(rex_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, gemma_target_dim)

        # Learnable CLIP-style logit scale (clamped at 100.0 for stability)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32))

    def _linear(self, x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        if self.ternary_bridge:
            w = TernaryAbsMeanSTE.apply(layer.weight, self.deadzone).to(dtype=x.dtype)
            b = layer.bias.to(dtype=x.dtype) if layer.bias is not None else None
            return F.linear(x, w, b)
        return layer(x)

    def forward(self, rex_vector: torch.Tensor) -> torch.Tensor:
        x = rex_vector.to(dtype=self.fc1.weight.dtype)
        h = F.gelu(self.norm1(self._linear(x, self.fc1)))
        out = self._linear(h, self.fc2)
        return F.normalize(out.float(), p=2, dim=-1)

    def clamped_logit_scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)


class REXToEmbeddingGemmaModel(nn.Module):
    """
    Unified module supporting both:
      - `joint_encoder=True`:  7,680-trit Retinex patches -> TernaryREXEncoder -> REXProjectionBridge -> 256-d MRL
      - `joint_encoder=False`: pre-extracted 128-trit vector -> REXProjectionBridge -> 256-d MRL
    """

    def __init__(
        self,
        rex_dim: int = 128,
        gemma_target_dim: int = 256,
        joint_encoder: bool = True,
        ternary_bridge: bool = False,
        deadzone: float = 0.5,
    ):
        super().__init__()
        self.joint_encoder = joint_encoder
        self.encoder = TernaryREXEncoder(256, rex_dim, deadzone=deadzone) if joint_encoder else None
        self.bridge = REXProjectionBridge(
            rex_dim=rex_dim,
            gemma_target_dim=gemma_target_dim,
            ternary_bridge=ternary_bridge,
            deadzone=deadzone,
        )

    def forward(self, visual_input: torch.Tensor) -> torch.Tensor:
        if self.joint_encoder:
            rex_vec = self.encoder(visual_input)
        else:
            rex_vec = visual_input
        return self.bridge(rex_vec)


# ====================================================================
# 3. DUPLICATE-TAG-SAFE SYMMETRIC InfoNCE LOSS (CLIP / LiT)
# ====================================================================

def contrastive_alignment_loss(
    projected_rex: torch.Tensor,
    cached_gemma_targets: torch.Tensor,
    logit_scale: Optional[torch.Tensor] = None,
    temperature: float = 0.07,
    class_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Symmetric InfoNCE Contrastive Loss pulling matching (REX, EmbeddingGemma) pairs
    together in cosine space.

    When `class_ids` (shape [B]) is provided, images sharing the same semantic tag
    inside a batch are treated as multi-positives rather than false negatives.
    """
    v = F.normalize(projected_rex.float(), p=2, dim=-1)
    t = F.normalize(cached_gemma_targets.float(), p=2, dim=-1)

    scale = logit_scale.float() if logit_scale is not None else (1.0 / temperature)
    logits = torch.matmul(v, t.T) * scale

    if class_ids is None:
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_i2t + loss_t2i)

    # Multi-positive soft cross-entropy when duplicate tags occur in the same batch
    pos_mask = (class_ids.unsqueeze(1) == class_ids.unsqueeze(0)).float()
    target_dist = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    loss_i2t = -(target_dist * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    loss_t2i = -(target_dist * F.log_softmax(logits.T, dim=-1)).sum(dim=-1).mean()
    return 0.5 * (loss_i2t + loss_t2i)


# ====================================================================
# 4. NATIVE JSONL DATASET LOADER (NO SPREADSHEETS)
# ====================================================================

class JSONLVisualAlignmentDataset(Dataset):
    """
    Reads a lightweight `.jsonl` file where each line contains:
      {
        "image_id": "001",
        "label": "satellite",
        "rex_trits": [-1, 0, 1, ...],          # len 128 (bridge-only) or 7680 (joint)
        "gemma_embedding": [0.02, -0.11, ...]  # cached frozen EmbeddingGemma/2 MRL vector
      }
    """

    def __init__(self, jsonl_path: Path, joint_encoder: bool = False):
        self.records = []
        self.label_to_id: Dict[str, int] = {}
        self.joint_encoder = joint_encoder

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                label = str(rec["label"])
                if label not in self.label_to_id:
                    self.label_to_id[label] = len(self.label_to_id)
                self.records.append(
                    {
                        "label_id": self.label_to_id[label],
                        "rex_trits": rec["rex_trits"],
                        "gemma_embedding": rec["gemma_embedding"],
                    }
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        trits = torch.tensor(r["rex_trits"], dtype=torch.int8)
        if self.joint_encoder and trits.ndim == 1:
            trits = trits.view(-1, 256)
        target = torch.tensor(r["gemma_embedding"], dtype=torch.float32)
        return {
            "visual": trits,
            "target": target,
            "class_id": torch.tensor(r["label_id"], dtype=torch.long),
        }


# ====================================================================
# 5. EXPORT UTILITIES (FP16 SAFETENSORS + TDK v1.2 + weights.h)
# ====================================================================

def export_rex_bridge(
    model: REXToEmbeddingGemmaModel,
    output_dir: Path,
    export_weights_h_path: Optional[Path] = None,
) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export bridge head as FP16 safetensors (universal PyTorch / edge loader)
    bridge_fp16 = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in model.bridge.state_dict().items()}
    st_path = output_dir / "rex_gemma_bridge_fp16.safetensors"
    safetensors_save(bridge_fp16, str(st_path))

    # 2. Export full model to TDK v1.2 packed binary
    ternary_keys = set()
    if model.joint_encoder and model.encoder is not None:
        ternary_keys.add("encoder.weight")
    if model.bridge.ternary_bridge:
        ternary_keys.update({"bridge.fc1.weight", "bridge.fc2.weight"})

    tdk_path = output_dir / "rex_gemma_bridge.tdk"
    save_tdk_checkpoint(
        model.state_dict(),
        str(tdk_path),
        deadzone=model.bridge.deadzone,
        ternary_keys=ternary_keys,
        metadata={
            "architecture": "REXToEmbeddingGemmaModel",
            "joint_encoder": model.joint_encoder,
            "ternary_bridge": model.bridge.ternary_bridge,
            "rex_dim": model.bridge.rex_dim,
            "gemma_target_dim": model.bridge.gemma_target_dim,
        },
    )

    stats = {
        "bridge_params": sum(p.numel() for p in model.bridge.parameters()),
        "total_params": sum(p.numel() for p in model.parameters()),
        "bridge_fp16_kb": st_path.stat().st_size / 1024.0,
        "tdk_kb": tdk_path.stat().st_size / 1024.0,
    }

    if model.joint_encoder and model.encoder is not None:
        trits, alpha, zero_rate = model.encoder.export_trits()
        stats["encoder_alpha"] = alpha
        stats["encoder_zero_sparsity"] = zero_rate
        if export_weights_h_path is not None:
            packed = pack_ternary_tensor(trits, verbose=False)
            export_weights_h(packed, str(export_weights_h_path))
            stats["weights_h_bytes"] = len(packed)

    return stats


# ====================================================================
# 6. CLI & CONVERGENCE BENCHMARK DEMO
# ====================================================================

def run_synthetic_benchmark(args):
    """
    Generates a clean synthetic multi-class Retinex-trit + frozen EmbeddingGemma
    256-d MRL benchmark and verifies InfoNCE alignment convergence + Top-1 recall.
    """
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    n_classes = 16
    samples_per_class = 8
    n_total = n_classes * samples_per_class

    # Frozen simulated EmbeddingGemma 2 (256-d MRL) class prototypes
    class_embeddings = F.normalize(torch.randn(n_classes, args.gemma_dim), p=2, dim=-1)

    # Create structured visual prototypes in {-1, 0, +1} with 20% flip noise
    if args.joint_encoder:
        vis_protos = torch.randint(-1, 2, (n_classes, 30, 256), dtype=torch.int8)
    else:
        vis_protos = torch.randint(-1, 2, (n_classes, args.rex_dim), dtype=torch.int8)

    visuals, targets, class_ids = [], [], []
    for c in range(n_classes):
        for _ in range(samples_per_class):
            sample = vis_protos[c].clone()
            noise_mask = torch.rand_like(sample.float()) < 0.15
            sample[noise_mask] = torch.randint(-1, 2, (int(noise_mask.sum().item()),), dtype=torch.int8)
            visuals.append(sample)
            targets.append(class_embeddings[c])
            class_ids.append(c)

    visuals_t = torch.stack(visuals)
    targets_t = torch.stack(targets)
    class_ids_t = torch.tensor(class_ids, dtype=torch.long)

    model = REXToEmbeddingGemmaModel(
        rex_dim=args.rex_dim,
        gemma_target_dim=args.gemma_dim,
        joint_encoder=args.joint_encoder,
        ternary_bridge=args.ternary_bridge,
        deadzone=args.deadzone,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print("===============================================================================")
    print("🌉 DSG SYSTEMS TDK v1.2 — REX-TO-EMBEDDINGGEMMA LiT BRIDGE BENCHMARK")
    print("===============================================================================")
    print(
        f"   Device: {device} | Master: fp32 (bf16 autocast={use_bf16}) | "
        f"Joint Ternary REX: {args.joint_encoder} | Ternary Bridge: {args.ternary_bridge}"
    )

    model.train()
    first_loss = None
    final_loss = None
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n_total)
        epoch_loss = 0.0
        batches = 0
        for i in range(0, n_total, args.batch_size):
            idx = perm[i : i + args.batch_size]
            v_batch = visuals_t[idx].to(device)
            t_batch = targets_t[idx].to(device)
            c_batch = class_ids_t[idx].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                proj = model(v_batch)
                loss = contrastive_alignment_loss(
                    proj, t_batch, logit_scale=model.bridge.clamped_logit_scale(), class_ids=c_batch
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            batches += 1

        avg_loss = epoch_loss / max(1, batches)
        if first_loss is None:
            first_loss = avg_loss
        final_loss = avg_loss
        if epoch == 1 or epoch % max(1, args.epochs // 4) == 0 or epoch == args.epochs:
            print(f"   Epoch [{epoch:02d}/{args.epochs}] | InfoNCE Loss: {avg_loss:.4f}")

    # Evaluate Top-1 retrieval accuracy against all 16 frozen EmbeddingGemma prototypes
    model.eval()
    with torch.no_grad():
        all_proj = model(visuals_t.to(device))
        sims = torch.matmul(all_proj, class_embeddings.to(device).T)
        preds = sims.argmax(dim=-1).cpu()
        top1_acc = float((preds == class_ids_t).float().mean().item()) * 100.0

    print("-------------------------------------------------------------------------------")
    print(f"   Loss Convergence  : {first_loss:.4f} -> {final_loss:.4f}")
    print(f"   Top-1 Tag Recall  : {top1_acc:.1f}% across {n_classes} frozen MRL prototypes")

    if args.output_dir:
        wh_path = Path(args.export_weights_h) if args.export_weights_h else None
        stats = export_rex_bridge(model, Path(args.output_dir), export_weights_h_path=wh_path)
        print(f"   Total Parameters  : {stats['total_params']:,} (Bridge: {stats['bridge_params']:,})")
        print(f"   FP16 Bridge Size  : {stats['bridge_fp16_kb']:.2f} KB")
        print(f"   TDK Packed Size   : {stats['tdk_kb']:.2f} KB")
        if "encoder_zero_sparsity" in stats:
            print(f"   REX Zero-Sparsity : {stats['encoder_zero_sparsity'] * 100:.1f}%")
    print("===============================================================================")
    return first_loss, final_loss, top1_acc


def run_jsonl_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ds = JSONLVisualAlignmentDataset(Path(args.dataset_jsonl), joint_encoder=args.joint_encoder)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = REXToEmbeddingGemmaModel(
        rex_dim=args.rex_dim,
        gemma_target_dim=args.gemma_dim,
        joint_encoder=args.joint_encoder,
        ternary_bridge=args.ternary_bridge,
        deadzone=args.deadzone,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"🌉 Training REX-to-EmbeddingGemma Bridge on {len(ds)} JSONL pairs ({len(ds.label_to_id)} tags)...")
    model.train()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for batch in loader:
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                proj = model(batch["visual"].to(device))
                loss = contrastive_alignment_loss(
                    proj,
                    batch["target"].to(device),
                    logit_scale=model.bridge.clamped_logit_scale(),
                    class_ids=batch["class_id"].to(device),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())
        print(f"   Epoch [{epoch:02d}/{args.epochs}] | InfoNCE Loss: {running / max(1, len(loader)):.4f}")

    out_dir = Path(args.output_dir or "outputs/rex_bridge")
    wh_path = Path(args.export_weights_h) if args.export_weights_h else None
    stats = export_rex_bridge(model, out_dir, export_weights_h_path=wh_path)
    print(f"✅ Exported REX Bridge to '{out_dir}': {stats}")


def parse_args():
    p = argparse.ArgumentParser(description="DSG Systems TDK v1.2 — REX-to-EmbeddingGemma LiT Bridge")
    p.add_argument("--dataset-jsonl", default="", help="Path to .jsonl visual-embedding alignment dataset")
    p.add_argument("--rex-dim", type=int, default=128)
    p.add_argument("--gemma-dim", type=int, default=256, help="Frozen EmbeddingGemma / EmbeddingGemma 2 MRL slice")
    p.add_argument("--joint-encoder", action="store_true", default=True, help="Jointly train 1.58-bit Ternary REX encoder")
    p.add_argument("--bridge-only", dest="joint_encoder", action="store_false", help="Train bridge MLP only on 128-trit inputs")
    p.add_argument("--ternary-bridge", action="store_true", help="Also ternary-quantize the 2-layer MLP bridge")
    p.add_argument("--deadzone", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--output-dir", default="", help="Optional directory to export FP16 safetensors + .tdk")
    p.add_argument("--export-weights-h", default="", help="Optional path to export learned [256, 128] weights.h")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.dataset_jsonl:
        run_jsonl_training(cli_args)
    else:
        run_synthetic_benchmark(cli_args)
