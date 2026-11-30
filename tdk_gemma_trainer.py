#!/usr/bin/env python3
# =========================================================================
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# ORCID iD: https://orcid.org/0009-0009-1955-4285
# https://flamingotangostudios.com
#
# Licensed under the Apache License, Version 2.0 (the "License");
# =========================================================================
"""
TDK v1.2 — Gemma 4 1.58-Bit Ternary-QAT LoRA Trainer (`tdk_gemma_trainer.py`)

Trains a natively balanced-ternary {-1, 0, +1} * alpha LoRA adapter on Gemma 4
(e2b / e4b / 12b / 31b) using our Straight-Through Estimator (STE) with tunable
zero-skipping dead-zone, then dual-exports:
  1. Kaggle ADK / vLLM-compatible PEFT directory:
       adapters/<name>/adapter_config.json
       adapters/<name>/adapter_model.safetensors
     (strictly ternary weights trits * alpha, verified <= 3 unique values/tensor)
  2. DSG TDK v1.2 5-to-1 packed ternary checkpoint:
       <name>.tdk  (~95% smaller than FP32, shareable across the Dobrya community)

Supports:
  - Kaggle's `tasks.jsonl` (+ optional `graphs/*.json`) SWE trajectory dataset
  - Local offline `--smoke-test` on a synthetic Gemma-shaped CausalLM (runs in ~5s)
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from trit_packer import quantize_ternary, save_tdk_checkpoint

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# ====================================================================
# 1. TDK 1.58-BIT TERNARY STE & TERNARY-QAT LoRA LAYER
# ====================================================================

class TernaryAbsMeanSTE(torch.autograd.Function):
    """
    Balanced ternary {-1, 0, +1} * alpha quantizer with Straight-Through Estimator.
    Handles exact-zero initialization (e.g., lora_B at step 0) cleanly:
      - Forward returns exact zeros when alpha < 1e-12 (zero initial perturbation).
      - Backward passes gradients straight through so lora_B learns from step 0.
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor, deadzone: float = 0.5):
        alpha = weight.detach().abs().mean()
        if alpha.item() < 1e-12:
            return torch.zeros_like(weight)
        scaled = weight / (alpha + 1e-7)
        trits = torch.zeros_like(scaled)
        trits[scaled >= deadzone] = 1.0
        trits[scaled <= -deadzone] = -1.0
        return trits * alpha

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class TernaryLoRALinear(nn.Module):
    """
    Wraps any frozen linear projection (nn.Linear, bitsandbytes 4-bit, or
    compressed-tensors W4A16) with a natively ternary-quantized LoRA branch:
        y = base_layer(x) + scaling * (dropout(x) @ Q(lora_A)^T @ Q(lora_B)^T)
    """

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        deadzone: float = 0.5,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / float(r)
        self.deadzone = deadzone
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # Master weights kept in fp32 for stable STE accumulation
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        q_a = TernaryAbsMeanSTE.apply(self.lora_A, self.deadzone).to(dtype=x.dtype)
        q_b = TernaryAbsMeanSTE.apply(self.lora_B, self.deadzone).to(dtype=x.dtype)
        lora_out = F.linear(F.linear(self.dropout(x), q_a), q_b) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def quantized_weights(self) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        trits_a, alpha_a = quantize_ternary(self.lora_A, deadzone=self.deadzone)
        trits_b, alpha_b = quantize_ternary(self.lora_B, deadzone=self.deadzone)
        w_a = trits_a.float() * alpha_a
        w_b = trits_b.float() * alpha_b
        z_a = float((trits_a == 0).float().mean().item())
        z_b = float((trits_b == 0).float().mean().item())
        return w_a, w_b, z_a, z_b


def _infer_linear_dims(module: nn.Module) -> Optional[Tuple[int, int]]:
    if hasattr(module, "in_features") and hasattr(module, "out_features"):
        return int(module.in_features), int(module.out_features)
    if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor) and module.weight.ndim == 2:
        return int(module.weight.shape[1]), int(module.weight.shape[0])
    return None


EXCLUDED_MULTIMODAL_KEYWORDS = ("vision", "audio", "multi_modal", "mm_projector", "image_encoder")
PEFT_EXCLUDE_MULTIMODAL_REGEX = r".*(vision_tower|audio_tower|embed_vision|embed_audio|multi_modal).*"


def chunked_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Computes mathematically exact next-token CrossEntropyLoss in small token chunks
    so huge vocabularies (Gemma 4's 262,144 tokens) never allocate a multi-GB FP32
    logits + grad_logits spike on 15 GB T4 GPUs.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().to(shift_logits.device)

    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_labels = shift_labels.view(-1)

    valid_mask = flat_labels != ignore_index
    total_valid = int(valid_mask.sum().item())
    if total_valid == 0:
        return flat_logits.sum() * 0.0

    # Restrict strictly to supervised (non -100) positions before chunking!
    # In SWE SFT, ~50-75% of tokens are prompt tokens (-100), so filtering first
    # cuts softmax/CE VRAM and compute by another 2-4x automatically.
    sup_logits = flat_logits[valid_mask]
    sup_labels = flat_labels[valid_mask]

    total_loss = torch.zeros((), device=shift_logits.device, dtype=torch.float32)
    n_sup = sup_labels.size(0)
    for start in range(0, n_sup, chunk_size):
        end = min(start + chunk_size, n_sup)
        chunk_l = sup_logits[start:end].float()
        chunk_y = sup_labels[start:end]
        total_loss = total_loss + F.cross_entropy(chunk_l, chunk_y, reduction="sum")

    return total_loss / float(total_valid)


def inject_ternary_lora(
    model: nn.Module,
    target_modules: List[str],
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    deadzone: float = 0.5,
    include_multimodal: bool = False,
) -> Dict[str, TernaryLoRALinear]:
    """
    Freezes all base model parameters and replaces matching target linear
    projections with `TernaryLoRALinear` wrappers. By default excludes frozen
    vision/audio towers so only language-model projections receive LoRA weights.
    Returns `{module_path: wrapper}`.
    """
    for p in model.parameters():
        p.requires_grad = False

    target_set = set(target_modules)
    injected: Dict[str, TernaryLoRALinear] = {}

    # Collect first so we don't mutate while iterating
    candidates = []
    skipped_mm = 0
    for full_name, module in model.named_modules():
        leaf_name = full_name.split(".")[-1]
        if leaf_name in target_set and not isinstance(module, TernaryLoRALinear):
            lower_name = full_name.lower()
            if not include_multimodal and any(k in lower_name for k in EXCLUDED_MULTIMODAL_KEYWORDS):
                skipped_mm += 1
                continue
            dims = _infer_linear_dims(module)
            if dims is not None:
                candidates.append((full_name, module, dims))

    if skipped_mm > 0:
        print(f"🧊 Kept {skipped_mm} frozen vision/audio projections untouched (language-only LoRA)")

    if not candidates:
        raise RuntimeError(
            f"No target modules matched {target_modules}. "
            "Inspect model.named_modules() and pass matching --target-modules."
        )

    for full_name, module, (in_f, out_f) in candidates:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        wrapper = TernaryLoRALinear(
            base_layer=module,
            in_features=in_f,
            out_features=out_f,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            deadzone=deadzone,
        )
        # Move wrapper parameters to the same device as base_layer
        try:
            dev = next(module.parameters()).device
            wrapper.lora_A.data = wrapper.lora_A.data.to(dev)
            wrapper.lora_B.data = wrapper.lora_B.data.to(dev)
        except StopIteration:
            pass
        setattr(parent, parts[-1], wrapper)
        injected[full_name] = wrapper

    return injected


# ====================================================================
# 2. DUAL EXPORTER: KAGGLE PEFT SAFETENSORS + TDK v1.2 PACKED BINARY
# ====================================================================

def export_ternary_lora(
    injected: Dict[str, TernaryLoRALinear],
    adapter_dir: Path,
    tdk_path: Optional[Path],
    base_model_name: str,
    target_modules: List[str],
    r: int,
    lora_alpha: int,
    lora_dropout: float,
    deadzone: float,
    export_dtype: torch.dtype = torch.bfloat16,
    exclude_multimodal: bool = True,
) -> Dict[str, float]:
    """
    Exports:
      1. PEFT-compatible `adapter_config.json` + `adapter_model.safetensors`
         where every LoRA tensor is strictly ternary (`{-alpha, 0, +alpha}`).
      2. Optional TDK v1.2 5-to-1 packed binary (`*.tdk`) for open-source sharing.
    """
    adapter_dir.mkdir(parents=True, exist_ok=True)

    peft_tensors: Dict[str, torch.Tensor] = {}
    raw_tdk_tensors: Dict[str, torch.Tensor] = {}
    zero_rates: List[float] = []
    total_trits = 0

    for mod_path, layer in injected.items():
        w_a, w_b, z_a, z_b = layer.quantized_weights()
        key_a = f"base_model.model.{mod_path}.lora_A.weight"
        key_b = f"base_model.model.{mod_path}.lora_B.weight"

        peft_tensors[key_a] = w_a.to(dtype=export_dtype).contiguous().cpu()
        peft_tensors[key_b] = w_b.to(dtype=export_dtype).contiguous().cpu()

        raw_tdk_tensors[key_a] = layer.lora_A.detach().cpu()
        raw_tdk_tensors[key_b] = layer.lora_B.detach().cpu()

        zero_rates.extend([z_a, z_b])
        total_trits += w_a.numel() + w_b.numel()

    safetensors_path = adapter_dir / "adapter_model.safetensors"
    safetensors_save(peft_tensors, str(safetensors_path))

    adapter_config = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "exclude_modules": PEFT_EXCLUDE_MULTIMODAL_REGEX if exclude_multimodal else None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": r,
        "revision": None,
        "target_modules": sorted(set(target_modules)),
        "task_type": "CAUSAL_LM",
    }
    config_path = adapter_dir / "adapter_config.json"
    config_path.write_text(json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8")

    # Verify exported safetensors: every tensor must have <= 3 unique values ({-alpha, 0, +alpha})
    reloaded = safetensors_load(str(safetensors_path))
    for k, t in reloaded.items():
        unique_vals = torch.unique(t.float())
        if unique_vals.numel() > 3:
            raise AssertionError(
                f"Ternary verification failed for {k}: found {unique_vals.numel()} unique values"
            )

    stats = {
        "num_lora_layers": len(injected),
        "total_trits": total_trits,
        "avg_zero_sparsity": sum(zero_rates) / max(1, len(zero_rates)),
        "safetensors_kb": safetensors_path.stat().st_size / 1024.0,
        "fp32_equiv_kb": (total_trits * 4) / 1024.0,
    }

    if tdk_path is not None:
        tdk_path.parent.mkdir(parents=True, exist_ok=True)
        save_tdk_checkpoint(
            raw_tdk_tensors,
            str(tdk_path),
            deadzone=deadzone,
            ternary_keys=set(raw_tdk_tensors.keys()),
            metadata={
                "architecture": "Gemma4TernaryLoRA",
                "base_model": base_model_name,
                "r": r,
                "lora_alpha": lora_alpha,
                "target_modules": sorted(set(target_modules)),
            },
        )
        stats["tdk_kb"] = tdk_path.stat().st_size / 1024.0
        stats["tdk_savings_pct"] = (1.0 - (stats["tdk_kb"] / max(1e-6, stats["fp32_equiv_kb"]))) * 100.0

    return stats


def load_ternary_lora(
    model: nn.Module,
    adapter_dir: Path,
    deadzone: float = 0.5,
    verify_ternary: bool = True,
) -> Dict[str, TernaryLoRALinear]:
    """
    Injects `TernaryLoRALinear` layers matching `adapter_config.json` and loads
    all PEFT-formatted `adapter_model.safetensors` tensors (`base_model.model.<path>.lora_{A,B}.weight`)
    with strict 0-missing / 0-unexpected key verification.
    """
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    target_modules = list(cfg["target_modules"])
    r = int(cfg["r"])
    lora_alpha = int(cfg["lora_alpha"])
    include_mm = cfg.get("exclude_modules") is None

    injected = inject_ternary_lora(
        model,
        target_modules=target_modules,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        deadzone=deadzone,
        include_multimodal=include_mm,
    )

    st_weights = safetensors_load(str(adapter_dir / "adapter_model.safetensors"))
    matched = 0
    unexpected = []

    with torch.no_grad():
        for raw_key, tensor in st_weights.items():
            # Strip PEFT prefix ("base_model.model.") and suffix (".lora_A[.default].weight")
            k = raw_key
            if k.startswith("base_model.model."):
                k = k[len("base_model.model."):]
            m = re.match(r"^(.+)\.(lora_[AB])(?:\.[^.]+)?\.weight$", k)
            if not m:
                unexpected.append(raw_key)
                continue
            mod_path, which = m.group(1), m.group(2)
            layer = injected.get(mod_path)
            if layer is None:
                unexpected.append(raw_key)
                continue
            if verify_ternary and torch.unique(tensor.float()).numel() > 3:
                raise AssertionError(f"Non-ternary tensor in adapter: {raw_key}")
            param = getattr(layer, which)
            if tuple(param.shape) != tuple(tensor.shape):
                raise ValueError(f"Shape mismatch on {raw_key}: expected {tuple(param.shape)}, got {tuple(tensor.shape)}")
            param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
            matched += 1

    expected_total = len(injected) * 2
    if unexpected or matched != expected_total:
        raise RuntimeError(
            f"TernaryLoRA load mismatch: matched={matched}/{expected_total}, unexpected={len(unexpected)} "
            f"(sample unexpected: {unexpected[:3]})"
        )

    # Confirm lora_B is active (non-zero delta)
    nonzero_b = sum(1 for layer in injected.values() if layer.lora_B.detach().abs().max().item() > 0)
    print(
        f"✅ Loaded {matched}/{expected_total} TernaryLoRA tensors cleanly "
        f"(0 missing, 0 unexpected, {nonzero_b}/{len(injected)} active lora_B layers)"
    )
    return injected


# ====================================================================
# 3. KAGGLE SWE TRAJECTORY BUILDER (tasks.jsonl -> SFT EXAMPLES)
# ====================================================================

def _strip_diff_path(raw_path: str) -> Optional[str]:
    cleaned = raw_path.split("\t", 1)[0].strip()
    if not cleaned or cleaned == "/dev/null":
        return None
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned or None


def _parse_patch_files_and_hunks(patch_text: str) -> List[Tuple[str, str, str]]:
    """
    Extracts `(filepath, old_snippet, new_snippet)` blocks from a unified diff
    (supporting both `diff --git a/... b/...` and plain `--- a/...` / `+++ b/...`
    unified diffs used by Kaggle's `tasks.jsonl`) so we can construct realistic
    `edit_file` training trajectories from gold patches.
    """
    edits: List[Tuple[str, str, str]] = []
    current_file: Optional[str] = None
    in_hunk = False
    old_lines: List[str] = []
    new_lines: List[str] = []

    def flush():
        nonlocal old_lines, new_lines
        if current_file and (old_lines or new_lines):
            old_s = "\n".join(old_lines).strip("\n")
            new_s = "\n".join(new_lines).strip("\n")
            if old_s and new_s and old_s != new_s:
                edits.append((current_file, old_s, new_s))
        old_lines, new_lines = [], []

    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            flush()
            in_hunk = False
            m = re.search(r" b/(.+)$", line)
            current_file = m.group(1).strip() if m else None
        elif line.startswith("--- "):
            flush()
            in_hunk = False
            fallback = _strip_diff_path(line[4:])
            if fallback:
                current_file = fallback
        elif line.startswith("+++ "):
            in_hunk = False
            target = _strip_diff_path(line[4:])
            if target:
                current_file = target
        elif line.startswith("@@ "):
            flush()
            in_hunk = True
        elif in_hunk and current_file:
            if line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith("+"):
                new_lines.append(line[1:])
            elif line.startswith(" "):
                old_lines.append(line[1:])
                new_lines.append(line[1:])
    flush()
    return edits


# ====================================================================
# 3B. NATIVE GEMMA 4 SWE TOOL SCHEMAS (MATCHES HARNESS_README.md §6)
# ====================================================================

def _tool_read_file(filepath: str, start_line: int = 1, end_line: int = 150) -> str:
    """Read a file from /workspace with 1-indexed inclusive line slicing.

    Args:
        filepath: Relative path inside /workspace.
        start_line: First line number to read (1-indexed).
        end_line: Last line number to read (inclusive).
    """
    return ""


def _tool_edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str:
    """Replace old_string with new_string in an existing file inside /workspace.

    Args:
        filepath: Relative path inside /workspace.
        old_string: Exact existing code block to replace.
        new_string: Replacement code block.
        allow_multiple: Allow replacing multiple occurrences.
    """
    return ""


def _tool_write_file(filepath: str, content: str) -> str:
    """Create or overwrite a file inside /workspace.

    Args:
        filepath: Relative path inside /workspace.
        content: Full file content to write.
    """
    return ""


def _tool_run_command(command: str) -> str:
    """Execute a bash command inside /workspace (offline sandbox).

    Args:
        command: Shell command to run via /bin/bash -c.
    """
    return ""


def _tool_get_status() -> str:
    """Return remaining tool-call and time budgets and current patch status."""
    return ""


def _tool_submit_patch() -> str:
    """Stage untracked file intents and submit the final git diff HEAD patch."""
    return ""


def _tool_get_code_neighbors(node: str, edge_type: str = "", max_neighbors: int = 50) -> str:
    """Find callers and callees of a symbol in the repository call graph.

    Args:
        node: Qualified or short Python symbol name.
        edge_type: Optional edge type filter (e.g. 'calls').
        max_neighbors: Maximum neighbor symbols to return.
    """
    return ""


def _tool_search_similar_code(query: str, k: int = 10) -> str:
    """Find top-k repository code symbols most similar to query.

    Args:
        query: Symbol path or short name to search.
        k: Number of similar nodes to return.
    """
    return ""


def _tool_get_code_subgraph(nodes: List[str]) -> str:
    """Extract the induced dependency subgraph connecting a list of symbols.

    Args:
        nodes: List of symbol names.
    """
    return ""


# Assign exact competition tool names so `apply_chat_template(tools=...)` emits exact names
_tool_read_file.__name__ = "read_file"
_tool_edit_file.__name__ = "edit_file"
_tool_write_file.__name__ = "write_file"
_tool_run_command.__name__ = "run_command"
_tool_get_status.__name__ = "get_status"
_tool_submit_patch.__name__ = "submit_patch"
_tool_get_code_neighbors.__name__ = "get_code_neighbors"
_tool_search_similar_code.__name__ = "search_similar_code"
_tool_get_code_subgraph.__name__ = "get_code_subgraph"

SWE_TOOL_FUNCTIONS = [
    _tool_run_command,
    _tool_read_file,
    _tool_edit_file,
    _tool_write_file,
    _tool_get_status,
    _tool_submit_patch,
    _tool_get_code_neighbors,
    _tool_search_similar_code,
    _tool_get_code_subgraph,
]

SWE_SYSTEM_PROMPT = (
    "You are Dobrya SWE Coder, a disciplined Python software engineering agent inside /workspace. "
    "Use read_file and code-graph tools to locate the root cause, apply minimal fixes with edit_file "
    "(never modifying test files, pytest.ini, or conftest.py), verify via run_command, and call "
    "submit_patch() as your final tool action."
)


def build_swe_sft_examples(tasks_jsonl: Path, max_tasks: Optional[int] = None) -> List[Dict]:
    """
    Converts `tasks.jsonl` into native multi-turn tool-calling SWE trajectories
    (`messages` with real `read_file` -> `edit_file` -> `submit_patch` tool_calls)
    so Gemma 4's `apply_chat_template(tools=...)` teaches native `<|tool_call>` syntax
    compatible with Kaggle's vLLM `tool_call_parser='gemma4'`.
    """
    examples: List[Dict] = []
    with tasks_jsonl.open("r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            if max_tasks is not None and idx >= max_tasks:
                break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            item = json.loads(raw_line)
            patch = (item.get("patch") or "").strip()
            if not patch:
                continue

            repo = item.get("repo", "unknown/repo")
            problem = (item.get("problem_statement") or "").strip()[:2200]
            hints = (item.get("hints_text") or "").strip()[:600]
            edits = _parse_patch_files_and_hunks(patch)
            if not edits:
                continue

            # Keep focused hunks so full multi-turn trajectory fits inside max_length
            selected_edits = edits[:3]
            files_touched = sorted({fp for fp, _, _ in selected_edits})
            first_file, first_old, _ = selected_edits[0]

            user_prompt = (
                f"You are evaluating a software engineering task for repository {repo}.\n\n"
                f"Problem Statement:\n{problem}\n"
            )
            if hints:
                user_prompt += f"\n## Hints:\n{hints}\n"

            messages: List[Dict] = [
                {"role": "system", "content": SWE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                # Turn 1: Inspect the primary target file
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": {"filepath": first_file, "start_line": 1, "end_line": 150},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_read_1",
                    "name": "read_file",
                    "content": json.dumps(
                        {"status": "ok", "filepath": first_file, "content": first_old[:900]},
                        ensure_ascii=False,
                    ),
                },
            ]

            # Turn 2..K: Apply each real hunk via native edit_file tool_calls
            for h_idx, (fp, old_s, new_s) in enumerate(selected_edits, 1):
                call_id = f"call_edit_{h_idx}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": {
                                        "filepath": fp,
                                        "old_string": old_s[:800],
                                        "new_string": new_s[:800],
                                    },
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": "edit_file",
                        "content": json.dumps(
                            {"status": "ok", "filepath": fp, "occurrences": 1, "strategy": "exact"},
                            ensure_ascii=False,
                        ),
                    }
                )

            # Final tool turn: submit_patch()
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_submit_1",
                            "type": "function",
                            "function": {"name": "submit_patch", "arguments": {}},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": "call_submit_1",
                    "name": "submit_patch",
                    "content": json.dumps(
                        {"status": "ok", "patch_size": len(patch), "files_changed": len(files_touched)},
                        ensure_ascii=False,
                    ),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Applied the verified root-cause fix in {', '.join(files_touched)} and submitted the patch.",
                }
            )

            examples.append(
                {
                    "prompt": user_prompt,
                    "response": f"Fixed {', '.join(files_touched)}",
                    "messages": messages,
                }
            )
    return examples


def _render_chat(tokenizer, messages: List[Dict], add_generation_prompt: bool = False) -> str:
    """Renders messages using the tokenizer's native Gemma 4 chat template with SWE tools."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tools=SWE_TOOL_FUNCTIONS,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            # Fallback without `tools` if a non-Gemma4 test tokenizer lacks tool schema support
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
    # Minimal fallback for synthetic tokenizers without a Jinja chat_template
    parts = []
    for m in messages:
        role = m["role"]
        content = m.get("content") or ""
        if m.get("tool_calls"):
            tc_str = "".join(
                f"<|tool_call>call:{tc['function']['name']}{json.dumps(tc['function']['arguments'])}<tool_call|>"
                for tc in m["tool_calls"]
            )
            content = (content + tc_str).strip()
        parts.append(f"<|turn>{role}\n{content}<turn|>\n")
    if add_generation_prompt:
        parts.append("<|turn>model\n")
    return "".join(parts)


class CausalLMTokenDataset(Dataset):
    """
    Tokenizes native multi-turn Gemma 4 tool-calling conversations and applies
    strict assistant-only loss masking (-100 on system, user, and tool_response turns).
    """

    def __init__(self, examples: List[Dict], tokenizer, max_length: int = 1280):
        self.samples = []
        preview_logged = False

        for ex in examples:
            messages = ex["messages"]
            full_text = _render_chat(tokenizer, messages, add_generation_prompt=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)

            # If over max_length, shrink the user problem statement first so tool calls are never cut off
            if len(full_ids) > max_length and len(messages) >= 2 and messages[1]["role"] == "user":
                trimmed_msgs = [dict(m) for m in messages]
                trimmed_msgs[1]["content"] = trimmed_msgs[1]["content"][:600] + "\n...[truncated]..."
                full_text = _render_chat(tokenizer, trimmed_msgs, add_generation_prompt=False)
                full_ids = tokenizer.encode(full_text, add_special_tokens=False)
                messages = trimmed_msgs

            # Build exact assistant-only label mask via incremental prefix lengths
            labels = [-100] * len(full_ids)
            for i, msg in enumerate(messages):
                if msg["role"] != "assistant":
                    continue
                prefix_text = _render_chat(tokenizer, messages[:i], add_generation_prompt=True)
                upto_text = _render_chat(tokenizer, messages[: i + 1], add_generation_prompt=False)
                start_idx = len(tokenizer.encode(prefix_text, add_special_tokens=False))
                end_idx = min(len(full_ids), len(tokenizer.encode(upto_text, add_special_tokens=False)))
                for pos in range(start_idx, end_idx):
                    labels[pos] = full_ids[pos]

            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]
                labels = labels[:max_length]

            if not any(y != -100 for y in labels):
                continue

            if not preview_logged:
                preview_logged = True
                has_tc = "<|tool_call>" in full_text or "call:edit_file" in full_text
                sup_count = sum(1 for y in labels if y != -100)
                print(
                    f"🔎 Native Chat Template Verified: len={len(full_ids)} tokens | "
                    f"supervised={sup_count} assistant tokens | native_tool_call_tokens={has_tc}"
                )

            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_padded(batch, pad_id: int = 0):
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        n = item["input_ids"].numel()
        input_ids[i, :n] = item["input_ids"]
        labels[i, :n] = item["labels"]
        attention_mask[i, :n] = 1

    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


# ====================================================================
# 4. SYNTHETIC GEMMA-SHAPED SMOKE MODEL (OFFLINE CI TEST)
# ====================================================================

class _SmokeGemmaBlock(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q = self.self_attn.q_proj(h)
        k = self.self_attn.k_proj(h)
        v = self.self_attn.v_proj(h)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (q.size(-1) ** -0.5), dim=-1)
        x = x + self.self_attn.o_proj(torch.matmul(attn, v))
        h2 = self.norm2(x)
        x = x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2))
        return x


class _SmokeGemmaForCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 512, d_model: int = 64, n_layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_SmokeGemmaBlock(d_model) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, labels=None):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(self.model.norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return type("Out", (), {"loss": loss, "logits": logits})()


class _SyntheticCausalDataset(Dataset):
    def __init__(self, n_samples: int = 24, seq_len: int = 32, vocab_size: int = 512):
        self.samples = []
        for _ in range(n_samples):
            ids = torch.randint(1, vocab_size, (seq_len,), dtype=torch.long)
            labels = ids.clone()
            labels[: seq_len // 2] = -100
            self.samples.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ====================================================================
# 5. MAIN TRAINING LOOP
# ====================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("===============================================================================")
    print("🧠 DSG SYSTEMS TDK v1.2 — GEMMA 4 TERNARY-QAT LoRA TRAINER")
    print("===============================================================================")
    print(f"   Device        : {device}")
    print(f"   Base Model    : {args.model_path}")
    print(f"   LoRA Rank (r) : {args.rank} | Alpha: {args.lora_alpha} | Deadzone: {args.deadzone}")
    print("===============================================================================")

    if args.smoke_test:
        model = _SmokeGemmaForCausalLM().to(device)
        dataset = _SyntheticCausalDataset()
        pad_id = 0
        export_dtype = torch.float32
        base_model_label = args.base_model_name
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not args.tasks_jsonl:
            raise ValueError("--tasks-jsonl is required unless --smoke-test is enabled.")

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id

        load_kwargs = {
            "device_map": "auto" if device.type == "cuda" else None,
            "trust_remote_code": True,
        }
        # On multi-GPU setups (e.g. Kaggle 2x T4 15 GB), reserve extra headroom on GPU 0
        # so accelerate shards transformer layers across BOTH GPUs instead of filling GPU 0.
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            max_mem = {}
            for i in range(torch.cuda.device_count()):
                total_gib = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                frac = 0.55 if i == 0 else 0.85
                max_mem[i] = f"{max(4, int(total_gib * frac))}GiB"
            load_kwargs["max_memory"] = max_mem
            print(f"⚖️  Multi-GPU sharding enabled across {torch.cuda.device_count()} GPUs: max_memory={max_mem}")

        if args.load_in_4bit and device.type == "cuda":
            from transformers import BitsAndBytesConfig

            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            print(f"🔧 4-bit NF4 QLoRA active (compute_dtype={compute_dtype})")
        else:
            load_kwargs["torch_dtype"] = (
                torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            )

        print(f"📥 Loading base model from '{args.model_path}'...")
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
        if hasattr(model, "config"):
            model.config.use_cache = False
        if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        examples = build_swe_sft_examples(Path(args.tasks_jsonl), max_tasks=args.max_tasks)
        print(f"📑 Built {len(examples)} SWE-agent SFT trajectories from '{args.tasks_jsonl}'")
        dataset = CausalLMTokenDataset(examples, tokenizer, max_length=args.max_length)
        export_dtype = torch.bfloat16
        base_model_label = args.base_model_name

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    injected = inject_ternary_lora(
        model,
        target_modules=target_modules,
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        deadzone=args.deadzone,
        include_multimodal=args.include_multimodal,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"🔗 Injected {len(injected)} TernaryLoRA layers "
        f"({n_trainable:,} trainable trits / {total_params:,} total params = {100.0 * n_trainable / total_params:.2f}%)"
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_padded(b, pad_id=pad_id),
    )

    optimizer = None
    if args.load_in_4bit and device.type == "cuda":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
            print("⚡ Using bitsandbytes PagedAdamW8bit optimizer (low VRAM)")
        except Exception:
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = max(1, (len(loader) * args.epochs) // max(1, args.grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    # Determine input device (GPU 0 when sharded via device_map="auto")
    try:
        input_device = next(model.parameters()).device
    except StopIteration:
        input_device = device

    model.train()
    global_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(loader, 1):
            input_ids = batch["input_ids"].to(input_device)
            labels = batch["labels"]
            attention_mask = batch["attention_mask"].to(input_device)

            # Compute logits without passing labels so we run memory-safe chunked CE loss
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            raw_loss = chunked_causal_lm_loss(out.logits, labels, chunk_size=args.loss_chunk_size)
            loss = raw_loss / max(1, args.grad_accum)
            loss.backward()
            running_loss += float(raw_loss.detach().item())
            del out, raw_loss, loss

            if step % args.grad_accum == 0 or step == len(loader):
                # Clip gradients per-device so multi-GPU sharding (e.g. 2x T4) never hits device mismatches
                params_by_dev: Dict[torch.device, List[torch.nn.Parameter]] = {}
                for p in trainable_params:
                    if p.grad is not None:
                        params_by_dev.setdefault(p.device, []).append(p)
                for dev_params in params_by_dev.values():
                    torch.nn.utils.clip_grad_norm_(dev_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if step == 1 or step % 25 == 0 or step == len(loader):
                print(
                    f"   Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{len(loader)}] | "
                    f"Avg Loss: {running_loss / step:.4f} | Elapsed: {time.time() - t0:.1f}s",
                    flush=True,
                )

        avg_loss = running_loss / max(1, len(loader))
        # Monitor ternary zero-sparsity across lora_B
        b_zeros = []
        for layer in injected.values():
            _, _, _, z_b = layer.quantized_weights()
            b_zeros.append(z_b)
        mean_zb = sum(b_zeros) / max(1, len(b_zeros))
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] | Loss: {avg_loss:.4f} | "
            f"lora_B Zero-Sparsity: {mean_zb * 100:.1f}% | Elapsed: {time.time() - t0:.1f}s"
        )

    adapter_dir = Path(args.output_dir) / args.adapter_name
    tdk_path = Path(args.tdk_out) if args.tdk_out else Path(args.output_dir) / f"{args.adapter_name}.tdk"

    stats = export_ternary_lora(
        injected=injected,
        adapter_dir=adapter_dir,
        tdk_path=tdk_path,
        base_model_name=base_model_label,
        target_modules=target_modules,
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        deadzone=args.deadzone,
        export_dtype=export_dtype,
        exclude_multimodal=not args.include_multimodal,
    )

    print("-------------------------------------------------------------------------------")
    print("✅ DUAL EXPORT COMPLETE & TERNARY-VERIFIED:")
    print(f"   Kaggle PEFT Adapter : {adapter_dir} ({stats['safetensors_kb']:.1f} KB safetensors)")
    print(f"   TDK v1.2 Packed Bin : {tdk_path} ({stats['tdk_kb']:.1f} KB, {stats['tdk_savings_pct']:.2f}% vs FP32)")
    print(f"   Total Trits         : {stats['total_trits']:,} | Avg Zero-Sparsity: {stats['avg_zero_sparsity'] * 100:.1f}%")
    print("===============================================================================")


def parse_args():
    p = argparse.ArgumentParser(description="DSG Systems TDK v1.2 — Gemma 4 Ternary-QAT LoRA Trainer")
    p.add_argument("--model-path", default="google/gemma-4-e4b-it", help="HF repo ID or Kaggle /kaggle/input/... path")
    p.add_argument(
        "--base-model-name",
        default="gemma-4-e4b-it-qat-w4a16-ct",
        help="Competition model alias recorded in adapter_config.json",
    )
    p.add_argument("--tasks-jsonl", default="", help="Path to Kaggle competition tasks.jsonl")
    p.add_argument("--max-tasks", type=int, default=None, help="Optional cap on tasks.jsonl entries")
    p.add_argument("--adapter-name", default="ternary_swe_lora", help="Adapter folder name under adapters/")
    p.add_argument("--output-dir", default="outputs/adapters", help="Directory to save PEFT adapter & .tdk binary")
    p.add_argument("--tdk-out", default="", help="Optional custom output path for .tdk packed file")
    p.add_argument("--target-modules", default=",".join(DEFAULT_TARGET_MODULES))
    p.add_argument("--rank", type=int, default=16, help="LoRA rank r (<= 128 for Kaggle vLLM)")
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--deadzone", type=float, default=0.5, help="Absmean deadzone threshold (0.5=BitNet b1.58)")
    p.add_argument("--max-length", type=int, default=1280)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--load-in-4bit", action="store_true", help="Load base model in NF4 QLoRA mode (bitsandbytes)")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--loss-chunk-size", type=int, default=128, help="Token chunk size for memory-safe CE loss")
    p.add_argument("--include-multimodal", action="store_true", help="Also inject LoRA into vision/audio towers")
    p.add_argument("--smoke-test", action="store_true", help="Run fast offline synthetic Gemma-shaped smoke test")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
