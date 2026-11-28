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

# ====================================================================
# 1.58-Bit Weight Compression Engine (The 5-to-1 Trit-Packer) - v1.2
# ====================================================================
import json
import struct
from pathlib import Path
import torch

TDK_MAGIC = b"TDK1"


def quantize_ternary(tensor: torch.Tensor, deadzone: float = 0.5):
    """
    Quantize a floating-point tensor into discrete balanced ternary {-1, 0, +1}
    with an absmean scale factor `alpha` and configurable zero dead-zone.

    - deadzone=0.5 matches standard absmean rounding (BitNet b1.58).
    - deadzone>0.5 increases zero-weight sparsity for hardware zero-skipping.
    """
    t = tensor.detach().float()
    alpha = float(t.abs().mean().item())
    if alpha < 1e-12:
        return torch.zeros_like(t, dtype=torch.int8), 0.0

    scaled = t / (alpha + 1e-7)
    trits = torch.zeros_like(scaled, dtype=torch.int8)
    trits[scaled >= deadzone] = 1
    trits[scaled <= -deadzone] = -1
    return trits, alpha


def pack_ternary_tensor(ternary_tensor: torch.Tensor, verbose: bool = True) -> bytearray:
    """
    Takes a tensor containing only values of -1, 0, or +1.
    Packs groups of 5 trits into single 8-bit unsigned bytes (0..242)
    using vectorized base-3 radix encoding:
      -1 -> 0 | 0 -> 1 | +1 -> 2
    Incomplete trailing chunks are padded with 1 (neutral 0 trit).
    """
    flat_trits = ternary_tensor.flatten().detach().cpu()
    total_elements = flat_trits.numel()

    if verbose:
        print("📦 Commencing Bit-Packing Optimization Matrix (v1.2)...")
        print(f"   Original parameter sequence length: {total_elements} elements")

    # Map signed {-1, 0, +1} -> unsigned {0, 1, 2}
    unsigned_trits = torch.clamp(torch.round(flat_trits.float()), -1.0, 1.0).to(torch.int64) + 1

    # Pad tail to multiple of 5 with 1 (neutral 0 trit)
    rem = total_elements % 5
    if rem != 0:
        padding = torch.ones(5 - rem, dtype=torch.int64)
        unsigned_trits = torch.cat([unsigned_trits, padding])

    chunks = unsigned_trits.view(-1, 5)
    weights = torch.tensor([81, 27, 9, 3, 1], dtype=torch.int64)
    packed_vals = (chunks * weights).sum(dim=1).to(torch.uint8)
    packed_bytes = bytearray(packed_vals.numpy().tobytes())

    if verbose:
        print(f"✅ Compression Complete! Final footprint size: {len(packed_bytes)} bytes.")
    return packed_bytes


def unpack_ternary_tensor(packed_bytes, num_elements: int, shape=None) -> torch.Tensor:
    """
    Unpacks 5-to-1 radix-3 bytes (0..242) back into an int8 tensor of {-1, 0, +1}.
    Raises ValueError if any byte >= 243 (Radix Dead-Zone violation).
    """
    raw = torch.tensor(list(packed_bytes), dtype=torch.int64)
    if raw.numel() > 0 and int(raw.max().item()) >= 243:
        bad_idx = int((raw >= 243).nonzero(as_tuple=False)[0].item())
        raise ValueError(f"Radix Dead-Zone violation: byte {int(raw[bad_idx])} >= 243 at index {bad_idx}")

    rem = raw
    t0 = rem // 81; rem = rem % 81
    t1 = rem // 27; rem = rem % 27
    t2 = rem // 9;  rem = rem % 9
    t3 = rem // 3;  rem = rem % 3
    t4 = rem

    stacked = torch.stack([t0, t1, t2, t3, t4], dim=1).reshape(-1)[:num_elements]
    trits = (stacked - 1).to(torch.int8)
    if shape is not None:
        trits = trits.view(*shape)
    return trits


def export_weights_h(packed_bytes, output_path: str = "weights.h", array_name: str = "MODEL_WEIGHTS"):
    """
    Exports a 5-to-1 packed byte payload directly to a C/C++ header (`weights.h`)
    so binary payloads and compiled headers stay bit-for-bit synchronized.
    """
    data = bytes(packed_bytes)
    lines = [
        "// ====================================================================",
        "// NANO-DIFFUSION GEMMA COMPILED NATIVE HARDWARE WEIGHT MANIFEST (v1.2)",
        "// Generated automatically via trit_packer.py C-Header Exporter Pipeline.",
        "// ====================================================================",
        "",
        "#ifndef WEIGHTS_H",
        "#define WEIGHTS_H",
        "",
        f"#define TOTAL_PACKED_BYTES {len(data)}",
        "#define TRITS_PER_BYTE 5",
        "",
        f"const unsigned char {array_name}[TOTAL_PACKED_BYTES] = {{",
    ]
    for i in range(0, len(data), 12):
        row = ", ".join(f"0x{b:02X}" for b in data[i:i + 12])
        comma = "," if i + 12 < len(data) else ""
        lines.append(f"    {row}{comma}")
    lines.append("};")
    lines.append("")
    lines.append("#endif // WEIGHTS_H")
    lines.append("")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def save_tdk_checkpoint(
    tensors: dict,
    output_path: str,
    deadzone: float = 0.5,
    ternary_keys=None,
    metadata: dict = None,
):
    """
    Saves a multi-tensor TDK v1.2 binary checkpoint (`.tdk`):
      - 4-byte magic: b"TDK1"
      - uint32 LE header length + JSON manifest (layer names, shapes, alpha scales, sparsity)
      - Concatenated payload bytes (5-to-1 packed trits for ternary tensors, fp16 for non-ternary)
    """
    manifest_entries = []
    payload_chunks = []

    for name, tensor in tensors.items():
        t = tensor.detach().cpu()
        is_ternary = (
            (name in ternary_keys) if ternary_keys is not None else (t.ndim >= 2)
        )
        if is_ternary:
            trits, alpha = quantize_ternary(t, deadzone=deadzone)
            packed = bytes(pack_ternary_tensor(trits, verbose=False))
            zero_rate = float((trits == 0).float().mean().item())
            manifest_entries.append({
                "name": name,
                "shape": list(t.shape),
                "numel": int(t.numel()),
                "dtype": "ternary_5to1",
                "alpha": alpha,
                "zero_rate": round(zero_rate, 6),
                "nbytes": len(packed),
            })
            payload_chunks.append(packed)
        else:
            fp16_bytes = t.to(torch.float16).contiguous().numpy().tobytes()
            manifest_entries.append({
                "name": name,
                "shape": list(t.shape),
                "numel": int(t.numel()),
                "dtype": "float16",
                "alpha": 1.0,
                "zero_rate": 0.0,
                "nbytes": len(fp16_bytes),
            })
            payload_chunks.append(fp16_bytes)

    manifest = {
        "format": "DSG_TDK",
        "version": "1.2",
        "deadzone": deadzone,
        "metadata": metadata or {},
        "tensors": manifest_entries,
    }
    header_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    with open(output_path, "wb") as f:
        f.write(TDK_MAGIC)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payload_chunks:
            f.write(chunk)

    return manifest


def load_tdk_checkpoint(path: str, dequantize: bool = False):
    """
    Loads a `.tdk` v1.2 checkpoint.
    Returns `(manifest, tensors)` where ternary entries are `(int8_trits, alpha)` tuples
    when `dequantize=False`, or float32 tensors (`trits * alpha`) when `dequantize=True`.
    """
    import numpy as np

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != TDK_MAGIC:
            raise ValueError(f"Invalid TDK file magic: {magic!r} (expected {TDK_MAGIC!r})")
        header_len = struct.unpack("<I", f.read(4))[0]
        manifest = json.loads(f.read(header_len).decode("utf-8"))
        tensors = {}
        for entry in manifest["tensors"]:
            raw = f.read(entry["nbytes"])
            if len(raw) != entry["nbytes"]:
                raise ValueError(f"Truncated TDK tensor payload for '{entry['name']}'")
            if entry["dtype"] == "ternary_5to1":
                trits = unpack_ternary_tensor(raw, entry["numel"], entry["shape"])
                if dequantize:
                    tensors[entry["name"]] = trits.float() * float(entry["alpha"])
                else:
                    tensors[entry["name"]] = (trits, float(entry["alpha"]))
            elif entry["dtype"] == "float16":
                arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(entry["shape"])
                tensors[entry["name"]] = torch.from_numpy(arr).float()
            else:
                raise ValueError(f"Unsupported TDK tensor dtype: {entry['dtype']}")
    return manifest, tensors


def run_compression_demo():
    print("===============================================================================")
    print("⚙️  TERNARY PARAMETER DENSITY PACKING & OPTIMIZATION CORE (v1.2)")
    print("===============================================================================")

    # Simulate a [256, 128] = 32,768-trit projection slice
    print("Simulating trained neural weight matrix [256, 128]...")
    mock_weight_matrix = torch.randn(256, 128)
    quantized_weights, alpha = quantize_ternary(mock_weight_matrix, deadzone=0.5)

    compressed_payload = pack_ternary_tensor(quantized_weights)

    original_size_fp32 = quantized_weights.numel() * 4 / 1024
    compressed_size_kb = len(compressed_payload) / 1024
    savings_ratio = (1.0 - (compressed_size_kb / original_size_fp32)) * 100

    print("-------------------------------------------------------------------------------")
    print("📊 HARDWARE PAYLOAD DENSITY METRICS:")
    print(f"   Absmean Scale (alpha)                     : {alpha:.6f}")
    print(f"   Uncompressed Weight Size (Float32 Memory) : {original_size_fp32:.2f} KB")
    print(f"   Compressed Weight Size (Packed Ternary)   : {compressed_size_kb:.2f} KB")
    print(f"   Physical Cache Space Saved                : {savings_ratio:.2f}% REDUCTION")
    print("===============================================================================")

    output_filename = "nano_weights_v1.1.bin"
    with open(output_filename, "wb") as f:
        f.write(compressed_payload)
    export_weights_h(compressed_payload, "weights.h")
    print(f"💾 Synchronized payloads written: '{output_filename}' and 'weights.h'")


if __name__ == "__main__":
    run_compression_demo()
