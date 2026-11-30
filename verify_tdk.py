#!/usr/bin/env python3
"""
DSG Systems TDK v1.2 End-to-End Verification Suite.
Verifies:
  1. T++ balanced 6-trit CSV codebook (all 128 ASCII symbols, length=6, exact decimal decoding)
  2. Vectorized 5-to-1 trit packer/unpacker roundtrip, padding neutrality, and .tdk multi-tensor checkpoint
  3. Synchronized weights.h <-> nano_weights_v1.1.bin parity + neutral padding
  4. NanoTernaryDiffusionGemma QAT smoke train + deadzone sparsity + .tdk export
  5. REX vision_transformer_color.py execution on test_room.jpg (Retinex + Direct)
  6. tri_hole_guard.cpp clean compilation, benchmark, and UTF-8 false-positive/true-positive check
"""
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from trit_packer import (
    export_weights_h,
    load_tdk_checkpoint,
    pack_ternary_tensor,
    quantize_ternary,
    save_tdk_checkpoint,
    unpack_ternary_tensor,
)

REPO_DIR = Path(__file__).resolve().parent


def decode_balanced_ternary(code: str) -> int:
    val = 0
    for ch in code:
        val *= 3
        if ch == "+":
            val += 1
        elif ch == "-":
            val -= 1
        elif ch == "0":
            pass
        else:
            raise ValueError(f"Illegal trit symbol: {ch!r}")
    return val


def test_t_plus_plus_csv():
    csv_path = REPO_DIR / "T_Plus_Plus_Spec_1.1.CSV"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Dec", "Char", "Tritcode Sequence"], f"Unexpected header: {rows[0]}"
    assert len(rows) == 129, f"Expected 128 entries + header, got {len(rows)}"

    for idx, row in enumerate(rows[1:]):
        assert len(row) == 3, f"Malformed CSV row {idx}: {row}"
        dec_s, char_s, code = row
        assert int(dec_s) == idx, f"Expected Dec={idx}, got {dec_s}"
        assert char_s != "", f"Empty Char field at Dec={idx}"
        assert code == code.strip(), f"Trailing whitespace at Dec={idx}: {code!r}"
        assert len(code) == 6, f"Expected 6 trits at Dec={idx}, got {len(code)}: {code!r}"
        decoded = decode_balanced_ternary(code)
        assert decoded == idx, f"Dec={idx} ({char_s}): {code} decoded to {decoded}"
    print("[PASS] 1. T++ 6-trit CSV codebook (all 128 ASCII entries verified)")


def test_packer_and_tdk_roundtrip():
    torch.manual_seed(42)
    # Test non-multiple-of-5 length (32768 % 5 == 3)
    w = torch.randn(256, 128)
    trits_05, alpha_05 = quantize_ternary(w, deadzone=0.5)
    trits_08, _ = quantize_ternary(w, deadzone=0.8)
    assert (trits_08 == 0).float().mean() > (trits_05 == 0).float().mean(), "Higher deadzone must raise zero sparsity"

    packed = pack_ternary_tensor(trits_05, verbose=False)
    assert len(packed) == 6554
    assert max(packed) <= 242

    # Verify padding neutrality on final byte (last 2 trits must decode to 0, 0)
    last_five = unpack_ternary_tensor(bytes([packed[-1]]), 5)
    assert last_five[3].item() == 0 and last_five[4].item() == 0, f"Non-neutral padding: {last_five.tolist()}"

    unpacked = unpack_ternary_tensor(packed, trits_05.numel(), trits_05.shape)
    assert torch.equal(trits_05, unpacked), "Pack/unpack roundtrip mismatch"

    # Multi-tensor .tdk roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        tdk_path = os.path.join(tmp, "test.tdk")
        tensors = {
            "layer0.weight": w,
            "layer0.norm": torch.ones(128),
        }
        save_tdk_checkpoint(tensors, tdk_path, deadzone=0.5, ternary_keys={"layer0.weight"})
        manifest, loaded = load_tdk_checkpoint(tdk_path, dequantize=False)
        assert manifest["version"] == "1.2"
        loaded_trits, loaded_alpha = loaded["layer0.weight"]
        assert torch.equal(loaded_trits, trits_05)
        assert abs(loaded_alpha - alpha_05) < 1e-6
        assert torch.allclose(loaded["layer0.norm"], torch.ones(128), atol=1e-3)
    print("[PASS] 2. Vectorized 5-to-1 trit packer & .tdk multi-tensor roundtrip")


def test_weights_h_sync():
    bin_bytes = (REPO_DIR / "nano_weights_v1.1.bin").read_bytes()
    h_text = (REPO_DIR / "weights.h").read_text(encoding="utf-8")
    h_bytes = bytes(int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]{2}", h_text))
    assert bin_bytes == h_bytes, "weights.h and nano_weights_v1.1.bin are out of sync!"
    last_five = unpack_ternary_tensor(bytes([h_bytes[-1]]), 5)
    assert last_five[3].item() == 0 and last_five[4].item() == 0, f"weights.h has non-neutral padding: {last_five.tolist()}"
    print("[PASS] 3. weights.h <-> nano_weights_v1.1.bin byte-for-byte parity & neutral padding")


def test_qat_smoke_train():
    with tempfile.TemporaryDirectory() as tmp:
        tdk_out = os.path.join(tmp, "smoke.tdk")
        wh_out = os.path.join(tmp, "smoke_weights.h")
        log_out = os.path.join(tmp, "smoke.log")
        cmd = [
            sys.executable,
            str(REPO_DIR / "run_gemma_automaton.py"),
            "--smoke-test",
            "--epochs", "2",
            "--batch-size", "8",
            "--log-file", log_out,
            "--export-tdk", tdk_out,
            "--export-weights-h", wh_out,
        ]
        res = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True, check=True)
        assert "MODEL OPTIMIZATION LOOP EXECUTED CLEANLY" in res.stdout
        assert os.path.exists(tdk_out) and os.path.getsize(tdk_out) > 0
        assert os.path.exists(wh_out) and os.path.getsize(wh_out) > 0
        manifest, _ = load_tdk_checkpoint(tdk_out)
        assert len(manifest["tensors"]) > 0
    print("[PASS] 4. NanoTernaryDiffusionGemma QAT smoke train + .tdk & weights.h export")


def test_rex_vision():
    for flag in ("--retinex", "--direct"):
        res = subprocess.run(
            [sys.executable, str(REPO_DIR / "vision_transformer_color.py"), flag, "--no-ansi"],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "128-Trit Embedding" in res.stdout, f"REX vision ({flag}) missing embedding output"
    print("[PASS] 5. REX vision_transformer_color.py (--retinex and --direct modes)")


def test_cpp_guard():
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "tri_hole_guard")
        subprocess.run(
            ["g++", "-O3", "-Wall", "-Wextra", str(REPO_DIR / "tri_hole_guard.cpp"), "-o", exe],
            cwd=REPO_DIR,
            check=True,
        )
        # Verify built-in benchmark
        res = subprocess.run([exe], cwd=REPO_DIR, capture_output=True, text=True, check=True)
        assert "1. Benign DNS Query        | Status: ALLOWED" in res.stdout
        assert "2. 3-Byte UTF-8 Worm       | Status: BLOCKED" in res.stdout
        assert "3. 243+ Dead-Zone Exploit  | Status: BLOCKED" in res.stdout

        # Verify normal UTF-8 punctuation (em-dash + curly apostrophe) is ALLOWED, while BiDi RLO is BLOCKED
        live_in = "hello\u2014world\u2019s-test.example.com\nattack\u202Ereverse.example.com\n"
        res_live = subprocess.run(
            [exe, "--live"],
            input=live_in,
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in res_live.stdout.splitlines() if ln.startswith("[ALLOWED]") or ln.startswith("[BLOCKED]")]
        assert len(lines) == 2, f"Expected 2 live telemetry lines, got: {lines}"
        assert lines[0].startswith("[ALLOWED]"), f"Normal UTF-8 punctuation falsely blocked: {lines[0]}"
        assert lines[1].startswith("[BLOCKED]"), f"BiDi RLO smuggling not blocked: {lines[1]}"
    print("[PASS] 6. tri_hole_guard.cpp compile (-Wall -Wextra), benchmark & UTF-8 precision")


def test_gemma4_ternary_lora_and_submission():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = os.path.join(tmp, "out")
        zip_path = os.path.join(tmp, "submission.zip")

        # 7. Train Ternary-QAT LoRA on synthetic Gemma-shaped CausalLM & dual-export
        subprocess.run(
            [
                sys.executable,
                str(REPO_DIR / "tdk_gemma_trainer.py"),
                "--smoke-test",
                "--epochs", "3",
                "--batch-size", "4",
                "--grad-accum", "1",
                "--rank", "8",
                "--lora-alpha", "16",
                "--deadzone", "0.5",
                "--adapter-name", "ternary_swe_lora",
                "--output-dir", out_dir,
            ],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        adapter_dir = Path(out_dir) / "ternary_swe_lora"
        tdk_file = Path(out_dir) / "ternary_swe_lora.tdk"
        assert (adapter_dir / "adapter_config.json").is_file()
        assert (adapter_dir / "adapter_model.safetensors").is_file()
        assert tdk_file.is_file()
        manifest, tensors = load_tdk_checkpoint(str(tdk_file), dequantize=False)
        assert manifest["metadata"]["architecture"] == "Gemma4TernaryLoRA"
        # Verify lora_B actually woke up from zero-init via STE
        b_keys = [k for k in tensors if k.endswith(".lora_B.weight")]
        assert any(int(tensors[k][0].abs().sum().item()) > 0 for k in b_keys), "lora_B stayed all zeros!"
        print("[PASS] 7. Gemma 4 Ternary-QAT LoRA trainer (--smoke-test) & dual PEFT/.tdk export")

        # 8. Package & strictly validate Kaggle submission.zip (including ternary check)
        subprocess.run(
            [
                sys.executable,
                str(REPO_DIR / "package_submission.py"),
                "--template-dir", str(REPO_DIR / "kaggle_submission"),
                "--output", zip_path,
                "--model", "gemma-4-e4b-it-qat-w4a16-ct",
                "--adapter", str(adapter_dir),
                "--verify-ternary",
            ],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        import zipfile
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert "agent.yaml" in names, "agent.yaml missing at zip root!"
            assert "adapters/ternary_swe_lora/adapter_config.json" in names
            assert "adapters/ternary_swe_lora/adapter_model.safetensors" in names
            assert "skills/swe_triage/SKILL.md" in names
        print("[PASS] 8. Kaggle ADK submission.zip packager & HARNESS_README pre-flight validator")


def test_rex_gemma_bridge():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = os.path.join(tmp, "rex_bridge")
        wh_out = os.path.join(tmp, "learned_weights.h")
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_DIR / "rex_gemma_bridge.py"),
                "--epochs", "15",
                "--batch-size", "32",
                "--output-dir", out_dir,
                "--export-weights-h", wh_out,
            ],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Top-1 Tag Recall" in res.stdout
        assert (Path(out_dir) / "rex_gemma_bridge_fp16.safetensors").is_file()
        assert (Path(out_dir) / "rex_gemma_bridge.tdk").is_file()
        assert Path(wh_out).is_file()
        manifest, loaded = load_tdk_checkpoint(str(Path(out_dir) / "rex_gemma_bridge.tdk"))
        assert manifest["metadata"]["architecture"] == "REXToEmbeddingGemmaModel"
        assert "encoder.weight" in loaded
    print("[PASS] 9. REX-to-EmbeddingGemma LiT bridge (joint Ternary STE + FP16/.tdk/weights.h export)")


def test_swe_sft_expander():
    import json
    from swe_sft_expander import expand_swe_dataset
    from tdk_gemma_trainer import build_swe_sft_examples

    sample_patch = (
        "diff --git a/pkg/math_utils.py b/pkg/math_utils.py\n"
        "--- a/pkg/math_utils.py\n"
        "+++ b/pkg/math_utils.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    # Kaggle tasks.jsonl format: plain unified diff without `diff --git` preamble (multi-file)
    kaggle_plain_patch = (
        "--- a/fastapi/routing.py\n"
        "+++ b/fastapi/routing.py\n"
        "@@ -10,3 +10,3 @@\n"
        " def route_ok(x):\n"
        "-    return False\n"
        "+    return True\n"
        "--- a/fastapi/params.py\n"
        "+++ b/fastapi/params.py\n"
        "@@ -5,3 +5,3 @@\n"
        " def param_ok(y):\n"
        "-    return None\n"
        "+    return y\n"
    )
    django_patch = sample_patch.replace("pkg/math_utils.py", "django/views.py")
    html_patch = (
        "diff --git a/web/index.html b/web/index.html\n"
        "--- a/web/index.html\n"
        "+++ b/web/index.html\n"
        "@@ -1 +1 @@\n"
        "-<div>old</div>\n"
        "+<div>new</div>\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        k_path = Path(tmp) / "kaggle.jsonl"
        e_path = Path(tmp) / "extra.jsonl"
        out_path = Path(tmp) / "merged.jsonl"

        k_path.write_text(
            json.dumps({
                "instance_id": "fastapi_1",
                "repo": "fastapi/fastapi",
                "problem_statement": "Fix routing & params",
                "hints_text": "",
                "patch": kaggle_plain_patch,
            }) + "\n",
            encoding="utf-8",
        )
        e_path.write_text(
            "\n".join([
                json.dumps({
                    "instance_id": "sympy_2",
                    "repo": "sympy/sympy",
                    "problem_statement": "Fix multiply",
                    "patch": sample_patch.replace("add", "mul"),
                }),
                json.dumps({
                    "instance_id": "django_3",
                    "repo": "django/django",
                    "problem_statement": "Excluded web repo",
                    "patch": django_patch,
                }),
                json.dumps({
                    "instance_id": "web_4",
                    "repo": "foo/web",
                    "problem_statement": "HTML-only patch",
                    "patch": html_patch,
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        stats = expand_swe_dataset(
            kaggle_tasks_jsonl=k_path,
            output_jsonl=out_path,
            extra_jsonl=e_path,
            max_extra=10,
        )
        assert stats == {"kaggle_tasks": 1, "extra_tasks_added": 1, "total_tasks": 2}, f"Unexpected stats: {stats}"
        sft_examples = build_swe_sft_examples(out_path)
        assert len(sft_examples) == 2
        assert "fastapi/routing.py" in sft_examples[0]["response"]
        assert "fastapi/params.py" in sft_examples[0]["response"]
    print("[PASS] 10. SWE-bench SFT dataset expander & plain `--- a/` unified diff parser")


def test_chunked_loss_and_multimodal_filter():
    import torch.nn as nn
    import torch.nn.functional as F
    from tdk_gemma_trainer import chunked_causal_lm_loss, inject_ternary_lora

    torch.manual_seed(0)
    logits = torch.randn(2, 40, 257, requires_grad=True)
    labels = torch.randint(0, 257, (2, 40))
    labels[:, :20] = -100  # prompt masking

    # Exact parity with standard F.cross_entropy
    ref_loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 257),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    chk_loss = chunked_causal_lm_loss(logits, labels, chunk_size=7)
    assert torch.allclose(ref_loss, chk_loss, atol=1e-5), f"Chunked loss mismatch: {ref_loss} vs {chk_loss}"

    # Verify frozen vision/audio towers are skipped by default
    class DummyMM(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.q_proj = nn.Linear(16, 16, bias=False)
            self.vision_tower = nn.Module()
            self.vision_tower.q_proj = nn.Linear(16, 16, bias=False)
            self.audio_tower = nn.Module()
            self.audio_tower.q_proj = nn.Linear(16, 16, bias=False)

    mm = DummyMM()
    inj = inject_ternary_lora(mm, ["q_proj"], r=4, lora_alpha=8)
    assert list(inj.keys()) == ["language_model.q_proj"], f"Multimodal tower leaked into LoRA: {list(inj.keys())}"
    print("[PASS] 11. Chunked CE loss mathematical parity & vision/audio tower LoRA exclusion")


def test_ternary_lora_loader_and_exclude_modules():
    import json
    from tdk_gemma_trainer import (
        PEFT_EXCLUDE_MULTIMODAL_REGEX,
        _SmokeGemmaForCausalLM,
        export_ternary_lora,
        inject_ternary_lora,
        load_ternary_lora,
    )

    torch.manual_seed(7)
    base = _SmokeGemmaForCausalLM()
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    x = torch.randint(1, 512, (2, 16))
    base.eval()
    with torch.no_grad():
        base_logits = base(x).logits.clone()

    # Train 2 steps so lora_B becomes non-zero
    inj = inject_ternary_lora(base, ["q_proj", "v_proj", "o_proj"], r=4, lora_alpha=16)
    opt = torch.optim.AdamW([p for p in base.parameters() if p.requires_grad], lr=5e-2)
    base.train()
    for _ in range(3):
        opt.zero_grad()
        out = base(x, labels=x)
        out.loss.backward()
        opt.step()

    with tempfile.TemporaryDirectory() as tmp:
        adir = Path(tmp) / "ternary_swe_lora"
        export_ternary_lora(
            injected=inj,
            adapter_dir=adir,
            tdk_path=None,
            base_model_name="gemma-4-e4b-it-qat-w4a16-ct",
            target_modules=["q_proj", "v_proj", "o_proj"],
            r=4,
            lora_alpha=16,
            lora_dropout=0.0,
            deadzone=0.5,
            export_dtype=torch.float32,
            exclude_multimodal=True,
        )
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        assert cfg["exclude_modules"] == PEFT_EXCLUDE_MULTIMODAL_REGEX

        # Reload into a fresh copy of base and confirm 0 unexpected keys & live logit delta
        fresh = _SmokeGemmaForCausalLM()
        fresh.load_state_dict(base_state)
        load_ternary_lora(fresh, adir, verify_ternary=True)
        fresh.eval()
        with torch.no_grad():
            adapted_logits = fresh(x).logits
        max_diff = (adapted_logits - base_logits).abs().max().item()
        assert max_diff > 1e-4, f"Adapter had no effect on logits (max_diff={max_diff})"
    print(f"[PASS] 12. load_ternary_lora (0 unexpected keys, PEFT exclude_modules, live delta={max_diff:.4f})")


def test_native_tool_calling_sft_dataset():
    import json
    from tdk_gemma_trainer import CausalLMTokenDataset, SWE_TOOL_FUNCTIONS, build_swe_sft_examples

    class _DummyTokenizer:
        chat_template = None
        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 250 + 1 for c in text]

    patch = (
        "--- a/httpx/_client.py\n"
        "+++ b/httpx/_client.py\n"
        "@@ -10,3 +10,3 @@\n"
        " def build_url(u):\n"
        "-    return u\n"
        "+    return u.strip()\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        jpath = Path(tmp) / "tasks.jsonl"
        jpath.write_text(
            json.dumps({
                "instance_id": "httpx_1",
                "repo": "encode/httpx",
                "problem_statement": "Strip whitespace from URL",
                "hints_text": "",
                "patch": patch,
            }) + "\n",
            encoding="utf-8",
        )
        examples = build_swe_sft_examples(jpath)
        assert len(examples) == 1
        msgs = examples[0]["messages"]
        tool_names_called = [
            tc["function"]["name"]
            for m in msgs
            if m["role"] == "assistant" and m.get("tool_calls")
            for tc in m["tool_calls"]
        ]
        assert tool_names_called == ["read_file", "edit_file", "submit_patch"], f"Unexpected calls: {tool_names_called}"
        assert len(SWE_TOOL_FUNCTIONS) == 9

        ds = CausalLMTokenDataset(examples, _DummyTokenizer(), max_length=2048)
        assert len(ds) == 1
        item = ds[0]
        masked = int((item["labels"] == -100).sum().item())
        supervised = int((item["labels"] != -100).sum().item())
        assert masked > 0 and supervised > 0, f"Invalid label masking: masked={masked}, sup={supervised}"
    print(f"[PASS] 13. Native Gemma 4 multi-turn tool-call SFT dataset (tools={tool_names_called}, sup={supervised}, masked={masked})")


if __name__ == "__main__":
    test_t_plus_plus_csv()
    test_packer_and_tdk_roundtrip()
    test_weights_h_sync()
    test_qat_smoke_train()
    test_rex_vision()
    test_cpp_guard()
    test_gemma4_ternary_lora_and_submission()
    test_rex_gemma_bridge()
    test_swe_sft_expander()
    test_chunked_loss_and_multimodal_filter()
    test_ternary_lora_loader_and_exclude_modules()
    test_native_tool_calling_sft_dataset()
    print("\n✅ ALL 13 TDK v1.3 + GEMMA 4 TRAINER + REX BRIDGE VERIFICATION CHECKS PASSED.")
