#!/usr/bin/env python3
# =========================================================================
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# ORCID iD: https://orcid.org/0009-0009-1955-4285
# https://flamingotangostudios.com
#
# Licensed under the Apache License, Version 2.0 (the "License");
# =========================================================================
"""
DSG Systems TDK v1.2 — Kaggle Gemma 4 Developer Agent Packager & Pre-Flight Validator

Stages `kaggle_submission/` + optional trained Ternary-LoRA adapter(s), enforces
every rule in `HARNESS_README.md`, and builds a verified `submission.zip`.
"""

import argparse
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Set

import yaml

ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
ALLOWED_EXTENSIONS = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
ROOT_CONFIG_NAMES = {"agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml"}
ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MAX_TOTAL_SIZE_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_CONTEXT_TOKENS = 32768
MAX_LORA_RANK = 128


class _IncludeLoader(yaml.SafeLoader):
    def __init__(self, stream, base_dir: Path, root_dir: Path, depth: int = 0):
        super().__init__(stream)
        self.base_dir = base_dir
        self.root_dir = root_dir
        self.depth = depth


def _construct_include(loader: _IncludeLoader, node: yaml.Node) -> Any:
    rel = loader.construct_scalar(node)
    if not isinstance(rel, str) or "\x00" in rel:
        raise ValueError(f"Invalid !include path: {rel!r}")
    if os.path.isabs(rel) or ".." in Path(rel).parts:
        raise ValueError(f"PathTraversalError: disallowed !include '{rel}' in {loader.base_dir}")
    if loader.depth >= 10:
        raise ValueError(f"Max !include depth (10) exceeded at '{rel}'")

    target = (loader.base_dir / rel).resolve()
    try:
        target.relative_to(loader.root_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"PathTraversalError: '{rel}' resolves outside submission root") from exc

    if not target.exists():
        raise FileNotFoundError(f"!include target missing: '{rel}' (from {loader.base_dir})")

    if target.suffix in {".yaml", ".yml"}:
        with target.open("r", encoding="utf-8") as f:
            sub = _IncludeLoader(f, target.parent, loader.root_dir, loader.depth + 1)
            try:
                return sub.get_single_data()
            finally:
                sub.dispose()
    return target.read_text(encoding="utf-8")


_IncludeLoader.add_constructor("!include", _construct_include)


def load_yaml_with_includes(yaml_path: Path, root_dir: Path) -> Dict[str, Any]:
    with yaml_path.open("r", encoding="utf-8") as f:
        loader = _IncludeLoader(f, yaml_path.parent, root_dir, depth=0)
        try:
            data = loader.get_single_data()
        finally:
            loader.dispose()
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}")
    return data


def _strip_model_prefix(model_name: str) -> str:
    for pref in ("openai/", "google/", "hosted_vllm/", "custom/"):
        if model_name.startswith(pref):
            return model_name[len(pref):]
    return model_name


def validate_submission_dir(sub_dir: Path, verify_ternary: bool = False) -> Dict[str, Any]:
    """
    Runs a strict HARNESS_README.md pre-flight audit on `sub_dir`.
    Raises ValueError/AssertionError on any violation.
    """
    root = sub_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Submission directory not found: {root}")

    # 1. Root config check
    root_configs = [p.name for p in root.iterdir() if p.is_file() and p.name in ROOT_CONFIG_NAMES]
    if len(root_configs) != 1:
        raise ValueError(f"Expected exactly 1 root config ({sorted(ROOT_CONFIG_NAMES)}), found: {root_configs}")

    # 2. Walk every file: no symlinks, strict extension allowlist, < 3 GiB
    total_size = 0
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            dp = Path(dirpath) / d
            if dp.is_symlink():
                raise ValueError(f"Symlink directory not allowed: {dp}")
        for fn in filenames:
            fp = Path(dirpath) / fn
            if fp.is_symlink():
                raise ValueError(f"Symlink file not allowed: {fp}")
            if fp.suffix.lower() not in ALLOWED_EXTENSIONS:
                raise ValueError(
                    f"Disallowed file extension '{fp.suffix}' on '{fp.relative_to(root)}'. "
                    f"Allowed: {sorted(ALLOWED_EXTENSIONS)}"
                )
            total_size += fp.stat().st_size
            file_count += 1

    if total_size >= MAX_TOTAL_SIZE_BYTES:
        raise ValueError(f"Unpacked submission exceeds 3 GiB limit: {total_size / (1024**3):.2f} GiB")

    # 3. Traverse agent YAML tree, validate models, adapters, skills, and generation config
    declared_models: Set[str] = set()
    referenced_adapters: Set[str] = set()
    visited_yamls: Set[Path] = set()

    def inspect_agent_yaml(yp: Path):
        yp_res = yp.resolve()
        if yp_res in visited_yamls:
            return
        visited_yamls.add(yp_res)

        cfg = load_yaml_with_includes(yp_res, root)
        if "model" in cfg and cfg["model"]:
            m = _strip_model_prefix(str(cfg["model"]))
            declared_models.add(m)
            if m not in ALLOWED_MODELS:
                raise ValueError(f"Model '{m}' in {yp.relative_to(root)} not in ALLOWED_MODELS={sorted(ALLOWED_MODELS)}")

        if cfg.get("adapter"):
            aname = str(cfg["adapter"])
            if not ADAPTER_NAME_RE.match(aname):
                raise ValueError(f"Invalid adapter name '{aname}' in {yp.relative_to(root)}")
            referenced_adapters.add(aname)

        # Check skills exist and have SKILL.md
        for s_rel in cfg.get("skills") or []:
            if ".." in Path(s_rel).parts or os.path.isabs(s_rel):
                raise ValueError(f"Invalid skill path: {s_rel}")
            skill_md = root / s_rel / "SKILL.md"
            if not skill_md.is_file():
                raise ValueError(f"Skill manifest missing: {skill_md.relative_to(root)}")

        # Check generation constraints
        gcfg = cfg.get("generate_content_config") or {}
        if isinstance(gcfg, dict):
            mot = gcfg.get("max_output_tokens")
            if mot is not None and not (1 <= int(mot) <= MAX_CONTEXT_TOKENS):
                raise ValueError(f"max_output_tokens={mot} out of bounds [1, {MAX_CONTEXT_TOKENS}]")
            tcfg = gcfg.get("thinking_config") or {}
            if isinstance(tcfg, dict):
                if "thinking_level" in tcfg:
                    raise ValueError(
                        f"Remove `thinking_level` in {yp.relative_to(root)} — HARNESS_README §2.4 advises "
                        "using `include_thoughts` + `thinking_budget` instead for vLLM/LoRA compatibility."
                    )
                tb = tcfg.get("thinking_budget")
                if tb is not None and not (0 <= int(tb) <= MAX_CONTEXT_TOKENS):
                    raise ValueError(f"thinking_budget={tb} out of bounds [0, {MAX_CONTEXT_TOKENS}]")

        # Recurse into sub_agents and agent_tool references
        for sub in cfg.get("sub_agents") or []:
            if isinstance(sub, dict) and sub.get("config_path"):
                inspect_agent_yaml(root / sub["config_path"])
        for tool in cfg.get("tools") or []:
            if isinstance(tool, dict) and isinstance(tool.get("agent_tool"), dict):
                cp = tool["agent_tool"].get("config_path")
                if cp:
                    inspect_agent_yaml(root / cp)

    inspect_agent_yaml(root / root_configs[0])

    if len(declared_models) != 1:
        raise ValueError(f"Single Base Model Rule violated: found {sorted(declared_models)}")

    # 4. Validate adapters/
    adapters_root = root / "adapters"
    verified_adapters: List[str] = []
    for aname in sorted(referenced_adapters):
        adir = adapters_root / aname
        cfg_file = adir / "adapter_config.json"
        st_file = adir / "adapter_model.safetensors"
        if not cfg_file.is_file() or not st_file.is_file():
            raise ValueError(
                f"Referenced adapter '{aname}' must contain adapter_config.json and adapter_model.safetensors in {adir}"
            )
        acfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        rank = int(acfg.get("r", 0))
        if not (1 <= rank <= MAX_LORA_RANK):
            raise ValueError(f"Adapter '{aname}' rank r={rank} out of bounds [1, {MAX_LORA_RANK}]")
        if acfg.get("peft_type") != "LORA":
            raise ValueError(f"Adapter '{aname}' peft_type={acfg.get('peft_type')!r} (expected 'LORA')")
        if verify_ternary:
            import torch
            from safetensors.torch import load_file

            tensors = load_file(str(st_file))
            for k, t in tensors.items():
                if torch.unique(t.float()).numel() > 3:
                    raise ValueError(f"Adapter '{aname}' tensor '{k}' is NOT strictly ternary (>3 unique values)")
        verified_adapters.append(aname)

    # 5. Validate optional eval_config.yaml
    eval_cfg_path = root / "eval_config.yaml"
    if eval_cfg_path.is_file():
        ecfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(ecfg, dict) or "evaluation" not in ecfg:
            raise ValueError("eval_config.yaml must contain a top-level `evaluation:` mapping")

    return {
        "root_config": root_configs[0],
        "model": next(iter(declared_models)),
        "adapters": verified_adapters,
        "file_count": file_count,
        "total_size_mb": round(total_size / (1024 * 1024), 3),
    }


def _rewrite_yaml_model_and_adapter(yaml_path: Path, model: str, adapter_name: str = ""):
    text = yaml_path.read_text(encoding="utf-8")
    text = re.sub(r"^model:\s*.*$", f"model: {model}", text, flags=re.MULTILINE)
    if adapter_name:
        if re.search(r"^#\s*adapter:\s*.*$", text, flags=re.MULTILINE):
            text = re.sub(r"^#\s*adapter:\s*.*$", f"adapter: {adapter_name}", text, count=1, flags=re.MULTILINE)
        elif re.search(r"^adapter:\s*.*$", text, flags=re.MULTILINE):
            text = re.sub(r"^adapter:\s*.*$", f"adapter: {adapter_name}", text, count=1, flags=re.MULTILINE)
        else:
            text = re.sub(
                r"^(model:\s*.*)$",
                rf"\1\nadapter: {adapter_name}",
                text,
                count=1,
                flags=re.MULTILINE,
            )
    yaml_path.write_text(text, encoding="utf-8")


def build_submission_zip(
    template_dir: Path,
    output_zip: Path,
    model: str,
    adapter_dir: str = "",
    analyzer_adapter_dir: str = "",
    verify_ternary: bool = False,
):
    if model not in ALLOWED_MODELS:
        raise ValueError(f"--model '{model}' not in {sorted(ALLOWED_MODELS)}")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "submission"
        shutil.copytree(template_dir, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))

        # Sync model across root & sub-agents
        root_adapter_name = ""
        if adapter_dir:
            src = Path(adapter_dir)
            root_adapter_name = src.name
            dst = stage / "adapters" / root_adapter_name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "adapter_config.json", dst / "adapter_config.json")
            shutil.copy2(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")

        analyzer_adapter_name = ""
        if analyzer_adapter_dir:
            src = Path(analyzer_adapter_dir)
            analyzer_adapter_name = src.name
            dst = stage / "adapters" / analyzer_adapter_name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "adapter_config.json", dst / "adapter_config.json")
            shutil.copy2(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")

        _rewrite_yaml_model_and_adapter(stage / "agent.yaml", model, root_adapter_name)
        sub_agent = stage / "sub_agents" / "code_analyzer.yaml"
        if sub_agent.is_file():
            _rewrite_yaml_model_and_adapter(sub_agent, model, analyzer_adapter_name)

        summary = validate_submission_dir(stage, verify_ternary=verify_ternary)

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(stage.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname=str(fp.relative_to(stage)))

        print("✅ Pre-flight validation PASSED & submission.zip built!")
        print(f"   Archive     : {output_zip} ({output_zip.stat().st_size / 1024:.1f} KB compressed)")
        print(f"   Base Model  : {summary['model']}")
        print(f"   Adapters    : {summary['adapters'] or ['(none - base model only)']}")
        print(f"   Files / Size: {summary['file_count']} files | {summary['total_size_mb']} MB unpacked")
        return summary


def main():
    p = argparse.ArgumentParser(description="Package & validate Kaggle Gemma 4 submission.zip")
    p.add_argument("--template-dir", default="kaggle_submission")
    p.add_argument("--output", default="submission.zip")
    p.add_argument("--model", default="gemma-4-e4b-it-qat-w4a16-ct", choices=sorted(ALLOWED_MODELS))
    p.add_argument("--adapter", default="", help="Path to trained PEFT LoRA directory for root agent")
    p.add_argument("--analyzer-adapter", default="", help="Optional path to PEFT LoRA directory for code_analyzer")
    p.add_argument("--verify-ternary", action="store_true", help="Verify all adapter tensors have <=3 unique values")
    p.add_argument("--validate-only", action="store_true", help="Only validate --template-dir without writing a zip")
    args = p.parse_args()

    if args.validate_only:
        summary = validate_submission_dir(Path(args.template_dir), verify_ternary=args.verify_ternary)
        print("✅ Validation PASSED:", json.dumps(summary))
    else:
        build_submission_zip(
            template_dir=Path(args.template_dir),
            output_zip=Path(args.output),
            model=args.model,
            adapter_dir=args.adapter,
            analyzer_adapter_dir=args.analyzer_adapter,
            verify_ternary=args.verify_ternary,
        )


if __name__ == "__main__":
    main()
