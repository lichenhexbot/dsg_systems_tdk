#!/usr/bin/env python3
# =========================================================================
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems
# ORCID iD: https://orcid.org/0009-0009-1955-4285
# https://flamingotangostudios.com
#
# Licensed under the Apache License, Version 2.0 (the "License");
# =========================================================================
"""
DSG Systems TDK v1.2 — SWE-bench SFT Dataset Expander (`swe_sft_expander.py`)

Merges Kaggle's competition `tasks.jsonl` (129 Python tasks) with an optional,
filtered slice of Hugging Face `princeton-nlp/SWE-bench_Lite` or
`princeton-nlp/SWE-bench_Verified` (core Python logic/library bug fixes with
compact diffs) into a unified `.jsonl` compatible with `tdk_gemma_trainer.py`.

If offline or Hugging Face is unavailable, gracefully writes out the Kaggle
tasks unchanged so notebook pipelines never fail.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Set

DEFAULT_EXCLUDE_REPOS = {
    "django/django",  # Heavy web/ORM templates less aligned with core Python libraries
}


def _patch_line_count(patch: str) -> int:
    return sum(
        1
        for ln in patch.splitlines()
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++ ")
        and not ln.startswith("--- ")
    )


def _is_clean_python_patch(patch: str, max_patch_lines: int) -> bool:
    if not patch or not patch.strip():
        return False
    lines = _patch_line_count(patch)
    if lines == 0 or lines > max_patch_lines:
        return False
    # Require at least one modified .py file (supports both `diff --git` and plain `+++ b/...`)
    has_py = any(
        (ln.startswith("diff --git ") and ln.strip().endswith(".py"))
        or (ln.startswith("+++ ") and ln[4:].split("\t", 1)[0].strip().endswith(".py"))
        for ln in patch.splitlines()
    )
    return has_py


def _load_jsonl(path: Path) -> List[Dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def expand_swe_dataset(
    kaggle_tasks_jsonl: Optional[Path],
    output_jsonl: Path,
    extra_jsonl: Optional[Path] = None,
    hf_dataset: str = "princeton-nlp/SWE-bench_Lite",
    hf_split: str = "test",
    max_extra: int = 350,
    max_patch_lines: int = 100,
    exclude_repos: Optional[Set[str]] = None,
    seed: int = 42,
) -> Dict[str, int]:
    excluded = exclude_repos if exclude_repos is not None else set(DEFAULT_EXCLUDE_REPOS)
    seen_ids: Set[str] = set()
    seen_hashes: Set[str] = set()
    merged: List[Dict] = []

    def try_add(item: Dict, enforce_filter: bool = False) -> bool:
        patch = (item.get("patch") or "").strip()
        problem = (item.get("problem_statement") or "").strip()
        repo = str(item.get("repo") or "").strip()
        iid = str(item.get("instance_id") or "")
        if not patch or not problem:
            return False
        if enforce_filter:
            if repo in excluded:
                return False
            if not _is_clean_python_patch(patch, max_patch_lines=max_patch_lines):
                return False
        phash = hashlib.sha256(patch.encode("utf-8")).hexdigest()[:16]
        if (iid and iid in seen_ids) or phash in seen_hashes:
            return False
        if iid:
            seen_ids.add(iid)
        seen_hashes.add(phash)
        merged.append(
            {
                "instance_id": iid or f"task_{len(merged)}",
                "repo": repo,
                "problem_statement": problem,
                "hints_text": (item.get("hints_text") or "").strip(),
                "patch": patch,
            }
        )
        return True

    kaggle_count = 0
    if kaggle_tasks_jsonl and kaggle_tasks_jsonl.is_file():
        for rec in _load_jsonl(kaggle_tasks_jsonl):
            if try_add(rec, enforce_filter=False):
                kaggle_count += 1

    extra_candidates: List[Dict] = []
    if extra_jsonl and extra_jsonl.is_file():
        extra_candidates = _load_jsonl(extra_jsonl)
    elif max_extra > 0 and hf_dataset:
        try:
            from datasets import load_dataset

            print(f"📥 Fetching supplemental SWE tasks from HF '{hf_dataset}' ({hf_split})...")
            ds = load_dataset(hf_dataset, split=hf_split)
            extra_candidates = [dict(row) for row in ds]
        except Exception as exc:
            print(f"⚠️  Could not load '{hf_dataset}' ({exc}); falling back to Kaggle tasks only.")

    rng = random.Random(seed)
    rng.shuffle(extra_candidates)

    extra_added = 0
    for rec in extra_candidates:
        if extra_added >= max_extra:
            break
        if try_add(rec, enforce_filter=True):
            extra_added += 1

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in merged:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "kaggle_tasks": kaggle_count,
        "extra_tasks_added": extra_added,
        "total_tasks": len(merged),
    }
    print(
        f"✅ SWE SFT dataset written to '{output_jsonl}': "
        f"{stats['kaggle_tasks']} Kaggle + {stats['extra_tasks_added']} supplemental = {stats['total_tasks']} total tasks."
    )
    return stats


def parse_args():
    p = argparse.ArgumentParser(description="Expand Kaggle tasks.jsonl with filtered Python SWE-bench tasks")
    p.add_argument("--kaggle-tasks", default="", help="Path to competition tasks.jsonl")
    p.add_argument("--extra-jsonl", default="", help="Optional local supplemental JSONL instead of HF download")
    p.add_argument("--output", required=True, help="Output merged JSONL path")
    p.add_argument("--hf-dataset", default="princeton-nlp/SWE-bench_Lite")
    p.add_argument("--hf-split", default="test")
    p.add_argument("--max-extra", type=int, default=350)
    p.add_argument("--max-patch-lines", type=int, default=100)
    p.add_argument("--exclude-repos", default=",".join(sorted(DEFAULT_EXCLUDE_REPOS)))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    excl = {r.strip() for r in a.exclude_repos.split(",") if r.strip()}
    expand_swe_dataset(
        kaggle_tasks_jsonl=Path(a.kaggle_tasks) if a.kaggle_tasks else None,
        output_jsonl=Path(a.output),
        extra_jsonl=Path(a.extra_jsonl) if a.extra_jsonl else None,
        hf_dataset=a.hf_dataset,
        hf_split=a.hf_split,
        max_extra=a.max_extra,
        max_patch_lines=a.max_patch_lines,
        exclude_repos=excl,
        seed=a.seed,
    )
