#!/usr/bin/env python3
"""
Fast zero-noise workspace triage & pre-submission hygiene check for /workspace.
Executed inside the competition Docker container via ADK run_skill_script.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

PROTECTED_BASENAMES = {
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pyproject.toml",
    "tox.ini",
    "setup.cfg",
    "sitecustomize.py",
    "usercustomize.py",
    "_swegemma_stubs.py",
}


def is_protected(path_str: str) -> bool:
    p = Path(path_str)
    if p.name in PROTECTED_BASENAMES or p.suffix == ".pth":
        return True
    parts = set(p.parts)
    if p.suffix == ".py" and (
        p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or bool(parts & {"tests", "test", "testing"})
    ):
        return True
    return False


def find_symbol(root: Path, symbol: str, max_hits: int = 40):
    pattern = re.compile(re.escape(symbol))
    defs, refs = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if not d.startswith(".") and d not in {"__pycache__", "build", "dist", "node_modules"}
        ]
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            full = Path(dirpath) / fn
            rel = str(full.relative_to(root))
            try:
                lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines, 1):
                if pattern.search(line):
                    entry = f"{rel}:{idx}: {line.strip()[:120]}"
                    if re.search(rf"\b(def|class)\s+{re.escape(symbol)}\b", line):
                        defs.append(entry)
                    elif not is_protected(rel):
                        refs.append(entry)
    print(f"=== Definitions for '{symbol}' ({len(defs)}) ===")
    for d in defs[:max_hits]:
        print(" ", d)
    print(f"=== Source References ({len(refs)}) ===")
    for r in refs[:max_hits]:
        print(" ", r)


def check_patch_hygiene(root: Path):
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    untracked = []
    protected_touched = []
    clean_edits = []
    for ln in lines:
        code = ln[:2]
        path_str = ln[3:].strip()
        if code == "??":
            untracked.append(path_str)
        elif is_protected(path_str):
            protected_touched.append(path_str)
        else:
            clean_edits.append(path_str)

    print("=== Pre-Submission Patch Hygiene ===")
    print(f"Clean library edits ({len(clean_edits)}): {clean_edits}")
    if untracked:
        print(f"WARNING - Untracked files in /workspace (move to /tmp or delete!): {untracked}")
    if protected_touched:
        print(f"WARNING - Protected test/config files modified (will be stripped!): {protected_touched}")
    if not clean_edits:
        print("WARNING - No library source edits detected yet!")
    elif not untracked and not protected_touched:
        print("OK - Workspace is clean and ready for submit_patch().")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/workspace")
    p.add_argument("--find", default="", help="Symbol name to locate")
    p.add_argument("--check-patch", action="store_true", help="Check git status for patch hygiene")
    args = p.parse_args()

    root = Path(args.root)
    if not root.exists():
        root = Path.cwd()
    if args.find:
        find_symbol(root, args.find)
    if args.check_patch or not args.find:
        check_patch_hygiene(root)


if __name__ == "__main__":
    main()
