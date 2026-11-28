---
name: swe_triage
description: Fast workspace triage, symbol search, and pre-submission patch hygiene checks inside /workspace.
---

# SWE Triage Skill

Use `scripts/triage_repo.py` when you want a single low-budget command to inspect repository layout, grep for a symbol across Python source files (excluding tests/caches), or verify patch hygiene before calling `submit_patch()`.

## Commands
- **Check clean patch hygiene before `submit_patch()`**:
  Run `triage_repo.py` with `--check-patch` to verify no untracked files, test files, or `pytest.ini`/`conftest.py` edits exist in `/workspace`.
- **Locate symbol definitions quickly**:
  Run `triage_repo.py` with `--find <symbol>` to find `def`/`class` definitions and references across non-test `.py` files with exact line numbers.
