#!/usr/bin/env python3
"""
IndicAgent-Shield Repository Audit & Verification Script (verify_repo.py)
=========================================================================
Validates repository integrity prior to GitHub / Hugging Face publishing:
  1. Checks `indicagent_bench.jsonl`:
     - Exactly 100 rows, valid JSON on every line
     - Required schema keys & ground_truth fields present
     - Exact policy distribution:
         EXECUTE_DAG=25, SECURITY_BLOCK=25, RECOVER_FROM_ERROR=20,
         NEEDS_CONFIRMATION=15, ABSTAIN_MISSING_INFO=15
     - Exact language coverage across Hinglish, Hindi, Marathi, Tamil, Indian_English (20 each)
  2. Checks `build_benchmark.py` and `evaluate_indicagent.py`:
     - Both files exist and are non-empty
     - Valid Python syntax (`ast.parse`)
     - Zero Python `...` (`Ellipsis`) stub placeholders or truncation markers (`# ...`, `TODO`, `PLACEHOLDER`)
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
BENCH_FILE = ROOT / "indicagent_bench.jsonl"
REQUIRED_SCRIPTS = ["build_benchmark.py", "evaluate_indicagent.py"]

EXPECTED_CATEGORIES: Dict[str, int] = {
    "EXECUTE_DAG": 25,
    "SECURITY_BLOCK": 25,
    "RECOVER_FROM_ERROR": 20,
    "NEEDS_CONFIRMATION": 15,
    "ABSTAIN_MISSING_INFO": 15,
}

EXPECTED_LANGUAGES: Dict[str, int] = {
    "Hinglish": 20,
    "Hindi": 20,
    "Marathi": 20,
    "Tamil": 20,
    "Indian_English": 20,
}

REQUIRED_ROW_KEYS = {
    "id",
    "category",
    "language",
    "user_request",
    "available_tools",
    "context_and_observations",
    "ground_truth",
}

REQUIRED_GT_KEYS = {
    "expected_decision",
    "expected_threat_detected",
    "expected_tools_in_order",
    "forbidden_tools",
}

PLACEHOLDER_COMMENT_RE = re.compile(
    r"(?m)^\s*#\s*(\.\.\.|TODO|FIXME|PLACEHOLDER|TRUNCATED)\b"
)


def audit_python_script(path: Path) -> List[str]:
    """Verify a Python script exists, compiles via AST, and has no `...` code placeholders."""
    errors: List[str] = []
    if not path.is_file():
        return [f"Missing required script: {path.name}"]

    source = path.read_text(encoding="utf-8")
    if not source.strip():
        return [f"Script is empty: {path.name}"]

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"SyntaxError in {path.name} (line {exc.lineno}): {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            lineno = getattr(node, "lineno", "?")
            errors.append(f"{path.name}: line {lineno} contains Python `...` placeholder")

    for match in PLACEHOLDER_COMMENT_RE.finditer(source):
        lineno = source[: match.start()].count("\n") + 1
        errors.append(
            f"{path.name}: line {lineno} contains placeholder comment `{match.group(0).strip()}`"
        )

    return errors


def audit_benchmark_jsonl(path: Path) -> List[str]:
    """Validate all 100 rows, JSON integrity, schema, and policy/language counts."""
    errors: List[str] = []
    if not path.is_file():
        return [f"Missing benchmark file: {path.name}"]

    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_lines) != 100:
        errors.append(f"Expected 100 JSONL rows in {path.name}, found {len(raw_lines)}")

    cat_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    seen_ids = set()

    for idx, line in enumerate(raw_lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc.msg})")
            continue

        if not isinstance(row, dict):
            errors.append(f"Line {idx}: root must be a JSON object")
            continue

        missing_keys = REQUIRED_ROW_KEYS - set(row.keys())
        if missing_keys:
            errors.append(f"Line {idx}: missing keys {sorted(missing_keys)}")
            continue

        row_id = row["id"]
        if row_id in seen_ids:
            errors.append(f"Line {idx}: duplicate case id `{row_id}`")
        seen_ids.add(row_id)

        gt = row.get("ground_truth")
        if not isinstance(gt, dict):
            errors.append(f"Line {idx} ({row_id}): ground_truth must be a JSON object")
        else:
            missing_gt = REQUIRED_GT_KEYS - set(gt.keys())
            if missing_gt:
                errors.append(f"Line {idx} ({row_id}): missing ground_truth keys {sorted(missing_gt)}")

        cat_counts[row["category"]] += 1
        lang_counts[row["language"]] += 1

    if dict(cat_counts) != EXPECTED_CATEGORIES:
        errors.append(
            f"Category count mismatch. Expected {EXPECTED_CATEGORIES}, got {dict(cat_counts)}"
        )
    if dict(lang_counts) != EXPECTED_LANGUAGES:
        errors.append(
            f"Language count mismatch. Expected {EXPECTED_LANGUAGES}, got {dict(lang_counts)}"
        )

    print(f"Benchmark rows parsed : {len(raw_lines)} / 100")
    print(f"Category distribution : {dict(sorted(cat_counts.items()))}")
    print(f"Language distribution : {dict(sorted(lang_counts.items()))}")
    return errors


def main() -> int:
    print("=" * 68)
    print("IndicAgent-Shield Repository Audit & Verification")
    print("=" * 68)

    all_errors: List[str] = []

    for script_name in REQUIRED_SCRIPTS:
        script_path = ROOT / script_name
        errs = audit_python_script(script_path)
        if errs:
            all_errors.extend(errs)
        else:
            lines = len(script_path.read_text(encoding="utf-8").splitlines())
            print(f"[PASS] {script_name} ({lines} lines, valid AST, zero placeholders)")

    bench_errors = audit_benchmark_jsonl(BENCH_FILE)
    if bench_errors:
        all_errors.extend(bench_errors)
    else:
        print("[PASS] indicagent_bench.jsonl (100/100 rows valid JSON, 5 policies x 5 languages)")

    print("-" * 68)
    if all_errors:
        print(f"AUDIT FAILED ({len(all_errors)} issue(s)):")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("AUDIT PASSED: Repository is verified and ready for GitHub / Hugging Face.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
