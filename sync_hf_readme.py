#!/usr/bin/env python3
"""
Synchronize HF_MODEL_DATASET_CARD.md to README.md on Hugging Face Hub
=====================================================================
Safely uploads ONLY `README.md` to `Mohammed654/adaption_indic_agent_shield`
without modifying or overwriting any adapter weights (`adapter_model.safetensors`,
`adapter_config.json`, or tokenizer files), then verifies public HTTP 200 access.

Usage:
  export HF_TOKEN="<your_write_token>"   # never commit or echo token
  python3 sync_hf_readme.py --dry_run    # inspect local card & remote adapter files
  python3 sync_hf_readme.py              # upload README.md and verify live HTTPS
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

HF_REPO_ID = "Mohammed654/adaption_indic_agent_shield"
HF_REPO_URL = f"https://huggingface.co/{HF_REPO_ID}"
DEFAULT_CARD_PATH = Path("HF_MODEL_DATASET_CARD.md")
REQUIRED_REMOTE_FILES = ("adapter_config.json", "adapter_model.safetensors")


def verify_remote_adapter_files(repo_id: str) -> dict:
    """Confirm the remote HF repository is publicly accessible and contains PEFT adapter files."""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    with urllib.request.urlopen(api_url, timeout=20) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {resp.status} for {api_url}")
        meta = json.loads(resp.read().decode("utf-8"))

    siblings = {item.get("rfilename") for item in meta.get("siblings", []) if isinstance(item, dict)}
    missing = [f for f in REQUIRED_REMOTE_FILES if f not in siblings]
    if missing:
        raise RuntimeError(f"Remote repo {repo_id} missing expected PEFT files: {missing}")

    cfg_url = f"https://huggingface.co/{repo_id}/raw/main/adapter_config.json"
    with urllib.request.urlopen(cfg_url, timeout=20) as resp:
        adapter_cfg = json.loads(resp.read().decode("utf-8"))

    return {
        "repo_id": repo_id,
        "private": bool(meta.get("private")),
        "gated": bool(meta.get("gated")),
        "library_name": meta.get("library_name"),
        "base_model_name_or_path": adapter_cfg.get("base_model_name_or_path"),
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "lora_dropout": adapter_cfg.get("lora_dropout"),
        "verified_files": sorted(REQUIRED_REMOTE_FILES),
    }


def upload_readme(card_path: Path, repo_id: str) -> str:
    """Upload ONLY README.md to the target Hugging Face model repo using env token."""
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "Missing Hugging Face write token. Export HF_TOKEN in your shell (never commit it) "
            "or run `huggingface-cli login` before running sync_hf_readme.py."
        )

    commit_message = (
        "Sync verified IndicAgent-Shield model & benchmark card (Tesla T4 actual_gpu_evaluation, LoRA r=48, alpha=96)"
    )

    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        commit_info = api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
        return str(getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}"))
    except ImportError:
        import base64
        import urllib.error

        raw_bytes = card_path.read_bytes()
        ndjson_lines = [
            json.dumps(
                {
                    "key": "header",
                    "value": {
                        "summary": commit_message,
                        "description": "",
                    },
                }
            ),
            json.dumps(
                {
                    "key": "file",
                    "value": {
                        "content": base64.b64encode(raw_bytes).decode("ascii"),
                        "path": "README.md",
                        "encoding": "base64",
                    },
                }
            ),
        ]
        payload = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
        commit_url = f"https://huggingface.co/api/models/{repo_id}/commit/main"
        req = urllib.request.Request(
            commit_url,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/x-ndjson",
                "User-Agent": "IndicAgent-Shield-Sync/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Hugging Face Hub commit failed (HTTP {exc.code}): {err_body}") from None
        return str(resp_data.get("commitUrl") or f"https://huggingface.co/{repo_id}")


def verify_public_readme(repo_id: str) -> None:
    """Verify the synced remote README.md is publicly readable over HTTPS (HTTP 200)."""
    raw_url = f"https://huggingface.co/{repo_id}/raw/main/README.md"
    with urllib.request.urlopen(raw_url, timeout=20) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Public README check failed with HTTP {resp.status}")
        text = resp.read().decode("utf-8", errors="replace")
    if "IndicAgent-Shield" not in text or "Qwen/Qwen3.5-2B" not in text:
        raise RuntimeError("Remote README.md does not contain expected IndicAgent-Shield header.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synchronize HF_MODEL_DATASET_CARD.md to README.md on Hugging Face Hub."
    )
    parser.add_argument("--repo_id", type=str, default=HF_REPO_ID)
    parser.add_argument("--card_path", type=str, default=str(DEFAULT_CARD_PATH))
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify local card and remote adapter files without uploading.",
    )
    args = parser.parse_args()

    card_path = Path(args.card_path)
    if not card_path.is_file():
        raise FileNotFoundError(f"Local model card not found: {card_path}")

    card_text = card_path.read_text(encoding="utf-8")
    for required_token in ("Qwen/Qwen3.5-2B", "48", "96", "indicagent_bench.jsonl", args.repo_id):
        if required_token not in card_text:
            raise ValueError(f"{card_path} missing required verified string: {required_token}")

    remote_info = verify_remote_adapter_files(args.repo_id)
    print("[VERIFIED REMOTE ADAPTER]", json.dumps(remote_info, indent=2))
    print(f"[LOCAL CARD READY] {card_path} ({len(card_text)} bytes)")

    if args.dry_run:
        print("[DRY RUN] Skipping upload. Set HF_TOKEN and re-run without --dry_run to publish README.md.")
        return 0

    commit_url = upload_readme(card_path, args.repo_id)
    verify_public_readme(args.repo_id)
    print(f"[SYNCED & VERIFIED] Public README live at {HF_REPO_URL} (commit: {commit_url})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
