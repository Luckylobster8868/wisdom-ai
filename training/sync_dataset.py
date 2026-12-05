"""
WISDOM — Teacher-Student & Pipeline Dataset Consolidator
=========================================================
Normalizes WISDOM's runtime training queues into the exact Alpaca JSONL files
consumed by `training/kaggle_train.py`, screens them via TrainingDataGuard,
deduplicates, and optionally uploads them to HF_DATA_REPO.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from monitoring.logger import get_logger
from security.guard import TrainingDataGuard

logger = get_logger("wisdom.training.sync_dataset")

_DEFAULT_OUT_DIR = Path("./data/kaggle_export")


def normalize_record(raw: dict[str, Any], default_source: str = "teacher_student") -> Optional[dict[str, Any]]:
    """Convert Alpaca, refinement_pairs, or OpenAI messages records into Alpaca format."""
    if not isinstance(raw, dict):
        return None

    instruction = ""
    inp = str(raw.get("input", "") or "").strip()
    output = ""

    if "instruction" in raw and ("output" in raw or "refined_output" in raw):
        instruction = str(raw.get("instruction", "") or "").strip()
        output = str(raw.get("output") or raw.get("refined_output") or "").strip()
    elif isinstance(raw.get("messages"), list):
        msgs = raw["messages"]
        user_parts = [str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        asst_parts = [str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        instruction = "\n".join(p for p in user_parts if p).strip()
        output = "\n".join(p for p in asst_parts if p).strip()
    elif "prompt" in raw and "completion" in raw:
        instruction = str(raw.get("prompt", "") or "").strip()
        output = str(raw.get("completion", "") or "").strip()

    if not instruction or not output:
        return None

    quality = raw.get("quality", 7.5)
    if isinstance(quality, str):
        quality = 8.0 if quality.lower() == "positive" else 3.0
    else:
        quality = float(quality)
        if 0.0 <= quality <= 1.0:
            quality = round(quality * 10.0, 2)

    return {
        "instruction": instruction[:2000],
        "input": inp[:1000],
        "output": output[:3000],
        "source": str(raw.get("source") or default_source),
        "quality": quality,
        "domain": str(raw.get("domain") or "general"),
        "timestamp": str(raw.get("timestamp") or ""),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def sync_local_datasets(
    *,
    data_root: Path = Path("./data"),
    out_dir: Path = _DEFAULT_OUT_DIR,
) -> dict[str, int]:
    """
    Consolidate local WISDOM queues into Alpaca JSONL files ready for Kaggle.
    Returns counts written per output filename.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = TrainingDataGuard()

    source_groups: dict[str, list[tuple[Path, str]]] = {
        "teacher_queue.jsonl": [
            (data_root / "teacher_student" / "teacher_queue.jsonl", "teacher_student"),
            (data_root / "refinement_training" / "refinement_pairs.jsonl", "refinement_pair"),
        ],
        "agent_training.jsonl": [
            (data_root / "agent_learning" / "agent_training.jsonl", "agent_learning"),
        ],
        "positive_queue.jsonl": [
            (data_root / "sdft" / "positive_queue.jsonl", "user_feedback"),
        ],
        "training_batch.jsonl": [
            (data_root / "pipeline_queue" / "training_queue.jsonl", "auto_learner"),
            (data_root / "pipeline_queue" / "training_batch.jsonl", "pipeline"),
        ],
    }

    counts: dict[str, int] = {}
    for target_name, inputs in source_groups.items():
        seen: set[str] = set()
        cleaned: list[dict[str, Any]] = []
        for path, default_src in inputs:
            for raw in _read_jsonl(path):
                norm = normalize_record(raw, default_source=default_src)
                if not norm:
                    continue
                if not guard.screen_example(norm["instruction"], norm["output"]).safe:
                    continue
                dedup_key = hashlib.sha256(
                    (norm["instruction"][:120] + "|" + norm["output"][:120]).lower().encode("utf-8")
                ).hexdigest()
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                cleaned.append(norm)

        target_path = out_dir / target_name
        with open(target_path, "w", encoding="utf-8") as f:
            for item in cleaned:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        counts[target_name] = len(cleaned)

    logger.info("Consolidated training datasets", extra={"counts": counts})
    return counts


def upload_synced_datasets(
    out_dir: Path = _DEFAULT_OUT_DIR,
    hf_token: Optional[str] = None,
    hf_data_repo: Optional[str] = None,
) -> list[str]:
    """Upload non-empty consolidated JSONL files to HuggingFace dataset repo."""
    token = (hf_token or os.getenv("HF_TOKEN", "")).strip()
    repo = (hf_data_repo or os.getenv("HF_DATA_REPO", "")).strip()
    if not token or not repo:
        return []

    import httpx
    uploaded: list[str] = []
    for jsonl in sorted(out_dir.glob("*.jsonl")):
        if jsonl.stat().st_size == 0:
            continue
        try:
            resp = httpx.put(
                f"https://huggingface.co/api/datasets/{repo}/upload/data/{jsonl.name}",
                headers={"Authorization": f"Bearer {token}"},
                content=jsonl.read_bytes(),
                timeout=60.0,
            )
            if resp.status_code in (200, 201):
                uploaded.append(jsonl.name)
        except Exception as e:
            logger.warning(f"Failed uploading {jsonl.name} to {repo}: {e}")
    return uploaded


if __name__ == "__main__":
    summary = sync_local_datasets()
    print("Synced:", summary)
    up = upload_synced_datasets()
    if up:
        print("Uploaded to HF:", up)
