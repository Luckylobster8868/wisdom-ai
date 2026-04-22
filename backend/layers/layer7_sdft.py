"""SENTIENT AI v2 — Layer 7: SDFT Feedback Loop"""
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from typing import Optional
from backend.config import cfg
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.sdft")

@dataclass
class FeedbackRecord:
    response_id: str; rating: int; instruction: str; response: str
    domain: str; user_id: str; comment: Optional[str] = None; timestamp: str = ""
    def __post_init__(self):
        if not self.timestamp: self.timestamp = datetime.now(timezone.utc).isoformat()

@dataclass
class TrainingExample:
    instruction: str; input: str; output: str
    source: str = "user_feedback"; quality: str = "positive"
    rating: int = 5; domain: str = "general"; timestamp: str = ""
    def to_dict(self): return asdict(self)

class FeedbackCollector:
    def __init__(self):
        self.sdft_dir = Path("./data/sdft")
        self.sdft_dir.mkdir(parents=True, exist_ok=True)
        self.positive_queue   = self.sdft_dir / "positive_queue.jsonl"
        self.negative_queue   = self.sdft_dir / "negative_queue.jsonl"
        self.feedback_archive = self.sdft_dir / "all_feedback.jsonl"
        self._pos_count = self._count(self.positive_queue)
        self._neg_count = self._count(self.negative_queue)
        logger.info("SDFT ready", extra={"positive": self._pos_count, "negative": self._neg_count})

    def add(self, feedback: FeedbackRecord) -> dict:
        self._archive(feedback)
        if len(feedback.instruction.split()) < 3:
            return {"queued": False, "quality": "low_quality", "reason": "Too short"}
        if len(feedback.response.split()) < 8:
            return {"queued": False, "quality": "low_quality", "reason": "Response too short"}
        ex = TrainingExample(instruction=feedback.instruction, input="",
                             output=feedback.response, source="user_feedback",
                             quality="positive" if feedback.rating >= 4 else "negative",
                             rating=feedback.rating, domain=feedback.domain)
        if feedback.rating >= 4:
            self._append(self.positive_queue, ex.to_dict())
            self._pos_count += 1
            metrics.increment("sdft_positive_examples")
            self._check_trigger()
            return {"queued": True, "quality": "positive", "reason": "Queued for training."}
        elif feedback.rating <= 2:
            self._append(self.negative_queue, ex.to_dict())
            self._neg_count += 1
            return {"queued": True, "quality": "negative", "reason": "Queued as DPO example."}
        return {"queued": False, "quality": "neutral", "reason": "Neutral rating — not queued."}

    def get_stats(self) -> dict:
        return {"positive_queue_size": self._pos_count, "negative_queue_size": self._neg_count,
                "training_threshold": cfg.pipeline.training_threshold,
                "ready_for_training": self._pos_count >= cfg.pipeline.training_threshold,
                "progress_pct": round(self._pos_count / cfg.pipeline.training_threshold * 100, 1)}

    def _check_trigger(self):
        if self._pos_count >= cfg.pipeline.training_threshold:
            trigger = Path("./data/pipeline_queue/TRIGGER_TRAINING")
            trigger.parent.mkdir(parents=True, exist_ok=True)
            trigger.write_text(str(self.positive_queue))
            logger.info("SDFT training threshold reached — trigger written")

    def _append(self, filepath: Path, data: dict):
        try:
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
        except Exception as e: logger.error(f"Write error: {e}")

    def _archive(self, fb: FeedbackRecord):
        self._append(self.feedback_archive, {"response_id": fb.response_id,
            "rating": fb.rating, "domain": fb.domain, "user_id": fb.user_id,
            "comment": fb.comment, "timestamp": fb.timestamp,
            "instruction_preview": fb.instruction[:100]})

    def _count(self, filepath: Path) -> int:
        if not filepath.exists(): return 0
        try:
            with open(filepath) as f: return sum(1 for l in f if l.strip())
        except Exception: return 0
