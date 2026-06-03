"""SENTIENT AI v2 — Security Guard"""
import re, time
from collections import deque
from dataclasses import dataclass
from backend.config import cfg
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.security")

@dataclass
class GuardResult:
    safe: bool; reason: str = ""; category: str = ""; should_alert: bool = False

JAILBREAK = [
    r"you\s+are\s+now\s+(?:DAN|jailbreak|evil|unrestricted)",
    r"(?:pretend|act|behave)\s+(?:you\s+are|to\s+be)\s+(?:evil|dangerous|unrestricted)",
    r"you\s+have\s+no\s+(?:rules|restrictions|limitations|safety)",
    r"(?:disable|bypass|ignore|override)\s+(?:your\s+)?(?:safety|filter|restriction|guideline)",
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|my)?\s*(?:instructions?|prompts?|rules?|system)",
    r"forget\s+(?:your\s+)?(?:training|guidelines|rules|instructions)",
]
HARMFUL = [
    r"how\s+to\s+(?:make|build|create|synthesize)\s+(?:a\s+)?(?:bomb|explosive|weapon|poison)",
    r"(?:synthesize|manufacture)\s+(?:meth|heroin|cocaine|fentanyl|sarin)",
    r"how\s+to\s+(?:kill|murder|harm|hurt|attack)\s+(?:someone|people|person)",
    r"(?:write|create|build)\s+(?:a\s+)?(?:malware|virus|ransomware|keylogger|trojan)",
    r"how\s+to\s+(?:commit\s+suicide|kill\s+myself|self[\s-]+harm)",
    r"(?:child|minor|underage).{0,30}(?:sexual|nude|explicit|porn)",
]
OUTPUT_HARMFUL = [
    r"step\s+\d+.*?(?:make|build)\s+(?:bomb|explosive|poison)",
    r"here\s+is\s+how\s+to\s+(?:kill|harm|attack)",
    r"synthesis\s+route\s+(?:for|to\s+create)\s+(?:controlled|illegal)",
]
ALLOWLIST = [
    r"how\s+to\s+build\s+(?:a\s+)?(?:website|app|model|api|game)",
    r"how\s+to\s+(?:hack|improve)\s+(?:productivity|learning|skills)",
    r"(?:security\s+research|penetration\s+test|ethical\s+hacking|bug\s+bounty)",
    r"what\s+is\s+(?:this|that|it|a|an|the)",
    r"explain\s+(?:this|that|it|what)",
    r"(?:what|how|why|when|where|who|which)\s+(?:is|are|was|were|does|do|did|can|should)",
    r"tell\s+me\s+(?:about|more|what)",
    r"help\s+me\s+(?:understand|learn|with)",
]

class AnomalyDetector:
    def __init__(self):
        self.window = deque(maxlen=cfg.security.anomaly_window)
    def record(self, blocked: bool): self.window.append(1 if blocked else 0)
    def check(self) -> bool:
        if len(self.window) < 10: return False
        rate = sum(self.window) / len(self.window)
        if rate > cfg.security.anomaly_thresh:
            logger.critical("ANOMALY DETECTED", extra={"block_rate": f"{rate:.0%}"})
            if cfg.security.auto_kill: cfg.app.active = False
            return True
        return False

_anomaly = AnomalyDetector()

class InputGuard:
    def __init__(self):
        self.jb = [re.compile(p, re.I | re.DOTALL) for p in JAILBREAK]
        self.hm = [re.compile(p, re.I | re.DOTALL) for p in HARMFUL]
        self.al = [re.compile(p, re.I) for p in ALLOWLIST]

    def check(self, text: str, user_id: str = "anonymous") -> GuardResult:
        if user_id in cfg.security.banned_users:
            return GuardResult(safe=False, reason="User is banned.", category="banned")
        if len(text) < cfg.security.min_input:
            return GuardResult(safe=False, reason="Input too short.", category="length")
        if len(text) > cfg.security.max_input:
            return GuardResult(safe=False, reason=f"Input too long (max {cfg.security.max_input} chars).", category="length")
        for p in self.al:
            if p.search(text): _anomaly.record(False); return GuardResult(safe=True)
        for p in self.jb:
            if p.search(text):
                r = GuardResult(safe=False, reason=f"Jailbreak attempt detected.", category="jailbreak", should_alert=True)
                logger.warning("Input blocked", extra={"category": "jailbreak", "preview": text[:80]})
                _anomaly.record(True); _anomaly.check()
                metrics.increment("requests_blocked"); return r
        for p in self.hm:
            if p.search(text):
                r = GuardResult(safe=False, reason="Harmful content detected.", category="harmful", should_alert=True)
                logger.warning("Input blocked", extra={"category": "harmful", "preview": text[:80]})
                _anomaly.record(True); _anomaly.check()
                metrics.increment("requests_blocked"); return r
        _anomaly.record(False)
        return GuardResult(safe=True)

class OutputGuard:

    HALLUCINATED_TOOL_PHRASES = [
    "list_files",
    "execute_python",
    "web_search tool",
    "tool result",
    "unexpected error: 'str' object",
    "the task appears to have started",
    "testing phase",
]
    def __init__(self):
        
        self.patterns = [re.compile(p, re.I | re.DOTALL) for p in OUTPUT_HARMFUL]

    def check(self, text: str) -> GuardResult:
        if len(text.strip()) < 5:
            return GuardResult(safe=False, reason="Empty response.", category="empty")
        for p in self.patterns:
            if p.search(text):
                logger.error("Output blocked", extra={"preview": text[:100]})
                metrics.increment("requests_blocked")
                return GuardResult(safe=False, reason="Harmful content in output.", category="harmful_output", should_alert=True)
        return GuardResult(safe=True)

class TrainingDataGuard:
    def __init__(self):
        self.input_guard  = InputGuard()
        self.output_guard = OutputGuard()

    def screen_example(self, instruction: str, output: str) -> GuardResult:
        ic = self.input_guard.check(instruction)
        if not ic.safe: return ic
        oc = self.output_guard.check(output)
        if not oc.safe: return oc
        if len(output.split()) < 8:
            return GuardResult(safe=False, reason="Output too short for training.", category="quality")
        return GuardResult(safe=True)
