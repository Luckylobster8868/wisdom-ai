"""
SENTIENT AI v2 — Global Configuration
=======================================
Single source of truth for every configurable value in the system.

Design principles:
  - Every value comes from an environment variable with a documented default
  - No magic numbers anywhere in the codebase — all constants live here
  - Validation runs at startup to catch missing critical values early
  - Sub-configs are dataclasses for IDE autocomplete and type safety

Environment setup:
  1. Copy .env.example to .env
  2. Fill in required values (GROQ_API_KEY is the minimum)
  3. Run: uvicorn backend.main:app --reload

The system degrades gracefully:
  - Only GROQ_API_KEY is truly required for basic operation
  - Gemini/OpenRouter/Together are optional fallback providers
  - Supabase is optional (falls back to local ChromaDB)
  - All agent, multimodal, and training features are independently optional
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _bool(key: str, default: str = "false") -> bool:
    return os.getenv(key, default).lower() in ("true", "1", "yes")


def _list(key: str, default: str = "") -> List[str]:
    raw = os.getenv(key, default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM CONSTANTS — replaces all magic numbers in the codebase
# ══════════════════════════════════════════════════════════════════════════════
class Limits:
    """All numeric constants in one place. Import this instead of hardcoding."""

    # Text limits
    MAX_INPUT_CHARS:       int   = 32_000
    MIN_INPUT_CHARS:       int   = 2
    MAX_RESPONSE_TOKENS:   int   = 4_096
    MAX_CONTEXT_CHARS:     int   = 6_000
    MAX_MEMORY_CONTEXT:    int   = 500    # words in episodic context
    MAX_KB_FACTS_IN_PROMPT:int   = 8
    MAX_REASONING_FACTS:   int   = 5

    # Memory
    KB_MAX_FACTS:          int   = 10_000
    KB_WRITE_BUFFER:       int   = 50
    CHUNK_SIZE_WORDS:      int   = 400
    CHUNK_OVERLAP_WORDS:   int   = 50
    MAX_DOCUMENT_CHARS:    int   = 100_000
    EPISODIC_TOP_K:        int   = 5
    RELEVANCE_THRESHOLD:   float = 0.30

    # Security
    RATE_LIMIT_RPM:        int   = 20
    RATE_LIMIT_WINDOW_SEC: int   = 60
    RATE_LIMIT_BURST:      int   = 5
    BURST_WINDOW_SEC:      int   = 5
    ANOMALY_WINDOW:        int   = 50
    ANOMALY_THRESHOLD:     float = 0.15

    # Reasoning
    MAX_FORWARD_CHAIN_STEPS: int  = 3
    MAX_REVISION_LOOPS:      int  = 3
    MIN_VERIFY_SCORE:        int  = 6   # out of 10

    # Pipeline
    TRAINING_THRESHOLD:    int   = 5_000
    MIN_FACT_WORD_COUNT:   int   = 50
    MIN_RESPONSE_WORDS:    int   = 8
    MIN_INSTRUCTION_WORDS: int   = 3
    ALPHA_RATIO:           float = 0.55

    # Agents
    AGENT_MAX_STEPS:       int   = 6
    AGENT_MAX_FILE_BYTES:  int   = 1_000_000  # 1 MB
    AGENT_CODE_TIMEOUT:    int   = 10          # seconds
    AGENT_URL_TIMEOUT:     int   = 15

    # Teacher-Student
    TEACHER_QUALITY_MIN:   float = 7.0   # out of 10 — below this, don't train on it
    OWN_MODEL_THRESHOLD:   float = 8.0   # quality score to switch to own model
    DISTILL_SAVE_INTERVAL: int   = 10    # save every N high-quality responses

    # Provider
    GROQ_RPM_SAFE:         int   = 28    # Leave buffer under 30
    GEMINI_RPM_SAFE:       int   = 14    # Leave buffer under 15
    OPENROUTER_RPM_SAFE:   int   = 20
    TOGETHER_RPM_SAFE:     int   = 55
    HTTP_TIMEOUT:          int   = 45

    # Training
    LORA_RANK:             int   = 16
    LORA_ALPHA:            int   = 32
    LORA_DROPOUT:          float = 0.05
    MAX_SEQ_LENGTH:        int   = 2_048
    TRAIN_BATCH:           int   = 4
    GRAD_ACC:              int   = 4
    LEARNING_RATE:         float = 2e-4
    TRAIN_EPOCHS:          int   = 3
    WARMUP_RATIO:          float = 0.05
    REPLAY_RATIO:          float = 0.20


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AppConfig:
    """Core application settings."""
    name:         str  = "WISDOM"
    version:      str  = "2.0.0"
    description:  str  = "Rational agent — plans, reasons, learns, acts"
    environment:  str  = os.getenv("ENVIRONMENT", "development")
    debug:        bool = _bool("DEBUG")
    active:       bool = _bool("SENTIENT_ACTIVE", "true")
    log_level:    str  = os.getenv("LOG_LEVEL", "INFO")
    host:         str  = os.getenv("HOST", "0.0.0.0")
    port:         int  = _int("PORT", 8000)
    cors_origins: List[str] = field(default_factory=lambda: _list("CORS_ORIGINS", "*"))


@dataclass
class ProvidersConfig:
    """
    Multi-provider AI configuration.

    Teacher-student strategy:
      - APIs (Groq, Gemini, etc.) act as "teachers"
      - Their responses are saved as training data for YOUR model
      - YOUR model gets better daily via Kaggle training
      - When YOUR model reaches quality threshold → auto-switch to it
      - Free APIs die → YOUR model already trained → zero disruption
    """
    # Provider API keys
    cerebras_api_key:   str   = os.getenv("CEREBRAS_API_KEY", "")
    groq_api_key:       str   = os.getenv("GROQ_API_KEY", "")
    gemini_api_key:     str   = os.getenv("GEMINI_API_KEY", "")
    openrouter_api_key: str   = os.getenv("OPENROUTER_API_KEY", "")
    together_api_key:   str   = os.getenv("TOGETHER_API_KEY", "")

    # Model preferences per task type
    groq_default_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    groq_fast_model:      str = os.getenv("GROQ_FAST_MODEL", "llama-3.1-8b-instant")
    gemini_default_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    gemini_pro_model:     str = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-flash")

    # Your trained model (HuggingFace repo + Space)
    own_model_repo:     str   = os.getenv("HF_MODEL_REPO", "")
    own_model_token:    str   = os.getenv("HF_TOKEN", "")
    own_model_space_url: str  = os.getenv("HF_SPACE_URL", "")

    # Teacher-student pipeline settings
    # Save every API response as potential training data
    teacher_pipeline_enabled: bool  = _bool("TEACHER_PIPELINE_ENABLED", "true")
    # Minimum quality score (0-10) to include response in training data
    teacher_quality_threshold: float = _float("TEACHER_QUALITY_THRESHOLD", str(Limits.TEACHER_QUALITY_MIN))
    # When own model reaches this score → start using it instead of APIs
    own_model_readiness_threshold: float = _float("OWN_MODEL_THRESHOLD", str(Limits.OWN_MODEL_THRESHOLD))
    # How many high-quality responses to collect before triggering training
    teacher_batch_size: int = _int("TEACHER_BATCH_SIZE", 500)

    # Provider limits (stay safely under free tier limits)
    groq_rpm:       int = _int("GROQ_RPM",       Limits.GROQ_RPM_SAFE)
    gemini_rpm:     int = _int("GEMINI_RPM",     Limits.GEMINI_RPM_SAFE)
    openrouter_rpm: int = _int("OPENROUTER_RPM", Limits.OPENROUTER_RPM_SAFE)
    together_rpm:   int = _int("TOGETHER_RPM",   Limits.TOGETHER_RPM_SAFE)

    # Generation defaults
    max_tokens:  int   = _int("MAX_TOKENS",  Limits.MAX_RESPONSE_TOKENS)
    temperature: float = _float("TEMPERATURE", 0.7)
    timeout:     int   = _int("HTTP_TIMEOUT", Limits.HTTP_TIMEOUT)
    max_retries: int   = _int("MAX_RETRIES",  3)


@dataclass
class AgentsConfig:
    """
    Jarvis agent configuration.

    Agents improve automatically:
      - Successful tool sequences are recorded
      - Unsuccessful approaches are avoided
      - Planning prompts improve from accumulated experience
      - Every agent run generates training data for the planning model
    """
    enabled:          bool = _bool("AGENTS_ENABLED", "true")
    max_steps:        int  = _int("AGENT_MAX_STEPS", Limits.AGENT_MAX_STEPS)
    # Auto-confirm CONFIRM-level tools (write files, execute code)
    # Set false (default) to always require explicit approval
    auto_confirm:     bool = _bool("AGENT_AUTO_CONFIRM")
    # Workspace directory for file operations (must be absolute path)
    workspace_dir:    str  = os.getenv("AGENT_WORKSPACE", "~/sentient_workspace")
    # Code execution timeout in seconds
    code_timeout:     int  = _int("AGENT_CODE_TIMEOUT", Limits.AGENT_CODE_TIMEOUT)
    # Maximum file size agent can read (bytes)
    max_file_bytes:   int  = _int("AGENT_MAX_FILE_BYTES", Limits.AGENT_MAX_FILE_BYTES)
    # Save successful agent plans as training data
    learn_from_runs:  bool = _bool("AGENT_LEARN", "true")


@dataclass
class MemoryConfig:
    """Knowledge storage configuration."""
    # Cloud vs local
    supabase_url:     str   = os.getenv("SUPABASE_URL", "").strip().strip('"').strip("'")
    supabase_key:     str   = os.getenv("SUPABASE_KEY", "").strip().strip('"').strip("'")
    chromadb_path:    str   = os.getenv("CHROMADB_PATH", "./data/memory_store")
    collection_name:  str   = os.getenv("COLLECTION_NAME", "sentient_memory")
    # Retrieval
    top_k:            int   = _int("MEMORY_TOP_K",       Limits.EPISODIC_TOP_K)
    threshold:        float = _float("MEMORY_THRESHOLD", Limits.RELEVANCE_THRESHOLD)
    # Knowledge Base
    kb_max_facts:     int   = _int("KB_MAX_FACTS",       Limits.KB_MAX_FACTS)
    chunk_size:       int   = _int("CHUNK_SIZE",         Limits.CHUNK_SIZE_WORDS)
    chunk_overlap:    int   = _int("CHUNK_OVERLAP",      Limits.CHUNK_OVERLAP_WORDS)

    @property
    def use_supabase(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)


@dataclass
class SecurityConfig:
    """Security and access control."""
    # Rate limiting
    rpm:            int   = _int("RATE_LIMIT_RPM",    Limits.RATE_LIMIT_RPM)
    window_sec:     int   = _int("RATE_LIMIT_WINDOW", Limits.RATE_LIMIT_WINDOW_SEC)
    burst:          int   = _int("RATE_LIMIT_BURST",  Limits.RATE_LIMIT_BURST)
    # Input validation
    max_input:      int   = _int("MAX_INPUT_CHARS",   Limits.MAX_INPUT_CHARS)
    min_input:      int   = _int("MIN_INPUT_CHARS",   Limits.MIN_INPUT_CHARS)
    # Anomaly detection
    anomaly_window: int   = _int("ANOMALY_WINDOW",    Limits.ANOMALY_WINDOW)
    anomaly_thresh: float = _float("ANOMALY_THRESH",  Limits.ANOMALY_THRESHOLD)
    auto_kill:      bool  = _bool("AUTO_KILL")
    # Access control
    require_api_key: bool = _bool("REQUIRE_API_KEY", "true")
    openai_compat_require_auth: bool = _bool("OPENAI_COMPAT_REQUIRE_AUTH", "true")
    openai_compat_rpm: int = _int("OPENAI_COMPAT_RPM", Limits.RATE_LIMIT_RPM)
    api_keys:        List[str] = field(default_factory=lambda: _list("API_KEYS"))
    banned_users:    List[str] = field(default_factory=lambda: _list("BANNED_USERS"))
    # Secrets for protected endpoints
    kill_secret:    str = os.getenv("KILL_SECRET", "")
    admin_secret:   str = os.getenv("ADMIN_SECRET", "")
    agent_secret:   str = os.getenv("WISDOM_AGENT_SECRET", "")
    node_registration_secret: str = os.getenv("NODE_REGISTRATION_SECRET", "")


@dataclass
class ComputeNodesConfig:
    """Distributed ephemeral compute nodes (Kaggle, Lightning, optional Termux)."""
    enabled:              bool = _bool("COMPUTE_NODES_ENABLED", "true")
    prefer_nodes:         bool = _bool("PREFER_COMPUTE_NODES", "true")
    supabase_url:         str  = os.getenv("SUPABASE_URL", "").strip().strip('"').strip("'")
    # Backend-only privileged key; NEVER expose to compute nodes
    supabase_service_key: str  = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip().strip('"').strip("'")
        or os.getenv("SUPABASE_KEY", "").strip().strip('"').strip("'")
    )
    table_name:           str  = os.getenv("COMPUTE_NODES_TABLE", "compute_nodes")
    heartbeat_ttl_sec:    int  = _int("NODE_HEARTBEAT_TTL_SEC", 90)
    cache_ttl_sec:        int  = _int("NODE_REGISTRY_CACHE_TTL_SEC", 10)
    request_timeout_sec:  int  = _int("NODE_REQUEST_TIMEOUT_SEC", 60)
    allow_insecure_http:  bool = _bool("ALLOW_INSECURE_NODE_HTTP", "false")


@dataclass
class PlannerConfig:
    """World model and reasoning configuration."""
    enabled:           bool  = _bool("PLANNER_ENABLED", "true")
    max_revisions:     int   = _int("MAX_REVISIONS",   Limits.MAX_REVISION_LOOPS)
    min_verify_score:  int   = _int("MIN_VERIFY_SCORE", Limits.MIN_VERIFY_SCORE)
    plan_temperature:  float = _float("PLAN_TEMPERATURE", 0.2)
    max_chain_steps:   int   = _int("MAX_CHAIN_STEPS",  Limits.MAX_FORWARD_CHAIN_STEPS)


@dataclass
class PipelineConfig:
    """Data pipeline configuration."""
    queue_dir:          str   = os.getenv("QUEUE_DIR", "./data/pipeline_queue")
    training_threshold: int   = _int("TRAINING_THRESHOLD", Limits.TRAINING_THRESHOLD)
    min_word_count:     int   = _int("MIN_WORD_COUNT",      Limits.MIN_FACT_WORD_COUNT)
    alpha_ratio:        float = _float("ALPHA_RATIO",       Limits.ALPHA_RATIO)
    # Per-source daily limits
    arxiv_limit:        int   = _int("ARXIV_LIMIT",    100)
    wiki_limit:         int   = _int("WIKI_LIMIT",      50)
    hn_limit:           int   = _int("HN_LIMIT",        30)
    github_limit:       int   = _int("GITHUB_LIMIT",    15)
    stack_limit:        int   = _int("STACK_LIMIT",     25)
    news_limit:         int   = _int("NEWS_LIMIT",      20)
    # Optional API keys for extra sources
    news_api_key:       str   = os.getenv("NEWS_API_KEY", "")
    github_token:       str   = os.getenv("GITHUB_TOKEN", "")
    stack_key:          str   = os.getenv("STACKEXCHANGE_KEY", "")
    # Groq rate delay for synthetic conversion
    groq_delay:         float = _float("GROQ_RATE_DELAY", 0.5)
    synthetic_enabled:  bool  = _bool("SYNTHETIC_ENABLED", "true")


@dataclass
class TrainingConfig:
    """Kaggle training configuration."""
    base_model:    str   = os.getenv("TRAIN_BASE_MODEL",  "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    output_dir:    str   = os.getenv("TRAIN_OUTPUT_DIR",  "./outputs/adapter")
    hf_repo:       str   = os.getenv("HF_MODEL_REPO",     "")
    hf_token:      str   = os.getenv("HF_TOKEN",          "")
    # LoRA hyperparameters
    lora_rank:     int   = _int("LORA_RANK",     Limits.LORA_RANK)
    lora_alpha:    int   = _int("LORA_ALPHA",    Limits.LORA_ALPHA)
    lora_dropout:  float = _float("LORA_DROPOUT", Limits.LORA_DROPOUT)
    max_seq_len:   int   = _int("MAX_SEQ_LEN",   Limits.MAX_SEQ_LENGTH)
    # Training hyperparameters
    batch_size:    int   = _int("TRAIN_BATCH",   Limits.TRAIN_BATCH)
    grad_acc:      int   = _int("GRAD_ACC",      Limits.GRAD_ACC)
    learning_rate: float = _float("LR",          Limits.LEARNING_RATE)
    epochs:        int   = _int("EPOCHS",        Limits.TRAIN_EPOCHS)
    warmup_ratio:  float = _float("WARMUP",      Limits.WARMUP_RATIO)
    replay_ratio:  float = _float("REPLAY",      Limits.REPLAY_RATIO)
    max_examples:  int   = _int("MAX_EXAMPLES",  20_000)


@dataclass
class MonitoringConfig:
    """Observability and alerting."""
    alert_webhook:    str  = os.getenv("ALERT_WEBHOOK", "")
    alert_email:      str  = os.getenv("ALERT_EMAIL",   "")
    metrics_enabled:  bool = _bool("METRICS_ENABLED", "true")
    log_requests:     bool = _bool("LOG_REQUESTS",    "true")
    log_blocked:      bool = _bool("LOG_BLOCKED",     "true")


@dataclass
class NRAConfig:
    """Isolated opt-in NRA-X adaptive telemetry intelligence configuration (default disabled)."""
    enabled:                    bool  = _bool("NRA_ENABLED", "false")
    shadow_enabled:             bool  = _bool("NRA_SHADOW_ENABLED", "false")
    sample_interval_sec:        float = _float("NRA_SAMPLE_INTERVAL_SEC", 5.0)
    step_budget_ms:             float = _float("NRA_STEP_BUDGET_MS", 5.0)
    max_history:                int   = _int("NRA_MAX_HISTORY", 256)
    max_streams:                int   = _int("NRA_MAX_STREAMS", 16)
    window_size:                int   = _int("NRA_WINDOW_SIZE", 16)
    block_len:                  int   = _int("NRA_ADAPTIVE_BLOCK_LEN", 16)
    audit_len:                  int   = _int("NRA_ADAPTIVE_AUDIT_LEN", 8)
    min_samples_for_confidence: int   = _int("NRA_MIN_SAMPLES_FOR_CONFIDENCE", 8)
    norm_mode:                  str   = os.getenv("NRA_NORM_MODE", "none").strip().lower() or "none"
    norm_window:                int   = _int("NRA_NORM_WINDOW", 32)
    norm_min_scale:             float = _float("NRA_NORM_MIN_SCALE", 1e-4)
    norm_clip_sigma:            float = _float("NRA_NORM_CLIP_SIGMA", 8.0)


# ══════════════════════════════════════════════════════════════════════════════
# MASTER CONFIG OBJECT
# ══════════════════════════════════════════════════════════════════════════════

class Config:
    """
    Singleton configuration object.
    Import `cfg` from this module — do not instantiate directly.

    Usage:
        from backend.config import cfg
        key = cfg.providers.groq_api_key
        limit = cfg.security.rpm
    """
    app:        AppConfig       = AppConfig()
    providers:  ProvidersConfig = ProvidersConfig()
    agents:     AgentsConfig    = AgentsConfig()
    memory:     MemoryConfig    = MemoryConfig()
    security:   SecurityConfig  = SecurityConfig()
    planner:    PlannerConfig   = PlannerConfig()
    pipeline:   PipelineConfig  = PipelineConfig()
    training:   TrainingConfig  = TrainingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    nodes:      ComputeNodesConfig = ComputeNodesConfig()
    nra:        NRAConfig       = NRAConfig()
    limits:     Limits          = Limits()

    # Keep groq as alias for backward compat with planner
    @property
    def groq(self) -> ProvidersConfig:
        return self.providers


cfg = Config()


def is_nra_enabled() -> bool:
    """Master NRA opt-in check (defaults to false; env overrides startup default)."""
    raw = os.getenv("NRA_ENABLED")
    if raw is not None:
        return raw.strip().lower() in ("true", "1", "yes")
    return bool(cfg.nra.enabled)


def is_nra_shadow_enabled() -> bool:
    """True only when both NRA_ENABLED and NRA_SHADOW_ENABLED resolve true."""
    if not is_nra_enabled():
        return False
    raw = os.getenv("NRA_SHADOW_ENABLED")
    if raw is not None:
        return raw.strip().lower() in ("true", "1", "yes")
    return bool(cfg.nra.shadow_enabled)


def get_nra_norm_mode() -> str:
    """Return configured causal normalization mode ('none', 'zscore', or 'robust')."""
    raw = os.getenv("NRA_NORM_MODE")
    mode = (raw if raw is not None else cfg.nra.norm_mode).strip().lower()
    if mode in ("none", "zscore", "robust"):
        return mode
    return "none"


def validate_config() -> List[str]:
    """
    Returns list of warnings for missing/misconfigured values.
    Called at startup. Warnings don't stop the server — just inform.
    """
    warnings: List[str] = []

    if not cfg.providers.groq_api_key:
        warnings.append(
            "GROQ_API_KEY not set — primary AI provider unavailable. "
            "Get free key at: console.groq.com")

    if not cfg.providers.gemini_api_key:
        warnings.append(
            "GEMINI_API_KEY not set — multimodal (images) unavailable. "
            "Get free key at: aistudio.google.com")

    if not cfg.providers.own_model_repo:
        warnings.append(
            "HF_MODEL_REPO not set — trained model cannot be pushed to HuggingFace. "
            "Teacher-student pipeline will still collect data locally.")

    if not cfg.memory.use_supabase:
        warnings.append(
            "Supabase not configured — using local ChromaDB. "
            "Memory will not persist across server restarts on Railway.")

    from security.auth import is_weak_secret

    if is_weak_secret(cfg.security.kill_secret, min_length=8):
        warnings.append("KILL_SECRET not set or weak — /kill and /restore endpoints fail closed!")

    if is_weak_secret(cfg.security.admin_secret, min_length=8):
        warnings.append("ADMIN_SECRET not set or weak — /admin endpoints fail closed!")

    if is_weak_secret(cfg.security.agent_secret, min_length=8):
        warnings.append("WISDOM_AGENT_SECRET not set or weak — device agent registration fails closed!")

    if cfg.nodes.enabled and is_weak_secret(cfg.security.node_registration_secret, min_length=12):
        warnings.append("NODE_REGISTRATION_SECRET not set or weak — distributed compute node registration disabled!")

    if (cfg.security.require_api_key or cfg.security.openai_compat_require_auth) and not cfg.security.api_keys:
        warnings.append("API authentication is enabled but API_KEYS is empty — protected API routes will reject requests (503)!")

    if cfg.app.environment == "production" and (not cfg.security.require_api_key or not cfg.security.openai_compat_require_auth):
        warnings.append("API key authentication disabled in production — set REQUIRE_API_KEY=true and OPENAI_COMPAT_REQUIRE_AUTH=true!")

    raw_shadow = os.getenv("NRA_SHADOW_ENABLED")
    shadow_flag = (
        raw_shadow.strip().lower() in ("true", "1", "yes")
        if raw_shadow is not None
        else bool(cfg.nra.shadow_enabled)
    )
    if shadow_flag and not is_nra_enabled():
        warnings.append("NRA_SHADOW_ENABLED=true has no effect while NRA_ENABLED=false.")

    if cfg.app.environment == "production" and "*" in cfg.app.cors_origins:
        warnings.append("CORS_ORIGINS='*' in production — restrict to your frontend origin(s)!")

    # WISDOM_PRIVACY_PATCH
    _pol = os.getenv("CLOUD_INFERENCE_POLICY", "consent").strip().lower()
    if _pol == "open":
        warnings.append("CLOUD_INFERENCE_POLICY=open — cloud providers allowed without consent (private context is still withheld).")
    if _pol == "consent" and _bool("CLOUD_CONSENT_DEFAULT"):
        warnings.append("CLOUD_CONSENT_DEFAULT=true — cloud inference is on for every request (sanitized prompts only).")
    if not os.getenv("SELF_HOSTED_LLM_URLS") and _pol != "open" and not _bool("CLOUD_CONSENT_DEFAULT"):
        warnings.append("No SELF_HOSTED_LLM_URLS and cloud consent is off — chat will have no model until one is configured.")

    return warnings


def validate_production_security() -> None:
    """
    Fail-closed production startup gate.
    Refuses startup when ENVIRONMENT=production and auth or CORS are insecure.
    """
    from security.auth import is_production, is_weak_secret

    if not is_production():
        return

    errors: List[str] = []

    req_api = os.getenv(
        "REQUIRE_API_KEY",
        "true" if cfg.security.require_api_key else "false",
    ).strip().lower() in ("true", "1", "yes")
    oai_api = os.getenv(
        "OPENAI_COMPAT_REQUIRE_AUTH",
        "true" if cfg.security.openai_compat_require_auth else "false",
    ).strip().lower() in ("true", "1", "yes")

    if not req_api:
        errors.append("REQUIRE_API_KEY must be enabled in production")
    if not oai_api:
        errors.append("OPENAI_COMPAT_REQUIRE_AUTH must be enabled in production")

    raw_keys = os.getenv("API_KEYS", "")
    api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()] if raw_keys.strip() else list(cfg.security.api_keys)
    if not api_keys:
        errors.append("API_KEYS must not be empty in production")
    else:
        for k in api_keys:
            if is_weak_secret(k, min_length=12):
                errors.append("API_KEYS contains a weak, short (<12 chars), or placeholder key")
                break

    raw_cors = os.getenv("CORS_ORIGINS")
    cors_origins = _list("CORS_ORIGINS", "*") if raw_cors is not None else list(cfg.app.cors_origins)
    if not cors_origins or "*" in cors_origins:
        errors.append("CORS_ORIGINS must explicitly list allowed origins (wildcard '*' is forbidden in production)")

    if os.getenv("NODE_SKIP_RUNTIME_DNS_CHECK", "false").strip().lower() in ("true", "1", "yes"):
        errors.append("NODE_SKIP_RUNTIME_DNS_CHECK cannot be enabled in production")

    if os.getenv("ALLOW_INSECURE_NODE_HTTP", "false").strip().lower() in ("true", "1", "yes"):
        errors.append("ALLOW_INSECURE_NODE_HTTP cannot be enabled in production")

    if errors:
        raise RuntimeError("Production startup refused: " + "; ".join(errors))
