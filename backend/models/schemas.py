"""SENTIENT AI v2 — Request & Response Models"""
from __future__ import annotations
from typing import Optional, List, Any
from pydantic import BaseModel, Field, field_validator
from enum import Enum

class Domain(str, Enum):
    GENERAL = "general"; WEBDEV = "webdev"; CODING = "coding"
    SCIENCE = "science"; MATH   = "math";   WRITING = "writing"; DATA = "data"

class ResponseStatus(str, Enum):
    OK = "ok"; BLOCKED = "blocked"; ERROR = "error"; MAINTENANCE = "maintenance"

class ChatMessage(BaseModel):
    role:    str  # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    message:      str    = Field(..., min_length=1, max_length=8000)
    user_id:      str    = Field(default="anonymous", max_length=128)
    session_id:   str    = Field(default="default",   max_length=128)
    domain:       Domain = Field(default=Domain.GENERAL)
    context:      Optional[str] = Field(default=None, max_length=2000)
    stream:       bool   = False
    agent_mode:   bool   = Field(default=False, description="Enable Jarvis agent with tools")
    force_search: bool   = Field(default=False, description="Force a real web search regardless of intent classification — used by the frontend's Web tab, since the auto-classifier is deliberately conservative and shouldn't override an explicit user choice to search")
    deep_mode:    bool   = Field(default=False, description="Enable Deep Thinking + Deep Research pipeline")
    image_b64:    Optional[str] = Field(default=None, description="Base64 encoded image")
    image_url:    Optional[str] = Field(default=None, description="URL of image to analyze")
    file_url:     Optional[str] = Field(default=None, description="URL to fetch and include")
    file_content: Optional[str] = Field(default=None, max_length=200_000,
                                        description="Raw text content of an uploaded file (code, txt, csv, pdf-text, etc.)")
    file_name:    Optional[str] = Field(default=None, max_length=260,
                                        description="Original filename of the uploaded file")
    # Conversation history for context
    history:      List[ChatMessage] = Field(default=[], description="Previous messages in conversation")

    @field_validator("message")
    @classmethod
    def not_empty(cls, v):
        if not v.strip(): raise ValueError("Message cannot be empty.")
        return v.strip()

class DocumentIngestRequest(BaseModel):
    content:  str    = Field(..., min_length=50, max_length=100_000)
    title:    str    = Field(default="Untitled", max_length=200)
    source:   str    = Field(default="user_upload", max_length=200)
    domain:   Domain = Field(default=Domain.GENERAL)
    user_id:  str    = Field(default="anonymous", max_length=128)

class FeedbackRequest(BaseModel):
    response_id: str = Field(...)
    rating:      int = Field(..., ge=1, le=5)
    comment:     Optional[str] = Field(default=None, max_length=500)
    user_id:     str = Field(default="anonymous", max_length=128)

class Plan(BaseModel):
    goal:            str
    constraints:     List[str]
    approach:        str
    complexity:      str  = "medium"
    needs_retrieval: bool = True
    domain:          str  = "general"

class VerificationResult(BaseModel):
    passes:     bool
    score:      int
    violations: List[str]
    domain:     str

class MemoryChunk(BaseModel):
    content: str
    score:   float
    source:  str  = "memory"
    meta:    dict = {}

class ChatResponse(BaseModel):
    status:             ResponseStatus
    response:           str
    response_id:        str       = ""
    verified:           bool      = False
    verification_score: int       = 0
    violations:         List[str] = []
    revision_count:     int       = 0
    latency_ms:         int       = 0
    layer_timings:      dict      = {}
    domain:             str       = "general"
    blocked:            bool      = False
    block_reason:       str       = ""
    memory_hits:        int       = 0
    provider_used:      str       = ""
    agent_steps:        int       = 0
    multimodal:         bool      = False
    images:             List[dict] = []   # [{url, title, source}] from image search
    searched:           bool       = False
    sources:            List[dict] = []   # [{title, url, snippet}] from web search
    # Deep Thinking + Deep Research
    thinking_steps:     List[dict] = []   # [{step_no, title, content, elapsed_ms, quantum}]
    deep_passes:        int        = 0    # total LLM calls in deep pipeline
    deep_mode:          bool       = False
    quantum_used:       bool       = False   # True if a quantum circuit ran this request
    quantum_backend:    str        = ""      # "ibm_quantum:ibm_brisbane" | "aer_simulator" | "classical"
    # UX extras
    chat_title:         str        = ""      # auto-generated sidebar title (first turn only)
    cache_hit:          bool       = False   # True when served from smart semantic cache
    file_count:         int        = 0       # number of code files generated (coding domain)
    total_lines:        int        = 0       # total lines of code across all files

class HealthResponse(BaseModel):
    status:         str
    version:        str
    environment:    str
    active:         bool
    memory_docs:    int
    kb_facts:       int
    uptime_seconds: int
