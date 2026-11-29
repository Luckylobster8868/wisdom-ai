"""SENTIENT AI v2 — Documents Router"""
from fastapi import APIRouter, Depends, Header, Request
from backend.routers.device_control import require_device_control
from backend.models.schemas import DocumentIngestRequest
from monitoring.logger import get_logger

logger = get_logger("sentient.router.docs")


async def _owner_gate(
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
) -> None:
    require_device_control(request, x_device_control_secret)


router = APIRouter(dependencies=[Depends(_owner_gate)])

@router.post("/ingest")
async def ingest(body: DocumentIngestRequest, request: Request) -> dict:
    p = request.app.state.pipeline
    # Ingest into episodic memory
    p.memory.ingest_document(text=body.content, source=body.source, title=body.title)
    # Also extract facts into knowledge base for reasoning
    facts = p.learner._extract_facts(body.content, source=f"document:{body.source}", confidence=0.75)
    stored = 0
    for f in facts:
        p.kb.store(f); stored += 1
    logger.info("Document ingested", extra={"title": body.title, "kb_facts": stored})
    return {"status": "ok", "message": f"'{body.title}' ingested.",
            "chars": len(body.content), "kb_facts_extracted": stored,
            "memory_docs": p.memory.count()}

@router.get("/memory/count")
async def count(request: Request) -> dict:
    p = request.app.state.pipeline
    return {"episodic_memory": p.memory.count(),
            "knowledge_base_facts": p.kb.stats()["total_facts"]}
