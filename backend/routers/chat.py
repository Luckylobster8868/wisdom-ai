"""WISDOM — Chat Router"""
from fastapi import APIRouter, Header, Request
from backend.models.schemas import ChatRequest, ChatResponse, FeedbackRequest
from backend.layers.layer7_sdft import FeedbackCollector, FeedbackRecord
from monitoring.logger import get_logger
from backend.routers.device_control import require_device_control

logger = get_logger("wisdom.router.chat")
router = APIRouter()
_feedback_collector = FeedbackCollector()

def get_pipeline(request: Request):
    return request.app.state.pipeline

@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
) -> ChatResponse:
    if body.agent_mode:
        require_device_control(request, x_device_control_secret)
    return await get_pipeline(request).process(body)

@router.post("/feedback")
async def feedback(body: FeedbackRequest, request: Request) -> dict:
    pipeline = get_pipeline(request)

    # SDFT training data queue
    instruction   = f"User feedback for response {body.response_id}"
    response_text = ""
    try:
        memories = pipeline.memory.retrieve(body.response_id, top_k=1)
        if memories: response_text = memories[0].get("content", "")
    except Exception: pass

    record = FeedbackRecord(
        response_id = body.response_id,
        rating      = body.rating,
        instruction = instruction,
        response    = response_text or f"Response {body.response_id}",
        domain      = "general",
        user_id     = body.user_id,
        comment     = getattr(body, "comment", ""),
    )
    sdft_result = _feedback_collector.add(record)

    # Phase 1: Reflection feedback — updates self-model and capability scores
    try:
        pipeline.reflection.record_feedback(
            interaction_id = body.response_id,
            rating         = body.rating,
            domain         = "general",
            self_model     = pipeline.self_model,
        )
    except Exception as e:
        logger.warning(f"Reflection feedback skipped: {e}")

    logger.info("Feedback received",
                extra={"rating": body.rating, "queued": sdft_result["queued"]})
    return {"status": "ok", "result": sdft_result}
