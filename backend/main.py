"""WISDOM — FastAPI Entry Point"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from backend.config import cfg, validate_config
from backend.orchestrator import SentientPipelineV2
from backend.routers.chat      import router as chat_router
from backend.routers.health    import router as health_router
from backend.routers.admin     import router as admin_router
from backend.routers.documents import router as docs_router
from backend.routers.generate  import router as generate_router
from backend.routers.stream    import router as stream_router
from backend.routers.quantum   import router as quantum_router
from backend.routers.transcribe import router as transcribe_router
from backend.routers.images    import router as images_router
from backend.connectors        import router as connectors_router
from backend.routers.agent_progress import router as agent_progress_router
from backend.routers.openai_compat import router as openai_compat_router
from backend.routers.device_control import router as device_control_router
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("WISDOM starting", extra={"version": cfg.app.version, "environment": cfg.app.environment})
    for w in validate_config(): logger.warning(f"Config warning: {w}")
    app.state.pipeline = SentientPipelineV2()
    logger.info("Pipeline ready — True Textbook AI online.")

    # Start autonomous self-learning on Render (no laptop/GPU needed)
    try:
        from auto_learner import start_background_learning
        start_background_learning()
        logger.info("Auto-learner started — scraping web every 6h for training data")
    except Exception as e:
        logger.warning(f"Auto-learner not started: {e}")

    yield

app = FastAPI(
    title="SENTIENT AI v2",
    version="2.0.0",
    description="Rational agent — plans, reasons, learns, acts",
    lifespan=lifespan,
)

# Wildcard origins must never be combined with credentialed CORS. Browser
# clients should use explicit origins configured through CORS_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.app.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Admin-Secret", "X-Kill-Secret"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start    = time.time()
    response = await call_next(request)
    latency  = int((time.time() - start) * 1000)
    logger.info("HTTP", extra={"method": request.method, "path": request.url.path,
                "status": response.status_code, "latency_ms": latency})
    return response

@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.exception("Unhandled request exception", extra={"path": request.url.path})
    metrics.increment("requests_failed")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal server error"},
    )

app.include_router(chat_router)
app.include_router(stream_router)
app.include_router(quantum_router)
app.include_router(health_router)
app.include_router(admin_router,  prefix="/admin")
app.include_router(docs_router)
app.include_router(generate_router)
app.include_router(transcribe_router)
app.include_router(images_router)
app.include_router(connectors_router, prefix="/connectors")
app.include_router(agent_progress_router)
app.include_router(openai_compat_router)
app.include_router(device_control_router)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.api_route("/", methods=["GET","HEAD"], include_in_schema=False)
async def root(request: Request):
    from fastapi.responses import RedirectResponse
    # Preserve query params (e.g. ?widget=1) so they reach index.html
    qs = request.url.query
    target = "/static/index.html" + (f"?{qs}" if qs else "")
    return RedirectResponse(url=target, status_code=302)

@app.get("/app", include_in_schema=False)
async def app_redirect():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html", status_code=301)

@app.api_route("/api", methods=["GET","HEAD"], include_in_schema=False)
async def api_info():
    return {"name": "Wisdom AI", "version": "2.0.0", "status": "online"}
