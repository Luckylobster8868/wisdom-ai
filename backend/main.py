"""WISDOM — FastAPI Entry Point"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from backend.config import cfg, validate_config, validate_production_security
from backend.orchestrator import SentientPipelineV2
from backend.routers.chat      import router as chat_router
from backend.routers.health    import router as health_router
from backend.routers.admin     import router as admin_router
from backend.routers.documents import router as docs_router
from backend.routers.generate  import router as generate_router
from backend.routers.codegen   import router as codegen_router
from backend.routers.stream    import router as stream_router
from backend.routers.quantum   import router as quantum_router
from backend.routers.transcribe import router as transcribe_router
from backend.routers.images    import router as images_router
from backend.connectors        import router as connectors_router
from backend.routers.agent_progress import router as agent_progress_router
from backend.routers.openai_compat import router as openai_compat_router
from backend.routers.nodes import router as nodes_router
from monitoring.logger import get_logger, metrics
from backend.privacy.gateway import CloudConsentMiddleware, make_context_executor  # WISDOM_PRIVACY_PATCH

logger = get_logger("sentient.main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("WISDOM starting", extra={"version": cfg.app.version, "environment": cfg.app.environment})
    validate_production_security()
    try:  # carry per-request cloud-consent into run_in_executor worker threads
        import asyncio as _asyncio
        _asyncio.get_running_loop().set_default_executor(make_context_executor())
    except Exception as e:
        logger.warning(f"Context executor not installed: {e}")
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

    nra_sampler_started = False
    try:
        from backend.config import is_nra_shadow_enabled

        if is_nra_shadow_enabled():
            from backend.cognition.nra_adapter import start_nra_shadow_sampler

            nra_sampler_started = start_nra_shadow_sampler()
            if nra_sampler_started:
                logger.info("NRA shadow telemetry sampler started (read-only shadow mode)")
    except Exception as e:
        logger.warning(f"NRA shadow telemetry sampler not started: {e}")

    yield

    if nra_sampler_started:
        try:
            from backend.cognition.nra_adapter import stop_nra_shadow_sampler

            stop_nra_shadow_sampler()
        except Exception as e:
            logger.warning(f"NRA shadow telemetry sampler stop warning: {e}")

app = FastAPI(
    title="SENTIENT AI v2",
    version="2.0.0",
    description="Rational agent — plans, reasons, learns, acts",
    lifespan=lifespan,
)

_cors_origins = cfg.app.cors_origins or ["*"]
_allow_creds = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(CloudConsentMiddleware)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    status_code = 500
    metrics.mark_http_start()
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency = int((time.time() - start) * 1000)
        metrics.mark_http_end(latency, status_code)
        logger.info("HTTP", extra={"method": request.method, "path": request.url.path,
                    "status": status_code, "latency_ms": latency})

@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", extra={"error": str(exc)})
    metrics.increment("requests_failed")
    msg = str(exc) if cfg.app.debug or cfg.app.environment != "production" else "Internal server error"
    return JSONResponse(status_code=500, content={"status": "error", "message": msg})

app.include_router(chat_router)
app.include_router(stream_router)
app.include_router(quantum_router)
app.include_router(health_router)
app.include_router(admin_router,  prefix="/admin")
app.include_router(docs_router)
app.include_router(generate_router)
app.include_router(codegen_router)
app.include_router(transcribe_router)
app.include_router(images_router)
app.include_router(connectors_router, prefix="/connectors")
app.include_router(agent_progress_router)
app.include_router(openai_compat_router)
app.include_router(nodes_router)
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
