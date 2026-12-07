"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.comparison_routes import router as comparison_router
from app.feedback_routes import router as feedback_router
from app.history_routes import router as history_router
from app.routes import router as vision_router
from app.services.ocr_process_pool import shutdown_pool as shutdown_ocr_pool
from app.services.ocr_process_pool import warm_up_pool as warm_up_ocr_pool
from app.services.yolo_detector import warm_up as warm_up_detector
from app.settings import get_settings

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up heavy vision models at process startup instead of on first request.

    Each model is warmed up independently: a failure (e.g. a missing exported
    OpenVINO model) is logged but does not stop the server from starting, and
    that model then falls back to lazy initialization on first use. OCR runs
    in its own worker process (see ocr_process_pool.py), so warming it up
    here starts that process rather than loading the model in this one.
    """
    if settings.preload_models_on_startup:
        started = perf_counter()
        logger.info("model_preload_started")
        try:
            await warm_up_ocr_pool()
            logger.info("model_preload_completed component=ocr duration_seconds=%.4f", perf_counter() - started)
        except Exception:
            logger.exception("model_preload_failed component=ocr")
        detector_started = perf_counter()
        try:
            await run_in_threadpool(warm_up_detector)
            logger.info("model_preload_completed component=detector duration_seconds=%.4f", perf_counter() - detector_started)
        except Exception:
            logger.exception("model_preload_failed component=detector")
        logger.info("model_preload_finished duration_seconds=%.4f", perf_counter() - started)
    yield
    shutdown_ocr_pool()


app = FastAPI(
    title=settings.app_name,
    description=(
        "Compare direct VLM image understanding with a local OCR/object-detection "
        "pipeline followed by a text-only LLM."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


app.include_router(vision_router)
app.include_router(comparison_router)
app.include_router(feedback_router)
app.include_router(history_router)


@app.middleware("http")
async def log_request_lifecycle(request: Request, call_next):
    """Log request start, completion, duration, and unexpected failures."""
    started = perf_counter()
    request_id = request.headers.get("x-request-id", "-")
    logger.info(
        "request_started method=%s path=%s request_id=%s",
        request.method,
        request.url.path,
        request_id,
    )
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "request_failed method=%s path=%s request_id=%s",
            request.method,
            request.url.path,
            request_id,
        )
        raise
    logger.info(
        "request_completed method=%s path=%s status_code=%s duration_seconds=%.4f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        perf_counter() - started,
        request_id,
    )
    return response


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    """Return process health without loading large vision models."""
    return {"status": "ok", "environment": settings.app_env}


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    """Provide a short service description."""
    return {"name": settings.app_name, "docs": "/docs"}
