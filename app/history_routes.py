"""Routes for browsing past comparison runs and their aggregated statistics."""

import logging

from fastapi import APIRouter, Query
from starlette.concurrency import run_in_threadpool

from app.services.experiment_store import get_history_stats, list_runs
from app.settings import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/history", tags=["history"])


@router.get("")
async def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    """Return a page of past comparison runs, most recent first."""
    logger.info("history_list_requested limit=%s offset=%s", limit, offset)
    settings = get_settings()
    runs, total = await run_in_threadpool(list_runs, settings.results_db_path, limit, offset)
    return {"runs": runs, "total": total, "limit": limit, "offset": offset}


@router.get("/stats")
async def get_history_statistics(limit: int = Query(default=200, ge=1, le=1000)) -> dict:
    """Return averages, a time series, and preference counts over recent runs."""
    logger.info("history_stats_requested limit=%s", limit)
    settings = get_settings()
    return await run_in_threadpool(get_history_stats, settings.results_db_path, limit)
