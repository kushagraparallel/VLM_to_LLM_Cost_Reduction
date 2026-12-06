"""Run PaddleOCR in a separate process instead of a thread.

PaddleOCR's `predict()` call holds Python's GIL for its entire duration
without releasing it (confirmed empirically: a concurrent thread doing
nothing but `time.sleep()` was starved for the whole call, even with idle
CPU cores available). Dispatched through `run_in_threadpool`, that means
every other concurrent call sharing this process - the direct-VLM provider
call, YOLO detection - gets blocked for just as long. A separate process has
its own independent GIL, so it cannot do that; see docs/ARCHITECTURE.md.
"""

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np

from app.services.paddle_ocr import extract_text, warm_up
from app.settings import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_pool() -> ProcessPoolExecutor:
    settings = get_settings()
    logger.info("ocr_process_pool_created workers=%s", settings.ocr_process_pool_workers)
    return ProcessPoolExecutor(max_workers=settings.ocr_process_pool_workers)


async def extract_text_in_process(image_array: np.ndarray) -> list[dict[str, Any]]:
    """Run `extract_text` in a worker process rather than a thread of this one."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_get_pool(), extract_text, image_array)


async def warm_up_pool() -> None:
    """Warm up the worker process(es) so the first real request is not slower.

    Submitting one warm-up task per worker only reliably warms every worker
    when there is exactly one (the default, since each worker also
    duplicates the OCR model's memory): for a larger pool, the executor does
    not guarantee an even one-task-per-worker distribution.
    """
    settings = get_settings()
    loop = asyncio.get_running_loop()
    pool = _get_pool()
    await asyncio.gather(
        *(loop.run_in_executor(pool, warm_up) for _ in range(settings.ocr_process_pool_workers))
    )


def shutdown_pool() -> None:
    """Shut down the worker process(es) at application exit, if ever started."""
    if _get_pool.cache_info().currsize == 0:
        return
    logger.info("ocr_process_pool_shutdown_started")
    _get_pool().shutdown(wait=False, cancel_futures=True)
