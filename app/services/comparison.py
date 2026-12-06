"""Run the direct-VLM and structured-text-LLM paths for one image."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from PIL import Image
from starlette.concurrency import run_in_threadpool

from app.providers import GenerationResult, ModelProvider
from app.services.experiment_store import save_ai_call
from app.services.ocr_process_pool import extract_text_in_process
from app.services.representation import (
    STRUCTURED_IMAGE_SYSTEM_INSTRUCTION,
    build_structured_user_message,
    structure_to_dict,
)
from app.services.yolo_detector import detect_objects
from app.settings import Settings

logger = logging.getLogger(__name__)


async def _safe_provider_call(
    call: Callable[..., GenerationResult],
    *args: Any,
    run_id: str,
    provider: str,
    operation: str,
    database_path: str,
    pricing_config_path: str,
    pricing_provider_key: str,
) -> dict[str, Any]:
    """Run one provider call and persist a log/storage record for it regardless of outcome."""
    started = perf_counter()
    call_name = getattr(call, "__qualname__", getattr(call, "__name__", "provider_call"))
    logger.info("provider_call_started function=%s run_id=%s", call_name, run_id)
    try:
        generation_result = await run_in_threadpool(call, *args)
        payload = generation_result.to_dict()
        status = "success"
        error_message = None
        logger.info(
            "provider_call_completed function=%s provider=%s model=%s duration_seconds=%.4f",
            call_name, generation_result.provider, generation_result.model, generation_result.latency_seconds,
        )
        payload["estimated_cost_usd"] = _estimate_cost(payload, pricing_provider_key, pricing_config_path)
    except Exception as exc:
        logger.exception("provider_call_failed function=%s duration_seconds=%.4f", call_name, perf_counter() - started)
        error_message = f"{type(exc).__name__}: {exc}"
        status = "error"
        payload = {
            "error": error_message,
            "provider_call_failed": True,
            "latency_seconds": round(perf_counter() - started, 6),
        }

    await run_in_threadpool(
        save_ai_call,
        database_path,
        {
            "call_id": str(uuid4()),
            "run_id": run_id,
            "provider": provider,
            "model": payload.get("model"),
            "operation": operation,
            "status": status,
            "duration_seconds": payload.get("latency_seconds"),
            "input_tokens": payload.get("input_tokens"),
            "output_tokens": payload.get("output_tokens"),
            "reasoning_tokens": payload.get("reasoning_tokens"),
            "estimated_cost_usd": payload.get("estimated_cost_usd"),
            "error": error_message,
        },
    )
    return payload


def _estimate_cost(
    result: dict[str, Any],
    provider: str,
    pricing_config_path: str,
) -> float | None:
    input_tokens = result.get("input_tokens")
    output_tokens = result.get("output_tokens")
    reasoning_tokens = result.get("reasoning_tokens") or 0
    if input_tokens is None or output_tokens is None:
        return None

    try:
        pricing = json.loads(Path(pricing_config_path).read_text(encoding="utf-8"))
        entry = pricing.get("models", {}).get(f"{provider}/{result.get('model')}")
        if not entry:
            return None
        today = datetime.now(UTC).date().isoformat()
        if entry.get("effective_from") and today < entry["effective_from"]:
            return None
        if entry.get("effective_until") and today > entry["effective_until"]:
            return None
        input_rate = entry.get("input_per_1m")
        output_rate = entry.get("output_per_1m")
        if input_rate is None or output_rate is None:
            return None
        return round((input_tokens * float(input_rate) + (output_tokens + reasoning_tokens) * float(output_rate)) / 1_000_000, 8)
    except (OSError, ValueError, TypeError):
        return None


def _resolve_pipeline(
    settings: Settings,
    vlm_provider_override: str | None,
    llm_provider_override: str | None,
) -> tuple[str, str, str, str, str, str]:
    """Resolve provider/model names and pricing keys, or raise ValueError."""
    vlm_provider = (vlm_provider_override or settings.vlm_provider).lower()
    llm_provider = (llm_provider_override or settings.llm_provider).lower()
    vlm_model = {
        "gemini": settings.gemini_vlm_model,
        "groq": settings.groq_vlm_model,
        "bedrock": settings.bedrock_vlm_model_id,
    }.get(vlm_provider)
    llm_model = {
        "gemini": settings.gemini_llm_model,
        "groq": settings.groq_llm_model,
        "bedrock": settings.bedrock_llm_model_id,
    }.get(llm_provider)

    if not vlm_model:
        raise ValueError(f"No vision model is configured for provider '{vlm_provider}'.")
    if not llm_model:
        raise ValueError(f"No text model is configured for provider '{llm_provider}'.")

    vlm_pricing_key = "vertex_gemini" if vlm_provider == "gemini" and settings.gemini_use_vertexai else vlm_provider
    llm_pricing_key = "vertex_gemini" if llm_provider == "gemini" and settings.gemini_use_vertexai else llm_provider
    return vlm_provider, vlm_model, vlm_pricing_key, llm_provider, llm_model, llm_pricing_key


async def _run_direct_vlm_path(
    *,
    provider: ModelProvider,
    vlm_provider: str,
    vlm_model: str,
    vlm_pricing_key: str,
    image_bytes: bytes,
    mime_type: str,
    user_prompt: str,
    run_id: str,
    settings: Settings,
) -> dict[str, Any]:
    """Run the direct-VLM path to completion, independent of the structured path."""
    vlm_result = await _safe_provider_call(
        provider.generate_image,
        vlm_provider,
        vlm_model,
        image_bytes,
        mime_type,
        user_prompt,
        run_id=run_id,
        provider=vlm_provider,
        operation="image",
        database_path=settings.results_db_path,
        pricing_config_path=settings.pricing_config_path,
        pricing_provider_key=vlm_pricing_key,
    )
    vlm_result.setdefault("provider", vlm_provider)
    vlm_result.setdefault("model", vlm_model)
    return {
        **vlm_result,
        "path_seconds": vlm_result.get("latency_seconds"),
        "cost_scope": "provider API estimate; local compute excluded",
    }


async def _run_structured_pipeline_path(
    *,
    provider: ModelProvider,
    llm_provider: str,
    llm_model: str,
    llm_pricing_key: str,
    image: Image.Image,
    image_array: Any,
    user_prompt: str,
    run_id: str,
    settings: Settings,
) -> dict[str, Any]:
    """Run OCR, detection, representation building, and the text LLM call to completion."""

    async def timed_ocr() -> tuple[list[dict[str, Any]], float]:
        started = perf_counter()
        # A separate process, not run_in_threadpool: PaddleOCR's predict()
        # holds the GIL for its whole duration, which would otherwise starve
        # the concurrently-running direct-VLM provider call and detection.
        regions = await extract_text_in_process(image_array)
        return regions, round(perf_counter() - started, 6)

    async def timed_detection() -> tuple[list[dict[str, Any]], float]:
        started = perf_counter()
        boxes = await run_in_threadpool(detect_objects, image)
        return boxes, round(perf_counter() - started, 6)

    # OCR and detection are independent of each other, so run them
    # concurrently instead of back-to-back; local_processing_seconds then
    # reflects the actual (overlapped) wall-clock time, not their sum.
    local_started = perf_counter()
    (ocr_regions, ocr_seconds), (detections, detection_seconds) = await asyncio.gather(
        timed_ocr(), timed_detection()
    )
    local_processing_seconds = round(perf_counter() - local_started, 6)
    logger.info("comparison_ocr_completed run_id=%s regions=%s duration_seconds=%.4f", run_id, len(ocr_regions), ocr_seconds)
    logger.info("comparison_detection_completed run_id=%s detections=%s duration_seconds=%.4f", run_id, len(detections), detection_seconds)

    structure = await run_in_threadpool(
        structure_to_dict,
        image_size=image.size,
        ocr_regions=ocr_regions,
        detections=detections,
        processing={
            "ocr_seconds": ocr_seconds,
            "detection_seconds": detection_seconds,
        },
    )
    structured_prompt = build_structured_user_message(
        user_prompt, structure, max_tokens=settings.structured_evidence_max_tokens
    )
    logger.debug("comparison_representation_built run_id=%s ocr_regions=%s detections=%s relationships=%s", run_id, len(ocr_regions), len(detections), len(structure.relationships))

    llm_result = await _safe_provider_call(
        provider.generate_text,
        llm_provider,
        llm_model,
        structured_prompt,
        STRUCTURED_IMAGE_SYSTEM_INSTRUCTION,
        run_id=run_id,
        provider=llm_provider,
        operation="text",
        database_path=settings.results_db_path,
        pricing_config_path=settings.pricing_config_path,
        pricing_provider_key=llm_pricing_key,
    )
    llm_result.setdefault("provider", llm_provider)
    llm_result.setdefault("model", llm_model)

    # OCR and detection ran concurrently above, so the wall-clock local-processing
    # time is local_processing_seconds (measured directly), not their sum.
    pipeline_seconds = round(
        local_processing_seconds + float(llm_result.get("latency_seconds", 0.0)),
        6,
    )
    return {
        "provider": llm_provider,
        "model": llm_model,
        "answer": llm_result.get("text"),
        "provider_result": llm_result,
        "local_processing_seconds": local_processing_seconds,
        "ocr_seconds": ocr_seconds,
        "detection_seconds": detection_seconds,
        "path_seconds": pipeline_seconds,
        "cost_estimate_usd": llm_result.get("estimated_cost_usd"),
        "cost_scope": "text-model API estimate; local compute excluded",
        "representation": structure.model_dump(mode="json"),
    }


def _path_failure_payload(exc: Exception) -> dict[str, Any]:
    """Shape an unexpected path-level failure like a provider-call failure."""
    return {
        "error": f"{type(exc).__name__}: {exc}",
        "path_seconds": None,
        "cost_scope": "",
    }


async def run_comparison(
    *,
    run_id: str,
    settings: Settings,
    image_bytes: bytes,
    image: Image.Image,
    image_array: Any,
    mime_type: str,
    user_prompt: str,
    vlm_provider_override: str | None = None,
    llm_provider_override: str | None = None,
) -> dict[str, Any]:
    """Run the two paths concurrently and report independent latency/usage metadata."""
    provider = ModelProvider(settings)
    vlm_provider, vlm_model, vlm_pricing_key, llm_provider, llm_model, llm_pricing_key = _resolve_pipeline(
        settings, vlm_provider_override, llm_provider_override
    )

    total_started = perf_counter()
    logger.info("comparison_pipeline_started run_id=%s vlm_provider=%s vlm_model=%s llm_provider=%s llm_model=%s", run_id, vlm_provider, vlm_model, llm_provider, llm_model)

    direct_vlm, structured_pipeline = await asyncio.gather(
        _run_direct_vlm_path(
            provider=provider,
            vlm_provider=vlm_provider,
            vlm_model=vlm_model,
            vlm_pricing_key=vlm_pricing_key,
            image_bytes=image_bytes,
            mime_type=mime_type,
            user_prompt=user_prompt,
            run_id=run_id,
            settings=settings,
        ),
        _run_structured_pipeline_path(
            provider=provider,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_pricing_key=llm_pricing_key,
            image=image,
            image_array=image_array,
            user_prompt=user_prompt,
            run_id=run_id,
            settings=settings,
        ),
    )

    vlm_seconds = direct_vlm.get("path_seconds")
    pipeline_seconds = structured_pipeline.get("path_seconds")
    logger.info("comparison_pipeline_completed run_id=%s elapsed_seconds=%.4f direct_vlm_seconds=%s structured_pipeline_seconds=%s", run_id, perf_counter() - total_started, vlm_seconds, pipeline_seconds)

    return {
        "run_id": run_id,
        "user_prompt": user_prompt,
        "direct_vlm": direct_vlm,
        "structured_pipeline": structured_pipeline,
        "comparison": {
            "preferred_path": None,
            "direct_vlm_seconds": vlm_seconds,
            "structured_pipeline_seconds": pipeline_seconds,
            "direct_vlm_cost_usd": direct_vlm.get("estimated_cost_usd"),
            "structured_pipeline_cost_usd": structured_pipeline.get("cost_estimate_usd"),
            "elapsed_wall_seconds": round(perf_counter() - total_started, 6),
        },
    }


async def run_comparison_stream(
    *,
    run_id: str,
    settings: Settings,
    image_bytes: bytes,
    image: Image.Image,
    image_array: Any,
    mime_type: str,
    user_prompt: str,
    vlm_provider_override: str | None = None,
    llm_provider_override: str | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield (event_name, payload) pairs as each path finishes, in completion order.

    Whichever of "direct_vlm" or "structured_pipeline" finishes first is yielded
    first, so a caller can render it without waiting for the slower path. A final
    "comparison" event carries the cross-path summary, and a "result" event carries
    the full record for persistence.
    """
    provider = ModelProvider(settings)
    vlm_provider, vlm_model, vlm_pricing_key, llm_provider, llm_model, llm_pricing_key = _resolve_pipeline(
        settings, vlm_provider_override, llm_provider_override
    )

    total_started = perf_counter()
    logger.info("comparison_stream_started run_id=%s vlm_provider=%s vlm_model=%s llm_provider=%s llm_model=%s", run_id, vlm_provider, vlm_model, llm_provider, llm_model)

    task_names: dict[asyncio.Task, str] = {
        asyncio.create_task(
            _run_direct_vlm_path(
                provider=provider,
                vlm_provider=vlm_provider,
                vlm_model=vlm_model,
                vlm_pricing_key=vlm_pricing_key,
                image_bytes=image_bytes,
                mime_type=mime_type,
                user_prompt=user_prompt,
                run_id=run_id,
                settings=settings,
            )
        ): "direct_vlm",
        asyncio.create_task(
            _run_structured_pipeline_path(
                provider=provider,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_pricing_key=llm_pricing_key,
                image=image,
                image_array=image_array,
                user_prompt=user_prompt,
                run_id=run_id,
                settings=settings,
            )
        ): "structured_pipeline",
    }

    results: dict[str, dict[str, Any]] = {}
    pending = set(task_names)
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            name = task_names[task]
            try:
                payload = task.result()
            except Exception as exc:  # noqa: BLE001 - surface as a failed path, not a crashed stream
                logger.exception("comparison_path_failed run_id=%s path=%s", run_id, name)
                payload = _path_failure_payload(exc)
            results[name] = payload
            logger.info("comparison_path_completed run_id=%s path=%s elapsed_seconds=%.4f", run_id, name, perf_counter() - total_started)
            yield name, payload

    direct_vlm = results["direct_vlm"]
    structured_pipeline = results["structured_pipeline"]
    comparison = {
        "preferred_path": None,
        "direct_vlm_seconds": direct_vlm.get("path_seconds"),
        "structured_pipeline_seconds": structured_pipeline.get("path_seconds"),
        "direct_vlm_cost_usd": direct_vlm.get("estimated_cost_usd"),
        "structured_pipeline_cost_usd": structured_pipeline.get("cost_estimate_usd"),
        "elapsed_wall_seconds": round(perf_counter() - total_started, 6),
    }
    logger.info("comparison_stream_completed run_id=%s elapsed_seconds=%.4f", run_id, comparison["elapsed_wall_seconds"])
    yield "comparison", comparison

    yield "result", {
        "run_id": run_id,
        "user_prompt": user_prompt,
        "direct_vlm": direct_vlm,
        "structured_pipeline": structured_pipeline,
        "comparison": comparison,
    }
