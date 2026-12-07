"""SQLite persistence for experiment runs and comparison feedback."""

import json
import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _connect(database_path: str) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.debug("experiment_store_connect path=%s", path)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_store(database_path: str) -> None:
    """Create the local experiment tables if they do not exist."""
    logger.debug("experiment_store_initialize_started path=%s", database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS comparison_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                prompt TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS comparison_feedback (
                run_id TEXT PRIMARY KEY REFERENCES comparison_runs(run_id),
                created_at TEXT NOT NULL,
                preferred_path TEXT NOT NULL,
                direct_vlm_rating INTEGER,
                structured_pipeline_rating INTEGER,
                comment TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_calls (
                call_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT,
                operation TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_seconds REAL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                reasoning_tokens INTEGER,
                estimated_cost_usd REAL,
                error TEXT
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_ai_calls_run_id ON ai_calls (run_id)"
        )
    logger.info("experiment_store_initialized path=%s", database_path)


def save_ai_call(database_path: str, call: dict[str, Any]) -> None:
    """Persist a single AI provider call, independent of overall run outcome."""
    logger.info(
        "ai_call_persistence_started run_id=%s provider=%s model=%s operation=%s status=%s",
        call.get("run_id"), call.get("provider"), call.get("model"), call.get("operation"), call.get("status"),
    )
    initialize_store(database_path)
    created_at = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO ai_calls (
                call_id, run_id, created_at, provider, model, operation, status,
                duration_seconds, input_tokens, output_tokens, reasoning_tokens,
                estimated_cost_usd, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call["call_id"],
                call["run_id"],
                created_at,
                call["provider"],
                call.get("model"),
                call["operation"],
                call["status"],
                call.get("duration_seconds"),
                call.get("input_tokens"),
                call.get("output_tokens"),
                call.get("reasoning_tokens"),
                call.get("estimated_cost_usd"),
                call.get("error"),
            ),
        )
    logger.info("ai_call_persistence_completed run_id=%s call_id=%s", call.get("run_id"), call.get("call_id"))


def save_comparison(database_path: str, result: dict[str, Any]) -> None:
    """Persist a comparison without retaining the uploaded image bytes."""
    logger.info("comparison_persistence_started run_id=%s", result.get("run_id"))
    initialize_store(database_path)
    created_at = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO comparison_runs (run_id, created_at, prompt, result_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                result["run_id"],
                created_at,
                result["user_prompt"],
                json.dumps(result, ensure_ascii=False),
            ),
        )
    logger.info("comparison_persistence_completed run_id=%s", result.get("run_id"))


def _summarize_run(row: tuple) -> dict[str, Any]:
    """Reduce one stored comparison run to the fields the history view needs."""
    run_id, created_at, prompt, result_json, preferred_path, direct_rating, structured_rating, comment = row
    result = json.loads(result_json)
    direct = result.get("direct_vlm") or {}
    structured = result.get("structured_pipeline") or {}
    structured_provider_result = structured.get("provider_result") or {}
    return {
        "run_id": run_id,
        "created_at": created_at,
        "prompt": prompt,
        "direct_vlm": {
            "provider": direct.get("provider"),
            "model": direct.get("model"),
            "path_seconds": direct.get("path_seconds"),
            "cost_usd": direct.get("estimated_cost_usd"),
            "input_tokens": direct.get("input_tokens"),
            "output_tokens": direct.get("output_tokens"),
            "error": direct.get("error"),
        },
        "structured_pipeline": {
            "provider": structured.get("provider"),
            "model": structured.get("model"),
            "path_seconds": structured.get("path_seconds"),
            "cost_usd": structured.get("cost_estimate_usd"),
            "input_tokens": structured_provider_result.get("input_tokens"),
            "output_tokens": structured_provider_result.get("output_tokens"),
            "error": structured.get("error") or structured_provider_result.get("error"),
        },
        "preferred_path": preferred_path,
        "direct_vlm_rating": direct_rating,
        "structured_pipeline_rating": structured_rating,
        "comment": comment,
    }


def list_runs(database_path: str, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Return a page of past comparison runs, most recent first, with their total count."""
    logger.debug("history_list_runs_started limit=%s offset=%s", limit, offset)
    initialize_store(database_path)
    with closing(_connect(database_path)) as connection:
        total = connection.execute("SELECT COUNT(*) FROM comparison_runs").fetchone()[0]
        rows = connection.execute(
            """
            SELECT r.run_id, r.created_at, r.prompt, r.result_json,
                   f.preferred_path, f.direct_vlm_rating, f.structured_pipeline_rating, f.comment
            FROM comparison_runs r
            LEFT JOIN comparison_feedback f ON r.run_id = f.run_id
            ORDER BY r.created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [_summarize_run(row) for row in rows], total


def _average(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def get_history_stats(database_path: str, limit: int) -> dict[str, Any]:
    """Aggregate recent comparison runs into averages, a time series, and preference counts."""
    logger.debug("history_stats_started limit=%s", limit)
    initialize_store(database_path)
    with closing(_connect(database_path)) as connection:
        total_runs = connection.execute("SELECT COUNT(*) FROM comparison_runs").fetchone()[0]
        rows = connection.execute(
            """
            SELECT r.run_id, r.created_at, r.result_json, f.preferred_path
            FROM comparison_runs r
            LEFT JOIN comparison_feedback f ON r.run_id = f.run_id
            ORDER BY r.created_at ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    timeseries = []
    direct_latencies: list[float] = []
    structured_latencies: list[float] = []
    direct_costs: list[float] = []
    structured_costs: list[float] = []
    direct_input_tokens: list[float] = []
    direct_output_tokens: list[float] = []
    structured_input_tokens: list[float] = []
    structured_output_tokens: list[float] = []
    preference_counts = {"direct_vlm": 0, "structured_pipeline": 0, "tie": 0, "unrated": 0}
    direct_error_count = 0
    structured_error_count = 0

    for run_id, created_at, result_json, preferred_path in rows:
        result = json.loads(result_json)
        direct = result.get("direct_vlm") or {}
        structured = result.get("structured_pipeline") or {}
        structured_provider_result = structured.get("provider_result") or {}

        direct_latency = direct.get("path_seconds")
        structured_latency = structured.get("path_seconds")
        direct_cost = direct.get("estimated_cost_usd")
        structured_cost = structured.get("cost_estimate_usd")

        if direct_latency is not None:
            direct_latencies.append(direct_latency)
        if structured_latency is not None:
            structured_latencies.append(structured_latency)
        if direct_cost is not None:
            direct_costs.append(direct_cost)
        if structured_cost is not None:
            structured_costs.append(structured_cost)
        if direct.get("input_tokens") is not None:
            direct_input_tokens.append(direct["input_tokens"])
        if direct.get("output_tokens") is not None:
            direct_output_tokens.append(direct["output_tokens"])
        if structured_provider_result.get("input_tokens") is not None:
            structured_input_tokens.append(structured_provider_result["input_tokens"])
        if structured_provider_result.get("output_tokens") is not None:
            structured_output_tokens.append(structured_provider_result["output_tokens"])

        if direct.get("error"):
            direct_error_count += 1
        if structured.get("error") or structured_provider_result.get("error"):
            structured_error_count += 1

        preference_counts[preferred_path or "unrated"] = preference_counts.get(preferred_path or "unrated", 0) + 1

        timeseries.append(
            {
                "run_id": run_id,
                "created_at": created_at,
                "direct_vlm_seconds": direct_latency,
                "structured_pipeline_seconds": structured_latency,
                "direct_vlm_cost_usd": direct_cost,
                "structured_pipeline_cost_usd": structured_cost,
            }
        )

    logger.debug("history_stats_completed runs_considered=%s", len(rows))
    return {
        "total_runs": total_runs,
        "averages": {
            "direct_vlm_seconds": _average(direct_latencies),
            "structured_pipeline_seconds": _average(structured_latencies),
            "direct_vlm_cost_usd": _average(direct_costs),
            "structured_pipeline_cost_usd": _average(structured_costs),
            "direct_vlm_input_tokens": _average(direct_input_tokens),
            "direct_vlm_output_tokens": _average(direct_output_tokens),
            "structured_pipeline_input_tokens": _average(structured_input_tokens),
            "structured_pipeline_output_tokens": _average(structured_output_tokens),
        },
        "error_counts": {"direct_vlm": direct_error_count, "structured_pipeline": structured_error_count},
        "preference_counts": preference_counts,
        "timeseries": timeseries,
    }


def save_feedback(
    database_path: str,
    *,
    run_id: str,
    preferred_path: str,
    direct_vlm_rating: int | None,
    structured_pipeline_rating: int | None,
    comment: str | None,
) -> None:
    """Persist a user's preference and optional per-answer ratings."""
    logger.info("feedback_persistence_started run_id=%s", run_id)
    initialize_store(database_path)
    created_at = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        run_exists = connection.execute(
            "SELECT 1 FROM comparison_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not run_exists:
            logger.warning("feedback_persistence_run_missing run_id=%s", run_id)
            raise KeyError(f"Comparison run '{run_id}' was not found.")
        connection.execute(
            """
            INSERT INTO comparison_feedback (
                run_id, created_at, preferred_path, direct_vlm_rating,
                structured_pipeline_rating, comment
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                created_at = excluded.created_at,
                preferred_path = excluded.preferred_path,
                direct_vlm_rating = excluded.direct_vlm_rating,
                structured_pipeline_rating = excluded.structured_pipeline_rating,
                comment = excluded.comment
            """,
            (
                run_id,
                created_at,
                preferred_path,
                direct_vlm_rating,
                structured_pipeline_rating,
                comment,
            ),
        )
    logger.info("feedback_persistence_completed run_id=%s", run_id)
