"""
job_service.py
--------------
Producer-Consumer job state & queue manager for asynchronous PDF batch uploads.

Supports two execution modes controlled by USE_EXTERNAL_WORKER:
  - Embedded mode (USE_EXTERNAL_WORKER=false, default):
      Jobs are tracked in Redis (or in-memory fallback if Redis is unavailable)
      and executed asynchronously by FastAPI's background task runner without
      blocking the HTTP upload response.
  - External worker mode (USE_EXTERNAL_WORKER=true):
      Jobs + file payloads are persisted to Redis and pushed onto `pdf_jobs_queue`
      so standalone worker processes (`python -m app.worker`) can consume and
      scale independently of the FastAPI web pods.
"""

import base64
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from app.services import redis_service

logger = logging.getLogger("job_service")

JOB_QUEUE_KEY = "pdf_jobs_queue"
JOB_TTL_SECONDS = 3_600  # 1 hour retention for job status & results

# In-memory fallback store used only when Redis is unavailable/disabled
_mem_lock = threading.Lock()
_mem_jobs: dict[str, dict[str, Any]] = {}
_mem_payloads: dict[str, list[dict[str, Any]]] = {}


def use_external_worker() -> bool:
    """Return True when jobs should be consumed by external worker processes."""
    return os.environ.get("USE_EXTERNAL_WORKER", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _job_key(job_id: str) -> str:
    return f"pdf_job:{job_id}"


def _payload_key(job_id: str) -> str:
    return f"pdf_job_payload:{job_id}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_job(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    client = redis_service.get_redis_client()
    if client is not None:
        try:
            client.setex(_job_key(job_id), JOB_TTL_SECONDS, json.dumps(job).encode("utf-8"))
            return
        except Exception as exc:
            logger.warning("[job_service] Redis _save_job fallback to memory: %s", exc)

    with _mem_lock:
        _mem_jobs[job_id] = dict(job)


def get_job(job_id: str) -> dict[str, Any] | None:
    """Fetch a job status record by job_id, or None if not found/expired."""
    client = redis_service.get_redis_client()
    if client is not None:
        try:
            raw = client.get(_job_key(job_id))
            if raw is not None:
                text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
                return json.loads(text)
        except Exception as exc:
            logger.warning("[job_service] Redis get_job fallback to memory: %s", exc)

    with _mem_lock:
        job = _mem_jobs.get(job_id)
        return dict(job) if job is not None else None


def create_job(
    *,
    user_id: str,
    batch_id: str,
    title: str,
    total_files: int,
) -> dict[str, Any]:
    """Create and persist a new pending job record."""
    job_id = str(uuid.uuid4())
    now = _now_iso()
    job: dict[str, Any] = {
        "job_id": job_id,
        "user_id": user_id,
        "batch_id": batch_id,
        "title": title,
        "status": "pending",
        "total_files": total_files,
        "processed_files": 0,
        "created_at": now,
        "updated_at": now,
        "result": None,
        "error": None,
    }
    _save_job(job)
    return job


def update_job(job_id: str, **updates: Any) -> dict[str, Any] | None:
    """Update fields on an existing job record and refresh its TTL."""
    job = get_job(job_id)
    if job is None:
        return None
    job.update(updates)
    job["updated_at"] = _now_iso()
    _save_job(job)
    return job


def enqueue_external_job(
    *,
    job_id: str,
    user_id: str,
    batch_id: str,
    title: str,
    files_data: list[tuple[str, bytes]],
) -> bool:
    """
    Persist file payloads and push job_id onto the Redis worker queue.
    Returns True if enqueued to Redis, False if Redis is unavailable.
    """
    client = redis_service.get_redis_client()
    if client is None:
        return False

    encoded_files = [
        {
            "filename": fname,
            "content_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }
        for fname, raw_bytes in files_data
    ]
    envelope = {
        "job_id": job_id,
        "user_id": user_id,
        "batch_id": batch_id,
        "title": title,
        "files": encoded_files,
    }
    try:
        client.setex(
            _payload_key(job_id),
            JOB_TTL_SECONDS,
            json.dumps(envelope).encode("utf-8"),
        )
        client.rpush(JOB_QUEUE_KEY, job_id.encode("utf-8"))
        return True
    except Exception as exc:
        logger.error("[job_service] Failed to enqueue job %s to Redis: %s", job_id, exc)
        return False


def pop_external_job(timeout: int = 5) -> dict[str, Any] | None:
    """
    Blocking-pop the next job_id from Redis and return its decoded payload.
    Returns None on timeout or if Redis is unavailable.
    """
    client = redis_service.get_redis_client()
    if client is None:
        return None

    try:
        popped = client.blpop(JOB_QUEUE_KEY, timeout=timeout)
        if not popped:
            return None
        _, raw_id = popped
        job_id = raw_id.decode("utf-8") if isinstance(raw_id, (bytes, bytearray)) else str(raw_id)

        raw_payload = client.get(_payload_key(job_id))
        if raw_payload is None:
            update_job(job_id, status="failed", error="Job payload expired before processing.")
            return None

        text = (
            raw_payload.decode("utf-8")
            if isinstance(raw_payload, (bytes, bytearray))
            else str(raw_payload)
        )
        envelope = json.loads(text)
        client.delete(_payload_key(job_id))

        files_data = [
            (item["filename"], base64.b64decode(item["content_b64"]))
            for item in envelope.get("files", [])
        ]
        return {
            "job_id": envelope["job_id"],
            "user_id": envelope["user_id"],
            "batch_id": envelope["batch_id"],
            "title": envelope["title"],
            "files": files_data,
        }
    except Exception as exc:
        logger.error("[job_service] Error popping external job: %s", exc)
        return None


def clear_memory_store() -> None:
    """Helper for test isolation."""
    with _mem_lock:
        _mem_jobs.clear()
        _mem_payloads.clear()
