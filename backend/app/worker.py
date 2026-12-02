"""
worker.py
---------
Standalone Redis consumer worker for asynchronous PDF batch ingestion.

Run alongside one or more FastAPI web instances:
    python -m app.worker

Listens on `pdf_jobs_queue` via BLPOP, executes PDF extraction, chunking,
Gemini batch embedding, Groq summarization, and Supabase storage, and updates
the job record in Redis so clients polling `GET /api/jobs/{job_id}` receive
real-time progress and results.
"""

import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()
load_dotenv("backend/.env")

from app.services import ai_service, db_service, job_service, pdf_service, redis_service  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pdf_worker")

_running = True


def _handle_signal(signum, _frame):
    global _running
    logger.info("Received signal %s — shutting down worker gracefully...", signum)
    _running = False


def process_batch_job(
    *,
    job_id: str,
    user_id: str,
    batch_id: str,
    title: str,
    files_data: list[tuple[str, bytes]],
) -> dict:
    """
    Execute a queued PDF batch job synchronously (used by both the standalone
    worker and FastAPI's embedded background task executor).
    """
    job_service.update_job(job_id, status="processing", processed_files=0)

    succeeded_docs: list[dict] = []
    failed_items: list[dict] = []

    for i, (filename, file_bytes) in enumerate(files_data):
        try:
            if i > 0:
                time.sleep(1.5)

            raw_text = pdf_service.extract_text_from_pdf(file_bytes)
            quality = pdf_service.assess_extraction_quality(raw_text)
            quality_warning = quality["reason"] if quality.get("is_likely_garbled") else None

            chunk_objects = pdf_service.split_text_into_chunks(raw_text, source_filename=filename)
            chunk_texts = [c.text for c in chunk_objects]
            chunk_metadatas = [c.metadata for c in chunk_objects]

            embeddings = ai_service.generate_embeddings_batch(chunk_texts)
            summary = ai_service.generate_summary(raw_text)

            doc_record = db_service.save_document_metadata(
                user_id=user_id,
                file_name=filename,
                file_url="",
                summary=summary,
                word_count=len(summary.split()) if summary else None,
                batch_id=batch_id,
            )
            document_id = doc_record["id"]

            db_service.store_document_chunks(
                document_id=document_id,
                chunks=chunk_texts,
                embeddings=embeddings,
                metadatas=chunk_metadatas,
                batch_id=batch_id,
            )

            succeeded_docs.append(
                {
                    "document_id": str(document_id),
                    "file_name": filename,
                    "chunk_count": len(chunk_objects),
                    "summary": summary,
                    "word_count": doc_record.get("word_count"),
                    "quality_warning": quality_warning,
                }
            )
        except Exception as exc:
            failed_items.append({"filename": filename, "error": str(exc)})
        finally:
            job_service.update_job(job_id, processed_files=i + 1)

    if not succeeded_docs:
        try:
            db_service.delete_batch(batch_id=batch_id, user_id=user_id)
        except Exception:
            pass
        error_msg = (
            f"All {len(files_data)} file(s) failed to process: "
            + "; ".join(f"{it['filename']}: {it['error']}" for it in failed_items)
        )
        job_service.update_job(job_id, status="failed", error=error_msg)
        return {"status": "failed", "error": error_msg}

    result = {
        "batch_id": batch_id,
        "title": title,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "documents": succeeded_docs,
        "failed": failed_items,
        "message": f"Processed {len(succeeded_docs)} of {len(files_data)} document(s) successfully.",
    }
    job_service.update_job(job_id, status="completed", result=result)
    return {"status": "completed", "result": result}


def run_worker() -> None:
    """Main polling loop for standalone worker containers."""
    if not redis_service.is_cache_enabled():
        logger.error(
            "REDIS_URL is missing or Redis is unreachable. "
            "Standalone worker requires Redis to consume pdf_jobs_queue."
        )
        sys.exit(1)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("PDF worker started (pid=%s). Waiting for jobs on %s...", os.getpid(), job_service.JOB_QUEUE_KEY)
    while _running:
        job_payload = job_service.pop_external_job(timeout=5)
        if not job_payload:
            continue
        job_id = job_payload["job_id"]
        logger.info("Picked up job %s (%d files)", job_id, len(job_payload["files"]))
        try:
            process_batch_job(
                job_id=job_id,
                user_id=job_payload["user_id"],
                batch_id=job_payload["batch_id"],
                title=job_payload["title"],
                files_data=job_payload["files"],
            )
            logger.info("Finished job %s", job_id)
        except Exception as exc:
            logger.exception("Unhandled error in job %s: %s", job_id, exc)
            job_service.update_job(job_id, status="failed", error=str(exc))


if __name__ == "__main__":
    run_worker()
