"""
main.py
-------
FastAPI application entry point.

Defines core endpoints:
  POST /api/process-pdf   – Upload PDF → extract → chunk → embed → store
  POST /api/summarize     – Summarise a document by ID or raw text
  POST /api/chat          – RAG-based Q&A against a stored document

Run locally with:
    uvicorn app.main:app --reload --port 8000
"""

import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

# ══ MUST be first: populate os.environ from .env BEFORE importing services ══
from dotenv import load_dotenv
load_dotenv()  # noqa: E402 — intentionally before service imports

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, EmailStr, Field  # noqa: E402
from starlette.middleware.base import BaseHTTPMiddleware  # noqa: E402
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware  # noqa: E402
from typing import Any, Callable, Literal, Optional  # noqa: E402

from slowapi import Limiter, _rate_limit_exceeded_handler  # noqa: E402
from slowapi.util import get_remote_address  # noqa: E402
from slowapi.errors import RateLimitExceeded  # noqa: E402

from app.auth import get_current_user  # noqa: E402
from app.services import ai_service, db_service, job_service, pdf_service  # noqa: E402
from app.services import redis_service  # noqa: E402
from app.worker import process_batch_job  # noqa: E402
import asyncio
import json

# ── Rate Limiter (SlowAPI — per-IP token bucket) ──────────────────────────────
# Uses Redis Cloud when connected so rate limits are shared across load-balanced
# replicas; falls back to in-memory storage when Redis is disabled/unreachable.
_limiter_storage = (
    redis_service.get_redis_url()
    if redis_service.is_cache_enabled() and redis_service.get_redis_url()
    else "memory://"
)
limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=_limiter_storage,
    in_memory_fallback_enabled=True,
    swallow_errors=True,
)
# ── Lifespan (startup / shutdown hooks) ───────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: validate config and log key status. Shutdown: log teardown."""

    # ── Configuration check ──────────────────────────────────────────────────
    required_vars = {
        "SUPABASE_URL": os.environ.get("SUPABASE_URL", "").strip(),
        "SUPABASE_KEY": os.environ.get("SUPABASE_KEY", "").strip(),
        "GROQ_API_KEY": os.environ.get("GROQ_API_KEY", "").strip(),
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", "").strip(),
    }

    missing = [name for name, val in required_vars.items() if not val]
    if missing:
        raise RuntimeError(
            f"[ERROR] Missing environment variable(s): {', '.join(missing)}. "
            "Ensure backend/.env exists and contains all required keys."
        )

    def _mask(val: str) -> str:
        return val[:6] + "*" * (len(val) - 6) if len(val) > 6 else "***"

    print("[INFO] PDF AI Assistant backend is starting up...")
    print("[OK] Configuration check: Required keys loaded successfully")
    print(f"     SUPABASE_URL   -> {required_vars['SUPABASE_URL']}")
    print(f"     SUPABASE_KEY   -> {_mask(required_vars['SUPABASE_KEY'])}")
    print(f"     GROQ_API_KEY   -> {_mask(required_vars['GROQ_API_KEY'])}")
    print(f"     GEMINI_API_KEY -> {_mask(required_vars['GEMINI_API_KEY'])}")

    print("[OK] Embeddings: using Gemini API (gemini-embedding-001, 768 dims)")

    yield

    print("[INFO] PDF AI Assistant backend is shutting down...")


# ── App Initialisation ─────────────────────────────────────────────────────────

app = FastAPI(
    title="PDF AI Assistant API",
    description=(
        "A FastAPI backend for uploading PDFs, generating AI summaries, "
        "and chatting with document content using Groq Cloud API "
        "(llama-3.3-70b-versatile for chat/summaries) and Gemini API "
        "(gemini-embedding-001 for 768-dim embeddings) with Supabase pgvector."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Attach limiter state + global 429 handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── CORS ───────────────────────────────────────────────────────────────────────

_frontend_url = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
_allowed_origins = list(filter(None, [
    "http://localhost:3000",          # always allow local dev
    "http://127.0.0.1:3000",          # alternate local dev address
    _frontend_url if _frontend_url else None,  # production Vercel URL
]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins if _allowed_origins else ["*"],
    allow_origin_regex=r"https://.*\.vercel\.app",  # Automatically allow all Vercel deployments and preview URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Security Headers Middleware ────────────────────────────────────────────────
# Adds defensive HTTP response headers on every response to harden against
# common browser-level attacks (clickjacking, MIME-sniffing, etc.).

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=()"
        return response


app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")


# ── Health Check ───────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint for load balancers, Render, and deployment platforms."""
    return {
        "status": "ok",
        "service": "PDF AI Assistant API",
        "cache": "enabled" if redis_service.is_cache_enabled() else "disabled",
        "worker_mode": "external" if job_service.use_external_worker() else "embedded",
        "instance": os.environ.get("HOSTNAME", "local"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }



# ── Request / Response Schemas ────────────────────────────────────────────────

class ProcessPdfResponse(BaseModel):
    document_id: str
    file_name: str
    chunk_count: int
    summary: str
    message: str
    batch_id: str | None = None
    quality_warning: str | None = None


class BatchDocumentItem(BaseModel):
    document_id: str
    file_name: str
    chunk_count: int
    summary: str
    word_count: int | None = None
    quality_warning: str | None = None


class BatchFailedItem(BaseModel):
    filename: str
    error: str


class ProcessBatchResponse(BaseModel):
    batch_id: str
    title: str
    created_at: str
    documents: list[BatchDocumentItem]
    failed: list[BatchFailedItem] = []
    message: str


class JobSubmitResponse(BaseModel):
    job_id: str
    batch_id: str
    title: str
    status: Literal["pending", "processing", "completed", "failed"]
    total_files: int
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    batch_id: str
    title: str
    status: Literal["pending", "processing", "completed", "failed"]
    total_files: int
    processed_files: int
    created_at: str
    updated_at: str
    result: ProcessBatchResponse | None = None
    error: str | None = None


class SummarizeRequest(BaseModel):
    document_id: str | None = None
    text: str | None = Field(
        default=None,
        max_length=50_000,
        description="Raw text to summarise. Maximum 50,000 characters.",
    )


class SummarizeResponse(BaseModel):
    document_id: str | None
    summary: str


class DocumentListItem(BaseModel):
    id: str
    file_name: str
    file_url: str
    created_at: str
    summary: str | None = None
    word_count: int | None = None
    batch_id: str | None = None


class BatchListItem(BaseModel):
    id: str
    title: str
    created_at: str
    documents: list[DocumentListItem] = []


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    document_id: str | None = None
    batch_id: str | None = None
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask. Maximum 2,000 characters.",
    )
    chat_history: list[ChatHistoryItem] = Field(
        default=[],
        max_length=20,
        description="Up to 20 previous conversation turns.",
    )


class ChatResponse(BaseModel):
    document_id: str | None = None
    batch_id: str | None = None
    question: str
    answer: str
    sources_used: int


# ── Health Check ───────────────────────────────────────────────────────────────

# ── File Size Constant ─────────────────────────────────────────────────────────
MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB hard cap per PDF file

# ── Share Expiry Constant ──────────────────────────────────────────────────────
SHARE_EXPIRY_DAYS = 10

# ── Share Token Regex (Supports 32-char hex, standard UUIDs, and safe tokens) ─
# Reject malformed tokens before they touch Postgres — prevents path-traversal
# probes and avoids database errors on malformed input.
_TOKEN_RE = re.compile(
    r'^[0-9a-zA-Z_\-]{16,64}$'
)


# ── Endpoint 0: List Batches / Documents ──────────────────────────────────────

@app.get(
    "/api/batches",
    response_model=list[BatchListItem],
    summary="List all upload batches and their documents for the user",
    tags=["Batches"],
)
async def list_batches(user_id: str = Depends(get_current_user)):
    raw_batches = db_service.get_batches_by_user(user_id)
    items: list[BatchListItem] = []
    for b in raw_batches:
        raw_docs = b.get("documents") or []
        doc_items = [
            DocumentListItem(
                id=str(d["id"]),
                file_name=d["file_name"],
                file_url=d.get("file_url") or "",
                created_at=str(d["created_at"]),
                summary=d.get("summary"),
                word_count=d.get("word_count"),
                batch_id=str(b["id"]),
            )
            for d in raw_docs
        ]
        items.append(
            BatchListItem(
                id=str(b["id"]),
                title=b["title"],
                created_at=str(b["created_at"]),
                documents=doc_items,
            )
        )
    return items


@app.delete(
    "/api/batches/{batch_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete an upload batch (and all nested documents, chunks, comments)",
    tags=["Batches"],
)
async def delete_batch(
    batch_id: str,
    user_id: str = Depends(get_current_user),
):
    batch = await asyncio.to_thread(db_service.get_batch_by_id, batch_id, user_id=user_id)
    deleted = await asyncio.to_thread(db_service.delete_batch, batch_id=batch_id, user_id=user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found or you do not have permission to delete it.",
        )
    doc_ids = [str(d["id"]) for d in (batch.get("documents") or [])] if batch else []
    redis_service.invalidate_scopes([batch_id, *doc_ids])
    return {"message": "Batch deleted successfully.", "batch_id": batch_id}


@app.get(
    "/api/documents",
    response_model=list[DocumentListItem],
    summary="List all documents uploaded by the authenticated user",
    tags=["Documents"],
)
async def list_documents(user_id: str = Depends(get_current_user)):
    docs = db_service.get_documents_by_user(user_id)
    return [
        DocumentListItem(
            id=str(d["id"]),
            file_name=d["file_name"],
            file_url=d.get("file_url") or "",
            created_at=str(d["created_at"]),
            summary=d.get("summary"),
            word_count=d.get("word_count"),
            batch_id=str(d.get("batch_id")) if d.get("batch_id") else None,
        )
        for d in docs
    ]


@app.delete(
    "/api/documents/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document (and its chunks, shares, comments)",
    tags=["Documents"],
)
async def delete_document(
    document_id: str,
    user_id: str = Depends(get_current_user),
):
    doc = await asyncio.to_thread(db_service.get_document_by_id, document_id, user_id=user_id)
    deleted = await asyncio.to_thread(db_service.delete_document, document_id=document_id, user_id=user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or you do not have permission to delete it.",
        )
    scopes = [document_id]
    if doc and doc.get("batch_id"):
        scopes.append(str(doc["batch_id"]))
    redis_service.invalidate_scopes(scopes)
    return {"message": "Document deleted successfully.", "document_id": document_id}


# ── Helper for processing a single PDF in a batch ─────────────────────────────

def _process_pdf_file_contents_sync(
    file_bytes: bytes,
    filename: str,
    user_id: str,
    batch_id: str | None = None,
) -> tuple[dict, int, str, str | None]:
    """
    Synchronous PDF ingestion pipeline (run inside a worker thread).
    Returns (doc_record, chunk_count, summary, quality_warning).
    """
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

    return doc_record, len(chunk_objects), summary, quality_warning


async def _process_pdf_file_contents(
    file_bytes: bytes,
    filename: str,
    user_id: str,
    batch_id: str | None = None,
) -> tuple[dict, int, str, str | None]:
    """Non-blocking wrapper around _process_pdf_file_contents_sync."""
    return await asyncio.to_thread(
        _process_pdf_file_contents_sync,
        file_bytes,
        filename,
        user_id,
        batch_id,
    )


def _compute_batch_title(filenames: list[str]) -> str:
    if len(filenames) == 1:
        return filenames[0] or "Document"
    title = f"Batch ({len(filenames)} files): {', '.join([name or 'doc' for name in filenames[:2]])}"
    if len(filenames) > 2:
        title += "..."
    return title


# ── Endpoint 1a: Process Batch (Multiple PDFs in 1 Session) ───────────────────

@app.post(
    "/api/process-batch",
    response_model=ProcessBatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload & process multiple PDFs under one batch session",
    tags=["Batches"],
)
@limiter.limit("5/minute")
async def process_batch(
    request: Request,
    files: list[UploadFile] = File(..., description="The PDF files to process together."),
    user_id: str = Depends(get_current_user),
):
    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No files provided.",
        )

    # Compute descriptive title
    if len(files) == 1:
        batch_title = files[0].filename or "Document"
    else:
        batch_title = f"Batch ({len(files)} files): {', '.join([f.filename or 'doc' for f in files[:2]])}"
        if len(files) > 2:
            batch_title += "..."

    batch_row = db_service.create_batch(user_id=user_id, title=batch_title)
    batch_id = str(batch_row["id"])

    succeeded_docs: list[BatchDocumentItem] = []
    failed_items: list[BatchFailedItem] = []

    # Fail-open loop: process each file independently
    for i, file in enumerate(files):
        filename = file.filename or "unknown.pdf"
        try:
            if i > 0:
                await asyncio.sleep(1.5)
            if file.content_type not in ("application/pdf", "application/octet-stream") and not filename.lower().endswith(".pdf"):
                raise ValueError("Only PDF files are accepted.")

            file_bytes = await file.read()

            # ── Hard file-size cap ────────────────────────────────────────────
            if len(file_bytes) > MAX_PDF_BYTES:
                raise ValueError(
                    f"File exceeds the 20 MB limit "
                    f"({len(file_bytes) // 1_048_576} MB uploaded). "
                    "Please compress or split your PDF."
                )
            doc_rec, chunk_count, summary, quality_warning = await _process_pdf_file_contents(
                file_bytes=file_bytes,
                filename=filename,
                user_id=user_id,
                batch_id=batch_id,
            )
            succeeded_docs.append(
                BatchDocumentItem(
                    document_id=str(doc_rec["id"]),
                    file_name=filename,
                    chunk_count=chunk_count,
                    summary=summary,
                    word_count=doc_rec.get("word_count"),
                    quality_warning=quality_warning,
                )
            )
        except Exception as exc:
            failed_items.append(BatchFailedItem(filename=filename, error=str(exc)))

    # If ALL files in the batch failed, clean up the empty batch shell and return 422
    if not succeeded_docs:
        db_service.delete_batch(batch_id=batch_id, user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"All {len(files)} file(s) failed to process: {'; '.join([f'{it.filename}: {it.error}' for it in failed_items])}",
        )

    return ProcessBatchResponse(
        batch_id=batch_id,
        title=batch_title,
        created_at=str(batch_row.get("created_at") or datetime.now(timezone.utc).isoformat()),
        documents=succeeded_docs,
        failed=failed_items,
        message=f"Processed {len(succeeded_docs)} of {len(files)} document(s) successfully.",
    )


# ── Endpoint 1b: Process Single PDF (Backward Compatible) ─────────────────────

@app.post(
    "/api/process-pdf",
    response_model=ProcessPdfResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload & process a single PDF",
    tags=["Documents"],
)
@limiter.limit("5/minute")
async def process_pdf(
    request: Request,
    file: UploadFile = File(..., description="The PDF file to process."),
    user_id: str = Depends(get_current_user),
):
    filename = file.filename or "unknown.pdf"
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Only PDF files are accepted.",
            )

    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {exc}",
        )

    # ── Hard file-size cap ────────────────────────────────────────────────────
    if len(file_bytes) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File exceeds the 20 MB limit "
                f"({len(file_bytes) // 1_048_576} MB uploaded). "
                "Please compress or split your PDF."
            ),
        )

    # Automatically create a 1-file batch for single upload
    try:
        batch_row = db_service.create_batch(user_id=user_id, title=filename)
        batch_id = str(batch_row["id"])
    except Exception:
        batch_id = None

    try:
        doc_record, chunk_count, summary, quality_warning = await _process_pdf_file_contents(
            file_bytes=file_bytes,
            filename=filename,
            user_id=user_id,
            batch_id=batch_id,
        )
    except ValueError as exc:
        if batch_id:
            db_service.delete_batch(batch_id=batch_id, user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        if batch_id:
            db_service.delete_batch(batch_id=batch_id, user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {exc}",
        )

    return ProcessPdfResponse(
        document_id=str(doc_record["id"]),
        file_name=filename,
        chunk_count=chunk_count,
        summary=summary,
        batch_id=batch_id,
        quality_warning=quality_warning,
        message="PDF processed and stored successfully.",
    )


# ── Endpoint 1c: Async Producer-Consumer Batch Upload (HTTP 202 + Polling) ────

@app.post(
    "/api/jobs/process-batch",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue multiple PDFs for asynchronous background processing",
    tags=["Jobs"],
)
@limiter.limit("5/minute")
async def submit_batch_job(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="The PDF files to process asynchronously."),
    user_id: str = Depends(get_current_user),
):
    """
    Producer endpoint: validates uploaded PDFs, creates the batch row, queues
    a job (Redis queue in external-worker mode, or non-blocking background task
    in embedded mode), and immediately returns HTTP 202 Accepted with a job_id.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No files provided.",
        )

    validated_files: list[tuple[str, bytes]] = []
    for file in files:
        filename = file.filename or "unknown.pdf"
        if file.content_type not in ("application/pdf", "application/octet-stream") and not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Only PDF files are accepted (invalid file: {filename}).",
            )
        file_bytes = await file.read()
        if len(file_bytes) > MAX_PDF_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"File '{filename}' exceeds the 20 MB limit "
                    f"({len(file_bytes) // 1_048_576} MB uploaded). "
                    "Please compress or split your PDF."
                ),
            )
        validated_files.append((filename, file_bytes))

    batch_title = _compute_batch_title([name for name, _ in validated_files])
    batch_row = await asyncio.to_thread(db_service.create_batch, user_id=user_id, title=batch_title)
    batch_id = str(batch_row["id"])

    job = job_service.create_job(
        user_id=user_id,
        batch_id=batch_id,
        title=batch_title,
        total_files=len(validated_files),
    )

    enqueued_externally = False
    if job_service.use_external_worker():
        enqueued_externally = job_service.enqueue_external_job(
            job_id=job["job_id"],
            user_id=user_id,
            batch_id=batch_id,
            title=batch_title,
            files_data=validated_files,
        )

    if not enqueued_externally:
        background_tasks.add_task(
            process_batch_job,
            job_id=job["job_id"],
            user_id=user_id,
            batch_id=batch_id,
            title=batch_title,
            files_data=validated_files,
        )

    return JobSubmitResponse(
        job_id=job["job_id"],
        batch_id=batch_id,
        title=batch_title,
        status="pending",
        total_files=len(validated_files),
        message="PDF batch accepted for background processing.",
    )


@app.get(
    "/api/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Poll background PDF processing job status",
    tags=["Jobs"],
)
async def get_job_status(
    job_id: str,
    user_id: str = Depends(get_current_user),
):
    job = job_service.get_job(job_id)
    if not job or job.get("user_id") != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or you do not have permission to view it.",
        )
    return JobStatusResponse(**job)


# ── Endpoint 2: Summarise ─────────────────────────────────────────────────────

@app.post(
    "/api/summarize",
    response_model=SummarizeResponse,
    summary="Generate a structured PDF summary",
    tags=["AI"],
)
@limiter.limit("10/minute")
async def summarize(request: Request, body: SummarizeRequest, user_id: str = Depends(get_current_user)):
    if not body.document_id and not body.text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either 'document_id' or 'text' (or both).",
        )

    text_to_summarise = body.text

    if not text_to_summarise and body.document_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="When providing only 'document_id', please also include 'text'.",
        )

    try:
        summary = ai_service.generate_summary(text_to_summarise)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq summarisation failed: {exc}",
        )

    return SummarizeResponse(
        document_id=body.document_id,
        summary=summary,
    )


# ── Endpoint 3: Chat (RAG) — Shared Helpers ───────────────────────────────────

def _retrieve_context_chunks(
    *,
    query_embedding: list[float],
    batch_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
):
    """Unified vector-search dispatcher for single-doc, batch, and multi-doc RAG."""
    if batch_id:
        return db_service.search_similar_chunks_by_batch(
            batch_id=batch_id,
            query_embedding=query_embedding,
            match_count=8,
            match_threshold=0.0,
        )
    if document_ids and len(document_ids) > 1:
        return db_service.search_similar_chunks_multi(
            document_ids=document_ids,
            query_embedding=query_embedding,
            match_count=8,
            match_threshold=0.0,
        )
    target_doc_id = document_ids[0] if document_ids else document_id
    return db_service.search_similar_chunks(
        document_id=target_doc_id,
        query_embedding=query_embedding,
        match_count=8 if document_ids else 5,
        match_threshold=0.0,
    )


def _execute_sync_rag(
    *,
    scope_id: str,
    question: str,
    history: list[dict],
    batch_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> tuple[str, int]:
    """
    Shared synchronous RAG pipeline (run in a worker thread) with Tier-1
    embedding cache and Tier-2 history-aware answer cache.
    Returns (answer, sources_used).
    """
    cached = redis_service.get_cached_rag_answer(scope_id, question, history)
    if cached:
        return cached, 0

    try:
        query_embedding = ai_service.generate_query_embedding(question)
    except Exception as exc:
        if "RESOURCE_EXHAUSTED" in str(exc) or "429" in str(exc):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="AI service is temporarily busy — please wait a few seconds and try again.",
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate query embedding: {exc}",
        )

    try:
        context_chunks = _retrieve_context_chunks(
            query_embedding=query_embedding,
            batch_id=batch_id,
            document_id=document_id,
            document_ids=document_ids,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {exc}",
        )

    try:
        answer = ai_service.generate_rag_answer(
            question=question,
            context_chunks=context_chunks,
            chat_history=history,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq answer generation failed: {exc}",
        )

    if answer:
        redis_service.set_cached_rag_answer(
            scope_id, question, answer, chat_history=history
        )
    return answer, len(context_chunks)


def _build_sse_rag_response(
    *,
    scope_id: str,
    question: str,
    history: list[dict],
    batch_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    on_complete: Callable[[str], None] | None = None,
) -> StreamingResponse:
    """Shared SSE generator for authenticated, multi-doc, and public share streams."""
    def _generate():
        cached_answer = redis_service.get_cached_rag_answer(scope_id, question, history)
        if cached_answer:
            yield f"data: {json.dumps({'type': 'source_count', 'sources': 0, 'cached': True})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'token': cached_answer})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            if on_complete:
                on_complete(cached_answer)
            return

        try:
            query_embedding = ai_service.generate_query_embedding(question)
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            return

        try:
            context_chunks = _retrieve_context_chunks(
                query_embedding=query_embedding,
                batch_id=batch_id,
                document_id=document_id,
                document_ids=document_ids,
            )
        except RuntimeError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'Vector search failed: {exc}'})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'source_count', 'sources': len(context_chunks)})}\n\n"

        full_answer_parts: list[str] = []
        try:
            for token in ai_service.stream_rag_answer(
                question=question,
                context_chunks=context_chunks,
                chat_history=history,
            ):
                full_answer_parts.append(token)
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

        assembled = "".join(full_answer_parts)
        if assembled:
            redis_service.set_cached_rag_answer(
                scope_id, question, assembled, chat_history=history
            )
        if on_complete and assembled:
            on_complete(assembled)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable Nginx buffering
        },
    )


@app.post(
    "/api/chat",
    response_model=ChatResponse,
    summary="Ask a question about a stored batch or document (RAG)",
    tags=["AI"],
)
@limiter.limit("30/minute")
async def chat(request: Request, body: ChatRequest, user_id: str = Depends(get_current_user)):
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    if not body.batch_id and not body.document_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Must provide either 'batch_id' or 'document_id'.",
        )

    # Verify ownership
    if body.batch_id:
        batch = await asyncio.to_thread(db_service.get_batch_by_id, body.batch_id, user_id=user_id)
        if not batch:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Batch not found or you do not have permission to access it.",
            )
    elif body.document_id:
        doc = await asyncio.to_thread(db_service.get_document_by_id, body.document_id, user_id=user_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found or you do not have permission to access it.",
            )

    scope_id = body.batch_id or body.document_id or ""
    history = [h.model_dump() for h in body.chat_history]
    answer, sources_used = await asyncio.to_thread(
        _execute_sync_rag,
        scope_id=scope_id,
        question=body.question,
        history=history,
        batch_id=body.batch_id,
        document_id=body.document_id,
    )

    return ChatResponse(
        document_id=body.document_id,
        batch_id=body.batch_id,
        question=body.question,
        answer=answer,
        sources_used=sources_used,
    )


# ── Endpoint 3b: Multi-Document Chat (RAG across multiple docs) ───────────────

class MultiChatRequest(BaseModel):
    document_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Between 1 and 10 document IDs.",
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask. Maximum 2,000 characters.",
    )
    chat_history: list[ChatHistoryItem] = Field(
        default=[],
        max_length=20,
        description="Up to 20 previous conversation turns.",
    )


class MultiChatResponse(BaseModel):
    document_ids: list[str]
    question: str
    answer: str
    sources_used: int


@app.post(
    "/api/chat/multi",
    response_model=MultiChatResponse,
    summary="Ask a question across multiple documents (RAG)",
    tags=["AI"],
)
@limiter.limit("30/minute")
async def chat_multi(request: Request, body: MultiChatRequest, user_id: str = Depends(get_current_user)):
    """
    RAG-based Q&A that retrieves context from multiple documents at once.
    All document IDs must belong to the authenticated user.
    """
    if len(body.document_ids) < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one document_id.",
        )
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    for doc_id in body.document_ids:
        doc = await asyncio.to_thread(db_service.get_document_by_id, doc_id, user_id=user_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {doc_id} not found or you do not have permission to access it.",
            )

    scope_id = ",".join(sorted(body.document_ids))
    history = [h.model_dump() for h in body.chat_history]
    answer, sources_used = await asyncio.to_thread(
        _execute_sync_rag,
        scope_id=scope_id,
        question=body.question,
        history=history,
        document_ids=body.document_ids,
    )

    return MultiChatResponse(
        document_ids=body.document_ids,
        question=body.question,
        answer=answer,
        sources_used=sources_used,
    )


@app.post(
    "/api/chat/multi/stream",
    summary="Streaming RAG chat across multiple documents (SSE) — authenticated",
    tags=["AI"],
)
@limiter.limit("30/minute")
async def chat_multi_stream(request: Request, body: MultiChatRequest, user_id: str = Depends(get_current_user)):
    """SSE streaming version of POST /api/chat/multi."""
    if len(body.document_ids) < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one document_id.",
        )
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    for doc_id in body.document_ids:
        doc = await asyncio.to_thread(db_service.get_document_by_id, doc_id, user_id=user_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {doc_id} not found or you do not have permission to access it.",
            )

    scope_id = ",".join(sorted(body.document_ids))
    history = [h.model_dump() for h in body.chat_history]
    return _build_sse_rag_response(
        scope_id=scope_id,
        question=body.question,
        history=history,
        document_ids=body.document_ids,
    )


# ── Endpoint 3c: Streaming Chat (SSE) ────────────────────────────────────────

@app.post(
    "/api/chat/stream",
    summary="Streaming RAG chat (SSE) — authenticated",
    tags=["AI"],
)
@limiter.limit("30/minute")
async def chat_stream(request: Request, body: ChatRequest, user_id: str = Depends(get_current_user)):
    """
    SSE streaming version of POST /api/chat with Tier-1 and Tier-2 Redis cache.
    """
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )
    if not body.batch_id and not body.document_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Must provide either 'batch_id' or 'document_id'.",
        )

    if body.batch_id:
        batch = await asyncio.to_thread(db_service.get_batch_by_id, body.batch_id, user_id=user_id)
        if not batch:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found or you do not have permission to access it.")
    elif body.document_id:
        doc = await asyncio.to_thread(db_service.get_document_by_id, body.document_id, user_id=user_id)
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found or you do not have permission to access it.")

    scope_id = body.batch_id or body.document_id or ""
    history = [h.model_dump() for h in body.chat_history]
    return _build_sse_rag_response(
        scope_id=scope_id,
        question=body.question,
        history=history,
        batch_id=body.batch_id,
        document_id=body.document_id,
    )


# ════════════════════════════════════════════════════════════════════════════
#  SHARE & COMMENTS FEATURE
# ════════════════════════════════════════════════════════════════════════════

class ShareCreateResponse(BaseModel):
    share_token: str
    share_url: str
    is_active: bool


class SharedDocumentSummary(BaseModel):
    document_id: str
    file_name: str
    summary: str | None = None


class ShareInfoResponse(BaseModel):
    # ── Single-document share shape ──
    document_id: str | None = None
    file_name: str | None = None
    summary: str | None = None
    # ── Batch share shape ──
    batch_id: str | None = None
    title: str | None = None
    documents: list[SharedDocumentSummary] | None = None


class CommentCreate(BaseModel):
    content: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Comment body. Maximum 1,000 characters.",
    )
    author_name: str = Field(
        default="Anonymous",
        min_length=1,
        max_length=80,
        description="Display name. Maximum 80 characters.",
    )
    parent_id: Optional[str] = None


class CommentResponse(BaseModel):
    id: str
    parent_id: Optional[str]
    author_name: str
    content: str
    created_at: str
    is_own: bool
    replies: list["CommentResponse"] = []


CommentResponse.model_rebuild()


class ShareChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask. Maximum 2,000 characters.",
    )
    chat_history: list[ChatHistoryItem] = Field(
        default=[],
        max_length=20,
        description="Up to 20 previous conversation turns.",
    )


class ShareChatHistoryMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str


@app.get(
    "/api/share/{token}/chat-history",
    response_model=list[ShareChatHistoryMessage],
    summary="Get persisted chat history for a share link (public)",
    tags=["Sharing"],
)
@limiter.limit("30/minute")
async def get_share_chat_history(request: Request, token: str):
    """
    Returns all saved chat messages for the given share token, ordered
    oldest-first. Used by the frontend to restore conversation history
    when the page is (re)loaded.
    """
    _get_active_share(token)  # 404 if token invalid / revoked

    try:
        rows = db_service.get_share_chat_history(token)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return [
        ShareChatHistoryMessage(
            id=row["id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )
        for row in rows
    ]



def _get_active_share(token: str) -> dict:
    """
    Validate a share token and return the active share row.

    Guards applied (in order):
      1. UUID regex — fast-fail non-UUID tokens before hitting Postgres.
      2. DB lookup  — returns None if revoked or not found.
      3. Expiry     — lazy-revoke shares older than SHARE_EXPIRY_DAYS days.
    """
    # 1. Reject non-UUID tokens immediately (prevents path-traversal probes)
    if not _TOKEN_RE.match(token.lower()):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This share link is no longer active or does not exist.",
        )

    # 2. DB lookup
    share = db_service.get_share_by_token(token)
    if not share:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This share link is no longer active or does not exist.",
        )

    # 3. Lazy expiry: auto-revoke shares older than SHARE_EXPIRY_DAYS
    created_at_str = share.get("created_at", "")
    if created_at_str:
        try:
            created_at = datetime.fromisoformat(
                str(created_at_str).replace("Z", "+00:00")
            )
            age = datetime.now(timezone.utc) - created_at
            if age > timedelta(days=SHARE_EXPIRY_DAYS):
                # Best-effort revocation in DB — non-fatal if the call fails
                try:
                    db_service.revoke_share_by_token(token)
                except Exception:
                    pass
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"This share link has expired. "
                        f"Share links are valid for {SHARE_EXPIRY_DAYS} days."
                    ),
                )
        except HTTPException:
            raise
        except Exception:
            # If we can't parse the timestamp, allow access rather than
            # silently breaking existing shares.
            pass

    return share


def _build_share_url(token: str, request: Optional[Request] = None) -> str:
    frontend = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
    if not frontend and request:
        origin = request.headers.get("origin") or request.headers.get("referer")
        if origin:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            if parsed.scheme and parsed.netloc:
                frontend = f"{parsed.scheme}://{parsed.netloc}"
    if not frontend:
        frontend = "http://localhost:3000"
    return f"{frontend}/share/{token}"


def _thread_comments(
    flat: list[dict],
    requesting_user_id: Optional[str] = None,
) -> list[CommentResponse]:
    index: dict[str, CommentResponse] = {}
    roots: list[CommentResponse] = []

    for row in flat:
        cr = CommentResponse(
            id=row["id"],
            parent_id=row.get("parent_id"),
            author_name=row["author_name"],
            content=row["content"],
            created_at=row["created_at"],
            is_own=(
                requesting_user_id is not None
                and row.get("user_id") == requesting_user_id
            ),
        )
        index[row["id"]] = cr

    for row in flat:
        cr = index[row["id"]]
        pid = row.get("parent_id")
        if pid and pid in index:
            index[pid].replies.append(cr)
        else:
            roots.append(cr)

    return roots


@app.post(
    "/api/documents/{document_id}/share",
    response_model=ShareCreateResponse,
    status_code=status.HTTP_200_OK,
    summary="Create or re-activate a shareable link for a document",
    tags=["Sharing"],
)
async def create_share(
    request: Request,
    document_id: str,
    user_id: str = Depends(get_current_user),
):
    try:
        share = db_service.create_share(document_id=document_id, user_id=user_id)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return ShareCreateResponse(
        share_token=str(share["share_token"]),
        share_url=_build_share_url(share["share_token"], request=request),
        is_active=share["is_active"],
    )


@app.delete(
    "/api/documents/{document_id}/share",
    status_code=status.HTTP_200_OK,
    summary="Revoke (deactivate) the shareable link for a document",
    tags=["Sharing"],
)
async def revoke_share(
    document_id: str,
    user_id: str = Depends(get_current_user),
):
    revoked = db_service.revoke_share(document_id=document_id, user_id=user_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active share link found for this document.",
        )
    return {"message": "Share link revoked successfully."}


@app.post(
    "/api/batches/{batch_id}/share",
    response_model=ShareCreateResponse,
    status_code=status.HTTP_200_OK,
    summary="Create or re-activate a shareable link for an entire upload batch",
    tags=["Sharing"],
)
async def create_batch_share(
    request: Request,
    batch_id: str,
    user_id: str = Depends(get_current_user),
):
    # Verify ownership before creating a share for it.
    batch = db_service.get_batch_by_id(batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found or you do not have permission to access it.",
        )

    try:
        share = db_service.create_share(user_id=user_id, batch_id=batch_id)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return ShareCreateResponse(
        share_token=str(share["share_token"]),
        share_url=_build_share_url(share["share_token"], request=request),
        is_active=share["is_active"],
    )


@app.delete(
    "/api/batches/{batch_id}/share",
    status_code=status.HTTP_200_OK,
    summary="Revoke (deactivate) the shareable link for an upload batch",
    tags=["Sharing"],
)
async def revoke_batch_share(
    batch_id: str,
    user_id: str = Depends(get_current_user),
):
    revoked = db_service.revoke_share(user_id=user_id, batch_id=batch_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active share link found for this batch.",
        )
    return {"message": "Share link revoked successfully."}


@app.get(
    "/api/share/{token}",
    response_model=ShareInfoResponse,
    summary="Get document info for a shared link (public)",
    tags=["Sharing"],
)
async def get_share_info(token: str):
    share = _get_active_share(token)

    if share.get("batch_id"):
        batch = share.get("upload_batches") or {}
        docs = batch.get("documents") or []
        return ShareInfoResponse(
            batch_id=share["batch_id"],
            title=batch.get("title"),
            documents=[
                SharedDocumentSummary(
                    document_id=d["id"],
                    file_name=d.get("file_name", "Document"),
                    summary=d.get("summary"),
                )
                for d in docs
            ],
        )

    doc = share.get("documents") or {}
    return ShareInfoResponse(
        document_id=share["document_id"],
        file_name=doc.get("file_name", "Document"),
        summary=doc.get("summary"),
    )


@app.post(
    "/api/share/{token}/chat",
    response_model=ChatResponse,
    summary="RAG chat via share link (public)",
    tags=["Sharing"],
)
@limiter.limit("10/minute")
async def share_chat(request: Request, token: str, body: ShareChatRequest):
    share = await asyncio.to_thread(_get_active_share, token)
    is_batch = bool(share.get("batch_id"))
    document_id = None if is_batch else share["document_id"]

    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    scope_id = share.get("batch_id") or document_id or token
    history = [h.model_dump() for h in body.chat_history]
    answer, sources_used = await asyncio.to_thread(
        _execute_sync_rag,
        scope_id=scope_id,
        question=body.question,
        history=history,
        batch_id=share.get("batch_id") if is_batch else None,
        document_id=document_id,
    )

    try:
        await asyncio.to_thread(
            db_service.save_share_chat_messages,
            share_token=token,
            user_content=body.question,
            assistant_content=answer,
        )
    except RuntimeError as exc:
        print(f"[share_chat] Warning: could not persist chat message: {exc}")

    return ChatResponse(
        document_id=document_id,
        batch_id=share.get("batch_id"),
        question=body.question,
        answer=answer,
        sources_used=sources_used,
    )


# ── Endpoint: Streaming Share Chat (SSE) — public ─────────────────────────────

@app.post(
    "/api/share/{token}/chat/stream",
    summary="Streaming RAG chat via share link (SSE, public)",
    tags=["Sharing"],
)
@limiter.limit("10/minute")
async def share_chat_stream(request: Request, token: str, body: ShareChatRequest):
    """
    SSE streaming version of POST /api/share/{token}/chat.
    Persists Q&A messages to Postgres on both fresh generations and cache hits.
    """
    share = await asyncio.to_thread(_get_active_share, token)
    is_batch = bool(share.get("batch_id"))
    document_id = None if is_batch else share["document_id"]

    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    scope_id = share.get("batch_id") or document_id or token
    question = body.question
    history = [h.model_dump() for h in body.chat_history]

    def _persist_share_turn(assembled: str) -> None:
        try:
            db_service.save_share_chat_messages(
                share_token=token,
                user_content=question,
                assistant_content=assembled,
            )
        except RuntimeError as exc:
            print(f"[share_chat_stream] Warning: could not persist chat message: {exc}")

    return _build_sse_rag_response(
        scope_id=scope_id,
        question=question,
        history=history,
        batch_id=share.get("batch_id") if is_batch else None,
        document_id=document_id,
        on_complete=_persist_share_turn,
    )


def _resolve_share_document_id(share: dict, document_id: Optional[str]) -> str:
    """
    Resolve which document a shared-link comment action applies to.

    - Single-document share: always use share['document_id']; any
      caller-supplied document_id is ignored (it can only be that one doc).
    - Batch share: the caller MUST supply document_id, and it must actually
      belong to this batch — this prevents a guest from passing an arbitrary
      document_id belonging to someone else's document.
    """
    if share.get("batch_id"):
        batch = share.get("upload_batches") or {}
        valid_ids = {d["id"] for d in (batch.get("documents") or [])}
        if not document_id or document_id not in valid_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="A valid document_id (belonging to this shared batch) is required.",
            )
        return document_id
    return share["document_id"]


@app.get(
    "/api/share/{token}/comments",
    response_model=list[CommentResponse],
    summary="List comments for a shared document or a document within a shared batch (public)",
    tags=["Comments"],
)
@limiter.limit("30/minute")
async def list_shared_comments(request: Request, token: str, document_id: Optional[str] = None):
    share = _get_active_share(token)
    resolved_document_id = _resolve_share_document_id(share, document_id)
    flat = db_service.get_comments(resolved_document_id)
    return _thread_comments(flat, requesting_user_id=None)


@app.post(
    "/api/share/{token}/comments",
    response_model=CommentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Post a comment on a shared document or a document within a shared batch (guests welcome)",
    tags=["Comments"],
)
@limiter.limit("5/minute")
async def post_shared_comment(
    request: Request,
    token: str,
    body: CommentCreate,
    document_id: Optional[str] = None,
):
    share = _get_active_share(token)
    resolved_document_id = _resolve_share_document_id(share, document_id)

    if not body.content.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Comment content must not be empty.",
        )
    if not body.author_name.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please enter a display name.",
        )

    try:
        row = db_service.create_comment(
            document_id=resolved_document_id,
            content=body.content.strip(),
            author_name=body.author_name.strip(),
            user_id=None,
            parent_id=body.parent_id,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return CommentResponse(
        id=row["id"],
        parent_id=row.get("parent_id"),
        author_name=row["author_name"],
        content=row["content"],
        created_at=row["created_at"],
        is_own=False,
    )


@app.post(
    "/api/documents/{document_id}/comments",
    response_model=CommentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Post a comment as the document owner",
    tags=["Comments"],
)
async def post_owner_comment(
    document_id: str,
    body: CommentCreate,
    user_id: str = Depends(get_current_user),
):
    if not body.content.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Comment content must not be empty.",
        )

    try:
        row = db_service.create_comment(
            document_id=document_id,
            content=body.content.strip(),
            author_name=(body.author_name.strip() or "You"),
            user_id=user_id,
            parent_id=body.parent_id,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return CommentResponse(
        id=row["id"],
        parent_id=row.get("parent_id"),
        author_name=row["author_name"],
        content=row["content"],
        created_at=row["created_at"],
        is_own=True,
    )


@app.get(
    "/api/documents/{document_id}/comments",
    response_model=list[CommentResponse],
    summary="List all comments on a document (owner only)",
    tags=["Comments"],
)
async def list_document_comments(
    document_id: str,
    user_id: str = Depends(get_current_user),
):
    flat = db_service.get_comments(document_id)
    return _thread_comments(flat, requesting_user_id=user_id)


@app.delete(
    "/api/comments/{comment_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a comment (and its replies)",
    tags=["Comments"],
)
async def delete_comment(
    comment_id: str,
    user_id: str = Depends(get_current_user),
):
    deleted = db_service.delete_comment(comment_id=comment_id, user_id=user_id)
    if not deleted:
        deleted = db_service.owner_delete_comment(
            comment_id=comment_id, owner_user_id=user_id
        )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Comment not found or you are not authorised to delete it.",
        )
    return {"message": "Comment deleted successfully."}


# ════════════════════════════════════════════════════════════════════════════
#  SHARE INVITE VIA EMAIL (BREVO API)
# ════════════════════════════════════════════════════════════════════════════

class ShareInviteRequest(BaseModel):
    recipient_email: EmailStr  # Validates email format (requires pydantic[email])
    sender_name: str = Field(
        default="Someone",
        min_length=1,
        max_length=80,
        description="Display name of the sender. Maximum 80 characters.",
    )


async def _send_share_invite_email(
    *,
    recipient_email: str,
    sender_name: str,
    subject_target_name: str,
    card_title: str,
    card_subtitle: str,
    share_url: str,
) -> None:
    """
    Shared Brevo transactional-email sender used by both the single-document
    and batch invite endpoints. Raises HTTPException on any failure.
    """
    import httpx

    brevo_api_key = os.environ.get("BREVO_API_KEY", "").strip()
    sender_email = os.environ.get("BREVO_SENDER_EMAIL", "no-reply@pdfintellect.com").strip()
    from_name = os.environ.get("BREVO_SENDER_NAME", "PDF Intellect").strip()

    if not brevo_api_key:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=(
                "Email sending is not configured. "
                "Add BREVO_API_KEY to your backend/.env file."
            ),
        )

    html_body = f"""
    <div style="font-family:Inter,sans-serif;background:#0a0a0f;padding:40px 0;min-height:100vh">
      <div style="max-width:520px;margin:0 auto;background:#111117;border:1px solid #2a2a3a;border-radius:20px;overflow:hidden">
        <!-- Header -->
        <div style="background:linear-gradient(135deg,#6d28d9,#4f46e5);padding:36px 40px;text-align:center">
          <div style="font-size:24px;font-weight:700;color:#fff;letter-spacing:-0.5px">📄 PDF Intellect</div>
          <div style="font-size:13px;color:rgba(255,255,255,0.7);margin-top:4px">AI Document Assistant</div>
        </div>
        <!-- Body -->
        <div style="padding:36px 40px">
          <p style="color:#e5e7eb;font-size:15px;line-height:1.6;margin:0 0 20px">
            Hi there,<br><br>
            <strong style="color:#fff">{sender_name}</strong> has shared {subject_target_name} with you on
            <strong style="color:#fff">PDF Intellect</strong>:
          </p>
          <!-- Doc card -->
          <div style="background:#1a1a2e;border:1px solid #2a2a3a;border-radius:14px;padding:20px 24px;margin-bottom:28px">
            <div style="display:flex;align-items:center;gap:12px">
              <div style="background:linear-gradient(135deg,#6d28d9,#4f46e5);border-radius:10px;width:40px;height:40px;display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0">📄</div>
              <div>
                <div style="color:#f3f4f6;font-weight:600;font-size:14px">{card_title}</div>
                <div style="color:#6b7280;font-size:12px;margin-top:2px">{card_subtitle}</div>
              </div>
            </div>
          </div>
          <!-- CTA -->
          <div style="text-align:center;margin-bottom:28px">
            <a href="{share_url}"
               style="display:inline-block;background:linear-gradient(135deg,#6d28d9,#4f46e5);color:#fff;text-decoration:none;font-weight:600;font-size:14px;border-radius:12px;padding:14px 32px;box-shadow:0 4px 20px rgba(109,40,217,0.4)">
              View Document →
            </a>
          </div>
          <p style="color:#6b7280;font-size:12px;text-align:center;margin:0">
            You can view the summary, ask the AI questions, and leave comments.<br>
            No account or sign-up required.
          </p>
        </div>
        <!-- Footer -->
        <div style="border-top:1px solid #2a2a3a;padding:20px 40px;text-align:center">
          <p style="color:#4b5563;font-size:11px;margin:0">
            This invitation was sent via PDF Intellect. If you weren't expecting this, you can safely ignore it.
          </p>
        </div>
      </div>
    </div>
    """

    payload = {
        "sender": {"name": from_name, "email": sender_email},
        "to": [{"email": recipient_email}],
        "subject": f"{sender_name} shared \"{card_title}\" with you",
        "htmlContent": html_body,
    }
    headers = {
        "accept": "application/json",
        "api-key": brevo_api_key,
        "content-type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post(
                "https://api.brevo.com/v3/smtp/email",
                json=payload,
                headers=headers,
            )
            if res.status_code not in (200, 201, 202):
                res_data = res.json() if res.headers.get("content-type") == "application/json" else {}
                err_msg = res_data.get("message") or res.text
                raise Exception(f"Brevo API Error ({res.status_code}): {err_msg}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to send email via Brevo: {exc}",
        )


@app.post(
    "/api/documents/{document_id}/share/invite",
    status_code=status.HTTP_200_OK,
    summary="Send a share-link invitation email to a recipient via Brevo",
    tags=["Sharing"],
)
@limiter.limit("3/minute")
async def send_share_invite(
    request: Request,
    document_id: str,
    body: ShareInviteRequest,
    user_id: str = Depends(get_current_user),
):
    """
    Sends a formatted email to `recipient_email` containing the document's
    active share link using Brevo's transactional API. Requires BREVO_API_KEY in .env.
    """
    try:
        share = db_service.create_share(document_id=document_id, user_id=user_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    share_url = _build_share_url(share["share_token"], request=request)

    doc = db_service.get_document_by_id(document_id, user_id=user_id)
    file_name = doc.get("file_name", "a document") if doc else "a document"

    await _send_share_invite_email(
        recipient_email=body.recipient_email,
        sender_name=body.sender_name,
        subject_target_name="a document",
        card_title=file_name,
        card_subtitle="Shared with you · No account needed",
        share_url=share_url,
    )

    return {
        "message": f"Invitation sent to {body.recipient_email}.",
        "share_url": share_url,
    }


@app.post(
    "/api/batches/{batch_id}/share/invite",
    status_code=status.HTTP_200_OK,
    summary="Send a share-link invitation email for an entire upload batch via Brevo",
    tags=["Sharing"],
)
@limiter.limit("3/minute")
async def send_batch_share_invite(
    request: Request,
    batch_id: str,
    body: ShareInviteRequest,
    user_id: str = Depends(get_current_user),
):
    batch = db_service.get_batch_by_id(batch_id, user_id=user_id)
    if not batch:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found or you do not have permission to access it.",
        )

    try:
        share = db_service.create_share(user_id=user_id, batch_id=batch_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    share_url = _build_share_url(share["share_token"], request=request)

    doc_count = len(batch.get("documents") or [])
    batch_title = batch.get("title") or f"{doc_count} documents"

    await _send_share_invite_email(
        recipient_email=body.recipient_email,
        sender_name=body.sender_name,
        subject_target_name=f"{doc_count} documents",
        card_title=batch_title,
        card_subtitle=f"Shared batch · {doc_count} files · No account needed",
        share_url=share_url,
    )

    return {
        "message": f"Invitation sent to {body.recipient_email}.",
        "share_url": share_url,
    }