"""
redis_service.py
-----------------
Two-tier Redis Cloud caching layer for PDF AI Intellect.

Tier 1 — Query Embedding Cache
  Key:  emb:<sha256(question)>
  TTL:  24 hours (86 400 s)
  Benefit: Same question never hits the Gemini embedding API twice.
           Typical embedding call: ~200 ms -> cache hit: ~2 ms.

Tier 2 — RAG Answer Cache
  Key:  rag:<sha256(scope_id + "|" + question)>
        where scope_id = batch_id or document_id (or comma-joined doc IDs)
  TTL:  1 hour (3 600 s)
  Benefit: Identical question on the same document skips both vector search
           AND the Groq LLM call -> response is instantaneous.

Graceful Degradation
  If REDIS_URL is not set, or if Redis is unreachable at any point, all
  cache operations silently return None (get) or are skipped (set).
  The application continues to work exactly as it did before -- no crashes,
  no user-visible errors.  A one-time WARNING is logged at startup so the
  developer is aware caching is disabled.

Connection
  Uses redis-py's ConnectionPool with socket_timeout=1 s so a slow/dead
  Redis never blocks an API request for more than 1 second.
"""

import hashlib
import json
import logging
import os

logger = logging.getLogger("redis_service")

# -- Attempt to import redis --------------------------------------------------
try:
    import redis
    _redis_available = True
except ImportError:
    logger.warning("[redis_service] redis package not installed -- caching disabled.")
    _redis_available = False

# -- Build the connection pool once at module load ----------------------------
_pool = None
_client = None
_cache_enabled = False

_REDIS_URL = os.environ.get("REDIS_URL", "").strip()

if _redis_available and _REDIS_URL:
    try:
        _pool = redis.ConnectionPool.from_url(
            _REDIS_URL,
            max_connections=10,
            socket_connect_timeout=2,
            socket_timeout=1,
            decode_responses=False,
        )
        _client = redis.Redis(connection_pool=_pool)
        _client.ping()
        _cache_enabled = True
        logger.info("[redis_service] Redis Cloud connected -- caching ENABLED.")
    except Exception as exc:
        logger.warning(
            "[redis_service] Could not connect to Redis (%s). "
            "Caching is DISABLED -- app will work normally without it.",
            exc,
        )
        _client = None
else:
    if _redis_available:
        logger.info(
            "[redis_service] REDIS_URL not set -- caching DISABLED "
            "(add REDIS_URL to backend/.env to enable)."
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _history_digest(chat_history: list[dict] | None) -> str:
    """Compact deterministic digest of the active chat window (last 12 turns)."""
    if not chat_history:
        return "none"
    normalized = [
        {"role": m.get("role", "user"), "content": m.get("content", "")}
        for m in chat_history[-12:]
    ]
    return _sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False))


def _scope_ver_key(scope_id: str) -> str:
    return f"scope_ver:{_sha256(scope_id)}"


def _get_scope_version(scope_id: str) -> str:
    """Return current monotonic version for a document/batch scope (O(1) lookup)."""
    if not _cache_enabled or _client is None:
        return "0"
    try:
        raw = _client.get(_scope_ver_key(scope_id))
        if raw is None:
            return "0"
        return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception as exc:
        logger.debug("[redis_service] _get_scope_version error (non-fatal): %s", exc)
        return "0"


def invalidate_scope_cache(scope_id: str) -> None:
    """
    Invalidate all Tier-2 RAG answers for a document/batch/multi-doc scope
    in O(1) time by bumping its version counter (avoids expensive KEYS/SCAN).
    """
    if not scope_id or not _cache_enabled or _client is None:
        return
    try:
        key = _scope_ver_key(scope_id)
        _client.incr(key)
        # Keep version key longer than the 1h RAG answer TTL
        _client.expire(key, 86_400)
    except Exception as exc:
        logger.debug("[redis_service] invalidate_scope_cache error (non-fatal): %s", exc)


def invalidate_scopes(scope_ids: list[str]) -> None:
    """Invalidate multiple scope keys (e.g. a batch and its child documents)."""
    for sid in scope_ids:
        if sid:
            invalidate_scope_cache(sid)


def _emb_key(question: str) -> str:
    return f"emb:{_sha256(question)}"


def _rag_key(
    scope_id: str,
    question: str,
    chat_history: list[dict] | None = None,
    version: str = "0",
) -> str:
    hist_hash = _history_digest(chat_history)
    return f"rag:v{version}:{_sha256(scope_id + '|' + hist_hash + '|' + question)}"


def get_cached_embedding(question: str):
    if not _cache_enabled or _client is None:
        return None
    try:
        raw = _client.get(_emb_key(question))
        if raw is None:
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.debug("[redis_service] get_cached_embedding error (non-fatal): %s", exc)
        return None


def set_cached_embedding(question: str, embedding, ttl: int = 86_400) -> None:
    if not _cache_enabled or _client is None:
        return
    try:
        _client.setex(_emb_key(question), ttl, json.dumps(embedding))
    except Exception as exc:
        logger.debug("[redis_service] set_cached_embedding error (non-fatal): %s", exc)


def get_cached_rag_answer(
    scope_id: str,
    question: str,
    chat_history: list[dict] | None = None,
):
    if not _cache_enabled or _client is None:
        return None
    try:
        ver = _get_scope_version(scope_id)
        raw = _client.get(_rag_key(scope_id, question, chat_history, version=ver))
        if raw is None:
            return None
        return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception as exc:
        logger.debug("[redis_service] get_cached_rag_answer error (non-fatal): %s", exc)
        return None


def set_cached_rag_answer(
    scope_id: str,
    question: str,
    answer: str,
    ttl: int = 3_600,
    chat_history: list[dict] | None = None,
) -> None:
    if not _cache_enabled or _client is None:
        return
    try:
        ver = _get_scope_version(scope_id)
        _client.setex(
            _rag_key(scope_id, question, chat_history, version=ver),
            ttl,
            answer.encode("utf-8"),
        )
    except Exception as exc:
        logger.debug("[redis_service] set_cached_rag_answer error (non-fatal): %s", exc)


def is_cache_enabled() -> bool:
    return _cache_enabled


def get_redis_client():
    """Return the shared Redis client if connected, else None."""
    return _client if _cache_enabled else None


def get_redis_url() -> str:
    """Return configured REDIS_URL (empty string if unset)."""
    return _REDIS_URL
