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


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _emb_key(question):
    return f"emb:{_sha256(question)}"


def _rag_key(scope_id, question):
    return f"rag:{_sha256(scope_id + '|' + question)}"


def get_cached_embedding(question):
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


def set_cached_embedding(question, embedding, ttl=86_400):
    if not _cache_enabled or _client is None:
        return
    try:
        _client.setex(_emb_key(question), ttl, json.dumps(embedding))
    except Exception as exc:
        logger.debug("[redis_service] set_cached_embedding error (non-fatal): %s", exc)


def get_cached_rag_answer(scope_id, question):
    if not _cache_enabled or _client is None:
        return None
    try:
        raw = _client.get(_rag_key(scope_id, question))
        if raw is None:
            return None
        return raw.decode("utf-8")
    except Exception as exc:
        logger.debug("[redis_service] get_cached_rag_answer error (non-fatal): %s", exc)
        return None


def set_cached_rag_answer(scope_id, question, answer, ttl=3_600):
    if not _cache_enabled or _client is None:
        return
    try:
        _client.setex(_rag_key(scope_id, question), ttl, answer.encode("utf-8"))
    except Exception as exc:
        logger.debug("[redis_service] set_cached_rag_answer error (non-fatal): %s", exc)


def is_cache_enabled():
    return _cache_enabled
