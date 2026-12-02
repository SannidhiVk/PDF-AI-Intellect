"""
Shared test bootstrap and lightweight fake Redis client.

Sets deterministic dummy environment variables BEFORE importing `app.main`
so tests never require live Supabase/Groq/Gemini/Redis credentials.
"""

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Prevent load_dotenv() inside main.py from failing startup checks in CI/offline tests
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-anon-key")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "test-service-key")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ["REDIS_URL"] = ""
os.environ["USE_EXTERNAL_WORKER"] = "false"


class FakeRedisClient:
    """Minimal in-memory Redis substitute supporting get/setex/incr/expire/delete/rpush/blpop."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.lists: dict[str, list[bytes]] = {}
        self.ttls: dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str):
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value) -> bool:
        if isinstance(value, str):
            value = value.encode("utf-8")
        self.store[key] = value
        self.ttls[key] = ttl
        return True

    def incr(self, key: str) -> int:
        cur = int(self.store.get(key, b"0").decode("utf-8")) + 1
        self.store[key] = str(cur).encode("utf-8")
        return cur

    def expire(self, key: str, ttl: int) -> bool:
        self.ttls[key] = ttl
        return True

    def delete(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0

    def rpush(self, key: str, value) -> int:
        if isinstance(value, str):
            value = value.encode("utf-8")
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def blpop(self, key: str, timeout: int = 0):
        lst = self.lists.get(key)
        if not lst:
            return None
        return (key.encode("utf-8"), lst.pop(0))
