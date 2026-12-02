import json
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

import tests.test_helpers  # noqa: F401
from tests.test_helpers import FakeRedisClient
from app.auth import get_current_user
from app.main import app
from app.services import redis_service


def _parse_sse_events(raw_text: str) -> list[dict]:
    events = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


class TestChatAndStreaming(unittest.TestCase):
    def setUp(self) -> None:
        app.dependency_overrides.clear()
        app.dependency_overrides[get_current_user] = lambda: "user-1"
        self.client = TestClient(app)

        self.fake_redis = FakeRedisClient()
        self._orig_client = redis_service._client
        self._orig_enabled = redis_service._cache_enabled
        redis_service._client = self.fake_redis
        redis_service._cache_enabled = True

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        redis_service._client = self._orig_client
        redis_service._cache_enabled = self._orig_enabled

    def test_chat_returns_404_when_document_not_owned(self) -> None:
        with patch("app.services.db_service.get_document_by_id", return_value=None):
            res = self.client.post(
                "/api/chat",
                json={"document_id": "foreign-doc", "question": "Secret?"},
            )
        self.assertEqual(res.status_code, 404)

    def test_sync_chat_uses_and_populates_tier2_cache(self) -> None:
        with patch("app.services.db_service.get_document_by_id", return_value={"id": "doc-1"}), \
             patch("app.services.ai_service.generate_query_embedding", return_value=[0.1] * 768) as m_emb, \
             patch("app.services.db_service.search_similar_chunks", return_value=["Revenue grew 20%."]), \
             patch("app.services.ai_service.generate_rag_answer", return_value="Revenue grew **20%**.") as m_llm:
            r1 = self.client.post("/api/chat", json={"document_id": "doc-1", "question": "Growth?"})
            r2 = self.client.post("/api/chat", json={"document_id": "doc-1", "question": "Growth?"})

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["answer"], "Revenue grew **20%**.")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["answer"], "Revenue grew **20%**.")
        # Second call hit Tier-2 cache and skipped embedding + LLM
        self.assertEqual(m_emb.call_count, 1)
        self.assertEqual(m_llm.call_count, 1)

    def test_chat_stream_and_multi_stream_sse(self) -> None:
        with patch("app.services.db_service.get_document_by_id", return_value={"id": "doc-a"}), \
             patch("app.services.ai_service.generate_query_embedding", return_value=[0.2] * 768), \
             patch("app.services.db_service.search_similar_chunks_multi", return_value=[{"text": "A", "source": "a.pdf"}]), \
             patch("app.services.ai_service.stream_rag_answer", return_value=iter(["Hello ", "world"])):
            res = self.client.post(
                "/api/chat/multi/stream",
                json={"document_ids": ["doc-a", "doc-b"], "question": "Summarize both"},
            )

        self.assertEqual(res.status_code, 200)
        events = _parse_sse_events(res.text)
        types_seen = [e["type"] for e in events]
        self.assertEqual(types_seen, ["source_count", "token", "token", "done"])
        tokens = "".join(e["token"] for e in events if e["type"] == "token")
        self.assertEqual(tokens, "Hello world")

        # Subsequent single-doc stream test verifies cache hit event
        with patch("app.services.db_service.get_document_by_id", return_value={"id": "doc-s"}), \
             patch("app.services.ai_service.generate_query_embedding", return_value=[0.2] * 768), \
             patch("app.services.db_service.search_similar_chunks", return_value=["ctx"]), \
             patch("app.services.ai_service.stream_rag_answer", return_value=iter(["Cached ", "ans"])) as m_stream:
            s1 = self.client.post("/api/chat/stream", json={"document_id": "doc-s", "question": "Q1"})
            s2 = self.client.post("/api/chat/stream", json={"document_id": "doc-s", "question": "Q1"})

        self.assertEqual(s1.status_code, 200)
        self.assertEqual(s2.status_code, 200)
        self.assertEqual(m_stream.call_count, 1)
        s2_events = _parse_sse_events(s2.text)
        self.assertTrue(s2_events[0].get("cached"))
        self.assertEqual(s2_events[1]["token"], "Cached ans")

    def test_share_chat_stream_persists_history_even_on_cache_hit(self) -> None:
        valid_token = "a" * 32
        active_share = {"document_id": "doc-shared", "batch_id": None, "created_at": "2099-01-01T00:00:00Z"}

        with patch("app.services.db_service.get_share_by_token", return_value=active_share), \
             patch("app.services.ai_service.generate_query_embedding", return_value=[0.3] * 768), \
             patch("app.services.db_service.search_similar_chunks", return_value=["Shared text"]), \
             patch("app.services.ai_service.stream_rag_answer", return_value=iter(["Shared answer"])), \
             patch("app.services.db_service.save_share_chat_messages") as m_save:
            r1 = self.client.post(f"/api/share/{valid_token}/chat/stream", json={"question": "Who?"})
            r2 = self.client.post(f"/api/share/{valid_token}/chat/stream", json={"question": "Who?"})

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(m_save.call_count, 2)


if __name__ == "__main__":
    unittest.main()
