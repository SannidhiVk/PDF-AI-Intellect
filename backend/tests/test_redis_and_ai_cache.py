import unittest
from unittest.mock import MagicMock, patch

import tests.test_helpers  # noqa: F401
from tests.test_helpers import FakeRedisClient
from app.services import ai_service, redis_service


class TestRedisAndAiCache(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeRedisClient()
        self._orig_client = redis_service._client
        self._orig_enabled = redis_service._cache_enabled
        redis_service._client = self.fake
        redis_service._cache_enabled = True

    def tearDown(self) -> None:
        redis_service._client = self._orig_client
        redis_service._cache_enabled = self._orig_enabled

    def test_tier2_cache_separates_chat_history_contexts(self) -> None:
        redis_service.set_cached_rag_answer("doc-1", "Explain point 2", "Standalone answer")
        redis_service.set_cached_rag_answer(
            "doc-1",
            "Explain point 2",
            "Follow-up answer",
            chat_history=[{"role": "user", "content": "List the 3 risks"}],
        )

        self.assertEqual(
            redis_service.get_cached_rag_answer("doc-1", "Explain point 2"),
            "Standalone answer",
        )
        self.assertEqual(
            redis_service.get_cached_rag_answer(
                "doc-1",
                "Explain point 2",
                chat_history=[{"role": "user", "content": "List the 3 risks"}],
            ),
            "Follow-up answer",
        )

    def test_scope_cache_invalidation_bumps_version(self) -> None:
        redis_service.set_cached_rag_answer("doc-42", "What is revenue?", "$10M")
        self.assertEqual(redis_service.get_cached_rag_answer("doc-42", "What is revenue?"), "$10M")

        redis_service.invalidate_scope_cache("doc-42")
        self.assertIsNone(redis_service.get_cached_rag_answer("doc-42", "What is revenue?"))

    def test_graceful_degradation_when_redis_errors(self) -> None:
        broken = MagicMock()
        broken.get.side_effect = ConnectionError("Redis down")
        broken.setex.side_effect = ConnectionError("Redis down")
        redis_service._client = broken

        self.assertIsNone(redis_service.get_cached_embedding("q"))
        self.assertIsNone(redis_service.get_cached_rag_answer("doc-1", "q"))
        # Must not raise
        redis_service.set_cached_embedding("q", [0.1, 0.2])
        redis_service.set_cached_rag_answer("doc-1", "q", "ans")

    def test_query_embedding_uses_tier1_cache(self) -> None:
        fake_resp = MagicMock()
        fake_emb = MagicMock()
        fake_emb.values = [0.25] * 768
        fake_resp.embeddings = [fake_emb]

        with patch.object(ai_service, "_gemini_client", MagicMock()), \
             patch.object(ai_service, "_embed_call", return_value=fake_resp) as mock_embed:
            v1 = ai_service.generate_query_embedding("What is the SLA?")
            v2 = ai_service.generate_query_embedding("What is the SLA?")

        self.assertEqual(len(v1), 768)
        self.assertEqual(v1, v2)
        self.assertEqual(mock_embed.call_count, 1)

    def test_rate_limit_predicate(self) -> None:
        self.assertTrue(ai_service._is_rate_limit_error(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertFalse(ai_service._is_rate_limit_error(ValueError("Invalid API key")))


if __name__ == "__main__":
    unittest.main()
