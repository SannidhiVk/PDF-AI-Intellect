import io
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from fastapi.testclient import TestClient

import tests.test_helpers  # noqa: F401
from tests.test_pdf_service import _make_pdf_bytes
from app.auth import get_current_user
from app.main import app
from app.services import job_service


class TestJobsAndBatches(unittest.TestCase):
    def setUp(self) -> None:
        app.dependency_overrides.clear()
        app.dependency_overrides[get_current_user] = lambda: "user-1"
        job_service.clear_memory_store()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        job_service.clear_memory_store()

    def test_async_batch_job_submit_and_poll(self) -> None:
        pdf_bytes = _make_pdf_bytes(["Quarterly engineering metrics and uptime targets."])

        with patch("app.services.db_service.create_batch", return_value={"id": "batch-1", "created_at": "2026-01-01T00:00:00Z"}), \
             patch("app.services.ai_service.generate_embeddings_batch", return_value=[[0.1] * 768]), \
             patch("app.services.ai_service.generate_summary", return_value="### Summary\nUptime targets."), \
             patch("app.services.db_service.save_document_metadata", return_value={"id": "doc-1", "word_count": 3}), \
             patch("app.services.db_service.store_document_chunks"):
            submit_res = self.client.post(
                "/api/jobs/process-batch",
                files={"files": ("report.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            )

        self.assertEqual(submit_res.status_code, 202)
        payload = submit_res.json()
        job_id = payload["job_id"]
        self.assertEqual(payload["batch_id"], "batch-1")

        # TestClient completes FastAPI BackgroundTasks before returning the response
        status_res = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(status_res.status_code, 200)
        status_body = status_res.json()
        self.assertEqual(status_body["status"], "completed")
        self.assertEqual(status_body["processed_files"], 1)
        self.assertEqual(len(status_body["result"]["documents"]), 1)
        self.assertEqual(status_body["result"]["documents"][0]["file_name"], "report.pdf")

        # Another user cannot view this job
        app.dependency_overrides[get_current_user] = lambda: "other-user"
        forbidden_res = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(forbidden_res.status_code, 404)

    def test_batch_fail_open_and_total_failure_cleanup(self) -> None:
        good_pdf = _make_pdf_bytes(["Valid PDF content with clear text for extraction."])
        empty_pdf = _make_pdf_bytes([""])

        with patch("app.services.db_service.create_batch", return_value={"id": "batch-2", "created_at": "2026-01-01T00:00:00Z"}), \
             patch("app.services.ai_service.generate_embeddings_batch", return_value=[[0.1] * 768]), \
             patch("app.services.ai_service.generate_summary", return_value="Summary"), \
             patch("app.services.db_service.save_document_metadata", return_value={"id": "doc-2", "word_count": 1}), \
             patch("app.services.db_service.store_document_chunks"), \
             patch("app.services.db_service.delete_batch") as m_del:
            res = self.client.post(
                "/api/process-batch",
                files=[
                    ("files", ("good.pdf", io.BytesIO(good_pdf), "application/pdf")),
                    ("files", ("empty.pdf", io.BytesIO(empty_pdf), "application/pdf")),
                ],
            )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(len(res.json()["documents"]), 1)
        self.assertEqual(len(res.json()["failed"]), 1)
        m_del.assert_not_called()

        # Total failure cleans up empty batch shell and returns 422
        with patch("app.services.db_service.create_batch", return_value={"id": "batch-3", "created_at": "2026-01-01T00:00:00Z"}), \
             patch("app.services.db_service.delete_batch") as m_del_all:
            res_fail = self.client.post(
                "/api/process-batch",
                files=[("files", ("empty.pdf", io.BytesIO(empty_pdf), "application/pdf"))],
            )
        self.assertEqual(res_fail.status_code, 422)
        m_del_all.assert_called_once_with(batch_id="batch-3", user_id="user-1")

    def test_share_lazy_expiry_revokes_after_10_days(self) -> None:
        token = "b" * 32
        expired_ts = (datetime.now(timezone.utc) - timedelta(days=11)).isoformat()
        share_row = {"document_id": "doc-1", "batch_id": None, "created_at": expired_ts}

        with patch("app.services.db_service.get_share_by_token", return_value=share_row), \
             patch("app.services.db_service.revoke_share_by_token") as m_revoke:
            res = self.client.get(f"/api/share/{token}")

        self.assertEqual(res.status_code, 404)
        self.assertIn("expired", res.json()["detail"].lower())
        m_revoke.assert_called_once_with(token)


if __name__ == "__main__":
    unittest.main()
