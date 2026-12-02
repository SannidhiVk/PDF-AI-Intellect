import io
import unittest
from fastapi.testclient import TestClient

import tests.test_helpers  # noqa: F401
from app.auth import get_current_user
from app.main import MAX_PDF_BYTES, app


class TestAuthAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        app.dependency_overrides.clear()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_protected_routes_require_bearer_token(self) -> None:
        res = self.client.get("/api/batches")
        self.assertIn(res.status_code, (401, 403))

        res_chat = self.client.post("/api/chat", json={"document_id": "d1", "question": "hi"})
        self.assertIn(res_chat.status_code, (401, 403))

    def test_invalid_share_token_rejected_before_db(self) -> None:
        for bad_token in ("short", "../../etc/passwd", "bad!token@chars"):
            res = self.client.get(f"/api/share/{bad_token}")
            self.assertEqual(res.status_code, 404)

    def test_upload_rejects_non_pdf_file(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: "user-123"
        res = self.client.post(
            "/api/process-pdf",
            files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
        )
        self.assertEqual(res.status_code, 422)

    def test_upload_rejects_oversized_pdf(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: "user-123"
        oversized = b"%PDF-1.4\n" + (b"A" * (MAX_PDF_BYTES + 1))
        res = self.client.post(
            "/api/process-pdf",
            files={"file": ("big.pdf", io.BytesIO(oversized), "application/pdf")},
        )
        self.assertEqual(res.status_code, 413)

        res_job = self.client.post(
            "/api/jobs/process-batch",
            files={"files": ("big.pdf", io.BytesIO(oversized), "application/pdf")},
        )
        self.assertEqual(res_job.status_code, 413)

    def test_chat_rejects_whitespace_question_and_missing_scope(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: "user-123"

        res_ws = self.client.post(
            "/api/chat",
            json={"document_id": "doc-1", "question": "   "},
        )
        self.assertEqual(res_ws.status_code, 422)

        res_no_scope = self.client.post(
            "/api/chat",
            json={"question": "What is this about?"},
        )
        self.assertEqual(res_no_scope.status_code, 422)

    def test_chat_rejects_oversized_question_or_history(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: "user-123"

        res_long_q = self.client.post(
            "/api/chat",
            json={"document_id": "doc-1", "question": "x" * 2001},
        )
        self.assertEqual(res_long_q.status_code, 422)

        res_long_hist = self.client.post(
            "/api/chat",
            json={
                "document_id": "doc-1",
                "question": "Summary?",
                "chat_history": [{"role": "user", "content": "hi"}] * 21,
            },
        )
        self.assertEqual(res_long_hist.status_code, 422)


if __name__ == "__main__":
    unittest.main()
