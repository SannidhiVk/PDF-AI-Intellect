import unittest
from fastapi.testclient import TestClient

import tests.test_helpers  # noqa: F401
from app.main import app


class TestHealthAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_root_and_health_endpoints(self) -> None:
        for path in ("/", "/health"):
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "ok")
            self.assertIn("cache", body)
            self.assertIn("worker_mode", body)
            self.assertIn("timestamp", body)

    def test_security_headers_present(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(res.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")
        self.assertEqual(res.headers.get("Permissions-Policy"), "geolocation=(), microphone=()")

    def test_cors_allows_localhost_and_vercel_previews(self) -> None:
        for origin in ("http://localhost:3000", "https://pdf-ai-preview.vercel.app"):
            res = self.client.options(
                "/api/chat",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("access-control-allow-origin"), origin)


if __name__ == "__main__":
    unittest.main()
