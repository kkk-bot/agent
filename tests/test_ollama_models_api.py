import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from main import MODEL_NAME, app


class OllamaModelsApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_lists_installed_models_and_default_availability(self) -> None:
        installed = [
            {
                "name": "qwen3:4b-instruct",
                "size": 2_600_000_000,
                "modified_at": "2026-08-17T00:00:00Z",
                "family": "qwen3",
            },
            {
                "name": MODEL_NAME,
                "size": 1_900_000_000,
                "modified_at": "2026-08-16T00:00:00Z",
                "family": "qwen2",
            },
        ]
        with patch(
            "main.fetch_ollama_models",
            new=AsyncMock(return_value=installed),
        ):
            response = self.client.get("/ollama/models")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["default_model"], MODEL_NAME)
        self.assertTrue(response.json()["default_model_available"])
        self.assertEqual(response.json()["models"], installed)

    def test_reports_ollama_connection_failure(self) -> None:
        request = httpx.Request("GET", "http://localhost:11434/api/tags")
        with patch(
            "main.fetch_ollama_models",
            new=AsyncMock(side_effect=httpx.ConnectError("offline", request=request)),
        ):
            response = self.client.get("/ollama/models")

        self.assertEqual(response.status_code, 503)
        self.assertIn("Ollama", response.json()["detail"])

    def test_chat_forwards_selected_model_to_ollama(self) -> None:
        captured_payload = {}

        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"message": {"content": "测试回复"}}

        class FakeClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback) -> None:
                return None

            async def post(self, url, json):
                captured_payload.update(json)
                return FakeResponse()

        with (
            patch("main.httpx.AsyncClient", FakeClient),
            patch("main.retrieve_context_and_sources", return_value=("", [])),
            patch(
                "main.retrieve_population_context_and_sources",
                return_value=("", []),
            ),
            patch("main.save_conversation") as save_conversation,
        ):
            response = self.client.post(
                "/chat",
                json={"message": "测试", "model_name": "fixture-switch:4b"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(captured_payload["model"], "fixture-switch:4b")
        save_conversation.assert_called_once_with(
            "测试", "测试回复", "fixture-switch:4b"
        )


if __name__ == "__main__":
    unittest.main()
