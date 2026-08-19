import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app
from population_db import init_database


class ModelBenchmarkApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "benchmark.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        self._seed_profiles(connection)
        connection.close()
        self.connection_patch = patch("main.get_connection", side_effect=connection_factory)
        self.connection_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.connection_patch.stop()
        self.temp_directory.cleanup()

    def _seed_profiles(self, connection: sqlite3.Connection) -> None:
        for index in (1, 2):
            profile_id = f"profile_benchmark_{index}"
            connection.execute(
                """
                INSERT INTO active_agent_profiles (
                    profile_id, project_id, persona_id, source_agent_id,
                    cohort_id, display_name, status, current_version,
                    represented_weight, created_at, updated_at
                ) VALUES (?, 'default', ?, ?, 'cohort_fixture', ?, 'active', 1,
                    1000, '2026-08-19', '2026-08-19')
                """,
                (
                    profile_id,
                    f"persona_benchmark_{index}",
                    f"agent_benchmark_{index}",
                    f"测试虚拟人{index}",
                ),
            )
            connection.execute(
                """
                INSERT INTO agent_profile_versions (
                    profile_version_id, profile_id, version_number,
                    immutable_facts_json, background_json, traits_json,
                    provenance_json, generation_model, prompt_version, created_at
                ) VALUES (?, ?, 1, '{}', '{}', ?, '{}', 'deterministic',
                    'virtual_human_profile_v1', '2026-08-19')
                """,
                (
                    f"profile_version_{index}",
                    profile_id,
                    json.dumps(
                        {
                            "innovation_adoption": 0.55 + 0.1 * index,
                            "price_sensitivity": 0.65 - 0.1 * index,
                            "privacy_concern": 0.5,
                            "risk_aversion": 0.45,
                        }
                    ),
                ),
            )
        connection.commit()

    def test_create_runs_background_benchmark_and_returns_metrics(self) -> None:
        async def fake_interview(model_name, context, question, scenario, **kwargs):
            probability = 0.62 if context["profile"]["profile_id"].endswith("1") else 0.38
            return (
                {
                    "answer": f"{context['profile']['display_name']} 使用 {model_name} 的独立回答",
                    "decision_label": "adopt" if probability >= 0.55 else "reject",
                    "behavior_probability": probability,
                    "cited_traits": ["innovation_adoption", "price_sensitivity"],
                    "cited_memory_ids": [],
                    "new_memories": [],
                    "state_updates": {},
                },
                "ollama",
            )

        with (
            patch(
                "main.fetch_ollama_models",
                new=AsyncMock(
                    return_value=[
                        {"name": "qwen2.5:3b"},
                        {"name": "qwen3:4b-instruct"},
                    ]
                ),
            ),
            patch(
                "main.request_virtual_human_interview",
                new=AsyncMock(side_effect=fake_interview),
            ),
        ):
            response = self.client.post(
                "/model-benchmarks",
                json={
                    "name": "API benchmark",
                    "question": "你会购买吗？",
                    "scenario": "月费29元，提供7天试用。",
                    "model_names": ["qwen2.5:3b", "qwen3:4b-instruct"],
                    "profile_ids": ["profile_benchmark_1", "profile_benchmark_2"],
                    "repeats": 1,
                },
            )
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["benchmark_run_id"]
        detail = self.client.get(f"/model-benchmarks/{run_id}")
        self.assertEqual(detail.status_code, 200, detail.text)
        payload = detail.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(len(payload["results"]), 4)
        self.assertEqual(payload["summary"]["sample_count"], 4)
        self.assertEqual(len(payload["summary"]["model_summaries"]), 2)
        listing = self.client.get("/model-benchmarks")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()[0]["benchmark_run_id"], run_id)

    def test_rejects_model_that_is_not_installed(self) -> None:
        with patch(
            "main.fetch_ollama_models",
            new=AsyncMock(return_value=[{"name": "qwen2.5:3b"}]),
        ):
            response = self.client.post(
                "/model-benchmarks",
                json={
                    "question": "问题",
                    "scenario": "场景",
                    "model_names": ["qwen2.5:3b", "missing:4b"],
                    "profile_ids": ["profile_benchmark_1"],
                    "repeats": 1,
                },
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("missing:4b", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
