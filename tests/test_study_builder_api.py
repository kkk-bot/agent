import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import _study_result_summary, app
from population_db import init_database


class StudyBuilderApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "study-api.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        version_result = {
            "population_basis": {"population_base_version_id": "pop_v1"},
            "trait_calibration": {"trait_calibration_version_id": "trait_v1"},
            "joint_trait_model": {"trait_joint_model_version_id": "joint_v1"},
        }
        connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort_api', 'API Cohort', '', '{}', ?, 12, 5000,
                      '2026-08-22')
            """,
            (json.dumps(version_result),),
        )
        connection.execute(
            """
            INSERT INTO scenarios VALUES (
                'scenario_api', 'API Scenario', 'confirmed',
                'scenario_version_api', '2026-08-22', '2026-08-22', NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO scenario_versions VALUES (
                'scenario_version_api', 'scenario_api', 1,
                '每月29元，提供7天试用。', '{}', 'human_edit', NULL, '2026-08-22'
            )
            """
        )
        connection.commit()
        connection.close()
        self.connection_patch = patch(
            "main.get_connection", side_effect=connection_factory
        )
        self.database_patch = patch("main.DATABASE_FILE", self.database_file)
        self.connection_patch.start()
        self.database_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.database_patch.stop()
        self.connection_patch.stop()
        self.temp_directory.cleanup()

    def _protocol(self, study_type: str = "synthetic_exploratory") -> dict:
        return {
            "study_type": study_type,
            "research_question": "该 Cohort 的采用概率是多少？",
            "hypothesis": "采用概率高于基准。",
            "outcome_stage": "adoption",
            "cohort_ids": ["cohort_api"],
            "scenario_refs": [
                {
                    "scenario_id": "scenario_api",
                    "scenario_version_id": "scenario_version_api",
                }
            ],
            "model_types": ["rule"],
            "model_names": [],
            "sample_size": 2,
            "repeats": 1,
            "random_seed": "api-seed",
        }

    def _create(self, study_type: str = "synthetic_exploratory") -> dict:
        response = self.client.post(
            "/studies",
            json={
                "name": "API Study",
                "description": "Bounded API test",
                "project_id": "default",
                "protocol": self._protocol(study_type),
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_preview_confirm_run_export_and_resume_boundary(self) -> None:
        options = self.client.get("/studies/options")
        self.assertEqual(options.status_code, 200, options.text)
        self.assertEqual(options.json()["limits"]["tasks"], 24)

        preview = self.client.post("/studies/preview", json=self._protocol())
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["task_count"], 1)

        study = self._create()
        study_id = study["study_id"]
        confirmed = self.client.post(f"/studies/{study_id}/confirm")
        self.assertEqual(confirmed.status_code, 200, confirmed.text)

        calls = []

        async def fake_rule_simulation(request):
            calls.append(request)
            return SimpleNamespace(
                model_dump=lambda **_: {
                    "simulation_id": "simulation_api_fixture",
                    "adoption_probability": 0.61,
                    "estimated_adopters": 3050.0,
                    "total_weight": 5000.0,
                    "confidence_summary": {
                        "scientific_status": "synthetic_exploratory"
                    },
                }
            )

        with patch("main.simulation_run", new=fake_rule_simulation):
            run_response = self.client.post(f"/studies/{study_id}/runs")
        self.assertEqual(run_response.status_code, 202, run_response.text)
        run_id = run_response.json()["study_run_id"]
        run_detail = self.client.get(f"/study-runs/{run_id}")
        self.assertEqual(run_detail.status_code, 200, run_detail.text)
        run = run_detail.json()
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["completed_tasks"], 1)
        self.assertEqual(run["cells"][0]["result"]["primary_probability"], 0.61)
        self.assertEqual(
            run["summary"]["scope"],
            "synthetic_exploratory_not_observed_validation",
        )
        self.assertEqual(len(calls), 1)

        resume = self.client.post(f"/study-runs/{run['study_run_id']}/resume")
        self.assertEqual(resume.status_code, 409, resume.text)
        export = self.client.get(f"/studies/{study_id}/export.json")
        self.assertEqual(export.status_code, 200, export.text)
        self.assertIn("attachment", export.headers["content-disposition"])
        self.assertIn("never created by Study execution", export.json()["scientific_boundary"])

    def test_observed_protocol_is_a_plan_and_cannot_run(self) -> None:
        study = self._create("observed_validation_protocol")
        confirmed = self.client.post(f"/studies/{study['study_id']}/confirm")
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        cell = confirmed.json()["current_version"]["cells"][0]
        self.assertEqual(cell["execution_mode"], "observation_plan")
        run = self.client.post(f"/studies/{study['study_id']}/runs")
        self.assertEqual(run.status_code, 422, run.text)
        self.assertIn("cannot execute synthetic predictions", run.text)

    def test_journey_llm_and_hybrid_results_remain_distinct(self) -> None:
        payload = {
            "simulation": {"simulation_id": "sim_journey", "total_weight": 1000},
            "journey_llm_simulation": {
                "llm_run_id": "llm_journey",
                "behavior_journey": {
                    "target_stage": "retention",
                    "target_hybrid_probability": 0.4,
                    "target_hybrid_population": 400,
                    "stage_results": [
                        {"stage": "awareness", "llm_full_conditional_probability": 0.8},
                        {"stage": "consideration", "llm_full_conditional_probability": 0.5},
                        {"stage": "purchase", "llm_full_conditional_probability": 0.5},
                        {"stage": "renewal", "llm_full_conditional_probability": 0.5},
                        {"stage": "retention", "llm_full_conditional_probability": 0.5},
                        {"stage": "churn"},
                    ],
                },
            },
        }
        _, _, llm = _study_result_summary(
            payload, execution_mode="llm", outcome_stage="retention"
        )
        _, _, hybrid = _study_result_summary(
            payload, execution_mode="hybrid", outcome_stage="retention"
        )
        self.assertAlmostEqual(llm["primary_probability"], 0.05)
        self.assertEqual(hybrid["primary_probability"], 0.4)


if __name__ == "__main__":
    unittest.main()
