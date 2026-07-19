import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluation_harness import (
    EVALUATION_MIGRATION_ID,
    EvaluationImportError,
    calculate_adoption_metrics,
    get_evaluation_dataset,
    import_evaluation_dataset,
    init_evaluation_schema,
    run_evaluation,
)
from population_db import init_database
from main import app


class EvaluationHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def import_records(
        self,
        records: list[dict],
        *,
        synthetic: bool = False,
        name: str = "QA outcomes",
    ) -> dict:
        return import_evaluation_dataset(
            self.connection,
            name=name,
            description="Evaluation QA fixture",
            source_name="QA source",
            source_uri="https://example.test/source",
            license_text="QA-only fixture",
            is_synthetic_demo=synthetic,
            default_split="test",
            default_source_confidence=0.8,
            content=None,
            file_name="qa.json",
            records=records,
        )

    def test_schema_migration_is_idempotent_and_versioned(self) -> None:
        init_evaluation_schema(self.connection)
        init_evaluation_schema(self.connection)

        migration = self.connection.execute(
            "SELECT * FROM schema_migrations WHERE migration_id = ?",
            (EVALUATION_MIGRATION_ID,),
        ).fetchone()
        tables = {
            row["name"]
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

        self.assertIsNotNone(migration)
        self.assertGreaterEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0], 1
        )
        self.assertTrue(
            {
                "evaluation_datasets",
                "evaluation_cases",
                "evaluation_predictions",
                "evaluation_runs",
            }.issubset(tables)
        )

    def test_csv_import_freezes_explicit_predictions_and_segments(self) -> None:
        csv_content = """external_case_id,actual_adoption_rate,sample_size,split,source_confidence,province,product_category,rule_probability,llm_probability,hybrid_probability
case-a,0.40,200,test,0.9,福建省,financial_service,0.50,0.45,0.47
case-b,0.60,300,test,0.8,广东省,financial_service,0.55,0.58,0.57
"""
        dataset = import_evaluation_dataset(
            self.connection,
            name="CSV outcomes",
            description="",
            source_name="Public pilot",
            source_uri="https://example.test/pilot",
            license_text="CC BY 4.0",
            is_synthetic_demo=False,
            default_split="test",
            default_source_confidence=0.7,
            content=csv_content,
            file_name="outcomes.csv",
        )
        detail = get_evaluation_dataset(
            self.connection, dataset["dataset_id"], include_cases=True
        )

        self.assertEqual(detail["record_count"], 2)
        self.assertEqual(detail["quality"]["prediction_coverage"]["hybrid"], 1.0)
        self.assertEqual(detail["cases"][0]["segments"]["province"], "福建省")
        self.assertEqual(detail["cases"][0]["predictions"]["rule"]["probability"], 0.5)
        self.assertEqual(
            detail["cases"][0]["database_version"]["evaluation_migration"],
            EVALUATION_MIGRATION_ID,
        )

    def test_simulation_id_resolves_rule_llm_and_hybrid_snapshots(self) -> None:
        self.connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort-1', '厦门青年', '', ?, ?, 20, 10000, '2026-07-19')
            """,
            (
                json.dumps({"province": "福建省", "age_group": "25-34"}),
                json.dumps(
                    {
                        "population_basis": {
                            "population_base_version_id": "population-v1"
                        },
                        "trait_calibration": {
                            "trait_calibration_version_id": "traits-v1"
                        },
                    }
                ),
            ),
        )
        self.connection.execute(
            """
            INSERT INTO simulation_runs (
                simulation_id, cohort_id, scenario, model_version, result_json, created_at
            ) VALUES ('sim-1', 'cohort-1', '测试AI理财产品', 'rule-v1', ?, '2026-07-19')
            """,
            (
                json.dumps(
                    {
                        "cohort_name": "厦门青年",
                        "adoption_probability": 0.42,
                        "scenario_profile": {"product_category": "financial_service"},
                    }
                ),
            ),
        )
        self.connection.execute(
            """
            INSERT INTO llm_agent_runs (
                llm_run_id, simulation_id, cohort_id, model_name,
                requested_sample_size, completed_decisions, result_json, created_at
            ) VALUES ('llm-1', 'sim-1', 'cohort-1', 'qwen-test', 6, 6, ?, '2026-07-19')
            """,
            (
                json.dumps(
                    {
                        "llm_probability": 0.48,
                        "hybrid_probability": 0.45,
                        "llm_output_quality": "good",
                        "fallback_count": 0,
                        "blend": {"version": "quality-gated-v1"},
                    }
                ),
            ),
        )
        self.connection.commit()

        dataset = self.import_records(
            [
                {
                    "external_case_id": "linked-case",
                    "simulation_id": "sim-1",
                    "actual_adoption_rate": 0.44,
                    "sample_size": 600,
                }
            ]
        )
        case = get_evaluation_dataset(
            self.connection, dataset["dataset_id"], include_cases=True
        )["cases"][0]

        self.assertEqual(case["scenario"], "测试AI理财产品")
        self.assertEqual(case["segments"]["province"], "福建省")
        self.assertEqual(case["segments"]["product_category"], "financial_service")
        self.assertEqual(case["predictions"]["rule"]["probability"], 0.42)
        self.assertEqual(case["predictions"]["llm"]["probability"], 0.48)
        self.assertEqual(case["predictions"]["hybrid"]["probability"], 0.45)
        self.assertEqual(
            case["database_version"]["population_base_version_id"], "population-v1"
        )

    def test_invalid_import_is_atomic(self) -> None:
        with self.assertRaises(EvaluationImportError) as context:
            self.import_records(
                [
                    {
                        "external_case_id": "valid",
                        "actual_adoption_rate": 0.4,
                        "rule_probability": 0.5,
                    },
                    {
                        "external_case_id": "invalid",
                        "actual_adoption_rate": 1.2,
                        "rule_probability": 0.5,
                    },
                ]
            )

        count = self.connection.execute(
            "SELECT COUNT(*) FROM evaluation_datasets"
        ).fetchone()[0]
        self.assertEqual(count, 0)
        self.assertIn("row 2", context.exception.errors[0])

    def test_observation_period_is_iso_validated_and_ordered(self) -> None:
        with self.assertRaises(EvaluationImportError) as context:
            self.import_records(
                [
                    {
                        "external_case_id": "bad-period",
                        "actual_adoption_rate": 0.4,
                        "rule_probability": 0.5,
                        "observed_start": "2026-07-31",
                        "observed_end": "2026-07-01",
                    }
                ]
            )

        self.assertIn("observed_end cannot be earlier", context.exception.errors[0])
        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM evaluation_datasets"
            ).fetchone()[0],
            0,
        )

    def test_weighted_metrics_have_expected_direction_and_values(self) -> None:
        metrics = calculate_adoption_metrics(
            [
                {
                    "predicted_probability": 0.5,
                    "actual_adoption_rate": 0.4,
                    "sample_size": 100,
                },
                {
                    "predicted_probability": 0.2,
                    "actual_adoption_rate": 0.4,
                    "sample_size": 300,
                },
            ]
        )

        self.assertEqual(metrics["mae"], 0.175)
        self.assertEqual(metrics["brier_score"], 0.0325)
        self.assertEqual(metrics["rmse"], 0.180278)
        self.assertEqual(metrics["bias"], -0.125)
        self.assertEqual(metrics["observed_sample_size"], 400)

    def test_demo_dataset_is_never_marked_as_real_market_validated(self) -> None:
        dataset = self.import_records(
            [
                {
                    "external_case_id": f"demo-{index}",
                    "actual_adoption_rate": 0.4,
                    "sample_size": 100,
                    "source_confidence": 1.0,
                    "rule_probability": 0.4,
                }
                for index in range(30)
            ],
            synthetic=True,
        )
        result = run_evaluation(
            self.connection, dataset["dataset_id"], model_types=["rule"]
        )

        self.assertEqual(result["models"][0]["readiness"]["status"], "unvalidated")
        self.assertEqual(result["readiness"]["prediction_validity"], "unvalidated")
        self.assertIn("Prediction validity is unvalidated", result["readiness"]["display_note"])

    def test_real_test_data_ranks_models_and_builds_segment_errors(self) -> None:
        records = []
        for index in range(30):
            actual = 0.3 if index < 15 else 0.7
            records.append(
                {
                    "external_case_id": f"real-{index}",
                    "actual_adoption_rate": actual,
                    "sample_size": 20,
                    "source_confidence": 0.9,
                    "observed_start": "2026-06-01",
                    "observed_end": "2026-06-30",
                    "cohort_name": "Observed pilot cohort",
                    "scenario": "Observed product pilot",
                    "province": "福建省" if index < 15 else "广东省",
                    "rule_probability": actual + 0.08,
                    "llm_probability": actual - 0.05,
                    "hybrid_probability": actual,
                }
            )
        dataset = self.import_records(records, synthetic=False, name="Held-out pilot")
        result = run_evaluation(self.connection, dataset["dataset_id"])
        models = {item["model_type"]: item for item in result["models"]}

        self.assertEqual(result["case_count"], 30)
        self.assertEqual(result["common_case_count"], 30)
        self.assertEqual(result["best_model"], "hybrid")
        self.assertEqual(models["hybrid"]["rank"], 1)
        self.assertEqual(models["hybrid"]["readiness"]["status"], "validated")
        self.assertEqual(models["rule"]["metrics"]["bias"], 0.08)
        self.assertTrue(
            any(
                item["segment_field"] == "province"
                and item["segment_value"] == "福建省"
                for item in result["segment_metrics"]
            )
        )
        self.assertEqual(
            result["reproducibility"]["metric_version"], "adoption_evaluation_v1"
        )

    def test_real_data_without_period_and_context_needs_review(self) -> None:
        dataset = self.import_records(
            [
                {
                    "external_case_id": f"incomplete-{index}",
                    "actual_adoption_rate": 0.4,
                    "sample_size": 20,
                    "source_confidence": 0.9,
                    "rule_probability": 0.4,
                }
                for index in range(30)
            ],
            synthetic=False,
            name="Incomplete observed data",
        )
        result = run_evaluation(
            self.connection, dataset["dataset_id"], model_types=["rule"]
        )

        self.assertEqual(
            result["models"][0]["readiness"]["status"], "needs_review"
        )
        self.assertIn(
            "observed_start",
            result["models"][0]["readiness"]["reasons"][0],
        )


class EvaluationApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "evaluation-api.db"
        self.database_patch = patch("main.DATABASE_FILE", self.database_file)
        self.database_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.database_patch.stop()
        self.temp_directory.cleanup()

    def test_template_import_run_list_and_detail_api(self) -> None:
        template = self.client.get("/evaluation-datasets/template.csv")
        self.assertEqual(template.status_code, 200)
        self.assertIn("actual_adoption_rate", template.text)

        imported = self.client.post(
            "/evaluation-datasets/import",
            json={
                "name": "API demo",
                "source_name": "QA API",
                "source_uri": "https://example.test/api",
                "license": "QA fixture",
                "is_synthetic_demo": True,
                "records": [
                    {
                        "external_case_id": "api-1",
                        "actual_adoption_rate": 0.4,
                        "sample_size": 100,
                        "rule_probability": 0.5,
                        "llm_probability": 0.45,
                        "hybrid_probability": 0.47,
                    }
                ],
            },
        )
        self.assertEqual(imported.status_code, 200)
        dataset_id = imported.json()["dataset_id"]

        datasets = self.client.get("/evaluation-datasets")
        detail = self.client.get(f"/evaluation-datasets/{dataset_id}")
        evaluated = self.client.post(
            "/evaluations/run",
            json={"dataset_id": dataset_id, "split": "test"},
        )

        self.assertEqual(datasets.status_code, 200)
        self.assertEqual(len(datasets.json()), 1)
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["cases"][0]["external_case_id"], "api-1")
        self.assertEqual(evaluated.status_code, 200)
        run_id = evaluated.json()["evaluation_run_id"]
        self.assertEqual(
            evaluated.json()["readiness"]["prediction_validity"], "unvalidated"
        )
        self.assertEqual(self.client.get(f"/evaluations/{run_id}").status_code, 200)
        self.assertEqual(
            len(self.client.get(f"/evaluations?dataset_id={dataset_id}").json()), 1
        )

    def test_import_api_returns_row_level_validation_errors(self) -> None:
        response = self.client.post(
            "/evaluation-datasets/import",
            json={
                "name": "Invalid API data",
                "source_name": "QA API",
                "records": [
                    {
                        "external_case_id": "bad",
                        "actual_adoption_rate": -0.1,
                        "rule_probability": 0.4,
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"]["message"],
            "Evaluation dataset validation failed.",
        )
        self.assertIn("row 1", response.json()["detail"]["errors"][0])
        self.assertEqual(self.client.get("/evaluation-datasets").json(), [])


if __name__ == "__main__":
    unittest.main()
