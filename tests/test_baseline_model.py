import tempfile
import unittest
from pathlib import Path

from baseline_model import (
    BASELINE_MIGRATION_ID,
    list_baseline_models,
    record_baseline_observation,
    resolve_baseline_model,
)
from model_benchmark import MODEL_BENCHMARK_SCHEMA_VERSION
from population_db import (
    build_dynamic_baseline,
    get_connection,
    init_database,
)


class BaselineSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.connection = get_connection(Path(self.temp_dir.name) / "baseline.db")
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()
        self.temp_dir.cleanup()

    def test_schema_seeds_are_idempotent(self) -> None:
        init_database(self.connection)
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        migration_count = self.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
            (BASELINE_MIGRATION_ID,),
        ).fetchone()[0]

        self.assertEqual(version, MODEL_BENCHMARK_SCHEMA_VERSION)
        self.assertEqual(migration_count, 1)
        self.assertEqual(len(list_baseline_models(self.connection)), 15)

    def test_stage_scope_falls_back_to_global_stage_prior(self) -> None:
        model = resolve_baseline_model(
            self.connection,
            product_category="financial_service",
            behavior_stage="purchase",
        )

        self.assertTrue(model["fallback_used"])
        self.assertIsNone(model["product_category"])
        self.assertEqual(model["posterior_value"], 0.48)
        self.assertEqual(model["validation_status"], "unvalidated")

    def test_observation_updates_posterior_with_sample_protection(self) -> None:
        small = record_baseline_observation(
            self.connection,
            product_category="financial_service",
            behavior_stage="purchase",
            successes=2,
            trials=5,
            source_name="small pilot",
        )
        large = record_baseline_observation(
            self.connection,
            product_category="financial_service",
            behavior_stage="purchase",
            successes=30,
            trials=100,
            source_name="larger pilot",
        )
        self.connection.commit()

        self.assertEqual(small["validation_status"], "unvalidated")
        self.assertEqual(large["validation_status"], "provisional")
        self.assertEqual(large["observed_trials"], 105)
        self.assertEqual(large["evidence_count"], 2)
        self.assertGreater(large["posterior_value"], 0.0)
        self.assertLess(large["posterior_value"], 1.0)
        self.assertEqual(
            resolve_baseline_model(
                self.connection, "financial_service", "purchase"
            )["baseline_model_id"],
            large["baseline_model_id"],
        )

    def test_validated_status_requires_two_distinct_sources(self) -> None:
        first = record_baseline_observation(
            self.connection,
            product_category="ecommerce",
            behavior_stage="purchase",
            successes=60,
            trials=200,
            source_name="single panel",
        )
        same_source = record_baseline_observation(
            self.connection,
            product_category="ecommerce",
            behavior_stage="purchase",
            successes=30,
            trials=100,
            source_name="single panel",
        )
        second_source = record_baseline_observation(
            self.connection,
            product_category="ecommerce",
            behavior_stage="purchase",
            successes=30,
            trials=100,
            source_name="transaction study",
        )

        self.assertEqual(first["validation_status"], "provisional")
        self.assertEqual(same_source["validation_status"], "provisional")
        self.assertEqual(second_source["validation_status"], "validated")

    def test_churn_observation_updates_retention_complement(self) -> None:
        model = record_baseline_observation(
            self.connection,
            product_category="consumer_subscription",
            behavior_stage="churn",
            successes=25,
            trials=100,
            source_name="renewal cohort",
        )

        self.assertEqual(model["behavior_stage"], "retention")
        self.assertEqual(model["observed_successes"], 75)

    def test_dynamic_baseline_exposes_provenance(self) -> None:
        baseline = build_dynamic_baseline(
            {
                "distributions": {},
                "confidence_summary": {"overall": 0.7},
            },
            {"product_category": "financial_service", "price_intensity": 0.0},
            connection=self.connection,
        )

        self.assertEqual(baseline["version"], "dynamic_baseline_v2")
        self.assertTrue(baseline["baseline_model_id"])
        self.assertEqual(baseline["validation_status"], "unvalidated")
        self.assertEqual(set(baseline["stage_models"]), {
            "awareness",
            "consideration",
            "trial",
            "purchase",
            "renewal",
            "retention",
        })


if __name__ == "__main__":
    unittest.main()
