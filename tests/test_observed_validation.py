import sqlite3
import unittest
from pathlib import Path

from evaluation_harness import import_evaluation_dataset, run_evaluation
from evidence_calibration import evidence_summary
from observed_validation import (
    FINDEX_CHINA_SOURCE_ID,
    OBSERVED_VALIDATION_SCHEMA_VERSION,
    import_cofinfad_90_day_activity,
    import_findex_china_reference,
    init_observed_validation_schema,
)
from population_db import DATABASE_SCHEMA_VERSION, init_database


ROOT = Path(__file__).resolve().parents[1]


class ObservedValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_schema_and_findex_reference_are_idempotent(self) -> None:
        init_observed_validation_schema(self.connection)
        first = import_findex_china_reference(
            self.connection,
            ROOT / "data/observed/findex-2025-china-reference.json",
        )
        second = import_findex_china_reference(
            self.connection,
            ROOT / "data/observed/findex-2025-china-reference.json",
        )
        self.assertEqual(first["source_id"], FINDEX_CHINA_SOURCE_ID)
        self.assertEqual(len(first["metrics"]), 88)
        self.assertFalse(first["automatic_calibration_allowed"])
        self.assertFalse(first["metadata"]["evaluation_case_eligible"])
        self.assertTrue(second["reused"])
        self.assertFalse(evidence_summary(self.connection)["prediction_validated"])
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            DATABASE_SCHEMA_VERSION,
        )

    def test_cofinfad_import_is_hashed_idempotent_and_not_churn(self) -> None:
        artifact = ROOT / "data/observed/cofinfad-90-day-activity-v1.json"
        first = import_cofinfad_90_day_activity(self.connection, artifact)
        second = import_cofinfad_90_day_activity(self.connection, artifact)
        self.assertEqual(first["dataset"]["record_count"], 142)
        self.assertEqual(
            first["provenance"]["import_config"]["split_customer_counts"],
            {"train": 34_775, "calibration": 6_740, "test": 7_208},
        )
        self.assertEqual(first["provenance"]["raw_record_count"], 48_723)
        self.assertEqual(
            first["provenance"]["import_config"]["raw_transaction_count"],
            3_159_157,
        )
        self.assertFalse(
            first["provenance"]["import_config"]["source_churn_probability_used"]
        )
        self.assertTrue(second["reused"])

    def test_external_compatibility_gate_blocks_validated_status(self) -> None:
        records = []
        for index in range(30):
            actual = 0.4 + (index % 3) * 0.01
            records.append(
                {
                    "external_case_id": f"case-{index}",
                    "cohort_name": "External cohort",
                    "cohort_filters": {"country": "Elsewhere"},
                    "scenario": "Observed external product decision.",
                    "actual_adoption_rate": actual,
                    "sample_size": 20,
                    "observed_start": "2025-01-01",
                    "observed_end": "2025-03-31",
                    "split": "test",
                    "source_confidence": 0.9,
                    "rule_prediction": actual,
                }
            )
        dataset = import_evaluation_dataset(
            self.connection,
            name="External perfect benchmark",
            description="Compatibility gate fixture",
            source_name="Fixture",
            source_uri="https://example.test",
            license_text="Test permission",
            is_synthetic_demo=False,
            default_split="test",
            default_source_confidence=0.9,
            content=None,
            file_name="fixture.json",
            records=records,
            metadata={
                "compatibility_status": "external_benchmark_only",
                "compatibility_reasons": ["Different geography."],
            },
        )
        result = run_evaluation(
            self.connection, dataset["dataset_id"], model_types=["rule"]
        )
        self.assertEqual(result["models"][0]["readiness"]["status"], "unvalidated")
        self.assertIn(
            "Different geography.", result["models"][0]["readiness"]["reasons"]
        )


if __name__ == "__main__":
    unittest.main()
