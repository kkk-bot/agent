import sqlite3
import unittest

from model_benchmark import MODEL_BENCHMARK_SCHEMA_VERSION

from evidence_calibration import (
    EVIDENCE_MIGRATION_ID,
    create_observed_source,
    evidence_summary,
    review_calibration_candidate,
    submit_calibration_candidate,
)
from population_db import init_database


class EvidenceCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def observed_source(self) -> dict:
        return create_observed_source(
            self.connection,
            name="Authorized purchase log",
            provider="QA client",
            source_uri="https://example.test/data",
            license_text="Authorized internal use",
            source_version="2026-08",
            geography="Fujian",
            methodology="Eligible users and completed purchases from transaction logs.",
            confidence=0.9,
        )

    def test_schema_and_summary_expose_evidence_boundary(self) -> None:
        migration = self.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
            (EVIDENCE_MIGRATION_ID,),
        ).fetchone()[0]
        summary = evidence_summary(self.connection)

        self.assertEqual(migration, 1)
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            MODEL_BENCHMARK_SCHEMA_VERSION,
        )
        self.assertFalse(summary["policy"]["llm_can_calibrate"])
        self.assertFalse(summary["policy"]["simulated_can_calibrate"])
        self.assertEqual(summary["accepted_baseline_observations"], 0)
        self.assertGreaterEqual(
            self.connection.execute("SELECT COUNT(*) FROM evidence_claims").fetchone()[0],
            24,
        )
        self.assertTrue(
            any(
                item["evidence_class"] == "llm"
                and "virtual_human_response" in item["fields"]
                for item in summary["field_evidence"]
            )
        )

    def test_pending_candidate_does_not_change_baseline(self) -> None:
        source = self.observed_source()
        candidate = submit_calibration_candidate(
            self.connection,
            evidence_source_id=source["evidence_source_id"],
            product_category="financial_service",
            behavior_stage="purchase",
            successes=30,
            trials=100,
            submitted_by="QA researcher",
        )

        self.assertEqual(candidate["review_status"], "pending_review")
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM baseline_observations").fetchone()[0],
            0,
        )

    def test_accept_updates_baseline_once_and_is_auditable(self) -> None:
        source = self.observed_source()
        candidate = submit_calibration_candidate(
            self.connection,
            evidence_source_id=source["evidence_source_id"],
            product_category="financial_service",
            behavior_stage="purchase",
            successes=30,
            trials=100,
            submitted_by="QA researcher",
            observed_start="2026-07-01",
            observed_end="2026-07-31",
        )
        reviewed = review_calibration_candidate(
            self.connection,
            candidate["calibration_candidate_id"],
            action="accept",
            reviewed_by="QA reviewer",
            review_note="Source and denominator verified.",
        )

        self.assertEqual(reviewed["review_status"], "accepted")
        self.assertIsNotNone(reviewed["baseline_observation_id"])
        self.assertEqual(reviewed["baseline_model"]["observed_trials"], 100)
        with self.assertRaisesRegex(ValueError, "already been reviewed"):
            review_calibration_candidate(
                self.connection,
                candidate["calibration_candidate_id"],
                action="accept",
                reviewed_by="another reviewer",
                review_note="duplicate",
            )

    def test_reject_preserves_baseline_and_simulation_cannot_submit(self) -> None:
        source = self.observed_source()
        candidate = submit_calibration_candidate(
            self.connection,
            evidence_source_id=source["evidence_source_id"],
            product_category="generic",
            behavior_stage="adoption",
            successes=1,
            trials=10,
            submitted_by="QA researcher",
        )
        rejected = review_calibration_candidate(
            self.connection,
            candidate["calibration_candidate_id"],
            action="reject",
            reviewed_by="QA reviewer",
            review_note="Source is a fixture, not an observed market result.",
        )
        self.assertEqual(rejected["review_status"], "rejected")
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM baseline_observations").fetchone()[0],
            0,
        )

        with self.assertRaisesRegex(ValueError, "only an observed"):
            submit_calibration_candidate(
                self.connection,
                evidence_source_id="evidence_simulation_runtime",
                product_category="generic",
                behavior_stage="adoption",
                successes=5,
                trials=10,
                submitted_by="invalid",
            )


if __name__ == "__main__":
    unittest.main()
