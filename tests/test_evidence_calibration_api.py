import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from population_db import init_database


class EvidenceCalibrationApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "evidence.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            return connection

        connection = connection_factory()
        init_database(connection)
        connection.close()
        self.connection_patch = patch("main.get_connection", side_effect=connection_factory)
        self.database_patch = patch("main.DATABASE_FILE", self.database_file)
        self.connection_patch.start()
        self.database_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.connection_patch.stop()
        self.database_patch.stop()
        self.temp_directory.cleanup()

    def test_reviewed_observation_flow_and_direct_write_guard(self) -> None:
        summary = self.client.get("/evidence/summary")
        self.assertEqual(summary.status_code, 200)
        self.assertFalse(summary.json()["policy"]["llm_can_calibrate"])

        source = self.client.post(
            "/evidence/sources",
            json={
                "name": "Observed QA pilot",
                "provider": "QA client",
                "methodology": "Observed eligible users and purchases.",
                "confidence": 0.9,
                "license": "Authorized internal use",
            },
        )
        self.assertEqual(source.status_code, 201, source.text)

        candidate = self.client.post(
            "/calibration-candidates",
            json={
                "evidence_source_id": source.json()["evidence_source_id"],
                "product_category": "financial_service",
                "behavior_stage": "purchase",
                "successes": 35,
                "trials": 100,
                "submitted_by": "QA researcher",
            },
        )
        self.assertEqual(candidate.status_code, 201, candidate.text)
        self.assertEqual(candidate.json()["review_status"], "pending_review")
        self.assertEqual(self.client.get("/baseline-observations").json(), [])

        accepted = self.client.post(
            f"/calibration-candidates/{candidate.json()['calibration_candidate_id']}/review",
            json={
                "action": "accept",
                "reviewed_by": "QA reviewer",
                "review_note": "Source and denominator verified.",
            },
        )
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()["baseline_model"]["observed_trials"], 100)
        self.assertEqual(len(self.client.get("/baseline-observations").json()), 1)

        direct = self.client.post(
            "/baseline-observations",
            json={
                "product_category": "generic",
                "behavior_stage": "adoption",
                "successes": 1,
                "trials": 2,
                "source_name": "bypass",
            },
        )
        self.assertEqual(direct.status_code, 409)


if __name__ == "__main__":
    unittest.main()
