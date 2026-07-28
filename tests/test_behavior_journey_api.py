import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from behavior_journey import apply_journey_residuals, calculate_rule_journey
from main import app
from population_db import init_database


class BehaviorJourneyApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "journey-api.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES (?, ?, '', '{}', ?, 24, 10000, '2026-07-25')
            """,
            (
                "cohort-journey-api",
                "厦门 AI 工具测试人群",
                json.dumps(
                    {
                        "average_traits": {
                            "innovation_adoption": 0.68,
                            "price_sensitivity": 0.47,
                            "privacy_concern": 0.56,
                            "risk_aversion": 0.44,
                            "trust_need": 0.53,
                            "social_influence": 0.49,
                        },
                        "confidence_summary": {"overall": 0.66},
                        "distributions": {
                            "age_group": [{"value": "25-34", "share": 1.0}],
                            "education_level": [{"value": "high", "share": 1.0}],
                            "income_band": [{"value": "middle", "share": 1.0}],
                            "urban_rural": [{"value": "urban", "share": 1.0}],
                        },
                        "region_adjustments": [],
                        "city_tier_adjustments": [],
                        "total_weight": 10000,
                        "matched_agents": 24,
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        connection.commit()
        connection.close()
        self.connection_patch = patch(
            "main.get_connection",
            side_effect=connection_factory,
        )
        self.database_patch = patch("main.DATABASE_FILE", self.database_file)
        self.connection_patch.start()
        self.database_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.database_patch.stop()
        self.connection_patch.stop()
        self.temp_directory.cleanup()

    def test_rule_journey_feedback_detail_and_report(self) -> None:
        response = self.client.post(
            "/simulations/run-journey",
            json={
                "cohort_id": "cohort-journey-api",
                "scenario": (
                    "测试正常月费29元、首月9.9元并提供7天免费试用的"
                    "AI效率工具，目标是首次购买。"
                ),
                "target_stage": "purchase",
                "use_market_data": False,
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        simulation = response.json()
        journey = simulation["behavior_journey"]
        self.assertEqual(journey["target_stage"], "purchase")
        self.assertIn("trial", journey["active_stages"])
        self.assertEqual(len(journey["stage_results"]), 7)
        journey_id = journey["journey_id"]

        feedback = self.client.post(
            f"/behavior-journeys/{journey_id}/feedback",
            json={
                "stage": "purchase",
                "denominator_count": 1000,
                "observed_count": 310,
                "source_name": "Stage 6 QA A/B test",
                "notes": "30-day purchase window",
            },
        )
        self.assertEqual(feedback.status_code, 201, feedback.text)
        self.assertEqual(feedback.json()["actual_rate"], 0.31)
        self.assertEqual(
            feedback.json()["scientific_status"],
            "promoted_to_versioned_baseline",
        )
        self.assertEqual(
            feedback.json()["baseline_model"]["observed_trials"],
            1000,
        )

        baseline_models = self.client.get("/baseline-models")
        self.assertEqual(baseline_models.status_code, 200)
        calibrated_purchase = next(
            model
            for model in baseline_models.json()
            if model["product_category"] == "ai_productivity"
            and model["behavior_stage"] == "purchase"
        )
        self.assertEqual(calibrated_purchase["validation_status"], "provisional")

        detail = self.client.get(f"/behavior-journeys/{journey_id}")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(len(detail.json()["stage_feedback"]), 1)
        self.assertEqual(
            detail.json()["stage_feedback"][0]["denominator_count"],
            1000,
        )

        report = self.client.post(
            "/reports/generate",
            json={"simulation_id": simulation["simulation_id"]},
        )
        self.assertEqual(report.status_code, 200, report.text)
        markdown = report.json()["report_markdown"]
        self.assertIn("## 多阶段行为旅程", markdown)
        self.assertIn("purchase", markdown)
        self.assertIn("Stage 6 QA A/B test", markdown)
        self.assertIn("Conditional", markdown)
        self.assertIn("baseline model id", markdown)
        self.assertIn("evidence status", markdown)

    def test_feedback_rejects_invalid_denominator(self) -> None:
        response = self.client.post(
            "/simulations/run-journey",
            json={
                "cohort_id": "cohort-journey-api",
                "scenario": "测试无免费试用的月费29元AI工具。",
                "use_market_data": False,
            },
        )
        journey_id = response.json()["behavior_journey"]["journey_id"]
        invalid = self.client.post(
            f"/behavior-journeys/{journey_id}/feedback",
            json={
                "stage": "purchase",
                "denominator_count": 10,
                "observed_count": 11,
                "source_name": "QA",
            },
        )

        self.assertEqual(invalid.status_code, 422)

    def test_ai_journey_route_persists_stage_residuals(self) -> None:
        traits = {
            "innovation_adoption": 0.72,
            "price_sensitivity": 0.45,
            "privacy_concern": 0.55,
            "risk_aversion": 0.42,
            "trust_need": 0.51,
            "social_influence": 0.47,
        }
        rule_journey = calculate_rule_journey(
            traits,
            {"trial_available": True},
            {"value": 0.4, "confidence": 0.6},
            10000,
            {"overall": 0.66},
        )
        agent_input = {
            "agent_id": "persona-stage-6",
            "source_agent_id": "base-stage-6",
            "behavioral_variant": "balanced",
            "behavioral_variant_label": "Balanced",
            "represented_weight": 10000,
            "demographics": {"province": "福建省", "city": "厦门市"},
            "traits": traits,
            "data_confidence": 0.66,
            "rule_journey": rule_journey,
        }
        signals = {
            stage: {
                "stage": stage,
                "adjustment_level": 1.0,
                "stance": "positive",
                "drivers": ["innovation_fit"],
                "barriers": [],
                "reason": (
                    "innovation_adoption 0.72 与 privacy_concern 0.55 "
                    "共同影响阶段判断。"
                ),
                "confidence": 0.75,
                "quality_weight": 0.35,
                "warnings": [],
                "status": "ok",
            }
            for stage in rule_journey["active_stages"]
        }
        agent_result = {
            **agent_input,
            "stage_signals": signals,
            "behavior_journey": apply_journey_residuals(rule_journey, signals),
            "status": "ok",
            "raw_response": {},
        }
        with (
            patch(
                "main.build_agent_journey_inputs",
                return_value=[agent_input],
            ),
            patch(
                "main.request_repeated_ollama_journey_decisions",
                new=AsyncMock(
                    return_value=(
                        [agent_result],
                        {
                            "quality": "stable",
                            "repeats": 2,
                            "unstable_stage_count": 0,
                        },
                    )
                ),
            ),
        ):
            response = self.client.post(
                "/simulations/run-journey-agents",
                json={
                    "cohort_id": "cohort-journey-api",
                    "scenario": (
                        "测试正常月费29元并提供7天免费试用的AI效率工具。"
                    ),
                    "sample_size": 1,
                    "stability_repeats": 2,
                    "use_market_data": False,
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        result = payload["journey_llm_simulation"]
        self.assertEqual(result["completed_agents"], 1)
        self.assertEqual(result["llm_stability"]["quality"], "stable")
        self.assertGreater(
            result["behavior_journey"]["target_hybrid_probability"],
            0,
        )
        self.assertTrue(
            all(
                "hybrid_conditional_probability" in stage
                for stage in result["behavior_journey"]["stage_results"]
            )
        )
        detail = self.client.get(
            f"/behavior-journeys/{result['journey_id']}"
        )
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(
            detail.json()["version"],
            "behavior_journey_residual_v1",
        )


if __name__ == "__main__":
    unittest.main()
