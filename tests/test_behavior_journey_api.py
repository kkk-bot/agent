import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from behavior_journey import apply_journey_residuals, calculate_rule_journey
from main import app, normalize_continuous_ai_analysis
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
            INSERT INTO population_cells (
                cell_id, country, region_level, province, province_code,
                city, city_code, county, county_code, urban_rural, year,
                population, source_file, created_at
            ) VALUES (
                'cell-stage8-api', 'China', 'county', '福建省', '35',
                '厦门市', '3502', '思明区', '350203', 'urban', 2020,
                10000, 'fixture', '2026-07-25'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO synthetic_agents (
                agent_id, cell_id, country, region_level, province, city,
                county, year, age_group, gender, urban_rural,
                education_level, income_band, weight, traits_json,
                confidence, tags_json, sources_json, version, created_at
            ) VALUES (
                'base-stage8-api', 'cell-stage8-api', 'China', 'county',
                '福建省', '厦门市', '思明区', 2020, '25-34', 'female',
                'urban', 'high', 'middle', 10000, '{}', 0.7, '[]', '[]',
                'fixture', '2026-07-25'
            )
            """
        )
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

    def test_continuous_ai_guard_rejects_direction_and_price_hallucinations(
        self,
    ) -> None:
        comparison = {
            "target_stage": "purchase",
            "scenario_changed": True,
            "scenario_changes": [
                {
                    "field": "introductory_price_amount",
                    "label": "优惠期价格",
                    "previous": 9.9,
                    "current": None,
                }
            ],
            "scenario_values": {
                "regular_monthly_price": {
                    "label": "标准月费",
                    "previous": 29.0,
                    "current": 29.0,
                }
            },
            "metrics": {
                "purchase": {"delta": -0.0216},
                "retention": {"delta": -0.0023},
                "churn": {"delta": -0.0015},
            },
            "structured_conclusion": "购买下降 2.2pp，流失下降 0.1pp。",
        }
        result = normalize_continuous_ai_analysis(
            comparison,
            "fixture-llm",
            {
                "headline": "标准月费上涨后表现变差",
                "conclusion": "购买下降，但流失风险增加。",
                "possible_explanations": ["标准月费提高导致购买减少。"],
            },
        )

        self.assertEqual(result["source"], "ollama_guarded_fallback")
        self.assertIn("regular_price_unchanged", result["guardrail_warnings"])
        self.assertIn("churn_direction", result["guardrail_warnings"])
        self.assertNotIn("ai_interpretation", result)
        self.assertEqual(result["conclusion"], comparison["structured_conclusion"])

    def test_continuous_ai_interpretation_is_labeled_as_unverified_hypothesis(
        self,
    ) -> None:
        comparison = {
            "target_stage": "purchase",
            "scenario_changed": True,
            "scenario_changes": [],
            "scenario_values": {},
            "metrics": {
                "purchase": {"delta": -0.02},
                "retention": {"delta": -0.01},
                "churn": {"delta": 0.0},
            },
            "structured_conclusion": "购买下降 2.0pp。",
        }
        result = normalize_continuous_ai_analysis(
            comparison,
            "fixture-llm",
            {
                "conclusion": "取消优惠导致购买下降，并影响了留存。",
                "possible_explanations": ["优惠取消产生了价格压力。"],
            },
        )

        self.assertEqual(result["source"], "ollama")
        self.assertTrue(result["ai_interpretation"].startswith("未验证假设："))
        self.assertNotIn("导致", result["ai_interpretation"])
        self.assertNotIn("影响了", result["ai_interpretation"])
        self.assertTrue(
            result["possible_explanations"][-1].startswith("未验证假设：")
        )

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
            "pending_evidence_review",
        )
        self.assertIsNone(feedback.json()["baseline_model"])
        candidate_id = feedback.json()["calibration_candidate"][
            "calibration_candidate_id"
        ]

        before_review = self.client.get("/baseline-observations")
        self.assertEqual(before_review.status_code, 200)
        self.assertEqual(before_review.json(), [])

        reviewed = self.client.post(
            f"/calibration-candidates/{candidate_id}/review",
            json={
                "action": "accept",
                "reviewed_by": "QA reviewer",
                "review_note": "Fixture source, denominator and observation window verified.",
            },
        )
        self.assertEqual(reviewed.status_code, 200, reviewed.text)
        self.assertEqual(reviewed.json()["review_status"], "accepted")
        self.assertEqual(
            reviewed.json()["baseline_model"]["observed_trials"],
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

    def test_continuous_journey_start_continue_duplicate_and_archive(self) -> None:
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
            "agent_id": "persona-stage8-api",
            "source_agent_id": "base-stage8-api",
            "behavioral_variant": "explorer",
            "behavioral_variant_label": "探索尝鲜型",
            "persona_weight_share": 0.35,
            "represented_weight": 10000,
            "demographics": {"province": "福建省", "city": "厦门市"},
            "traits": traits,
            "data_confidence": 0.66,
            "rule_journey": rule_journey,
        }

        async def run_agents(
            model_name,
            scenario,
            scenario_profile,
            agents,
            repeats,
        ):
            results = []
            for agent in agents:
                signals = {
                    stage: {
                        "stage": stage,
                        "adjustment_level": 0.0,
                        "stance": "neutral",
                        "drivers": [],
                        "barriers": [],
                        "reason": "结构化测试理由。",
                        "confidence": 0.7,
                        "quality_weight": 0.3,
                        "warnings": [],
                        "status": "ok",
                    }
                    for stage in agent["rule_journey"]["active_stages"]
                }
                results.append(
                    {
                        **agent,
                        "stage_signals": signals,
                        "behavior_journey": apply_journey_residuals(
                            agent["rule_journey"], signals
                        ),
                        "status": "ok",
                        "raw_response": {},
                    }
                )
            return results, {
                "quality": "stable",
                "repeats": repeats,
                "unstable_stage_count": 0,
            }

        request_body = {
            "cohort_id": "cohort-journey-api",
            "scenario": "测试月费29元并提供优惠的AI效率工具。",
            "sample_size": 1,
            "stability_repeats": 2,
            "use_market_data": False,
        }
        with (
            patch(
                "main.build_agent_journey_inputs",
                return_value=[agent_input],
            ),
            patch(
                "main.request_repeated_ollama_journey_decisions",
                new=AsyncMock(side_effect=run_agents),
            ),
        ):
            started = self.client.post(
                "/simulations/run-journey-agents",
                json={
                    **request_body,
                    "continuous_action": "start",
                    "continuous_name": "厦门 AI 连续测试",
                    "simulation_as_of": "2026-07-30",
                    "step_months": 0,
                },
            )
            self.assertEqual(started.status_code, 200, started.text)
            continuous = started.json()["continuous_simulation"]
            continuous_id = continuous["continuous_simulation_id"]
            self.assertEqual(continuous["period_count"], 1)

            continued = self.client.post(
                "/simulations/run-journey-agents",
                json={
                    **request_body,
                    "continuous_action": "continue",
                    "continuous_simulation_id": continuous_id,
                    "simulation_as_of": "2026-08-30",
                    "step_months": 1,
                },
            )
            self.assertEqual(continued.status_code, 200, continued.text)
            timeline = continued.json()["continuous_simulation"]
            self.assertEqual(timeline["period_count"], 2)
            self.assertEqual(timeline["latest_comparison"]["from_period"], 1)
            self.assertEqual(timeline["latest_comparison"]["to_period"], 2)
            latest = [
                state
                for state in timeline["persona_states"]
                if state["period_number"] == 2
            ]
            self.assertEqual(len(latest), 1)
            self.assertTrue(
                latest[0]["memory_context"]["previous_period_available"]
            )
            self.assertTrue(latest[0]["memory_context"]["memory_applied"])

            ai_analysis = {
                "version": "continuous_comparison_analysis_v1",
                "source": "ollama",
                "model_name": "fixture-llm",
                "headline": "购买概率较上一期上升",
                "conclusion": "优惠场景下购买概率上升，但不能确认因果关系。",
                "key_changes": ["购买概率上升"],
                "possible_explanations": ["优惠力度变化"],
                "risks": ["仅为模拟结果"],
                "recommended_action": "开展真实小流量测试。",
                "confidence_note": "需要真实反馈验证。",
                "scientific_status": "exploratory_ai_interpretation_not_causal",
            }
            with patch(
                "main.request_ollama_continuous_comparison_analysis",
                new=AsyncMock(return_value=ai_analysis),
            ):
                analyzed = self.client.post(
                    f"/continuous-simulations/{continuous_id}/analyze-latest"
                )
            self.assertEqual(analyzed.status_code, 200, analyzed.text)
            saved_analysis = analyzed.json()["latest_comparison"]["ai_analysis"]
            self.assertEqual(saved_analysis["source"], "ollama")
            self.assertEqual(saved_analysis["headline"], "购买概率较上一期上升")

            duplicate = self.client.post(
                "/simulations/run-journey-agents",
                json={
                    **request_body,
                    "continuous_action": "continue",
                    "continuous_simulation_id": continuous_id,
                    "simulation_as_of": "2026-08-30",
                    "step_months": 0,
                },
            )
            self.assertEqual(duplicate.status_code, 422, duplicate.text)
            self.assertIn("duplicate period", duplicate.text)

        listed = self.client.get("/continuous-simulations")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(len(listed.json()), 1)
        archived = self.client.delete(
            f"/continuous-simulations/{continuous_id}"
        )
        self.assertEqual(archived.status_code, 200)
        self.assertTrue(archived.json()["history_preserved"])
        self.assertEqual(
            self.client.get("/continuous-simulations").json(),
            [],
        )
        preserved = self.client.get(
            f"/continuous-simulations/{continuous_id}"
        )
        self.assertEqual(preserved.status_code, 200)
        self.assertEqual(preserved.json()["period_count"], 2)


if __name__ == "__main__":
    unittest.main()
