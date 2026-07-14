import json
import sqlite3
import unittest

from population_db import build_agent_detail, init_database, stable_id


class AgentDetailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)
        now = "2026-07-14T00:00:00+00:00"
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, source_file, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "cell-1",
                "China",
                "county",
                "测试省",
                "测试市",
                "测试区",
                "urban",
                2020,
                10000,
                "public-census.csv",
                now,
            ),
        )
        traits = {
            "risk_aversion": 0.5,
            "price_sensitivity": 0.6,
            "privacy_concern": 0.58,
            "innovation_adoption": 0.6,
            "trust_need": 0.5,
            "social_influence": 0.5,
        }
        confidence = {key: 0.45 for key in traits}
        lineage = {
            "population_source": "public-census.csv",
            "combined_trait_adjustment": {
                "innovation_adoption": 0.05,
                "price_sensitivity": -0.02,
            },
            "region_adjustment": {
                "region_name": "测试省",
                "adjustment": {"innovation_adoption": 0.03},
                "source_type": "rule_estimate",
                "confidence": 0.35,
            },
            "city_tier_adjustment": {
                "city_name": "测试市",
                "city_tier": "qa",
                "adjustment": {"innovation_adoption": 0.02},
                "source_type": "rule_estimate",
                "confidence": 0.34,
            },
        }
        self.connection.execute(
            """
            INSERT INTO synthetic_agents (
                agent_id, cell_id, country, region_level, province, city, county,
                year, age_group, gender, urban_rural, education_level, income_band,
                weight, traits_json, trait_confidence_json, confidence, tags_json,
                sources_json, lineage_json, version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "agent-base",
                "cell-1",
                "China",
                "county",
                "测试省",
                "测试市",
                "测试区",
                2020,
                "25-34",
                "female",
                "urban",
                "high",
                "high",
                10000,
                json.dumps(traits),
                json.dumps(confidence),
                0.45,
                json.dumps(["qa"]),
                json.dumps(["public-census.csv"]),
                json.dumps(lineage),
                "qa-v1",
                now,
            ),
        )
        self.connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("cohort-1", "QA", "", "{}", "{}", 1, 10000, now),
        )
        simulation_result = {
            "calibration": {
                "is_applied": True,
                "trait_deltas": {"innovation_adoption": 0.02},
                "model": {"calibration_version_id": "calibration-1"},
            }
        }
        self.connection.execute(
            """
            INSERT INTO simulation_runs (
                simulation_id, cohort_id, scenario, model_version,
                result_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "simulation-1",
                "cohort-1",
                "QA scenario",
                "qa-model",
                json.dumps(simulation_result),
                now,
            ),
        )
        decision = {
            "agent_id": "persona-1",
            "source_agent_id": "agent-base",
            "behavioral_variant": "cautious",
            "behavioral_variant_label": "谨慎信任型",
            "persona_weight_share": 0.25,
            "represented_weight": 2500,
            "traits": {
                **traits,
                "risk_aversion": 0.596,
                "price_sensitivity": 0.68,
                "privacy_concern": 0.664,
                "innovation_adoption": 0.48,
                "trust_need": 0.556,
                "social_influence": 0.416,
            },
            "deterministic_probability": 0.5,
            "llm_probability": 0.4,
            "hybrid_probability": 0.455,
            "decision": "uncertain",
            "drivers": [],
            "barriers": ["privacy_concern"],
            "reason": "QA",
            "confidence": 0.44,
            "status": "ok",
        }
        run_result = {"decisions": [decision]}
        self.connection.execute(
            """
            INSERT INTO llm_agent_runs (
                llm_run_id, simulation_id, cohort_id, model_name,
                requested_sample_size, completed_decisions, result_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "run-1",
                "simulation-1",
                "cohort-1",
                "qa-model",
                1,
                1,
                json.dumps(run_result),
                now,
            ),
        )
        self.connection.execute(
            """
            INSERT INTO llm_agent_decisions (
                decision_id, llm_run_id, agent_id, represented_weight,
                deterministic_probability, llm_probability, hybrid_probability,
                decision, willingness_to_pay, drivers_json, barriers_json,
                reason, confidence, status, raw_response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                stable_id("decision", "run-1", "persona-1"),
                "run-1",
                "agent-base",
                2500,
                0.5,
                0.4,
                0.455,
                "uncertain",
                None,
                "[]",
                '["privacy_concern"]',
                "QA",
                0.44,
                "ok",
                "{}",
                now,
            ),
        )
        self.connection.commit()

    def tearDown(self) -> None:
        self.connection.close()

    def test_base_agent_detail_contains_provenance_and_weight(self) -> None:
        detail = build_agent_detail(self.connection, "agent-base")
        self.assertIsNotNone(detail)
        self.assertEqual(detail["agent_kind"], "base")
        self.assertEqual(detail["population_cell"]["source_file"], "public-census.csv")
        self.assertEqual(detail["represented_population"]["base_agent_weight"], 10000)
        self.assertEqual(len(detail["traits"]["trace"]), 6)

    def test_persona_detail_traces_every_adjustment_stage(self) -> None:
        detail = build_agent_detail(
            self.connection, "persona-1", simulation_id="simulation-1"
        )
        self.assertIsNotNone(detail)
        self.assertEqual(detail["agent_kind"], "persona")
        self.assertEqual(detail["base_agent_id"], "agent-base")
        self.assertEqual(detail["represented_population"]["persona_weight_share"], 0.25)
        trace = {
            item["trait_name"]: item for item in detail["traits"]["trace"]
        }
        innovation = trace["innovation_adoption"]
        self.assertEqual(innovation["demographic_rule_estimate"], 0.55)
        self.assertEqual(innovation["region_city_delta"], 0.05)
        self.assertEqual(innovation["persona_delta"], -0.14)
        self.assertEqual(innovation["calibration_delta"], 0.02)
        self.assertEqual(innovation["effective_value"], 0.48)
        self.assertEqual(len(detail["decision_history"]), 1)

    def test_unknown_agent_and_wrong_simulation_are_not_found(self) -> None:
        self.assertIsNone(build_agent_detail(self.connection, "missing"))
        self.assertIsNone(
            build_agent_detail(
                self.connection, "persona-1", simulation_id="simulation-missing"
            )
        )


if __name__ == "__main__":
    unittest.main()
