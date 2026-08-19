import json
import tempfile
import unittest

from model_benchmark import MODEL_BENCHMARK_SCHEMA_VERSION
from pathlib import Path

from behavior_journey import calculate_rule_journey, save_behavior_journey
from continuous_simulation import (
    CONTINUOUS_MIGRATION_ID,
    apply_memory_to_agent_inputs,
    apply_memory_to_rule_journey,
    archive_continuous_simulation,
    continuous_timeline,
    create_continuous_simulation,
    latest_persona_states,
    list_continuous_simulations,
    save_continuous_period,
)
from population_db import get_connection, init_database


TRAITS = {
    "innovation_adoption": 0.68,
    "price_sensitivity": 0.47,
    "privacy_concern": 0.56,
    "risk_aversion": 0.44,
    "trust_need": 0.53,
    "social_influence": 0.49,
}
SCENARIO_PROFILE = {
    "target_behavior_stage": "purchase",
    "trial_available": True,
    "trial_strength": 0.5,
    "promotion_strength": 0.4,
    "initial_price_intensity": 0.2,
    "long_term_price_intensity": 0.4,
    "price_intensity": 0.4,
    "regular_monthly_price": 29.0,
    "introductory_price_amount": 9.9,
    "promotion_duration_months": 1.0,
    "privacy_intensity": 0.5,
    "data_action_intensity": 0.4,
    "innovation_fit": 0.7,
    "trust_requirement": 0.5,
    "social_spread": 0.3,
    "market_competition_pressure": 0.5,
    "financial_assurance": 0.5,
    "economic_pressure": 0.3,
    "macro_demand_signal": 0.6,
}
BASELINE = {"value": 0.36, "confidence": 0.35, "source": "test"}


class ContinuousSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "continuous.db"
        self.connection = get_connection(self.database)
        self.connection.execute("PRAGMA foreign_keys = ON")
        init_database(self.connection)
        self._seed_population_and_cohort()

    def tearDown(self) -> None:
        self.connection.close()
        self.temp_dir.cleanup()

    def _seed_population_and_cohort(self) -> None:
        created_at = "2026-07-30T00:00:00+00:00"
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, province_code,
                city, city_code, county, county_code, urban_rural, year,
                population, household_size, male_female_ratio, age_0_14_pct,
                age_15_59_pct, age_60_pct, age_65_pct, source_file, coord,
                created_at
            ) VALUES (
                'cell_stage8', 'China', 'county', '福建省', '35',
                '厦门市', '3502', '思明区', '350203', 'urban', 2020,
                100000, 2.5, 105, 15, 65, 20, 14, 'fixture', NULL, ?
            )
            """,
            (created_at,),
        )
        for index in (1, 2):
            self.connection.execute(
                """
                INSERT INTO synthetic_agents (
                    agent_id, cell_id, country, region_level, province, city,
                    county, year, age_group, gender, urban_rural,
                    education_level, income_band, weight, traits_json,
                    trait_confidence_json, confidence, tags_json, sources_json,
                    lineage_json, version, created_at
                ) VALUES (
                    ?, 'cell_stage8', 'China', 'county', '福建省', '厦门市',
                    '思明区', 2020, '25-34', ?, 'urban', 'high', 'middle',
                    50000, ?, '{}', 0.7, '[]', '[]', '{}', 'fixture', ?
                )
                """,
                (
                    f"source_agent_{index}",
                    "female" if index == 1 else "male",
                    json.dumps(TRAITS),
                    created_at,
                ),
            )
        self.connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES (
                'cohort_stage8', 'Stage 8 cohort', '', '{}', '{}',
                2, 100000, ?
            )
            """,
            (created_at,),
        )
        self.connection.commit()

    def _period_payload(
        self,
        suffix: str,
        scenario: str,
        *,
        prior_states=None,
        scenario_profile=None,
    ):
        effective_profile = scenario_profile or SCENARIO_PROFILE
        simulation_id = f"simulation_{suffix}"
        self.connection.execute(
            """
            INSERT INTO simulation_runs (
                simulation_id, cohort_id, scenario, model_version,
                result_json, created_at
            ) VALUES (?, 'cohort_stage8', ?, 'hybrid-test', ?, ?)
            """,
            (
                simulation_id,
                scenario,
                json.dumps({"scenario_profile": effective_profile}),
                "2026-07-30T00:00:00+00:00",
            ),
        )
        agent_inputs = []
        for index, variant in ((1, "explorer"), (2, "cautious")):
            rule_journey = calculate_rule_journey(
                TRAITS,
                effective_profile,
                BASELINE,
                50000,
                {"overall": 0.7},
            )
            agent_inputs.append(
                {
                    "agent_id": f"persona_{index}",
                    "source_agent_id": f"source_agent_{index}",
                    "behavioral_variant": variant,
                    "behavioral_variant_label": (
                        "探索尝鲜型" if index == 1 else "谨慎信任型"
                    ),
                    "persona_weight_share": 0.5,
                    "represented_weight": 50000,
                    "traits": TRAITS,
                    "demographics": {"province": "福建省", "city": "厦门市"},
                    "rule_journey": rule_journey,
                }
            )
        if prior_states is not None:
            agent_inputs = apply_memory_to_agent_inputs(
                agent_inputs, prior_states
            )
        cohort_journey = calculate_rule_journey(
            TRAITS,
            effective_profile,
            BASELINE,
            100000,
            {"overall": 0.7},
        )
        stored_journey = save_behavior_journey(
            self.connection,
            simulation_id,
            "cohort_stage8",
            cohort_journey,
            "hybrid-test",
        )
        simulation = {
            "simulation_id": simulation_id,
            "cohort_id": "cohort_stage8",
            "scenario": scenario,
            "scenario_id": "scenario_stage8",
            "scenario_version_id": suffix,
            "market_context_id": None,
            "model_version": "hybrid-test",
            "baseline_profile": {
                "baseline_model_id": "baseline_test",
                "validation_status": "unvalidated",
            },
        }
        journey_result = {
            "journey_id": stored_journey["journey_id"],
            "model_name": "fixture-llm",
            "completed_agents": 2,
            "behavior_journey": cohort_journey,
            "agent_journeys": [
                {
                    **agent,
                    "behavior_journey": agent["rule_journey"],
                }
                for agent in agent_inputs
            ],
        }
        return simulation, journey_result

    def test_schema_migration_is_idempotent(self) -> None:
        init_database(self.connection)
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        migration_count = self.connection.execute(
            """
            SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?
            """,
            (CONTINUOUS_MIGRATION_ID,),
        ).fetchone()[0]

        self.assertEqual(version, MODEL_BENCHMARK_SCHEMA_VERSION)
        self.assertEqual(migration_count, 1)

    def test_memory_blend_can_raise_or_lower_current_scenario(self) -> None:
        journey = calculate_rule_journey(
            TRAITS,
            SCENARIO_PROFILE,
            BASELINE,
            100000,
            {"overall": 0.7},
        )
        base_purchase = next(
            stage
            for stage in journey["stage_results"]
            if stage["stage"] == "purchase"
        )["rule_unconditional_probability"]
        optimistic = apply_memory_to_rule_journey(
            journey,
            {
                "snapshot_id": "high",
                "stage_probabilities": {
                    stage: 1.0 for stage in (*journey["active_stages"], "churn")
                },
            },
        )
        cautious = apply_memory_to_rule_journey(
            journey,
            {
                "snapshot_id": "low",
                "stage_probabilities": {
                    stage: 0.0 for stage in (*journey["active_stages"], "churn")
                },
            },
        )
        optimistic_purchase = next(
            stage
            for stage in optimistic["stage_results"]
            if stage["stage"] == "purchase"
        )["rule_unconditional_probability"]
        cautious_purchase = next(
            stage
            for stage in cautious["stage_results"]
            if stage["stage"] == "purchase"
        )["rule_unconditional_probability"]

        self.assertGreater(optimistic_purchase, base_purchase)
        self.assertLess(cautious_purchase, base_purchase)

    def test_periods_preserve_roster_memory_and_evidence_boundary(self) -> None:
        create_continuous_simulation(
            self.connection,
            continuous_simulation_id="continuous_stage8",
            name="厦门 AI 工具连续测试",
            cohort_id="cohort_stage8",
            sample_size=2,
            product_key="ai_productivity",
            scenario_id="scenario_stage8",
        )
        baseline_before = self.connection.execute(
            "SELECT COUNT(*) FROM baseline_observations"
        ).fetchone()[0]
        simulation, journey = self._period_payload("v1", "首次场景")
        journey["behavior_journey"]["target_stage"] = "consideration"
        first = save_continuous_period(
            self.connection,
            continuous_simulation_id="continuous_stage8",
            simulation=simulation,
            journey_result=journey,
            simulation_as_of="2026-07-30",
            step_months=0,
        )

        self.assertEqual(first["period_count"], 1)
        first_states = latest_persona_states(
            self.connection, "continuous_stage8"
        )
        self.assertEqual(set(first_states), {"persona_1", "persona_2"})
        for state in first_states.values():
            self.assertAlmostEqual(
                sum(state["exclusive_state"].values()), 1.0, places=5
            )
            self.assertFalse(
                state["memory_context"]["previous_period_available"]
            )

        second_simulation, second_journey = self._period_payload(
            "v2",
            "第二周期提高优惠力度",
            prior_states=first_states,
            scenario_profile={
                **SCENARIO_PROFILE,
                "introductory_price_amount": None,
                "promotion_duration_months": None,
                "promotion_strength": 0.0,
            },
        )
        second = save_continuous_period(
            self.connection,
            continuous_simulation_id="continuous_stage8",
            simulation=second_simulation,
            journey_result=second_journey,
            simulation_as_of="2026-08-30",
            step_months=1,
        )

        self.assertEqual(second["period_count"], 2)
        timeline = continuous_timeline(self.connection, "continuous_stage8")
        comparison = timeline["latest_comparison"]
        self.assertEqual(comparison["from_period"], 1)
        self.assertEqual(comparison["to_period"], 2)
        self.assertEqual(comparison["target_stage"], "purchase")
        self.assertTrue(comparison["scenario_changed"])
        self.assertTrue(comparison["target_stage_changed"])
        self.assertEqual(comparison["previous_target_stage"], "consideration")
        scenario_changes = {
            change["field"]: change for change in comparison["scenario_changes"]
        }
        self.assertNotIn("regular_monthly_price", scenario_changes)
        self.assertEqual(
            scenario_changes["introductory_price_amount"],
            {
                "field": "introductory_price_amount",
                "label": "优惠期价格",
                "previous": 9.9,
                "current": None,
            },
        )
        self.assertIn("purchase", comparison["metrics"])
        self.assertIn("retention", comparison["metrics"])
        self.assertIn("churn", comparison["metrics"])
        self.assertEqual(comparison["previous_decisions"]["reject"]["personas"], 2)
        self.assertEqual(comparison["current_decisions"]["reject"]["personas"], 2)
        self.assertEqual(len(comparison["persona_changes"]), 2)
        self.assertIn(
            comparison["persona_changes"][0]["current_decision"],
            {"adopt", "uncertain", "reject"},
        )
        self.assertIn("不能视为已验证的因果结论", comparison["structured_conclusion"])
        second_states = latest_persona_states(
            self.connection, "continuous_stage8"
        )
        self.assertEqual(set(second_states), set(first_states))
        self.assertTrue(
            all(
                state["memory_context"]["previous_period_available"]
                for state in second_states.values()
            )
        )
        baseline_after = self.connection.execute(
            "SELECT COUNT(*) FROM baseline_observations"
        ).fetchone()[0]
        origins = {
            row[0]
            for row in self.connection.execute(
                "SELECT DISTINCT origin FROM persona_longitudinal_events"
            ).fetchall()
        }
        evidence = {
            row[0]
            for row in self.connection.execute(
                """
                SELECT DISTINCT evidence_status
                FROM persona_longitudinal_events
                """
            ).fetchall()
        }
        self.assertEqual(baseline_after, baseline_before)
        self.assertEqual(origins, {"simulated_prediction"})
        self.assertEqual(evidence, {"exploratory_not_observed"})

    def test_duplicate_period_roster_change_and_archive_are_guarded(self) -> None:
        create_continuous_simulation(
            self.connection,
            continuous_simulation_id="continuous_guards",
            name="Guard test",
            cohort_id="cohort_stage8",
            sample_size=2,
            product_key="ai_productivity",
            scenario_id="scenario_stage8",
        )
        simulation, journey = self._period_payload("guard_v1", "固定场景")
        save_continuous_period(
            self.connection,
            continuous_simulation_id="continuous_guards",
            simulation=simulation,
            journey_result=journey,
            simulation_as_of="2026-07-30",
            step_months=0,
        )
        duplicate_simulation, duplicate_journey = self._period_payload(
            "guard_v1_copy", "固定场景"
        )
        duplicate_simulation["scenario_version_id"] = "guard_v1"
        with self.assertRaisesRegex(ValueError, "duplicate period"):
            save_continuous_period(
                self.connection,
                continuous_simulation_id="continuous_guards",
                simulation=duplicate_simulation,
                journey_result=duplicate_journey,
                simulation_as_of="2026-07-30",
                step_months=0,
            )

        changed_simulation, changed_journey = self._period_payload(
            "guard_v2", "改变场景"
        )
        changed_journey["agent_journeys"].pop()
        with self.assertRaisesRegex(ValueError, "roster changed"):
            save_continuous_period(
                self.connection,
                continuous_simulation_id="continuous_guards",
                simulation=changed_simulation,
                journey_result=changed_journey,
                simulation_as_of="2026-08-30",
                step_months=1,
            )

        archived = archive_continuous_simulation(
            self.connection, "continuous_guards"
        )
        self.assertEqual(archived["status"], "archived")
        self.assertEqual(list_continuous_simulations(self.connection), [])
        timeline = continuous_timeline(
            self.connection, "continuous_guards"
        )
        self.assertEqual(timeline["period_count"], 1)

    def test_persona_requires_a_real_source_agent(self) -> None:
        create_continuous_simulation(
            self.connection,
            continuous_simulation_id="continuous_source_guard",
            name="Source guard",
            cohort_id="cohort_stage8",
            sample_size=2,
            product_key="generic",
            scenario_id=None,
        )
        simulation, journey = self._period_payload("source_guard", "场景")
        journey["agent_journeys"][0]["source_agent_id"] = "missing"

        with self.assertRaisesRegex(ValueError, "source Agent does not exist"):
            save_continuous_period(
                self.connection,
                continuous_simulation_id="continuous_source_guard",
                simulation=simulation,
                journey_result=journey,
                simulation_as_of="2026-07-30",
                step_months=0,
            )


if __name__ == "__main__":
    unittest.main()
