import tempfile
import unittest

from model_benchmark import MODEL_BENCHMARK_SCHEMA_VERSION
from pathlib import Path

from behavior_journey import (
    BEHAVIOR_JOURNEY_MIGRATION_ID,
    apply_journey_residuals,
    calculate_rule_journey,
    get_behavior_journey,
    save_behavior_journey,
    save_stage_feedback,
)
from population_db import get_connection, init_database


TRAITS = {
    "innovation_adoption": 0.65,
    "price_sensitivity": 0.62,
    "privacy_concern": 0.58,
    "risk_aversion": 0.48,
    "trust_need": 0.55,
    "social_influence": 0.52,
}
PROFILE = {
    "target_behavior_stage": "renewal",
    "trial_available": True,
    "trial_strength": 0.5,
    "promotion_strength": 0.7,
    "initial_price_intensity": 0.2,
    "long_term_price_intensity": 0.45,
    "price_intensity": 0.45,
    "regular_monthly_price": 39.0,
    "introductory_price_amount": 9.9,
    "privacy_intensity": 0.8,
    "data_action_intensity": 0.8,
    "innovation_fit": 0.7,
    "trust_requirement": 0.6,
    "social_spread": 0.2,
    "market_competition_pressure": 0.8,
    "financial_assurance": 0.5,
    "economic_pressure": 0.2,
    "macro_demand_signal": 0.6,
}
BASELINE = {
    "value": 0.36,
    "confidence": 0.35,
    "source": "test_prior",
}


class BehaviorJourneyRuleTests(unittest.TestCase):
    def journey(self, profile=None):
        return calculate_rule_journey(
            TRAITS,
            profile or PROFILE,
            BASELINE,
            100_000,
            {"overall": 0.7},
        )

    def test_journey_probabilities_and_populations_are_monotonic(self) -> None:
        journey = self.journey()
        main_stages = [
            item
            for item in journey["stage_results"]
            if item["stage"] != "churn"
        ]

        self.assertEqual(
            [item["stage"] for item in main_stages],
            [
                "awareness",
                "consideration",
                "trial",
                "purchase",
                "renewal",
                "retention",
            ],
        )
        self.assertTrue(
            all(
                0 <= item["rule_conditional_probability"] <= 1
                for item in main_stages
            )
        )
        self.assertEqual(
            [item["reached_population"] for item in main_stages],
            sorted(
                [item["reached_population"] for item in main_stages],
                reverse=True,
            ),
        )

    def test_no_trial_product_skips_trial_without_breaking_funnel(self) -> None:
        profile = {**PROFILE, "trial_available": False, "trial_strength": 0.0}
        journey = self.journey(profile)
        stages = [item["stage"] for item in journey["stage_results"]]
        purchase = next(
            item for item in journey["stage_results"] if item["stage"] == "purchase"
        )

        self.assertNotIn("trial", stages)
        self.assertTrue(journey["trial_skipped"])
        self.assertEqual(purchase["parent_stage"], "consideration")

    def test_free_trial_changes_trial_not_renewal_conditional_rule(self) -> None:
        without_trial = self.journey(
            {**PROFILE, "trial_strength": 0.0, "promotion_strength": 0.0}
        )
        with_trial = self.journey(PROFILE)

        without_trial_result = next(
            item
            for item in without_trial["stage_results"]
            if item["stage"] == "trial"
        )
        with_trial_result = next(
            item
            for item in with_trial["stage_results"]
            if item["stage"] == "trial"
        )
        without_renewal = next(
            item
            for item in without_trial["stage_results"]
            if item["stage"] == "renewal"
        )
        with_renewal = next(
            item
            for item in with_trial["stage_results"]
            if item["stage"] == "renewal"
        )

        self.assertGreater(
            with_trial_result["rule_conditional_probability"],
            without_trial_result["rule_conditional_probability"],
        )
        self.assertEqual(
            with_renewal["rule_conditional_probability"],
            without_renewal["rule_conditional_probability"],
        )

    def test_higher_long_term_price_lowers_purchase_and_renewal(self) -> None:
        low = self.journey(
            {
                **PROFILE,
                "long_term_price_intensity": 0.2,
                "price_intensity": 0.2,
            }
        )
        high = self.journey(
            {
                **PROFILE,
                "long_term_price_intensity": 0.9,
                "price_intensity": 0.9,
            }
        )
        low_map = {item["stage"]: item for item in low["stage_results"]}
        high_map = {item["stage"]: item for item in high["stage_results"]}

        self.assertLess(
            high_map["purchase"]["rule_conditional_probability"],
            low_map["purchase"]["rule_conditional_probability"],
        )
        self.assertLess(
            high_map["renewal"]["rule_conditional_probability"],
            low_map["renewal"]["rule_conditional_probability"],
        )

    def test_retention_and_churn_are_complements(self) -> None:
        journey = self.journey()
        stages = {item["stage"]: item for item in journey["stage_results"]}

        self.assertAlmostEqual(
            stages["retention"]["rule_conditional_probability"]
            + stages["churn"]["rule_conditional_probability"],
            1.0,
            places=4,
        )
        self.assertAlmostEqual(
            stages["retention"]["rule_unconditional_probability"]
            + stages["churn"]["rule_unconditional_probability"],
            stages["renewal"]["rule_unconditional_probability"],
            places=4,
        )

    def test_llm_stage_residuals_preserve_funnel_constraints(self) -> None:
        rule = self.journey()
        adjusted = apply_journey_residuals(
            rule,
            {
                "awareness": {
                    "adjustment_level": 1,
                    "quality_weight": 0.45,
                    "stance": "positive",
                },
                "purchase": {
                    "adjustment_level": -2,
                    "quality_weight": 0.1,
                    "stance": "strongly_negative",
                },
            },
        )
        main_stages = [
            item
            for item in adjusted["stage_results"]
            if item["stage"] != "churn"
        ]
        reached = [item["hybrid_reached_population"] for item in main_stages]

        self.assertEqual(reached, sorted(reached, reverse=True))
        self.assertEqual(adjusted["version"], "behavior_journey_residual_v1")
        self.assertIn("target_hybrid_probability", adjusted)


class BehaviorJourneySchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "journey.db"
        self.connection = get_connection(self.database)
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()
        self.temp_dir.cleanup()

    def test_schema_migration_is_recorded_and_idempotent(self) -> None:
        init_database(self.connection)
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        migration_count = self.connection.execute(
            """
            SELECT COUNT(*)
            FROM schema_migrations
            WHERE migration_id = ?
            """,
            (BEHAVIOR_JOURNEY_MIGRATION_ID,),
        ).fetchone()[0]

        self.assertEqual(version, MODEL_BENCHMARK_SCHEMA_VERSION)
        self.assertEqual(migration_count, 1)

    def test_journey_persistence_and_stage_feedback_denominator(self) -> None:
        created_at = "2026-07-25T00:00:00+00:00"
        self.connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort_test', 'Test', '', '{}', '{}', 1, 100000, ?)
            """,
            (created_at,),
        )
        self.connection.execute(
            """
            INSERT INTO simulation_runs (
                simulation_id, cohort_id, scenario, model_version,
                result_json, created_at
            ) VALUES ('sim_test', 'cohort_test', 'test', 'rule', '{}', ?)
            """,
            (created_at,),
        )
        journey = calculate_rule_journey(
            TRAITS,
            PROFILE,
            BASELINE,
            100_000,
            {"overall": 0.7},
        )
        stored = save_behavior_journey(
            self.connection,
            "sim_test",
            "cohort_test",
            journey,
            "rule",
        )
        loaded = get_behavior_journey(
            self.connection,
            journey_id=stored["journey_id"],
        )
        feedback = save_stage_feedback(
            self.connection,
            journey_id=stored["journey_id"],
            stage="purchase",
            denominator_count=1000,
            observed_count=240,
            source_name="pilot",
        )

        self.assertEqual(loaded["journey_id"], stored["journey_id"])
        self.assertEqual(feedback["actual_rate"], 0.24)
        self.assertEqual(feedback["denominator_count"], 1000)
        self.assertEqual(
            feedback["scientific_status"],
            "pending_evidence_review",
        )
        self.assertIsNone(feedback["baseline_model"])
        self.assertEqual(
            feedback["calibration_candidate"]["review_status"],
            "pending_review",
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM baseline_observations"
            ).fetchone()[0],
            0,
        )
        with self.assertRaisesRegex(ValueError, "between zero"):
            save_stage_feedback(
                self.connection,
                journey_id=stored["journey_id"],
                stage="purchase",
                denominator_count=100,
                observed_count=101,
                source_name="invalid",
            )


if __name__ == "__main__":
    unittest.main()
