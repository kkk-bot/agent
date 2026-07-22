import unittest

from population_db import (
    analyze_scenario_text,
    build_counterfactual_benchmark,
)


class CounterfactualBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.traits = {
            "innovation_adoption": 0.62,
            "price_sensitivity": 0.60,
            "privacy_concern": 0.58,
            "risk_aversion": 0.52,
            "trust_need": 0.55,
            "social_influence": 0.50,
        }
        self.profile = analyze_scenario_text(
            "测试一个月费29元、提供7天免费试用、需要读取交易记录的AI理财产品"
        )

    def test_rule_model_passes_directional_counterfactuals(self) -> None:
        benchmark = build_counterfactual_benchmark(
            self.traits, self.profile, 0.29
        )

        self.assertEqual(benchmark["status"], "passed")
        self.assertEqual(benchmark["passed_cases"], len(benchmark["cases"]))
        self.assertGreaterEqual(benchmark["passed_cases"], 14)
        self.assertEqual(benchmark["failed_cases"], 0)
        self.assertTrue(all(item["passed"] for item in benchmark["cases"]))

    def test_financial_record_access_creates_privacy_and_trust_pressure(self) -> None:
        self.assertGreaterEqual(self.profile["data_action_intensity"], 0.55)
        self.assertGreaterEqual(self.profile["privacy_intensity"], 0.55)
        self.assertGreaterEqual(self.profile["trust_requirement"], 0.4)

    def test_price_and_privacy_pressure_never_raise_probability(self) -> None:
        benchmark = build_counterfactual_benchmark(
            self.traits, self.profile, 0.29
        )
        cases = {item["case_id"]: item for item in benchmark["cases"]}

        self.assertLessEqual(
            cases["higher_price_pressure"]["counterfactual_probability"],
            cases["higher_price_pressure"]["baseline_probability"],
        )
        self.assertLessEqual(
            cases["higher_privacy_pressure"]["counterfactual_probability"],
            cases["higher_privacy_pressure"]["baseline_probability"],
        )

    def test_innovation_and_trial_improvements_never_lower_probability(self) -> None:
        benchmark = build_counterfactual_benchmark(
            self.traits, self.profile, 0.29
        )
        cases = {item["case_id"]: item for item in benchmark["cases"]}

        self.assertGreaterEqual(
            cases["stronger_innovation_fit"]["counterfactual_probability"],
            cases["stronger_innovation_fit"]["baseline_probability"],
        )
        self.assertGreaterEqual(
            cases["stronger_free_trial"]["counterfactual_probability"],
            cases["stronger_free_trial"]["baseline_probability"],
        )


if __name__ == "__main__":
    unittest.main()
