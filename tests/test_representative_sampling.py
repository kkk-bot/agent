import unittest

from population_db import (
    analyze_scenario_text,
    build_agent_simulation_inputs,
    build_sampling_diagnostics,
    select_representative_agents,
    summarize_sampling_pool,
    weighted_stratified_sample,
)


def make_agent(index: int) -> dict:
    return {
        "agent_id": f"agent-{index}",
        "weight": float((index % 9) + 2) * 100,
        "province": f"province-{index % 4}",
        "city": f"city-{(index // 2) % 8}",
        "county": f"county-{(index // 3) % 12}",
        "age_group": ["18-24", "25-34", "35-44", "45-59"][index % 4],
        "gender": ["female", "male"][(index // 2) % 2],
        "urban_rural": ["urban", "rural"][(index // 3) % 2],
        "education_level": ["low", "middle", "high"][(index // 5) % 3],
        "income_band": ["low", "middle", "high"][(index // 4) % 3],
        "traits": {
            "privacy_concern": 0.50 + (index % 3) * 0.08,
            "innovation_adoption": 0.42 + ((index // 2) % 3) * 0.12,
            "price_sensitivity": 0.52 + ((index // 3) % 3) * 0.10,
            "risk_aversion": 0.5,
            "trust_need": 0.5,
            "social_influence": 0.5,
        },
        "confidence": 0.5,
        "tags": [],
    }


class RepresentativeSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agents = [make_agent(index) for index in range(80)]
        self.cohort = {
            "cohort_id": "qa-cohort",
            "filters": {},
            "result": {
                "sampling_candidates": self.agents,
                "sampling_summary": summarize_sampling_pool(self.agents, {}),
                "sample_agents": self.agents[:20],
                "matched_agents": 80,
                "total_weight": 50_000,
            },
        }
        self.simulation = {
            "simulation_id": "qa-simulation",
            "scenario_profile": analyze_scenario_text("测试一个月费29元的AI效率产品"),
            "baseline_profile": {"value": 0.36},
            "calibration": {"is_applied": False},
            "adoption_probability": 0.48,
        }

    def test_weighted_sample_is_unique_and_repeatable(self) -> None:
        first = weighted_stratified_sample(self.agents, 12, "seed-a", {})
        repeated = weighted_stratified_sample(self.agents, 12, "seed-a", {})
        alternate = weighted_stratified_sample(self.agents, 12, "seed-b", {})
        self.assertEqual(len(first), 12)
        self.assertEqual(len({item["agent_id"] for item in first}), 12)
        self.assertEqual(
            [item["agent_id"] for item in first],
            [item["agent_id"] for item in repeated],
        )
        self.assertNotEqual(
            [item["agent_id"] for item in first],
            [item["agent_id"] for item in alternate],
        )

    def test_requested_agents_use_distinct_parents_before_persona_reuse(self) -> None:
        selected = select_representative_agents(self.cohort, 12, "qa-seed")
        self.assertEqual(len(selected), 12)
        self.assertEqual(len({item["source_agent_id"] for item in selected}), 12)
        self.assertEqual(len({item["behavioral_variant"] for item in selected}), 3)

    def test_single_parent_can_only_expand_to_three_personas(self) -> None:
        cohort = {
            "filters": {},
            "result": {
                "sampling_candidates": self.agents[:1],
                "sample_agents": self.agents[:1],
            },
        }
        selected = select_representative_agents(cohort, 12, "single-parent")
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({item["behavioral_variant"] for item in selected}), 3)

    def test_convergence_diagnostics_use_thirty_repeats(self) -> None:
        inputs = build_agent_simulation_inputs(
            self.cohort, self.simulation, 12, "qa-seed"
        )
        diagnostics = build_sampling_diagnostics(
            self.cohort, self.simulation, 12, inputs
        )
        convergence = diagnostics["convergence"]
        self.assertEqual(convergence["repeats"], 30)
        self.assertEqual(diagnostics["selected_source_agents"], 12)
        self.assertGreaterEqual(convergence["mean_probability"], 0)
        self.assertLessEqual(convergence["mean_probability"], 1)
        self.assertGreaterEqual(convergence["confidence_interval_width"], 0)


if __name__ == "__main__":
    unittest.main()
