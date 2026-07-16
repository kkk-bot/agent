import unittest

from population_db import (
    build_weighted_factor_labels,
    format_llm_agent_simulation_for_report,
)


class LlmFactorAttributionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.decisions = [
            {
                "agent_id": "agent-a",
                "source_agent_id": "source-a",
                "behavioral_variant_label": "探索尝鲜型",
                "represented_weight": 60.0,
                "drivers": ["innovation_adoption", "innovation_adoption"],
                "barriers": ["privacy_concern"],
            },
            {
                "agent_id": "agent-b",
                "source_agent_id": "source-b",
                "behavioral_variant_label": "谨慎信任型",
                "represented_weight": 40.0,
                "drivers": ["innovation_adoption"],
                "barriers": ["price_sensitivity"],
            },
        ]

    def test_weighted_factor_labels_include_each_source_agent(self) -> None:
        drivers = build_weighted_factor_labels(self.decisions, "drivers")

        self.assertEqual(len(drivers), 1)
        self.assertEqual(drivers[0]["label"], "innovation_adoption")
        self.assertEqual(drivers[0]["agent_count"], 2)
        self.assertEqual(drivers[0]["share"], 1.0)
        self.assertEqual(
            [item["agent_id"] for item in drivers[0]["agents"]],
            ["agent-a", "agent-b"],
        )
        self.assertEqual(drivers[0]["agents"][0]["sample_weight_share"], 0.6)

    def test_report_names_agents_behind_aggregated_factors(self) -> None:
        result = {
            "decisions": self.decisions,
            "top_drivers": build_weighted_factor_labels(self.decisions, "drivers"),
            "top_barriers": build_weighted_factor_labels(self.decisions, "barriers"),
        }

        report = format_llm_agent_simulation_for_report(result)

        self.assertIn("innovation_adoption (100.0%; Agents: agent-a, agent-b)", report)
        self.assertIn("privacy_concern (60.0%; Agents: agent-a)", report)


if __name__ == "__main__":
    unittest.main()
