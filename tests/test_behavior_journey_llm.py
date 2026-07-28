import json
import unittest
from unittest.mock import patch

from behavior_journey import calculate_rule_journey
from main import (
    aggregate_journey_stage_signals,
    aggregate_repeated_journey_decisions,
    normalize_journey_stage_signal,
    request_ollama_journey_decisions,
)


def build_agent(agent_id: str = "agent-1", weight: float = 100.0) -> dict:
    traits = {
        "innovation_adoption": 0.78,
        "price_sensitivity": 0.42,
        "privacy_concern": 0.61,
        "risk_aversion": 0.36,
        "trust_need": 0.55,
        "social_influence": 0.48,
    }
    scenario_profile = {
        "trial_available": True,
        "trial_strength": 0.7,
        "promotion_strength": 0.4,
        "initial_price_intensity": 0.3,
        "long_term_price_intensity": 0.5,
        "innovation_fit": 0.6,
        "privacy_intensity": 0.4,
        "trust_requirement": 0.4,
    }
    return {
        "agent_id": agent_id,
        "source_agent_id": f"base-{agent_id}",
        "behavioral_variant": "balanced",
        "behavioral_variant_label": "Balanced",
        "represented_weight": weight,
        "demographics": {"province": "福建省", "city": "厦门市"},
        "traits": traits,
        "data_confidence": 0.72,
        "rule_journey": calculate_rule_journey(
            traits,
            scenario_profile,
            {"value": 0.42, "confidence": 0.6},
            weight,
            {"overall": 0.7},
            target_stage="purchase",
        ),
    }


def build_raw_stage(stage: str, level: int = 1) -> dict:
    return {
        "stage": stage,
        "adjustment_level": level,
        "stance": "positive" if level > 0 else "neutral",
        "drivers": ["innovation_fit"] if level > 0 else [],
        "barriers": [],
        "reason": (
            "innovation_adoption 0.78 与 privacy_concern 0.61 "
            "共同影响该阶段判断。"
        ),
        "confidence": 0.8,
    }


class FakeResponse:
    def __init__(self, content: dict) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"message": {"content": json.dumps(self.content)}}


class FakeAsyncClient:
    response_content: dict = {}

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def post(self, *args, **kwargs) -> FakeResponse:
        return FakeResponse(self.response_content)


class SequencedFakeAsyncClient:
    response_contents: list[dict] = []
    call_index = 0

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def post(self, *args, **kwargs) -> FakeResponse:
        content = self.response_contents[self.call_index]
        self.__class__.call_index += 1
        return FakeResponse(content)


class JourneySignalQualityTests(unittest.TestCase):
    def test_clean_signal_receives_confidence_based_weight(self) -> None:
        agent = build_agent()
        signal = normalize_journey_stage_signal(
            agent,
            "purchase",
            build_raw_stage("purchase"),
        )

        self.assertEqual(signal["status"], "ok")
        self.assertEqual(signal["warnings"], [])
        self.assertEqual(signal["reason_source"], "llm")
        self.assertGreater(signal["quality_weight"], 0.1)
        self.assertLessEqual(signal["quality_weight"], 0.45)

    def test_missing_stage_becomes_neutral_zero_weight_fallback(self) -> None:
        signal = normalize_journey_stage_signal(
            build_agent(),
            "renewal",
            None,
        )

        self.assertEqual(signal["status"], "fallback")
        self.assertEqual(signal["stance"], "neutral")
        self.assertEqual(signal["adjustment_level"], 0.0)
        self.assertEqual(signal["quality_weight"], 0.0)
        self.assertTrue(signal["warnings"])

    def test_inconsistent_signal_uses_structured_reason_and_capped_weight(self) -> None:
        raw = build_raw_stage("trial", level=1)
        raw["stance"] = "negative"
        raw["reason"] = "感觉可能会试用。"
        signal = normalize_journey_stage_signal(build_agent(), "trial", raw)

        self.assertEqual(signal["stance"], "positive")
        self.assertEqual(signal["reason_source"], "structured_fallback")
        self.assertEqual(signal["quality_weight"], 0.1)
        self.assertGreaterEqual(len(signal["warnings"]), 2)


class JourneyLlmRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_normalizes_every_active_stage(self) -> None:
        agent = build_agent()
        stages = agent["rule_journey"]["active_stages"]
        FakeAsyncClient.response_content = {
            "agents": [
                {
                    "agent_id": agent["agent_id"],
                    "stages": [build_raw_stage(stage) for stage in stages],
                }
            ]
        }
        with patch("main.httpx.AsyncClient", FakeAsyncClient):
            decisions = await request_ollama_journey_decisions(
                "test-model",
                "测试订阅产品",
                {},
                [agent],
            )

        self.assertEqual(len(decisions), 1)
        self.assertEqual(set(decisions[0]["stage_signals"]), set(stages))
        self.assertEqual(decisions[0]["status"], "ok")
        for stage in stages:
            self.assertIn(
                "hybrid_conditional_probability",
                next(
                    item
                    for item in decisions[0]["behavior_journey"]["stage_results"]
                    if item["stage"] == stage
                ),
            )

    async def test_missing_stages_receive_targeted_retry(self) -> None:
        agent = build_agent()
        stages = agent["rule_journey"]["active_stages"]
        first_stage = stages[0]
        SequencedFakeAsyncClient.call_index = 0
        SequencedFakeAsyncClient.response_contents = [
            {
                "agents": [
                    {
                        "agent_id": agent["agent_id"],
                        "stages": [build_raw_stage(first_stage)],
                    }
                ]
            },
            {
                "agents": [
                    {
                        "agent_id": agent["agent_id"],
                        "stages": [
                            build_raw_stage(stage) for stage in stages[1:]
                        ],
                    }
                ]
            },
        ]
        with patch("main.httpx.AsyncClient", SequencedFakeAsyncClient):
            decisions = await request_ollama_journey_decisions(
                "test-model",
                "测试订阅产品",
                {},
                [agent],
            )

        self.assertEqual(SequencedFakeAsyncClient.call_index, 2)
        self.assertTrue(
            all(
                signal["status"] == "ok"
                for signal in decisions[0]["stage_signals"].values()
            )
        )
        retry = decisions[0]["raw_response"]["targeted_retry"]
        self.assertEqual(set(retry["attempted_stages"]), set(stages[1:]))
        self.assertEqual(set(retry["recovered_stages"]), set(stages[1:]))


class JourneyAggregationTests(unittest.TestCase):
    def test_stance_flip_caps_repeated_signal_weight(self) -> None:
        agent = build_agent()
        positive = {
            **agent,
            "stage_signals": {
                stage: normalize_journey_stage_signal(
                    agent, stage, build_raw_stage(stage, level=1)
                )
                for stage in agent["rule_journey"]["active_stages"]
            },
        }
        positive["behavior_journey"] = agent["rule_journey"]
        negative = {
            **positive,
            "stage_signals": {
                **positive["stage_signals"],
                "purchase": normalize_journey_stage_signal(
                    agent,
                    "purchase",
                    {
                        **build_raw_stage("purchase", level=1),
                        "adjustment_level": -1,
                        "stance": "negative",
                        "drivers": [],
                        "barriers": ["price_pressure"],
                    },
                ),
            },
        }

        aggregated, diagnostics = aggregate_repeated_journey_decisions(
            [[positive], [negative]]
        )

        purchase = aggregated[0]["stage_signals"]["purchase"]
        self.assertTrue(purchase["stability"]["stance_flip"])
        self.assertLessEqual(purchase["quality_weight"], 0.1)
        self.assertEqual(diagnostics["quality"], "unstable")

    def test_weighted_stage_aggregation_uses_represented_population(self) -> None:
        first = build_agent("agent-1", 90.0)
        second = build_agent("agent-2", 10.0)
        first["stage_signals"] = {
            stage: normalize_journey_stage_signal(
                first, stage, build_raw_stage(stage, level=2)
            )
            for stage in first["rule_journey"]["active_stages"]
        }
        second["stage_signals"] = {
            stage: normalize_journey_stage_signal(
                second,
                stage,
                {
                    **build_raw_stage(stage, level=1),
                    "adjustment_level": -2,
                    "stance": "strongly_negative",
                    "drivers": [],
                    "barriers": ["price_pressure"],
                },
            )
            for stage in second["rule_journey"]["active_stages"]
        }

        aggregated = aggregate_journey_stage_signals(
            [first, second],
            first["rule_journey"]["active_stages"],
        )

        self.assertAlmostEqual(
            aggregated["purchase"]["adjustment_level"],
            1.6,
            places=3,
        )
        self.assertEqual(
            aggregated["purchase"]["sample_population_coverage"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
