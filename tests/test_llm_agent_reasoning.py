import json
import unittest
from unittest.mock import AsyncMock, patch

from main import (
    aggregate_repeated_llm_decisions,
    normalize_agent_reason,
    request_ollama_agent_decisions,
    retry_low_quality_agent_outputs,
)
from population_db import classify_adoption_probability


def make_agent(index: int) -> dict:
    return {
        "agent_id": f"agent-reason-{index}",
        "source_agent_id": f"source-{index}",
        "behavioral_variant": "balanced",
        "behavioral_variant_label": "Balanced",
        "persona_weight_share": 1.0,
        "represented_weight": 10_000.0 + index,
        "demographics": {
            "province": "测试省",
            "city": "测试市",
            "county": f"测试区{index}",
            "age_group": "25-34",
            "gender": "female" if index % 2 else "male",
        },
        "traits": {
            "innovation_adoption": 0.55 + index * 0.1,
            "price_sensitivity": 0.65 - index * 0.1,
            "privacy_concern": 0.4 + index * 0.05,
        },
        "data_confidence": 0.72,
        "deterministic_probability": 0.42 + index * 0.08,
    }


class FakeResponse:
    def __init__(self, content: dict) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"message": {"content": json.dumps(self.content, ensure_ascii=False)}}


class FakeAsyncClient:
    requests: list[dict] = []
    stubborn = False

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def post(self, url: str, json: dict) -> FakeResponse:
        self.__class__.requests.append(json)
        prompt = json["messages"][1]["content"]
        agent_ids = [
            agent_id
            for agent_id in ("agent-reason-1", "agent-reason-2")
            if agent_id in prompt
        ]
        decisions = []
        for agent_id in agent_ids:
            index = int(agent_id.rsplit("-", 1)[1])
            reason = "这是重复的通用理由。"
            if len(agent_ids) == 1 and not self.__class__.stubborn:
                reason = f"Agent {index} 的创新接受度和价格敏感度共同影响采用。"
            decisions.append(
                {
                    "agent_id": agent_id,
                    "adoption_probability": 0.4 + index * 0.1,
                    "decision": "adopt",
                    "willingness_to_pay": 20,
                    "drivers": ["innovation_adoption"],
                    "barriers": ["price_sensitivity"],
                    "reason": reason,
                    "confidence": 0.7,
                }
            )
        return FakeResponse({"decisions": decisions})


class LlmAgentReasoningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        FakeAsyncClient.requests = []
        FakeAsyncClient.stubborn = False
        self.agents = [make_agent(1), make_agent(2)]

    def test_reason_normalization_removes_agent_id_persona_prefixes(self) -> None:
        first = normalize_agent_reason(
            "agent_id_persona_5efd247f9f4d1ac6 的高创新倾向支持采用。"
        )
        second = normalize_agent_reason(
            "agent_id_persona_68353c732872eb1d 的高创新倾向支持采用。"
        )

        self.assertEqual(first, second)

    def repeated_decision(self, probability: float) -> dict:
        agent = make_agent(1)
        label = classify_adoption_probability(probability)
        return {
            **agent,
            "llm_probability": probability,
            "hybrid_probability": probability,
            "decision": label,
            "llm_raw_decision": label,
            "reason": "创新接受度 0.65 与价格敏感度 0.55 共同影响采用。",
            "confidence": 0.8,
            "llm_reported_confidence": 0.8,
            "status": "ok",
            "raw_response": {"decision": label},
        }

    @patch("main.request_ollama_quality_repairs", new_callable=AsyncMock)
    async def test_quality_retry_only_replaces_an_improved_output(
        self, mocked_repair: AsyncMock
    ) -> None:
        agent = self.agents[0]
        original = {
            **self.repeated_decision(0.4),
            "agent_id": agent["agent_id"],
            "reason_warnings": ["reason issue"],
            "factor_warnings": ["factor issue"],
        }
        improved = {
            "agent_id": agent["agent_id"],
            "reason": "隐私担忧0.45与价格敏感度0.55共同影响采用。",
            "drivers": [],
            "barriers": [],
        }
        mocked_repair.return_value = {agent["agent_id"]: improved}

        decisions = await retry_low_quality_agent_outputs(
            "qa-model",
            "测试场景",
            {},
            [agent],
            [original],
        )

        self.assertEqual(decisions[0]["reason_warnings"], [])
        self.assertEqual(
            decisions[0]["raw_response"]["quality_retry"],
            {
                "trigger": "reason_or_factor_warning",
                "original_issue_count": 2,
                "replacement_issue_count": 0,
            },
        )

    def test_repeated_llm_stability_detects_stable_probabilities(self) -> None:
        decisions, diagnostics = aggregate_repeated_llm_decisions(
            [
                [self.repeated_decision(0.49)],
                [self.repeated_decision(0.50)],
                [self.repeated_decision(0.51)],
            ]
        )

        self.assertEqual(diagnostics["quality"], "stable")
        self.assertEqual(diagnostics["label_flip_count"], 0)
        self.assertEqual(decisions[0]["llm_probability"], 0.5)
        self.assertFalse(decisions[0]["llm_stability"]["label_flip"])

    def test_repeated_llm_stability_detects_label_flips(self) -> None:
        decisions, diagnostics = aggregate_repeated_llm_decisions(
            [
                [self.repeated_decision(0.20)],
                [self.repeated_decision(0.50)],
                [self.repeated_decision(0.80)],
            ]
        )

        self.assertEqual(diagnostics["quality"], "unstable")
        self.assertEqual(diagnostics["label_flip_count"], 1)
        self.assertEqual(diagnostics["unstable_agent_count"], 1)
        self.assertTrue(decisions[0]["llm_stability"]["label_flip"])
        self.assertEqual(decisions[0]["blend_llm_weight"], 0.2)

    def test_repeated_probability_only_outputs_do_not_invent_raw_labels(self) -> None:
        runs = []
        for probability in (0.49, 0.50, 0.51):
            decision = self.repeated_decision(probability)
            decision["llm_raw_decision"] = ""
            decision["raw_response"] = {}
            runs.append([decision])

        decisions, _ = aggregate_repeated_llm_decisions(runs)

        self.assertEqual(decisions[0]["llm_raw_decision"], "missing")
        self.assertEqual(
            decisions[0]["decision_consistency"], "probability_derived"
        )
        self.assertEqual(decisions[0]["llm_decision"], "uncertain")

    @patch("main.httpx.AsyncClient", FakeAsyncClient)
    async def test_duplicate_batch_reasons_are_retried_per_agent(self) -> None:
        decisions = await request_ollama_agent_decisions(
            "qa-model",
            "测试月费产品",
            {"price": 20},
            self.agents,
        )

        self.assertEqual(len(FakeAsyncClient.requests), 4)
        self.assertEqual(len({item["reason"] for item in decisions}), 2)
        self.assertTrue(all(item["status"] == "ok" for item in decisions))
        self.assertTrue(
            all(
                item["raw_response"]["reason_quality"]
                == "individual_retry_after_duplicate"
                for item in decisions
            )
        )
        self.assertTrue(
            all(
                item["raw_response"]["reason_retry"]["trigger"]
                == "duplicate_batch_reason"
                for item in decisions
            )
        )
        system_prompt = FakeAsyncClient.requests[0]["messages"][0]["content"]
        user_prompt = FakeAsyncClient.requests[0]["messages"][1]["content"]
        self.assertIn("至少两个", system_prompt)
        self.assertIn("不得复用相同reason", system_prompt)
        self.assertIn("不要输出decision字段", system_prompt)
        self.assertNotIn("deterministic_probability", user_prompt)
        self.assertNotIn('"decision"', user_prompt)

    @patch("main.httpx.AsyncClient", FakeAsyncClient)
    async def test_stubborn_duplicate_reasons_receive_factual_evidence(self) -> None:
        FakeAsyncClient.stubborn = True
        decisions = await request_ollama_agent_decisions(
            "qa-model",
            "测试月费产品",
            {"price": 20},
            self.agents,
        )

        self.assertEqual(len({item["reason"] for item in decisions}), 2)
        self.assertTrue(all("个体依据" in item["reason"] for item in decisions))
        self.assertTrue(all("规则概率" in item["reason"] for item in decisions))
        self.assertTrue(
            all(
                item["raw_response"]["reason_quality"]
                == "evidence_enriched_after_duplicate"
                for item in decisions
            )
        )
        self.assertTrue(
            all("reason_retry" in item["raw_response"] for item in decisions)
        )


if __name__ == "__main__":
    unittest.main()
