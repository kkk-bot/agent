import json
import unittest
from unittest.mock import patch

from main import (
    _deterministic_sentence_grounding_guard,
    _repair_extension_items,
    _repair_replacement_items,
    fallback_virtual_human_interview,
    parse_json_object,
    request_virtual_human_interview,
)
from virtual_human_runtime import (
    interview_answer_similarity,
    persona_voice_fingerprint,
    validate_interview_output,
)


class FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "sentence_replacements": [
                            {"sentence_index": 0, "replacement": "不应改写的安全句。"},
                            {
                                "sentence_index": 1,
                                "replacement": "我没有足够的既往使用依据，所以会先通过试用判断。",
                            },
                        ],
                        "behavior_probability": 0.99,
                        "state_updates": {"interest": 0.99},
                        "cited_traits": ["innovation_adoption", "privacy_concern"],
                        "cited_memory_ids": [],
                    },
                    ensure_ascii=False,
                )
            }
        }


class FakeAsyncClient:
    requests: list[dict] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def post(self, url: str, json: dict) -> FakeResponse:
        self.__class__.requests.append(json)
        return FakeResponse()


class FakeExtensionResponse(FakeResponse):
    def json(self) -> dict:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "sentence_extensions": [
                            "我还会确认交易记录是否只用于异常支出提醒。",
                            "读取范围和删除方式说清楚，我才会继续。",
                        ],
                        "cited_traits": ["privacy_concern", "risk_aversion"],
                        "cited_memory_ids": [],
                    },
                    ensure_ascii=False,
                )
            }
        }


class FakeExtensionClient(FakeAsyncClient):
    async def post(self, url: str, json: dict) -> FakeExtensionResponse:
        self.__class__.requests.append(json)
        return FakeExtensionResponse()


class FakeHybridRepairResponse(FakeResponse):
    def json(self) -> dict:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "sentence_replacements": [
                            {
                                "sentence_index": 1,
                                "replacement": "异常支出提醒真能减少重复整理，我才会觉得有帮助。",
                            }
                        ],
                        "sentence_extensions": [
                            "我还会确认交易记录的保存期限和删除入口。",
                            "这些规则都能核实以后，我再决定是否授权。",
                        ],
                        "cited_traits": ["privacy_concern", "risk_aversion"],
                        "cited_memory_ids": [],
                    },
                    ensure_ascii=False,
                )
            }
        }


class FakeHybridRepairClient(FakeAsyncClient):
    async def post(self, url: str, json: dict) -> FakeHybridRepairResponse:
        self.__class__.requests.append(json)
        return FakeHybridRepairResponse()


class VirtualHumanGenerationTests(unittest.IsolatedAsyncioTestCase):
    def test_repair_parser_accepts_list_map_and_single_replacement_shapes(self) -> None:
        self.assertEqual(
            _repair_replacement_items(
                {"sentence_replacements": [{"sentence_index": 2, "replacement": "新句。"}]},
                [2],
            ),
            [{"sentence_index": 2, "replacement": "新句。"}],
        )
        self.assertEqual(
            _repair_replacement_items(
                {"sentence_replacements": {"1": "第一句。", "3": "第三句。"}},
                [1, 3],
            ),
            [
                {"sentence_index": "1", "replacement": "第一句。"},
                {"sentence_index": "3", "replacement": "第三句。"},
            ],
        )
        self.assertEqual(
            _repair_replacement_items({"replacement": "唯一替换。"}, [4]),
            [{"sentence_index": 4, "replacement": "唯一替换。"}],
        )
        self.assertEqual(
            _repair_extension_items(
                {"extensions": [{"content": "补充一。"}, "补充二。"]}
            ),
            ["补充一。", "补充二。"],
        )

    def test_json_parser_skips_invalid_braces_before_the_response_object(self) -> None:
        parsed = parse_json_object(
            '<think>{not valid json}</think>\n```json\n{"answer":"可以试试"}\n```'
        )

        self.assertEqual(parsed, {"answer": "可以试试"})

    def test_deterministic_guard_removes_duplicate_without_meta_safety_text(self) -> None:
        repeated_sentence = "说实话，我对这个财务助手还是挺心动的。"
        answer = (
            repeated_sentence
            + repeated_sentence
            + "交易记录和异常支出提醒是否真的有用，我会先通过试用判断。"
        )
        context = {
            "profile": {
                "traits": {"innovation_adoption": 0.6, "privacy_concern": 0.6},
                "background": {},
                "immutable_facts": {},
            },
            "question": "你现在最想确认什么？",
            "scenario": "AI财务助手读取交易记录并提醒异常支出。",
            "recent_messages": [{"role": "agent", "content": "我还在考虑。"}],
            "relevant_memories": [],
        }
        output = {"answer": answer, "behavior_probability": 0.5}
        validated = validate_interview_output(output, context)

        guarded, trace = _deterministic_sentence_grounding_guard(
            output,
            validated,
            context,
            context["question"],
        )

        self.assertIsNotNone(guarded)
        self.assertEqual(guarded["answer"].count(repeated_sentence), 1)
        self.assertNotIn("没有明确依据的细节", guarded["answer"])
        self.assertEqual(trace["applied_indexes"], [1])

    def test_deterministic_guard_does_not_invent_price_or_trial(self) -> None:
        context = {
            "profile": {
                "profile_id": "vhprofile_53fb3960a6838090",
                "traits": {
                    "innovation_adoption": 0.63,
                    "price_sensitivity": 0.61,
                    "privacy_concern": 0.69,
                },
                "background": {"occupation": "社区服务人员"},
                "immutable_facts": {},
            },
            "question": "读取交易记录时，你愿意授权吗？",
            "scenario": "AI财务助手读取交易记录并提醒异常支出。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "我愿意先看看提醒是否准确。"
            "每月29元不算贵。"
            "我会先完成产品明确提供的免费试用。"
            "交易记录的读取范围和删除入口也要说清楚。"
        )
        output = {"answer": answer, "behavior_probability": 0.5}
        validated = validate_interview_output(output, context)

        guarded, trace = _deterministic_sentence_grounding_guard(
            output,
            validated,
            context,
            context["question"],
        )
        guarded_validation = validate_interview_output(guarded or {}, context)

        self.assertIsNotNone(guarded)
        self.assertEqual(trace["applied_indexes"], [1, 2])
        self.assertNotIn("29元", guarded["answer"])
        self.assertNotIn("明确提供的免费试用", guarded["answer"])
        self.assertTrue(guarded_validation["scenario_boundary_sufficient"])

    def test_deterministic_guard_repairs_awkward_expression_examples(self) -> None:
        context = {
            "profile": {
                "profile_id": "vhprofile_d6dd18a33ec916c4",
                "traits": {
                    "innovation_adoption": 0.71,
                    "price_sensitivity": 0.63,
                    "privacy_concern": 0.52,
                },
                "background": {"occupation": "灵活就业者"},
                "immutable_facts": {"age_group": "18-24"},
            },
            "question": "读取交易记录时，你愿意授权吗？",
            "scenario": "AI财务助手读取交易记录并提醒异常支出。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "我得先看清交易记录的读取范围。"
            "我担心这些数据最后被卖给我家人。"
            "异常支出提醒是否准确也需要实际确认。"
        )
        output = {"answer": answer, "behavior_probability": 0.5}
        validated = validate_interview_output(output, context)

        guarded, trace = _deterministic_sentence_grounding_guard(
            output,
            validated,
            context,
            context["question"],
        )
        repaired = validate_interview_output(guarded or {}, context)

        self.assertEqual(trace["applied_indexes"], [1])
        self.assertNotIn("卖给我家人", guarded["answer"])
        self.assertTrue(repaired["expression_natural"])
        self.assertTrue(repaired["natural_answer"])

    def test_fallback_answers_keep_same_case_personas_distinct(self) -> None:
        profile_ids = [
            "vhprofile_53fb3960a6838090",
            "vhprofile_d6dd18a33ec916c4",
            "vhprofile_abe8bec2924c5832",
        ]
        profiles = [
            {
                "profile_id": profile_id,
                "immutable_facts": {"age_group": "25-34"},
                "background": {"occupation": occupation},
                "traits": traits,
            }
            for profile_id, occupation, traits in (
                (
                    profile_ids[0],
                    "社区服务人员",
                    {"innovation_adoption": 0.63, "price_sensitivity": 0.61, "privacy_concern": 0.69, "risk_aversion": 0.51},
                ),
                (
                    profile_ids[1],
                    "灵活就业者",
                    {"innovation_adoption": 0.71, "price_sensitivity": 0.63, "privacy_concern": 0.52, "risk_aversion": 0.33},
                ),
                (
                    profile_ids[2],
                    "技术支持人员",
                    {"innovation_adoption": 0.62, "price_sensitivity": 0.61, "privacy_concern": 0.70, "risk_aversion": 0.55},
                ),
            )
        ]
        scenario = "AI财务助手读取交易记录，提供预算和异常支出提醒，每月35元。"
        answers = [
            fallback_virtual_human_interview(
                {"profile": profile, "recent_messages": [], "relevant_memories": []},
                "你会买吗？",
                scenario,
            )["answer"]
            for profile in profiles
        ]
        similarities = [
            interview_answer_similarity(answers[left], answers[right])
            for left in range(len(answers))
            for right in range(left + 1, len(answers))
        ]

        self.assertLess(max(similarities), 0.68)
        self.assertEqual(len(set(answers)), 3)
        self.assertGreaterEqual(
            len({persona_voice_fingerprint(profile)["archetype"] for profile in profiles}),
            3,
        )

    async def test_service_applies_only_allowed_sentence_replacements(self) -> None:
        FakeAsyncClient.requests = []
        safe_opening = "我有兴趣，但会先确认它是否真的省事。"
        unsupported = "我之前试过类似工具，每天能省下两小时。"
        safe_closing = "隐私范围和长期价格说清楚以后，我才会完成一次试用。"
        draft = {
            "answer": safe_opening + unsupported + safe_closing,
            "decision_label": "reject",
            "behavior_probability": 0.41,
            "cited_traits": ["innovation_adoption", "risk_aversion"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {"interest": 0.4},
        }
        context = {
            "profile": {
                "profile_id": "profile-generation",
                "immutable_facts": {"age_group": "25-34", "province": "福建省"},
                "background": {"occupation": "社区服务人员"},
                "traits": {
                    "innovation_adoption": 0.65,
                    "privacy_concern": 0.7,
                    "risk_aversion": 0.5,
                },
            },
            "current_state": {},
            "continuous_state": None,
            "recent_messages": [],
            "relevant_memories": [],
            "question": "你会怎样判断它是否值得长期使用？",
        }
        issue = {
            "sentence_index": 1,
            "sentence": unsupported,
            "reason": "unsupported_personal_history",
        }

        with patch("main.httpx.AsyncClient", FakeAsyncClient):
            repaired, source = await request_virtual_human_interview(
                "qwen3:4b-instruct",
                context,
                context["question"],
                "AI效率助手可生成摘要和待办，每月29元",
                repair_warnings=["回答声称了档案或记忆中不存在的个人经历。"],
                draft_output=draft,
                grounding_issues=[issue],
            )

        self.assertEqual(source, "ollama")
        self.assertTrue(repaired["answer"].startswith(safe_opening))
        self.assertTrue(repaired["answer"].endswith(safe_closing))
        self.assertNotIn("不应改写的安全句", repaired["answer"])
        self.assertNotIn(unsupported, repaired["answer"])
        self.assertEqual(repaired["behavior_probability"], 0.41)
        self.assertEqual(repaired["state_updates"], {"interest": 0.4})
        self.assertEqual(repaired["_local_repair_trace"]["target_indexes"], [1])
        self.assertEqual(repaired["_local_repair_trace"]["applied_indexes"], [1])
        self.assertEqual(repaired["_local_repair_trace"]["safe_sentence_retention"], 1.0)
        self.assertEqual(
            repaired["_local_repair_trace"]["original_sentence_retention"],
            0.6667,
        )
        self.assertEqual(repaired["new_memories"], [])
        prompt = FakeAsyncClient.requests[0]["messages"][1]["content"]
        self.assertIn("本轮事实计划", prompt)
        self.assertIn('产品具体词：["待办", "摘要"]', prompt)
        self.assertIn("6到8个完整句子", prompt)
        self.assertIn("只讨论场景明确列出的价格和收费条件", prompt)
        self.assertIn("场景没有提供试用", prompt)
        self.assertIn("只允许替换的句子编号：[1]", prompt)
        self.assertIn("必须为每一个允许替换的编号各返回一项", prompt)

    async def test_service_extends_short_draft_without_rewriting_original_sentences(self) -> None:
        FakeExtensionClient.requests = []
        draft_answer = (
            "我愿意先确认交易记录的读取范围。"
            "异常支出提醒确实有用。"
            "但数据用途必须透明。"
            "这些条件清楚以后我再决定。"
        )
        draft = {
            "answer": draft_answer,
            "decision_label": "uncertain",
            "behavior_probability": 0.5,
            "cited_traits": ["privacy_concern", "risk_aversion"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        context = {
            "profile": {
                "profile_id": "profile-extension",
                "immutable_facts": {"age_group": "25-34"},
                "background": {},
                "traits": {
                    "privacy_concern": 0.7,
                    "risk_aversion": 0.6,
                },
            },
            "current_state": {},
            "continuous_state": None,
            "recent_messages": [],
            "relevant_memories": [],
            "question": "你愿意授权吗？",
        }

        with patch("main.httpx.AsyncClient", FakeExtensionClient):
            repaired, source = await request_virtual_human_interview(
                "qwen3:4b-instruct",
                context,
                context["question"],
                "AI财务助手读取交易记录并提醒异常支出。",
                repair_warnings=["首次深入回答过短，需补充新的具体信息。"],
                draft_output=draft,
                grounding_issues=[],
            )

        self.assertEqual(source, "ollama")
        self.assertTrue(repaired["answer"].startswith(draft_answer))
        self.assertEqual(repaired["_local_repair_trace"]["target_indexes"], [])
        self.assertEqual(repaired["_local_repair_trace"]["applied_indexes"], [])
        self.assertEqual(repaired["_local_repair_trace"]["appended_sentence_count"], 2)
        self.assertTrue(repaired["_local_repair_trace"]["extension_repair_mode"])
        prompt = FakeExtensionClient.requests[0]["messages"][1]["content"]
        self.assertIn("原句全部冻结", prompt)
        self.assertIn('"sentence_extensions"', prompt)

    async def test_service_repairs_issue_and_extends_short_draft_in_one_call(self) -> None:
        FakeHybridRepairClient.requests = []
        original_sentences = [
            "我会拿它和现在的办法比，得看多出来什么。",
            "这个功能符合我控制长期支出的目标。",
            "但我不愿马上授权，除非先说清楚交易记录如何使用。",
            "这些规则明确后我再决定。",
        ]
        draft = {
            "answer": "".join(original_sentences),
            "decision_label": "uncertain",
            "behavior_probability": 0.5,
            "cited_traits": ["privacy_concern", "risk_aversion"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        context = {
            "profile": {
                "profile_id": "profile-hybrid-repair",
                "immutable_facts": {"age_group": "25-34"},
                "background": {},
                "traits": {
                    "privacy_concern": 0.7,
                    "risk_aversion": 0.6,
                },
            },
            "current_state": {},
            "continuous_state": None,
            "recent_messages": [],
            "relevant_memories": [],
            "question": "需要读取交易记录时，你愿意授权吗？",
        }
        issue = {
            "sentence_index": 1,
            "sentence": original_sentences[1],
            "reason": "profile_goal_recitation",
        }

        with patch("main.httpx.AsyncClient", FakeHybridRepairClient):
            repaired, source = await request_virtual_human_interview(
                "qwen3:4b-instruct",
                context,
                context["question"],
                "AI财务助手读取交易记录并提醒异常支出。",
                repair_warnings=[
                    "首次深入回答过短，需补充新的具体信息。",
                    "回答包含生硬的人口档案复述或不自然的数据用途举例。",
                ],
                draft_output=draft,
                grounding_issues=[issue],
            )

        self.assertEqual(source, "ollama")
        self.assertTrue(repaired["answer"].startswith(original_sentences[0]))
        self.assertIn(original_sentences[2], repaired["answer"])
        self.assertIn(original_sentences[3], repaired["answer"])
        self.assertNotIn(original_sentences[1], repaired["answer"])
        trace = repaired["_local_repair_trace"]
        self.assertEqual(trace["target_indexes"], [1])
        self.assertEqual(trace["applied_indexes"], [1])
        self.assertEqual(trace["appended_sentence_count"], 2)
        self.assertFalse(trace["extension_repair_mode"])
        self.assertTrue(trace["hybrid_repair_mode"])
        self.assertEqual(trace["safe_sentence_retention"], 1.0)
        prompt = FakeHybridRepairClient.requests[0]["messages"][1]["content"]
        self.assertIn("局部修复并补充短答", prompt)
        self.assertIn("只允许替换的句子编号：[1]", prompt)
        self.assertIn('"sentence_extensions"', prompt)


if __name__ == "__main__":
    unittest.main()
