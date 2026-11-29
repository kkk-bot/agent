import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app, fallback_virtual_human_interview
from population_db import init_database
from virtual_human_runtime import end_interview_session, delete_interview_session_history


TRAITS = {
    "innovation_adoption": 0.68,
    "price_sensitivity": 0.47,
    "privacy_concern": 0.56,
    "risk_aversion": 0.44,
    "trust_need": 0.53,
    "social_influence": 0.49,
}


class VirtualHumanApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "virtual-humans.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        self._seed(connection)
        connection.close()
        self.connection_patch = patch("main.get_connection", side_effect=connection_factory)
        self.database_patch = patch("main.DATABASE_FILE", self.database_file)
        self.connection_patch.start()
        self.database_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.connection_patch.stop()
        self.database_patch.stop()
        self.temp_directory.cleanup()

    def _seed(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, province_code,
                city, city_code, county, county_code, urban_rural, year,
                population, source_file, created_at
            ) VALUES (
                'cell-vh-api', 'China', 'county', '福建省', '35', '厦门市',
                '3502', '思明区', '350203', 'urban', 2020, 100000,
                'fixture', '2026-08-02'
            )
            """
        )
        candidates = []
        for index in range(1, 7):
            source_id = f"source-vh-api-{index}"
            traits = {**TRAITS, "innovation_adoption": 0.50 + index * 0.05}
            weight = 5000 * index
            connection.execute(
                """
                INSERT INTO synthetic_agents (
                    agent_id, cell_id, country, region_level, province, city,
                    county, year, age_group, gender, urban_rural,
                    education_level, income_band, weight, traits_json,
                    confidence, tags_json, sources_json, version, created_at
                ) VALUES (?, 'cell-vh-api', 'China', 'county', '福建省', '厦门市',
                    '思明区', 2020, '25-34', ?, 'total', 'high', 'middle',
                    ?, ?, 0.7, '[]', '[]', 'fixture', '2026-08-02')
                """,
                (source_id, "female" if index % 2 else "male", weight, json.dumps(traits)),
            )
            candidates.append(
                {
                    "agent_id": source_id,
                    "country": "China",
                    "region_level": "county",
                    "province": "福建省",
                    "city": "厦门市",
                    "county": "思明区",
                    "year": 2020,
                    "age_group": "25-34",
                    "gender": "female" if index % 2 else "male",
                    "urban_rural": "total",
                    "education_level": "high",
                    "income_band": "middle",
                    "weight": weight,
                    "traits": traits,
                }
            )
        connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort-vh-api', '厦门虚拟人', '', '{}', ?, 6, 105000, '2026-08-02')
            """,
            (
                json.dumps(
                    {"sampling_candidates": candidates, "sample_agents": candidates},
                    ensure_ascii=False,
                ),
            ),
        )
        connection.commit()

    def _activate(self, count: int = 3) -> list[dict]:
        response = self.client.post(
            "/virtual-humans/activate",
            json={"cohort_id": "cohort-vh-api", "count": count},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["activated"]

    def test_ended_session_is_rejected_before_generation(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions", json={"profile_id": profile["profile_id"]}
        ).json()["session_id"]
        self.client.delete(f"/virtual-humans/sessions/{session_id}")
        with patch("main.generate_grounded_virtual_human_interview", new=AsyncMock()) as generate:
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={"question": "你会购买吗？"},
            )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn("访谈已结束", response.json()["detail"])
        generate.assert_not_awaited()
        self.assertEqual(self.client.get(f"/virtual-humans/sessions/{session_id}").json()["messages"], [])

    def test_session_ended_or_deleted_during_generation_has_no_partial_turn(self) -> None:
        profile = self._activate(1)[0]
        for action, expected_status in ((end_interview_session, 409), (delete_interview_session_history, 404)):
            with self.subTest(action=action.__name__):
                session_id = self.client.post(
                    "/virtual-humans/sessions", json={"profile_id": profile["profile_id"]}
                ).json()["session_id"]

                async def generate(*args):
                    connection = self.connection_factory()
                    try:
                        action(connection, session_id)
                    finally:
                        connection.close()
                    return {"answer": "模拟回答", "behavior_probability": 0.5}, "fixture", {}

                with patch("main.generate_grounded_virtual_human_interview", side_effect=generate):
                    response = self.client.post(
                        f"/virtual-humans/sessions/{session_id}/messages",
                        json={"question": "你会购买吗？"},
                    )
                self.assertEqual(response.status_code, expected_status, response.text)
                if expected_status == 409:
                    session = self.client.get(f"/virtual-humans/sessions/{session_id}").json()
                    self.assertEqual(session["messages"], [])
                connection = self.connection_factory()
                try:
                    self.assertEqual(connection.execute(
                        "SELECT COUNT(*) FROM agent_messages WHERE session_id = ?", (session_id,)
                    ).fetchone()[0], 0)
                finally:
                    connection.close()

    def test_missing_session_does_not_call_generation(self) -> None:
        with patch("main.generate_grounded_virtual_human_interview", new=AsyncMock()) as generate:
            response = self.client.post(
                "/virtual-humans/sessions/missing/messages", json={"question": "你会购买吗？"}
            )
        self.assertEqual(response.status_code, 404)
        generate.assert_not_awaited()

    def test_activate_list_detail_and_archive_profiles(self) -> None:
        profiles = self._activate(3)
        self.assertEqual(len(profiles), 3)
        self.assertEqual(len({profile["display_name"] for profile in profiles}), 3)

        listing = self.client.get("/virtual-humans/profiles")
        detail = self.client.get(f"/virtual-humans/profiles/{profiles[0]['profile_id']}")
        archived = self.client.delete(f"/virtual-humans/profiles/{profiles[0]['profile_id']}")

        self.assertEqual(listing.status_code, 200)
        self.assertEqual(len(listing.json()), 3)
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["immutable_facts"]["province"], "福建省")
        self.assertEqual(archived.status_code, 200)
        self.assertEqual(len(self.client.get("/virtual-humans/profiles").json()), 2)

    def test_cohort_api_supports_expanded_limit_and_search(self) -> None:
        connection = self.connection_factory()
        for index in range(30):
            connection.execute(
                """
                INSERT INTO cohorts (
                    cohort_id, name, description, filters_json, result_json,
                    matched_agents, total_weight, created_at
                ) VALUES (?, ?, '', '{}', '{}', 1, 1, ?)
                """,
                (f"cohort-extra-{index:02d}", f"测试人群 {index:02d}", f"2026-08-03T00:{index:02d}:00Z"),
            )
        connection.commit()
        connection.close()

        expanded = self.client.get("/cohorts?limit=100")
        searched = self.client.get("/cohorts?limit=100&search=测试人群%2029")

        self.assertEqual(expanded.status_code, 200)
        self.assertEqual(len(expanded.json()), 31)
        self.assertEqual([item["name"] for item in searched.json()], ["测试人群 29"])

    def test_structured_fallback_is_a_grounded_conversational_answer(self) -> None:
        profile = self._activate(1)[0]
        output = fallback_virtual_human_interview(
            {
                "profile": profile,
                "recent_messages": [],
                "relevant_memories": [
                    {
                        "memory_id": "memory-existing",
                        "memory_type": "preference",
                        "content": "倾向先免费试用",
                    }
                ],
            },
            "你愿意订阅吗？",
            "AI个人财务助手，免费试用后每月29元。",
        )
        answer = output["answer"]

        self.assertGreaterEqual(len(answer), 180)
        self.assertNotIn("对于“", answer)
        self.assertNotIn("在这个前提下", answer)
        self.assertNotIn("我之前提到过", answer)
        self.assertIn(profile["background"]["occupation"], answer)
        self.assertEqual(output["cited_memory_ids"], [])

    def test_single_interview_persists_message_memory_and_state(self) -> None:
        profile = self._activate(1)[0]
        session_response = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "购买访谈"},
        )
        self.assertEqual(session_response.status_code, 200, session_response.text)
        session_id = session_response.json()["session_id"]
        mocked_output = {
            "answer": "我的创新接受度和价格敏感度会共同影响购买判断。",
            "decision_label": "adopt",
            "behavior_probability": 0.62,
            "cited_traits": ["innovation_adoption", "price_sensitivity"],
            "cited_memory_ids": [],
            "new_memories": [
                {
                    "memory_type": "preference",
                    "content": "倾向先试用再购买",
                    "confidence": 0.7,
                }
            ],
            "state_updates": {"interest": 0.7, "trust": 0.55},
        }
        with patch(
            "main.request_virtual_human_interview",
            new=AsyncMock(return_value=(mocked_output, "ollama")),
        ):
            turn = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={"question": "你愿意购买吗？", "scenario": "月费29元"},
            )

        self.assertEqual(turn.status_code, 200, turn.text)
        payload = turn.json()
        self.assertEqual(payload["validated_output"]["decision_label"], "adopt")
        self.assertEqual(len(payload["memories"]), 1)
        restored = self.client.get(f"/virtual-humans/sessions/{session_id}").json()
        self.assertEqual([message["role"] for message in restored["messages"]], ["user", "agent"])
        detail = self.client.get(f"/virtual-humans/profiles/{profile['profile_id']}").json()
        self.assertEqual(len(detail["memories"]), 1)
        self.assertEqual(detail["runtime_state"]["decision_label"], "adopt")

        deleted = self.client.delete(f"/virtual-humans/sessions/{session_id}/history")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(deleted.json()["deleted_messages"], 2)
        self.assertEqual(deleted.json()["deleted_memories"], 1)
        self.assertEqual(self.client.get(f"/virtual-humans/sessions/{session_id}").status_code, 404)
        profile_after_delete = self.client.get(
            f"/virtual-humans/profiles/{profile['profile_id']}"
        ).json()
        self.assertEqual(profile_after_delete["memories"], [])

    def test_single_interview_blocks_unsupported_personal_experience(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "经历依据检查"},
        ).json()["session_id"]
        hallucinated = {
            "answer": "我之前试过类似工具，但后来觉得提醒太多就停用了。",
            "decision_label": "reject",
            "behavior_probability": 0.4,
            "cited_traits": ["innovation_adoption", "risk_aversion"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        with patch(
            "main.request_virtual_human_interview",
            new=AsyncMock(return_value=(hallucinated, "ollama")),
        ):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={"question": "你以前用过类似工具吗？", "scenario": "AI 效率工具"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertTrue(validated["experience_grounded"])
        self.assertEqual(validated["inference_source"], "ollama_sentence_guard")
        self.assertEqual(validated["generation_path"], "sentence_guard")
        self.assertFalse(validated["model_answer_retained"])
        self.assertNotIn("我之前试过", validated["answer"])
        self.assertNotIn("initial_answer", validated)
        self.assertIn("initial_answer_sha256", validated)
        self.assertNotIn(hallucinated["answer"], response.text)
        self.assertNotIn("value", validated["fact_plan_snapshot"].get("entry_kinds", {}))

    def test_single_interview_replaces_a_shallow_model_answer(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "自然对话检查"},
        ).json()["session_id"]
        shallow = {
            "answer": "我会先看看具体价值和使用边界，再决定是否尝试。",
            "decision_label": "consider",
            "behavior_probability": 0.5,
            "cited_traits": ["innovation_adoption", "risk_aversion"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        with patch(
            "main.request_virtual_human_interview",
            new=AsyncMock(return_value=(shallow, "ollama")),
        ):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={
                    "question": "如果这款财务助手首月九块九、以后每月二十九元，你会订阅吗？",
                    "scenario": "AI 个人财务助手订阅测试",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertEqual(validated["inference_source"], "structured_fallback_conversation_guard")
        self.assertTrue(validated["natural_answer"])
        self.assertTrue(validated["conversation_depth_sufficient"])
        self.assertTrue(validated["experience_grounded"])
        self.assertGreaterEqual(len(validated["answer"]), 160)
        self.assertNotIn("在这个前提下", validated["answer"])

    def test_soft_validation_warning_does_not_trigger_a_second_generation(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "软告警检查"},
        ).json()["session_id"]
        answer = (
            "我愿意先认真体验一轮，但不会只看功能列表就直接长期付费。"
            "如果工作安排突然变忙，我希望它能把需要整理的内容放在一起，让我少做几次重复确认。"
            "真正决定我会不会留下的，是提醒是否准确、操作是否省事，以及不用时能不能马上停掉。"
            "隐私规则也要写得够清楚，尤其是读取范围、保存时间和删除方式，不能只给一句笼统承诺。"
            "我会先完成一次实际任务，再根据这次体验决定要不要继续。"
        )
        mocked = AsyncMock(
            return_value=(
                {
                    "answer": answer,
                    "decision_label": "uncertain",
                    "behavior_probability": 0.52,
                    "cited_traits": ["privacy_concern"],
                    "cited_memory_ids": [],
                    "new_memories": [],
                    "state_updates": {},
                },
                "ollama",
            )
        )
        with patch("main.request_virtual_human_interview", new=mocked):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={
                    "question": "你会怎样判断这款效率工具是否值得长期订阅？",
                    "scenario": "提供14天试用，之后每月29元，可随时取消。",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertEqual(mocked.await_count, 1)
        self.assertEqual(validated["generation_path"], "direct")
        self.assertEqual(validated["inference_source"], "ollama")
        self.assertGreaterEqual(validated["initial_warning_count"], 1)
        self.assertTrue(validated["model_answer_retained"])

    def test_local_repair_preserves_every_safe_sentence(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "句级修复检查"},
        ).json()["session_id"]
        safe_opening = "我对这个产品有兴趣，但不会因为介绍听起来省事就直接付费。"
        unsupported = "我之前试过类似工具，而且每天都能省下两小时。"
        safe_middle = (
            "如果这次试用能稳定完成整理和提醒，我会重点看它有没有减少重复确认，"
            "而不是把时间花在重新纠正分类上。"
            "我也会刻意选一个步骤比较多的任务，看看从设置到拿到结果是否一直顺畅。"
        )
        safe_closing = (
            "隐私范围、删除方式和恢复原价后的长期成本也要一起看清楚；"
            "这些条件都过关，我才会考虑继续订阅。"
        )
        initial = {
            "answer": safe_opening + unsupported + safe_middle + safe_closing,
            "decision_label": "uncertain",
            "behavior_probability": 0.53,
            "cited_traits": ["innovation_adoption", "privacy_concern"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {"interest": 0.6},
        }

        async def fake_interview(model_name, context, question, scenario, **kwargs):
            if not kwargs.get("draft_output"):
                return dict(initial), "ollama"
            self.assertTrue(kwargs.get("grounding_issues"))
            repaired = dict(kwargs["draft_output"])
            repaired["answer"] = repaired["answer"].replace(
                unsupported,
                "我没有足够的既往使用依据，所以会先用这次试用验证实际效果。",
            )
            repaired["_local_repair_trace"] = {
                "target_indexes": [1],
                "applied_indexes": [1],
                "safe_sentence_retention": 1.0,
                "original_sentence_count": 6,
                "original_sentence_retained_count": 5,
                "original_sentence_retention": 0.8333,
                "model_character_share": 0.82,
            }
            return repaired, "ollama"

        mocked = AsyncMock(side_effect=fake_interview)
        with patch("main.request_virtual_human_interview", new=mocked):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={
                    "question": "你会怎样判断它有没有实际价值，又有哪些条件必须先满足？",
                    "scenario": "AI效率助手提供完整试用，试用后每月29元。",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertEqual(mocked.await_count, 2)
        self.assertEqual(validated["generation_path"], "local_repair")
        self.assertEqual(validated["inference_source"], "ollama_local_repair")
        self.assertEqual(validated["sentence_replacement_count"], 1)
        self.assertEqual(validated["safe_sentence_retention"], 1.0)
        self.assertTrue(validated["local_repair_success"])
        self.assertTrue(validated["model_answer_retained"])
        self.assertIn(safe_opening, validated["answer"])
        self.assertIn(safe_middle, validated["answer"])
        self.assertIn(safe_closing, validated["answer"])
        self.assertNotIn(unsupported, validated["answer"])
        self.assertEqual(validated["behavior_probability"], 0.53)

    def test_sentence_guard_avoids_whole_answer_fallback_after_failed_patch(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "句级安全保护"},
        ).json()["session_id"]
        safe_opening = (
            "我愿意先看看它能不能解决实际问题，但不会只因为首月便宜就直接长期订阅。"
        )
        unsupported = "我之前用过同类产品，每周都能稳定省下两小时。"
        safe_body = (
            "如果这次体验能把信息整理和提醒真正连起来，我会观察自己是否少做了重复确认，"
            "也会检查出错以后能不能很快纠正，而不是被迫迁就工具的分类方式。"
        )
        safe_closing = (
            "授权范围、数据删除和恢复原价后的成本都必须说清楚；"
            "完成一次完整任务后，我再决定它值不值得留下。"
        )
        stubborn = {
            "answer": safe_opening + unsupported + safe_body + safe_closing,
            "decision_label": "uncertain",
            "behavior_probability": 0.51,
            "cited_traits": ["innovation_adoption", "privacy_concern"],
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        mocked = AsyncMock(return_value=(stubborn, "ollama"))
        with patch("main.request_virtual_human_interview", new=mocked):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={
                    "question": "你会怎么权衡产品价值、隐私规则和长期价格，再做最后决定？",
                    "scenario": "AI效率助手提供14天试用，之后每月29元。",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertEqual(mocked.await_count, 2)
        self.assertEqual(validated["generation_path"], "sentence_guard")
        self.assertEqual(validated["inference_source"], "ollama_sentence_guard")
        self.assertFalse(validated["local_repair_success"])
        self.assertTrue(validated["sentence_guard_applied"])
        self.assertTrue(validated["model_answer_retained"])
        self.assertTrue(validated["experience_grounded"])
        self.assertIn(safe_opening, validated["answer"])
        self.assertIn(safe_body, validated["answer"])
        self.assertIn(safe_closing, validated["answer"])
        self.assertNotIn(unsupported, validated["answer"])

    def test_sentence_guard_extends_a_nearly_complete_short_answer(self) -> None:
        profile = self._activate(1)[0]
        session_id = self.client.post(
            "/virtual-humans/sessions",
            json={"profile_id": profile["profile_id"], "title": "短答局部补充"},
        ).json()["session_id"]
        initial_answer = (
            "我不会因为功能看起来完整就马上答应，还是要先看实际使用是不是省事。"
            "权限范围和自动续费如果说得含糊，我会很难信任这个产品。"
            "我也会检查取消入口是不是容易找到，重要操作能不能由我自己确认。"
            "试用可以让我继续观察，但这些基本规则不清楚，我就会直接放弃。"
        )
        output = {
            "answer": initial_answer,
            "decision_label": "reject",
            "behavior_probability": 0.42,
            "cited_traits": ["privacy_concern", "risk_aversion"],
            "identity_claims": {
                "age_group": profile["immutable_facts"]["age_group"],
            },
            "cited_memory_ids": [],
            "new_memories": [],
            "state_updates": {},
        }
        mocked = AsyncMock(return_value=(output, "ollama"))
        with patch("main.request_virtual_human_interview", new=mocked):
            response = self.client.post(
                f"/virtual-humans/sessions/{session_id}/messages",
                json={
                    "question": "什么情况会让你明确拒绝这个产品，而不是继续观望？",
                    "scenario": "产品涉及权限、自动续费和退出规则。",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        validated = response.json()["validated_output"]
        self.assertEqual(validated["generation_path"], "sentence_guard")
        self.assertEqual(validated["sentence_extension_count"], 1)
        self.assertEqual(validated["sentence_replacement_count"], 0)
        self.assertTrue(validated["answer"].startswith(initial_answer))
        self.assertTrue(validated["conversation_depth_sufficient"])
        self.assertTrue(validated["model_answer_retained"])
        self.assertGreaterEqual(validated["model_character_share"], 0.5)

    def test_group_research_returns_weighted_traceable_result(self) -> None:
        profiles = self._activate(3)

        async def mocked_interview(model_name, context, question, scenario, repair_warnings=None):
            probability = 0.7 if context["profile"]["represented_weight"] < 10000 else 0.35
            return (
                {
                    "answer": f"{context['profile']['display_name']}的独立回答",
                    "decision_label": "adopt" if probability >= 0.55 else "reject",
                    "behavior_probability": probability,
                    "cited_traits": ["innovation_adoption", "price_sensitivity"],
                    "cited_memory_ids": [],
                    "new_memories": [],
                    "state_updates": {"interest": probability},
                },
                "ollama",
            )

        with (
            patch("main.request_virtual_human_interview", side_effect=mocked_interview),
            patch(
                "main.request_virtual_human_moderator_summary",
                new=AsyncMock(return_value=("加权主持人总结", "fixture_moderator")),
            ),
        ):
            response = self.client.post(
                "/virtual-humans/research-runs",
                json={
                    "profile_ids": [profile["profile_id"] for profile in profiles],
                    "question": "你会订阅吗？",
                    "scenario": "月费29元",
                    "name": "订阅测试",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["result"]
        self.assertEqual(result["completed_profiles"], 3)
        self.assertEqual(len(result["members"]), 3)
        self.assertTrue(all(member["response_message_id"] for member in result["members"]))
        self.assertIn("按每个虚拟人代表的人口权重", result["method_note"])
        self.assertEqual(result["moderator_summary"], "加权主持人总结")
        self.assertEqual(result["moderator_source"], "fixture_moderator")
        self.assertNotEqual(result["weighted_probability"], 2 / 3)
        sessions = self.client.get("/virtual-humans/sessions").json()
        self.assertTrue(all(session["status"] == "ended" for session in sessions))

        run_id = response.json()["research_run_id"]
        blocked_member_delete = self.client.delete(
            f"/virtual-humans/sessions/{sessions[0]['session_id']}/history"
        )
        self.assertEqual(blocked_member_delete.status_code, 409)
        deleted = self.client.delete(f"/virtual-humans/research-runs/{run_id}")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(deleted.json()["deleted_sessions"], 3)
        self.assertEqual(self.client.get(f"/virtual-humans/research-runs/{run_id}").status_code, 404)
        self.assertEqual(self.client.get("/virtual-humans/sessions").json(), [])
        self.assertEqual(len(self.client.get("/virtual-humans/profiles").json()), 3)


if __name__ == "__main__":
    unittest.main()
