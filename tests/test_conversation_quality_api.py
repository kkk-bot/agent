import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app
from population_db import init_database


class ConversationQualityApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_file = Path(self.temp_directory.name) / "quality.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_file)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        connection.execute(
            """
            INSERT INTO active_agent_profiles (
                profile_id, project_id, persona_id, source_agent_id,
                cohort_id, display_name, status, current_version,
                represented_weight, created_at, updated_at
            ) VALUES ('profile_quality', 'default', 'persona_quality',
                'agent_quality', 'cohort_quality', '质量测试虚拟人', 'active', 1,
                1000, '2026-08-23', '2026-08-23')
            """
        )
        connection.execute(
            """
            INSERT INTO agent_profile_versions (
                profile_version_id, profile_id, version_number,
                immutable_facts_json, background_json, traits_json,
                provenance_json, generation_model, prompt_version, created_at
            ) VALUES ('profile_version_quality', 'profile_quality', 1,
                ?, ?, ?, '{}', 'deterministic',
                'virtual_human_profile_v1', '2026-08-23')
            """,
            (
                json.dumps({"age_group": "25-34", "province": "广东省"}),
                json.dumps({"occupation": "社区服务人员"}),
                json.dumps(
                    {
                        "innovation_adoption": 0.65,
                        "price_sensitivity": 0.55,
                        "privacy_concern": 0.7,
                        "risk_aversion": 0.5,
                    }
                ),
            ),
        )
        connection.commit()
        connection.close()
        self.connection_patch = patch("main.get_connection", side_effect=connection_factory)
        self.connection_patch.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.connection_patch.stop()
        self.temp_directory.cleanup()

    def test_suite_run_and_rating_endpoints(self) -> None:
        suite = self.client.get("/virtual-humans/quality-suite")
        self.assertEqual(suite.status_code, 200)
        self.assertEqual(len(suite.json()["cases"]), 24)
        self.assertEqual(suite.json()["suite_version"], "conversation_realism_zh_v9")
        self.assertEqual(
            suite.json()["human_review_version"],
            "conversation_human_review_v1",
        )
        self.assertEqual(
            suite.json()["human_review_rubric_version"],
            "conversation_human_review_rubric_v1",
        )
        self.assertEqual(
            suite.json()["human_review_rubric"]["specificity"]["label"],
            "具体度",
        )
        self.assertEqual(
            suite.json()["thresholds"]["minimum_product_specificity_rate"],
            1.0,
        )
        self.assertEqual(
            suite.json()["thresholds"]["minimum_scenario_boundary_rate"],
            1.0,
        )
        self.assertEqual(suite.json()["thresholds"]["maximum_full_fallback_rate"], 0.2)
        selected = [item["case_id"] for item in suite.json()["cases"][:2]]

        async def fake_interview(model_name, context, question, scenario, **kwargs):
            topic = "长期费用" if "时间" in question else "隐私权限"
            product_detail = "日程" if "时间" in question else "摘要和待办"
            return (
                {
                    "answer": (
                        f"我愿意先认真试一轮，但不会看到功能介绍就马上长期付费。"
                        f"平时工作节奏有变化时，我更看重它能不能少掉重复整理，而不是再增加一套操作。"
                        f"这次我会重点观察{product_detail}和{topic}：说明必须清楚，也要允许我随时停用。"
                        "实际体验时我会选一个完整任务，从开始设置到拿到结果都走一遍，"
                        "看看提醒是否准确、分类是否需要反复修改，以及退出之后数据能不能按说明删除。"
                        "如果两周后确实省下时间，而且没有出现额外麻烦，我才会考虑继续使用。"
                    ),
                    "decision_label": "uncertain",
                    "behavior_probability": 0.52,
                    "cited_traits": ["innovation_adoption", "privacy_concern"],
                    "cited_background_fields": [],
                    "identity_claims": {},
                    "cited_memory_ids": [],
                    "new_memories": [],
                    "state_updates": {},
                },
                "ollama",
            )

        interview_mock = AsyncMock(side_effect=fake_interview)
        with (
            patch(
                "main.fetch_ollama_models",
                new=AsyncMock(return_value=[{"name": "qwen3:8b"}]),
            ),
            patch(
                "main.request_virtual_human_interview",
                new=interview_mock,
            ),
        ):
            created = self.client.post(
                "/virtual-humans/quality-runs",
                json={
                    "name": "接口真实性评测",
                    "model_name": "qwen3:8b",
                    "profile_ids": ["profile_quality"],
                    "case_ids": selected,
                },
            )
        self.assertEqual(created.status_code, 202, created.text)
        run_id = created.json()["quality_run_id"]
        detail = self.client.get(f"/virtual-humans/quality-runs/{run_id}")
        self.assertEqual(detail.status_code, 200, detail.text)
        payload = detail.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["prompt_version"], "virtual_human_interview_v13")
        self.assertEqual(payload["suite_version"], "conversation_realism_zh_v9")
        self.assertEqual(len(payload["results"]), 2)
        self.assertEqual(payload["summary"]["sample_count"], 2)
        self.assertEqual(payload["summary"]["direct_pass_rate"], 1.0)
        self.assertEqual(payload["summary"]["scenario_boundary_rate"], 1.0)
        self.assertEqual(payload["summary"]["expression_naturalness_rate"], 1.0)
        self.assertEqual(payload["summary"]["full_fallback_rate"], 0.0)
        self.assertIsNone(payload["summary"]["local_repair_success_rate"])
        self.assertEqual(interview_mock.await_count, 2)

        result_id = payload["results"][0]["quality_result_id"]
        rating = self.client.post(
            f"/virtual-humans/quality-results/{result_id}/ratings",
            json={
                "reviewer": "researcher",
                "naturalness": 5,
                "specificity": 4,
                "consistency": 5,
                "credibility": 4,
                "note": "自然、具体",
                "issue_tags": ["template_language"],
            },
        )
        self.assertEqual(rating.status_code, 200, rating.text)
        self.assertEqual(rating.json()["human_average"], 4.5)
        self.assertEqual(
            rating.json()["ratings"][0]["issue_tags"],
            ["template_language"],
        )
        review_queue = self.client.get(
            f"/virtual-humans/quality-runs/{run_id}/review",
            params={"reviewer": "researcher"},
        )
        self.assertEqual(review_queue.status_code, 200, review_queue.text)
        review_payload = review_queue.json()
        self.assertTrue(review_payload["blind"])
        self.assertEqual(review_payload["reviewed_count"], 1)
        self.assertEqual(review_payload["remaining_count"], 1)
        self.assertEqual(
            review_payload["rubric_version"],
            "conversation_human_review_rubric_v1",
        )
        self.assertNotIn("model_name", review_payload)
        self.assertTrue(
            all("display_name" not in item for item in review_payload["items"])
        )
        invalid_tag = self.client.post(
            f"/virtual-humans/quality-results/{result_id}/ratings",
            json={
                "reviewer": "researcher",
                "naturalness": 4,
                "specificity": 4,
                "consistency": 4,
                "credibility": 4,
                "issue_tags": ["not_a_supported_tag"],
            },
        )
        self.assertEqual(invalid_tag.status_code, 422, invalid_tag.text)
        unattributed_low_score = self.client.post(
            f"/virtual-humans/quality-results/{result_id}/ratings",
            json={
                "reviewer": "low-score-reviewer",
                "naturalness": 2,
                "specificity": 3,
                "consistency": 3,
                "credibility": 3,
            },
        )
        self.assertEqual(unattributed_low_score.status_code, 422)
        self.assertIn("requires at least one issue tag", unattributed_low_score.text)
        listing = self.client.get("/virtual-humans/quality-runs")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()[0]["quality_run_id"], run_id)

    def test_follow_up_case_uses_seed_and_accepts_a_concise_new_answer(self) -> None:
        captured_contexts = []

        async def fake_follow_up(model_name, context, question, scenario, **kwargs):
            captured_contexts.append(context)
            return (
                {
                    "answer": (
                        "我现在最想先确认的是停用后能不能彻底删除数据，包括备份是否一起清理。"
                        "这个规则说清楚，而且能在设置里由我自己操作，我才会继续试用。"
                    ),
                    "decision_label": "uncertain",
                    "behavior_probability": 0.5,
                    "cited_traits": ["privacy_concern", "risk_aversion"],
                    "cited_background_fields": [],
                    "identity_claims": {},
                    "cited_memory_ids": [],
                    "new_memories": [],
                    "state_updates": {},
                },
                "ollama",
            )

        interview_mock = AsyncMock(side_effect=fake_follow_up)
        with (
            patch(
                "main.fetch_ollama_models",
                new=AsyncMock(return_value=[{"name": "qwen3:8b"}]),
            ),
            patch("main.request_virtual_human_interview", new=interview_mock),
        ):
            created = self.client.post(
                "/virtual-humans/quality-runs",
                json={
                    "name": "追问上下文检查",
                    "model_name": "qwen3:8b",
                    "profile_ids": ["profile_quality"],
                    "case_ids": ["priority_followup"],
                },
            )

        self.assertEqual(created.status_code, 202, created.text)
        run_id = created.json()["quality_run_id"]
        detail = self.client.get(f"/virtual-humans/quality-runs/{run_id}").json()
        self.assertEqual(detail["status"], "completed")
        self.assertEqual(interview_mock.await_count, 1)
        self.assertEqual(
            [item["role"] for item in captured_contexts[0]["recent_messages"]],
            ["user", "agent"],
        )
        result = detail["results"][0]
        self.assertEqual(result["generation_path"], "direct")
        self.assertTrue(result["conversation_depth_sufficient"])
        self.assertEqual(
            result["validation"]["quality_case_context"]["turn_type"],
            "follow_up",
        )
        self.assertTrue(
            result["validation"]["quality_case_context"]["seeded_previous_turn"]
        )


if __name__ == "__main__":
    unittest.main()
