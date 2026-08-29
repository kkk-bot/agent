import sqlite3
import unittest

from conversation_quality import (
    CONVERSATION_QUALITY_MIGRATION_ID,
    CONVERSATION_QUALITY_SCHEMA_VERSION,
    HUMAN_REVIEW_RUBRIC_VERSION,
    complete_conversation_quality_run,
    create_conversation_quality_run,
    get_conversation_quality_review_queue,
    init_conversation_quality_schema,
    list_standard_conversation_cases,
    mark_conversation_quality_running,
    save_conversation_quality_rating,
    save_conversation_quality_result,
    summarize_conversation_quality_results,
)


class ConversationQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE schema_migrations (
                migration_id TEXT PRIMARY KEY,
                stage_name TEXT NOT NULL,
                details_json TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE active_agent_profiles (
                profile_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            );
            INSERT INTO active_agent_profiles VALUES ('profile_1', 'active');
            INSERT INTO active_agent_profiles VALUES ('profile_2', 'active');
            INSERT INTO active_agent_profiles VALUES ('profile_3', 'active');
            """
        )
        init_conversation_quality_schema(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_catalog_and_schema_are_versioned(self) -> None:
        cases = list_standard_conversation_cases()
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({item["case_id"] for item in cases}), 24)
        self.assertGreaterEqual(len({item["category"] for item in cases}), 6)
        follow_ups = [item for item in cases if item["category"] == "follow_up"]
        self.assertTrue(all(item["turn_type"] == "follow_up" for item in follow_ups))
        self.assertTrue(all(item["seeded_previous_turn"] for item in follow_ups))
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            CONVERSATION_QUALITY_SCHEMA_VERSION,
        )
        migration_count = self.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
            (CONVERSATION_QUALITY_MIGRATION_ID,),
        ).fetchone()[0]
        self.assertEqual(migration_count, 1)

    def test_run_is_bounded_and_requires_active_profiles(self) -> None:
        case_ids = [item["case_id"] for item in list_standard_conversation_cases()]
        with self.assertRaisesRegex(ValueError, "1-6"):
            create_conversation_quality_run(
                self.connection,
                name="too large",
                model_name="qwen3:8b",
                profile_ids=["profile_1"],
                case_ids=case_ids[:7],
                prompt_version="v4",
            )
        with self.assertRaisesRegex(ValueError, "active Virtual Human"):
            create_conversation_quality_run(
                self.connection,
                name="missing profile",
                model_name="qwen3:8b",
                profile_ids=["missing"],
                case_ids=case_ids[:1],
                prompt_version="v4",
            )

    def test_results_similarity_summary_and_human_rating_are_persisted(self) -> None:
        cases = list_standard_conversation_cases()[:2]
        run = create_conversation_quality_run(
            self.connection,
            name="quality",
            model_name="qwen3:8b",
            profile_ids=["profile_1"],
            case_ids=[item["case_id"] for item in cases],
            prompt_version="v4",
        )
        mark_conversation_quality_running(self.connection, run["quality_run_id"])
        validation = {
            "natural_answer": True,
            "conversation_depth_sufficient": True,
            "product_specificity_sufficient": True,
            "experience_grounded": True,
            "identity_consistent": True,
            "warnings": [],
        }
        first = save_conversation_quality_result(
            self.connection,
            run_id=run["quality_run_id"],
            profile_id="profile_1",
            display_name="测试虚拟人",
            case=cases[0],
            answer="我会先试用一段时间，确认它确实能减少整理资料的时间，再决定是否长期订阅。",
            inference_source="ollama",
            latency_ms=100,
            validation=validation,
        )
        second = save_conversation_quality_result(
            self.connection,
            run_id=run["quality_run_id"],
            profile_id="profile_1",
            display_name="测试虚拟人",
            case=cases[1],
            answer="我会先试用一段时间，确认它确实能减少整理资料的时间，再决定是否长期订阅。",
            inference_source="ollama",
            latency_ms=120,
            validation=validation,
        )
        self.assertTrue(first["passed"])
        self.assertEqual(second["max_run_similarity"], 1.0)
        self.assertFalse(second["passed"])
        completed = complete_conversation_quality_run(self.connection, run["quality_run_id"])
        self.assertEqual(completed["summary"]["pass_rate"], 0.5)
        self.assertEqual(completed["summary"]["direct_pass_rate"], 1.0)
        self.assertEqual(completed["summary"]["model_answer_retention_rate"], 1.0)
        self.assertEqual(completed["summary"]["full_fallback_rate"], 0.0)
        rated = save_conversation_quality_rating(
            self.connection,
            result_id=first["quality_result_id"],
            reviewer="researcher",
            naturalness=5,
            specificity=4,
            consistency=5,
            credibility=4,
            note="自然且边界清楚",
            issue_tags=["template_language", "repeated_idea"],
        )
        self.assertEqual(rated["human_average"], 4.5)
        self.assertEqual(
            rated["ratings"][0]["issue_tags"],
            ["template_language", "repeated_idea"],
        )
        self.assertEqual(rated["ratings"][0]["note"], "自然且边界清楚")
        refreshed = complete_conversation_quality_run(self.connection, run["quality_run_id"])
        self.assertEqual(refreshed["summary"]["human_average"], 4.5)
        self.assertTrue(refreshed["summary"]["human_target_met"])
        self.assertEqual(refreshed["summary"]["human_reviewer_count"], 1)
        self.assertFalse(refreshed["summary"]["stage_15_human_review_target_met"])
        self.assertEqual(
            refreshed["summary"]["human_issue_tag_counts"],
            {"repeated_idea": 1, "template_language": 1},
        )
        self.assertEqual(
            refreshed["summary"]["human_dimension_averages"]["naturalness"],
            5.0,
        )
        queue = get_conversation_quality_review_queue(
            self.connection,
            run_id=run["quality_run_id"],
            reviewer="researcher",
        )
        self.assertTrue(queue["blind"])
        self.assertEqual(queue["reviewed_count"], 1)
        self.assertEqual(queue["remaining_count"], 1)
        self.assertTrue(any(item["existing_rating"] for item in queue["items"]))
        self.assertTrue(all("profile_id" not in item for item in queue["items"]))
        self.assertTrue(all("display_name" not in item for item in queue["items"]))
        self.assertTrue(all("inference_source" not in item for item in queue["items"]))
        self.assertEqual(queue["rubric_version"], HUMAN_REVIEW_RUBRIC_VERSION)
        self.assertEqual(queue["rubric"]["naturalness"]["label"], "自然度")
        self.assertEqual(set(queue["rubric"]["credibility"]["anchors"]), {"1", "3", "5"})
        with self.assertRaisesRegex(ValueError, "requires at least one issue tag"):
            save_conversation_quality_rating(
                self.connection,
                result_id=second["quality_result_id"],
                reviewer="low-score-reviewer",
                naturalness=2,
                specificity=3,
                consistency=3,
                credibility=3,
            )

    def test_summary_separates_resolution_paths(self) -> None:
        base = {
            "passed": True,
            "natural_answer": True,
            "conversation_depth_sufficient": True,
            "product_specificity_sufficient": True,
            "experience_grounded": True,
            "identity_consistent": True,
            "max_run_similarity": 0.1,
            "ratings": [],
            "human_average": None,
            "local_repair_attempted": False,
            "local_repair_success": False,
            "safe_sentence_retention": None,
            "inference_source": "ollama",
            "model_answer_retained": True,
        }
        results = [
            {**base, "generation_path": "direct", "direct_pass": True},
            {
                **base,
                "generation_path": "local_repair",
                "direct_pass": False,
                "local_repair_attempted": True,
                "local_repair_success": True,
                "safe_sentence_retention": 1.0,
            },
            {
                **base,
                "generation_path": "sentence_guard",
                "direct_pass": False,
                "local_repair_attempted": True,
                "safe_sentence_retention": 1.0,
            },
            {
                **base,
                "generation_path": "fallback",
                "direct_pass": False,
                "inference_source": "structured_fallback_conversation_guard",
                "model_answer_retained": False,
            },
        ]

        summary = summarize_conversation_quality_results(results)

        self.assertEqual(summary["resolution_counts"], {
            "direct": 1,
            "local_repair": 1,
            "sentence_guard": 1,
            "fallback": 1,
            "legacy_repair": 0,
            "legacy_unknown": 0,
        })
        self.assertEqual(summary["direct_pass_rate"], 0.25)
        self.assertEqual(summary["local_repair_attempt_rate"], 0.5)
        self.assertEqual(summary["local_repair_success_rate"], 0.5)
        self.assertEqual(summary["model_answer_retention_rate"], 0.75)
        self.assertEqual(summary["full_fallback_rate"], 0.25)
        self.assertEqual(summary["direct_or_local_repair_rate"], 0.5)
        self.assertEqual(summary["sentence_guard_rate"], 0.25)
        self.assertFalse(summary["stage_14_2_target_met"])
        self.assertFalse(summary["stage_14_9_automatic_target_met"])

    def test_sentence_guard_only_run_does_not_meet_stage_target(self) -> None:
        results = [
            {
                "passed": True,
                "natural_answer": True,
                "conversation_depth_sufficient": True,
                "product_specificity_sufficient": True,
                "experience_grounded": True,
                "identity_consistent": True,
                "max_run_similarity": 0.1,
                "ratings": [],
                "human_average": None,
                "local_repair_attempted": True,
                "local_repair_success": False,
                "safe_sentence_retention": None,
                "inference_source": "ollama_sentence_guard",
                "generation_path": "sentence_guard",
                "direct_pass": False,
                "model_answer_retained": False,
            }
            for _ in range(5)
        ]

        summary = summarize_conversation_quality_results(results)

        self.assertEqual(summary["full_fallback_rate"], 0.0)
        self.assertEqual(summary["direct_pass_rate"], 0.0)
        self.assertEqual(summary["model_answer_retention_rate"], 0.0)
        self.assertFalse(summary["stage_14_2_target_met"])

    def test_stage_14_3_target_requires_product_specificity(self) -> None:
        base = {
            "passed": True,
            "natural_answer": True,
            "conversation_depth_sufficient": True,
            "product_specificity_sufficient": True,
            "experience_grounded": True,
            "identity_consistent": True,
            "max_run_similarity": 0.1,
            "ratings": [],
            "human_average": None,
            "local_repair_attempted": False,
            "local_repair_success": False,
            "safe_sentence_retention": None,
            "inference_source": "ollama",
            "generation_path": "direct",
            "direct_pass": True,
            "model_answer_retained": True,
        }
        results = [{**base} for _ in range(5)]
        results[0]["product_specificity_sufficient"] = False

        summary = summarize_conversation_quality_results(results)

        self.assertEqual(summary["product_specificity_rate"], 0.8)
        self.assertTrue(summary["stage_14_2_target_met"])
        self.assertFalse(summary["stage_14_3_target_met"])

        scenario_violation = [
            {**base, "scenario_boundary_sufficient": True}
            for _ in range(5)
        ]
        scenario_violation[0]["scenario_boundary_sufficient"] = False
        boundary_summary = summarize_conversation_quality_results(
            scenario_violation
        )
        self.assertEqual(boundary_summary["scenario_boundary_rate"], 0.8)
        self.assertFalse(boundary_summary["stage_14_3_target_met"])

    def test_cross_profile_differentiation_requires_three_reviewed_voices(self) -> None:
        rating = {
            "reviewer": "researcher",
            "naturalness": 5,
            "specificity": 4,
            "consistency": 5,
            "credibility": 4,
        }
        base = {
            "passed": True,
            "case_id": "financial_data",
            "natural_answer": True,
            "conversation_depth_sufficient": True,
            "product_specificity_sufficient": True,
            "experience_grounded": True,
            "identity_consistent": True,
            "max_run_similarity": 0.1,
            "ratings": [rating],
            "human_average": 4.5,
            "local_repair_attempted": False,
            "local_repair_success": False,
            "safe_sentence_retention": None,
            "inference_source": "ollama",
            "generation_path": "direct",
            "direct_pass": True,
            "model_answer_retained": True,
        }
        results = [
            {
                **base,
                "profile_id": "profile_1",
                "answer": "我的判断很直接：交易记录范围说清楚，我就会先跑一次完整体验。",
            },
            {
                **base,
                "profile_id": "profile_2",
                "answer": "有一条线不能含糊，账单授权超出预算分析所需范围，我就不会继续。",
            },
            {
                **base,
                "profile_id": "profile_3",
                "answer": "我会拿它和手动记账比较，异常提醒确实省事才值得承担长期费用。",
            },
        ]

        summary = summarize_conversation_quality_results(results)

        self.assertEqual(summary["distinct_profile_count"], 3)
        self.assertEqual(summary["shared_case_count"], 1)
        self.assertEqual(summary["cross_profile_pair_count"], 3)
        self.assertEqual(summary["persona_differentiation_rate"], 1.0)
        self.assertTrue(summary["persona_differentiation_ready"])
        self.assertEqual(summary["human_review_coverage"], 1.0)
        self.assertTrue(summary["stage_14_6_target_met"])
        self.assertTrue(summary["stage_15_human_review_target_met"])

        converged = [
            {**item, "answer": "我会先试一下，确认有价值以后再决定要不要长期使用。"}
            for item in results
        ]
        converged_summary = summarize_conversation_quality_results(converged)
        self.assertEqual(converged_summary["persona_differentiation_rate"], 0.0)
        self.assertFalse(converged_summary["stage_14_6_target_met"])

    def test_legacy_critic_result_is_not_reclassified_as_direct(self) -> None:
        case = list_standard_conversation_cases()[0]
        run = create_conversation_quality_run(
            self.connection,
            name="legacy",
            model_name="qwen3:8b",
            profile_ids=["profile_1"],
            case_ids=[case["case_id"]],
            prompt_version="virtual_human_interview_v4",
        )
        result = save_conversation_quality_result(
            self.connection,
            run_id=run["quality_run_id"],
            profile_id="profile_1",
            display_name="旧结果",
            case=case,
            answer="我会先体验，再根据实际价值决定是否继续使用。",
            inference_source="ollama_critic_retry",
            latency_ms=100,
            validation={
                "natural_answer": True,
                "conversation_depth_sufficient": True,
                "experience_grounded": True,
                "identity_consistent": True,
            },
        )

        self.assertEqual(result["generation_path"], "legacy_repair")
        self.assertFalse(result["direct_pass"])


if __name__ == "__main__":
    unittest.main()
