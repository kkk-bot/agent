import sqlite3
import unittest

from conversation_quality import (
    CONVERSATION_QUALITY_MIGRATION_ID,
    CONVERSATION_QUALITY_SCHEMA_VERSION,
    complete_conversation_quality_run,
    create_conversation_quality_run,
    init_conversation_quality_schema,
    list_standard_conversation_cases,
    mark_conversation_quality_running,
    save_conversation_quality_rating,
    save_conversation_quality_result,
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
        rated = save_conversation_quality_rating(
            self.connection,
            result_id=first["quality_result_id"],
            reviewer="researcher",
            naturalness=5,
            specificity=4,
            consistency=5,
            credibility=4,
            note="自然且边界清楚",
        )
        self.assertEqual(rated["human_average"], 4.5)
        refreshed = complete_conversation_quality_run(self.connection, run["quality_run_id"])
        self.assertEqual(refreshed["summary"]["human_average"], 4.5)
        self.assertTrue(refreshed["summary"]["human_target_met"])
        self.assertEqual(
            refreshed["summary"]["human_dimension_averages"]["naturalness"],
            5.0,
        )


if __name__ == "__main__":
    unittest.main()
