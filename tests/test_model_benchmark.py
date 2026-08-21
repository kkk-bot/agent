import sqlite3
import unittest

from model_benchmark import (
    MODEL_BENCHMARK_MIGRATION_ID,
    MODEL_BENCHMARK_SCHEMA_VERSION,
    answer_similarity,
    complete_model_benchmark_run,
    create_model_benchmark_run,
    get_model_benchmark_run,
    init_model_benchmark_schema,
    mark_model_benchmark_running,
    save_model_benchmark_result,
)


class ModelBenchmarkTests(unittest.TestCase):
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
                project_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                source_agent_id TEXT NOT NULL,
                cohort_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                status TEXT NOT NULL,
                current_version INTEGER NOT NULL,
                represented_weight REAL NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived_at TEXT
            );
            """
        )
        for index in (1, 2):
            self.connection.execute(
                """
                INSERT INTO active_agent_profiles VALUES (
                    ?, 'default', ?, ?, 'cohort_1', ?, 'active', 1,
                    1000, '2026-08-19', '2026-08-19', NULL
                )
                """,
                (
                    f"profile_{index}",
                    f"persona_{index}",
                    f"agent_{index}",
                    f"Agent {index}",
                ),
            )
        self.connection.commit()
        init_model_benchmark_schema(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def _create_run(self) -> dict:
        return create_model_benchmark_run(
            self.connection,
            name="Qwen comparison",
            question="你会购买这个产品吗？",
            scenario="月费29元的AI效率工具，提供7天试用。",
            model_names=["qwen2.5:3b", "qwen3:4b-instruct"],
            profile_ids=["profile_1", "profile_2"],
            repeats=2,
        )

    def test_schema_is_idempotent_and_versioned(self) -> None:
        init_model_benchmark_schema(self.connection)
        migration_count = self.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
            (MODEL_BENCHMARK_MIGRATION_ID,),
        ).fetchone()[0]
        self.assertEqual(migration_count, 1)
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            MODEL_BENCHMARK_SCHEMA_VERSION,
        )

    def test_quick_suite_requires_six_profiles_and_three_repeats(self) -> None:
        for index in range(3, 7):
            self.connection.execute(
                """
                INSERT INTO active_agent_profiles VALUES (
                    ?, 'default', ?, ?, 'cohort_1', ?, 'active', 1,
                    1000, '2026-08-19', '2026-08-19', NULL
                )
                """,
                (
                    f"profile_{index}",
                    f"persona_{index}",
                    f"agent_{index}",
                    f"Agent {index}",
                ),
            )
        profiles = [f"profile_{index}" for index in range(1, 7)]
        run = create_model_benchmark_run(
            self.connection,
            name="Quick suite",
            question="",
            scenario="",
            model_names=["model-a", "model-b"],
            profile_ids=profiles,
            repeats=3,
            suite_type="quick",
        )
        self.assertEqual(run["suite_type"], "quick")
        self.assertEqual(len(run["cases"]), 3)
        with self.assertRaisesRegex(ValueError, "6-12"):
            create_model_benchmark_run(
                self.connection,
                name="Too small",
                question="",
                scenario="",
                model_names=["model-a", "model-b"],
                profile_ids=profiles[:5],
                repeats=3,
                suite_type="quick",
            )

    def test_run_validation_and_persistence(self) -> None:
        run = self._create_run()
        self.assertEqual(run["status"], "queued")
        self.assertEqual(run["repeats"], 2)
        self.assertEqual(len(run["model_names"]), 2)
        with self.assertRaisesRegex(ValueError, "2-3"):
            create_model_benchmark_run(
                self.connection,
                name="invalid",
                question="question",
                scenario="scenario",
                model_names=["one-model"],
                profile_ids=["profile_1"],
                repeats=1,
            )
        with self.assertRaisesRegex(ValueError, "active Virtual Human"):
            create_model_benchmark_run(
                self.connection,
                name="invalid profile",
                question="question",
                scenario="scenario",
                model_names=["model-a", "model-b"],
                profile_ids=["missing"],
                repeats=1,
            )

    def test_results_produce_separate_structural_metrics(self) -> None:
        run = self._create_run()
        run_id = run["benchmark_run_id"]
        mark_model_benchmark_running(self.connection, run_id)
        answers = {
            ("model-a", "profile_1", 1): "我重视效率，也会考虑长期价格。",
            ("model-a", "profile_1", 2): "效率有价值，但长期价格仍需比较。",
            ("model-a", "profile_2", 1): "我更担心隐私，因此暂时不会购买。",
            ("model-a", "profile_2", 2): "隐私风险没有解释清楚，我会先观望。",
            ("model-b", "profile_1", 1): "固定模板回答。",
            ("model-b", "profile_1", 2): "固定模板回答。",
            ("model-b", "profile_2", 1): "固定模板回答。",
            ("model-b", "profile_2", 2): "固定模板回答。",
        }
        for model_name in ("model-a", "model-b"):
            for profile_id in ("profile_1", "profile_2"):
                for repeat_index in (1, 2):
                    probability = 0.62 if profile_id == "profile_1" else 0.38
                    raw = {
                        "answer": answers[(model_name, profile_id, repeat_index)],
                        "decision_label": "adopt" if probability >= 0.55 else "reject",
                        "behavior_probability": probability,
                        "cited_traits": ["innovation_adoption", "price_sensitivity"],
                        "cited_memory_ids": [],
                    }
                    validated = {
                        **raw,
                        "cited_background_fields": ["occupation", "budget_context"],
                        "identity_claims": {"age_group": "25-34"},
                        "identity_consistent": True,
                        "natural_answer": True,
                        "raw_decision_label": raw["decision_label"],
                        "warnings": [],
                    }
                    save_model_benchmark_result(
                        self.connection,
                        benchmark_run_id=run_id,
                        model_name=model_name,
                        profile_id=profile_id,
                        display_name=profile_id,
                        repeat_index=repeat_index,
                        latency_ms=100 if model_name == "model-a" else 200,
                        inference_source="ollama",
                        raw_output=raw,
                        validated_output=validated,
                        allowed_memory_ids=set(),
                    )
        completed = complete_model_benchmark_run(self.connection, run_id)
        self.assertEqual(completed["status"], "completed")
        summaries = {
            item["model_name"]: item
            for item in completed["summary"]["model_summaries"]
        }
        self.assertEqual(summaries["model-a"]["json_success_rate"], 1.0)
        self.assertEqual(summaries["model-a"]["average_latency_ms"], 100.0)
        self.assertEqual(summaries["model-a"]["natural_answer_rate"], 1.0)
        self.assertEqual(summaries["model-a"]["background_grounding_rate"], 1.0)
        self.assertGreater(
            summaries["model-a"]["persona_differentiation"],
            summaries["model-b"]["persona_differentiation"],
        )
        self.assertEqual(len(get_model_benchmark_run(self.connection, run_id)["results"]), 8)

    def test_chinese_answer_similarity_is_bounded(self) -> None:
        self.assertEqual(answer_similarity("完全相同", "完全相同"), 1.0)
        self.assertGreaterEqual(answer_similarity("价格敏感", "隐私担忧"), 0.0)
        self.assertLessEqual(answer_similarity("价格敏感", "隐私担忧"), 1.0)


if __name__ == "__main__":
    unittest.main()
