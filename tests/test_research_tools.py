import asyncio
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
import research_tools as tools
import test_virtual_human_api as fixtures
from scenario_builder import create_scenario


class ResearchToolsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "research-tools.db"
        with tools.open_research_database(self.connect) as connection:
            fixtures.VirtualHumanApiTests()._seed(connection)
            connection.execute("""
                INSERT INTO cohorts (cohort_id, name, description, filters_json, result_json,
                                     matched_agents, total_weight, created_at)
                VALUES ('empty', 'Empty', '', '{}', '{}', 0, 0, '2026-01-01'),
                       ('other', 'Other group', '', '{}', '{}', 2, 2, '2026-01-01')
            """)
            connection.commit()

    def connect(self):
        connection = sqlite3.connect(self.db)
        connection.row_factory = sqlite3.Row
        return connection

    def scenario(self, connection, key, text="售价99元的收纳架"):
        return tools.save_research_scenario(
            connection, operation_id=key, name=key, raw_text=text,
            definition=main.build_scenario_definition(text, main.analyze_scenario_text(text)),
            parser_source="rules_v2",
        )

    @staticmethod
    def protocol(*scenarios):
        return {
            "cohort_ids": ["cohort-vh-api"], "scenario_refs": list(scenarios),
            "research_question": "用户会考虑购买收纳架吗？", "outcome_stage": "adoption",
            "model_types": ["rule"], "repeats": 1,
        }

    async def test_cohort_to_interview_to_study_and_report(self):
        with tools.open_research_database(self.connect) as connection:
            cohort = tools.read_research_cohort(connection, "cohort-vh-api")
            self.assertEqual(cohort["matched_agents"], 6)
            profiles = tools.research_participants(
                connection, cohort_id=cohort["cohort_id"], research_id="test",
            )
            self.assertEqual(len(profiles), 2)
            self.assertTrue(all(profile["cohort_id"] == cohort["cohort_id"] for profile in profiles))
            fields = dict(cohort_id=cohort["cohort_id"], profile_id=profiles[0]["profile_id"],
                          operation_id="session", title="试投放", model_name="fixture")
            session = tools.start_research_interview(connection, **fields)
            self.assertEqual(tools.start_research_interview(connection, **fields)["session_id"],
                             session["session_id"])

        generate = AsyncMock(return_value=(
            {"answer": "我想先看看承重。", "behavior_probability": 0.5}, "fixture", {},
        ))
        turn = dict(session_id=session["session_id"], question="你还想先了解什么？",
                    scenario="免打孔收纳架", model_name="fixture", operation_id="turn")
        answer = await tools.run_interview_turn(self.connect, generate, **turn)
        self.assertEqual(await tools.run_interview_turn(self.connect, generate, **turn), answer)
        generate.assert_awaited_once()
        self.assertTrue(answer["message_id"])
        self.assertEqual(answer["answer"], "我想先看看承重。")

        with tools.open_research_database(self.connect) as connection:
            original = self.scenario(connection, "a")
            changed = self.scenario(connection, "b", "售价89元的收纳架")
            self.assertEqual(self.scenario(connection, "a"), original)
            protocol = self.protocol(original, changed)
            self.assertEqual(tools.preview_research_study(connection, protocol)["task_count"], 2)
            submitted = tools.submit_research_study(
                connection, operation_id="study", name="收纳架比较", protocol=protocol,
            )
            self.assertEqual(tools.submit_research_study(
                connection, operation_id="study", name="收纳架比较", protocol=protocol,
            ), submitted)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM study_runs").fetchone()[0], 1)

        with patch("main.get_connection", self.connect), patch("main.DATABASE_FILE", self.db):
            await main.execute_study_run(submitted["study_run_id"])
            with TestClient(main.app) as api:
                route = api.get(f'/study-runs/{submitted["study_run_id"]}')
                self.assertEqual(route.status_code, 200)
                self.assertEqual(route.json()["status"], "completed", route.text)

        with tools.open_research_database(self.connect) as connection:
            run = tools.read_research_run(connection, submitted["study_run_id"])
            self.assertEqual(run["completed_tasks"], 2)
            self.assertIn("收纳架比较", tools.research_report(connection, submitted["study_id"]))

    async def test_invalid_cohorts_profiles_and_study_inputs(self):
        with tools.open_research_database(self.connect) as connection:
            for invalid in ("empty", "unknown"):
                with self.assertRaisesRegex(ValueError, "Cohort"):
                    tools.read_research_cohort(connection, invalid)
            profile = tools.research_participants(
                connection, cohort_id="cohort-vh-api", research_id="scope", count=1,
            )[0]
            with self.assertRaisesRegex(ValueError, "selected Cohort"):
                tools.start_research_interview(
                    connection, cohort_id="other", profile_id=profile["profile_id"],
                    operation_id="bad-scope", title="试投放", model_name="fixture",
                )
            draft = create_scenario(connection, name="草稿", raw_text="售价99元", definition={})
            draft_ref = {"scenario_id": draft["scenario_id"],
                         "scenario_version_id": draft["current_version_id"]}
            with self.assertRaisesRegex(ValueError, "must be confirmed"):
                tools.submit_research_study(
                    connection, operation_id="invalid", name="草稿验证",
                    protocol=self.protocol(draft_ref),
                )
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM research_studies").fetchone()[0], 0)
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM research_tool_operations WHERE operation_id = 'invalid'"
            ).fetchone()[0], 0)
            refs = [self.scenario(connection, f"price-{index}") for index in range(6)]
            protocol = self.protocol(*refs)
            protocol.update(cohort_ids=["cohort-vh-api", "other"], repeats=3)
            with self.assertRaisesRegex(ValueError, "24"):
                tools.preview_research_study(connection, protocol)
            with self.assertRaisesRegex(ValueError, "different inputs"):
                self.scenario(connection, "price-0", "售价79元")

    async def test_concurrent_duplicate_submissions_share_one_run(self):
        with tools.open_research_database(self.connect) as connection:
            protocol = self.protocol(self.scenario(connection, "a"), self.scenario(connection, "b"))

        def submit():
            with tools.open_research_database(self.connect) as connection:
                return tools.submit_research_study(
                    connection, operation_id="same", name="并发验证", protocol=protocol,
                )

        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=2) as executor:
            first, second = await asyncio.gather(
                loop.run_in_executor(executor, submit), loop.run_in_executor(executor, submit),
            )
        self.assertEqual(first, second)
        with tools.open_research_database(self.connect) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM study_runs").fetchone()[0], 1)

    async def test_study_and_operations_roll_back_together(self):
        with tools.open_research_database(self.connect) as connection:
            protocol = self.protocol(self.scenario(connection, "base"), self.scenario(connection, "change"))
            connection.execute("""
                CREATE TRIGGER break_operation BEFORE INSERT ON research_tool_operations
                WHEN NEW.kind = 'study'
                BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END
            """)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "fixture write failure"):
                tools.submit_research_study(
                    connection, operation_id="broken", name="失败写入", protocol=protocol,
                )
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM research_studies").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM study_runs").fetchone()[0], 0)
