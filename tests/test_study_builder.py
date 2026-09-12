import json
import sqlite3
import unittest

from population_db import init_database
from study_builder import (
    STUDY_MIGRATION_ID,
    complete_study_run,
    confirm_study,
    create_study,
    create_study_run,
    fail_study_run_cell,
    get_study,
    init_study_schema,
    link_study_evaluation,
    mark_study_run_cell_running,
    pending_study_run_cells,
    preview_study_protocol,
    revise_study,
    save_study_run_cell_result,
    update_study_draft,
)
from population_db import DATABASE_SCHEMA_VERSION


class StudyBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)
        self._seed_cohorts()
        self._seed_scenarios()

    def tearDown(self) -> None:
        self.connection.close()

    def _seed_cohorts(self) -> None:
        version_result = {
            "population_basis": {"population_base_version_id": "pop_v1"},
            "trait_calibration": {"trait_calibration_version_id": "trait_v1"},
            "joint_trait_model": {"trait_joint_model_version_id": "joint_v1"},
        }
        for index, province in ((1, "福建省"), (2, "广东省")):
            self.connection.execute(
                """
                INSERT INTO cohorts (
                    cohort_id, name, description, filters_json, result_json,
                    matched_agents, total_weight, created_at
                ) VALUES (?, ?, '', ?, ?, 20, 10000, '2026-08-22')
                """,
                (
                    f"cohort_{index}",
                    f"Cohort {index}",
                    json.dumps({"country": "China", "province": province}),
                    json.dumps(version_result),
                ),
            )
        self.connection.commit()

    def _seed_scenarios(self) -> None:
        for index in (1, 2):
            scenario_id = f"scenario_{index}"
            version_id = f"scenario_version_{index}"
            self.connection.execute(
                """
                INSERT INTO scenarios VALUES (
                    ?, ?, 'confirmed', ?, '2026-08-22', '2026-08-22', NULL
                )
                """,
                (scenario_id, f"Scenario {index}", version_id),
            )
            self.connection.execute(
                """
                INSERT INTO scenario_versions VALUES (
                    ?, ?, 1, ?, '{}', 'human_edit', NULL, '2026-08-22'
                )
                """,
                (version_id, scenario_id, f"Scenario text {index}"),
            )
        self.connection.commit()

    def _protocol(self, **overrides):
        protocol = {
            "study_type": "synthetic_exploratory",
            "research_question": "不同 Cohort 对产品采用意愿是否不同？",
            "hypothesis": "两个 Cohort 的采用概率不同。",
            "outcome_stage": "adoption",
            "cohort_ids": ["cohort_1", "cohort_2"],
            "scenario_refs": [
                {
                    "scenario_id": "scenario_1",
                    "scenario_version_id": "scenario_version_1",
                }
            ],
            "model_types": ["rule", "llm", "hybrid"],
            "model_names": ["qwen2.5:3b"],
            "sample_size": 2,
            "repeats": 1,
            "random_seed": "study-test-seed",
        }
        protocol.update(overrides)
        return protocol

    def test_schema_is_idempotent_and_versioned(self) -> None:
        init_study_schema(self.connection)
        init_study_schema(self.connection)
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            DATABASE_SCHEMA_VERSION,
        )

        count = self.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
            (STUDY_MIGRATION_ID,),
        ).fetchone()[0]
        self.assertEqual(count, 1)
        for table in (
            "research_studies",
            "study_versions",
            "study_cells",
            "study_runs",
            "study_run_cells",
            "study_evaluation_links",
        ):
            self.assertIsNotNone(
                self.connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
            )

    def test_explicit_baseline_order_survives_confirmation(self):
        refs = [{"scenario_id": f"scenario_{i}", "scenario_version_id": f"scenario_version_{i}"} for i in (2, 1)]
        study = create_study(self.connection, name="Chosen baseline", description="", project_id="test",
                             protocol=self._protocol(scenario_refs=refs, model_types=["rule"], model_names=[]))
        confirmed = confirm_study(self.connection, study["study_id"])
        self.assertEqual(confirmed["current_version"]["protocol"]["scenario_refs"], refs)
        run = create_study_run(self.connection, study["study_id"])
        self.assertEqual(run["comparison"]["baseline_scenario_version_id"], "scenario_version_2")

    def test_explicitly_inapplicable_outcome_rejected_unknown_warned(self):
        definition = {"consumer_product": {"type": "physical", "behaviors": {
            "renewal": {"state": "not_applicable", "detail": "一次性商品"}
        }}}
        self.connection.execute(
            "UPDATE scenario_versions SET definition_json=? WHERE scenario_version_id='scenario_version_1'",
            (json.dumps(definition),),
        )
        with self.assertRaisesRegex(ValueError, "not applicable"):
            preview_study_protocol(self.connection, self._protocol(outcome_stage="renewal"))
        preview = preview_study_protocol(self.connection, self._protocol(outcome_stage="purchase"))
        self.assertTrue(any("applicability" in w for w in preview["warnings"]))

    def test_preview_builds_bounded_frozen_matrix(self) -> None:
        preview = preview_study_protocol(self.connection, self._protocol())
        self.assertEqual(preview["cell_count"], 6)
        self.assertEqual(preview["task_count"], 6)
        self.assertFalse(preview["overlap"]["may_overlap"])
        self.assertEqual(
            preview["compatibility"]["population_base_version_id"], ["pop_v1"]
        )
        self.assertEqual(
            {cell["execution_mode"] for cell in preview["cells"]},
            {"rule", "llm", "hybrid"},
        )
        with self.assertRaisesRegex(ValueError, "24 tasks"):
            preview_study_protocol(
                self.connection,
                self._protocol(
                    scenario_refs=[
                        {
                            "scenario_id": f"scenario_{index}",
                            "scenario_version_id": f"scenario_version_{index}",
                        }
                        for index in (1, 2)
                    ],
                    model_names=["model-a", "model-b"],
                    repeats=3,
                ),
            )

    def test_confirmed_version_is_immutable_and_revision_is_new(self) -> None:
        study = create_study(
            self.connection,
            name="Adoption study",
            description="Study description",
            project_id="default",
            protocol=self._protocol(),
        )
        self.assertEqual(study["status"], "draft")
        study = update_study_draft(
            self.connection,
            study["study_id"],
            name="Updated adoption study",
            description="Updated",
            protocol=self._protocol(hypothesis="Updated hypothesis"),
        )
        confirmed = confirm_study(self.connection, study["study_id"])
        self.assertEqual(confirmed["status"], "confirmed")
        self.assertEqual(len(confirmed["current_version"]["cells"]), 6)
        with self.assertRaisesRegex(ValueError, "Only a draft"):
            update_study_draft(
                self.connection,
                study["study_id"],
                name="Invalid edit",
                description="",
                protocol=self._protocol(),
            )
        revised = revise_study(self.connection, study["study_id"])
        self.assertEqual(revised["status"], "draft")
        self.assertEqual(revised["current_version"]["version_number"], 2)
        self.assertEqual(revised["versions"][1]["status"], "confirmed")

    def test_run_ledger_resumes_without_repeating_completed_tasks(self) -> None:
        study = create_study(
            self.connection,
            name="Run study",
            description="",
            project_id="default",
            protocol=self._protocol(model_types=["rule"], model_names=[]),
        )
        confirm_study(self.connection, study["study_id"])
        run = create_study_run(self.connection, study["study_id"])
        self.assertEqual(run["total_tasks"], 2)
        pending = pending_study_run_cells(self.connection, run["study_run_id"])
        first, second = pending
        mark_study_run_cell_running(
            self.connection, first["study_run_cell_id"]
        )
        save_study_run_cell_result(
            self.connection,
            first["study_run_cell_id"],
            simulation_id=None,
            llm_run_id=None,
            result={"primary_probability": 0.55},
        )
        resumed = pending_study_run_cells(self.connection, run["study_run_id"])
        self.assertEqual(
            [item["study_run_cell_id"] for item in resumed],
            [second["study_run_cell_id"]],
        )
        fail_study_run_cell(
            self.connection, second["study_run_cell_id"], "fixture failure"
        )
        completed = complete_study_run(self.connection, run["study_run_id"])
        self.assertEqual(completed["status"], "partial_failed")
        self.assertEqual(completed["completed_tasks"], 1)
        self.assertEqual(completed["failed_tasks"], 1)

    def test_rule_only_protocol_drops_unused_llm_names(self) -> None:
        preview = preview_study_protocol(
            self.connection,
            self._protocol(model_types=["rule"], model_names=["unused-model"]),
        )
        self.assertEqual(preview["protocol"]["model_names"], [])
        self.assertEqual(
            {cell["execution_mode"] for cell in preview["cells"]}, {"rule"}
        )

    def test_observed_protocol_cannot_run_and_link_is_explicit(self) -> None:
        study = create_study(
            self.connection,
            name="Observed protocol",
            description="",
            project_id="default",
            protocol=self._protocol(
                study_type="observed_validation_protocol",
                model_types=[],
                model_names=[],
                observed_start="2026-09-01",
                observed_end="2026-09-30",
            ),
        )
        confirmed = confirm_study(self.connection, study["study_id"])
        self.assertEqual(
            confirmed["current_version"]["cells"][0]["execution_mode"],
            "observation_plan",
        )
        with self.assertRaisesRegex(ValueError, "cannot execute synthetic"):
            create_study_run(self.connection, study["study_id"])
        self.connection.execute(
            """
            INSERT INTO evaluation_datasets (
                dataset_id, name, description, source_name, source_uri,
                license_text, is_synthetic_demo, default_split, record_count,
                import_format, quality_status, quality_json, metadata_json, created_at
            ) VALUES (
                'dataset_1', 'Observed', '', 'Authorized source', 'https://example.test',
                'internal', 0, 'test', 0, 'json', 'needs_review', '{}', '{}', '2026-08-22'
            )
            """
        )
        self.connection.commit()
        link = link_study_evaluation(
            self.connection,
            study["study_id"],
            dataset_id="dataset_1",
            evaluation_run_id=None,
            note="Explicit observed-data link",
        )
        self.assertEqual(link["dataset_id"], "dataset_1")
        refreshed = get_study(self.connection, study["study_id"])
        self.assertEqual(len(refreshed["evaluation_links"]), 1)


if __name__ == "__main__":
    unittest.main()
