import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from population_db import analyze_scenario_text, calculate_scenario_score, init_database
from scenario_builder import (
    SCENARIO_MIGRATION_ID,
    ScenarioValidationError,
    archive_scenario,
    build_scenario_definition,
    clone_scenario,
    create_scenario,
    get_scenario,
    list_scenarios,
    normalize_scenario_definition,
    resolve_scenario_reference,
    scenario_definition_to_profile,
    update_scenario,
)


class ScenarioBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def parse(self, text: str) -> dict:
        return build_scenario_definition(text, analyze_scenario_text(text))

    def test_schema_migration_is_idempotent_and_adds_simulation_references(self) -> None:
        init_database(self.connection)
        migration = self.connection.execute(
            "SELECT * FROM schema_migrations WHERE migration_id = ?",
            (SCENARIO_MIGRATION_ID,),
        ).fetchone()
        columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(simulation_runs)")
        }

        self.assertIsNotNone(migration)
        self.assertGreaterEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0], 2
        )
        self.assertIn("scenario_id", columns)
        self.assertIn("scenario_version_id", columns)

    def test_negated_trial_and_data_access_are_not_treated_as_offers(self) -> None:
        definition = self.parse(
            "测试月费29元的AI效率工具，不提供免费试用，也不需要读取个人数据"
        )
        profile = scenario_definition_to_profile(definition)

        self.assertEqual(definition["trial"]["available"], "no")
        self.assertEqual(definition["privacy"]["data_access_required"], "no")
        self.assertEqual(definition["target_behavior"]["stage"], "unknown")
        self.assertFalse(profile["trial_available"])
        self.assertEqual(profile["trial_strength"], 0.0)
        self.assertEqual(profile["data_action_intensity"], 0.0)

    def test_financial_management_scope_survives_definition_round_trip(self) -> None:
        raw_text = (
            "测试AI个人财务管理App，读取银行卡账单和消费记录，"
            "生成预算并提供储蓄建议，但不会执行投资操作"
        )
        definition = self.parse(raw_text)

        self.assertEqual(
            definition["finance"]["context_scope"],
            "financial_management_tool",
        )
        profile = scenario_definition_to_profile(definition)
        self.assertEqual(
            profile["financial_context_scope"],
            "financial_management_tool",
        )

    def test_free_trial_without_product_price_does_not_make_product_free(self) -> None:
        profile = analyze_scenario_text("测试AI工具，提供7天免费试用")

        self.assertIsNone(profile["price_amount"])
        self.assertEqual(profile["price_tier"], "unknown")
        self.assertTrue(profile["trial_available"])

    def test_unknown_fields_remain_explicit(self) -> None:
        definition = self.parse("测试一个新产品")

        self.assertIn("pricing.regular_amount", definition["unknown_fields"])
        self.assertIn("market.economic_outlook", definition["unknown_fields"])
        self.assertEqual(definition["market"]["economic_outlook"], "unknown")
        self.assertLess(definition["confidence_summary"]["field_coverage"], 1.0)

    def test_structured_edits_override_legacy_profile(self) -> None:
        definition = self.parse("测试月费29元的会员产品")
        definition["pricing"]["regular_amount"] = 49
        definition["pricing"]["regular_monthly_amount"] = 49
        definition["pricing"]["long_term_price_intensity"] = 0.45
        definition["market"]["competition_intensity"] = "high"
        normalized = normalize_scenario_definition(definition)
        profile = scenario_definition_to_profile(normalized)

        self.assertEqual(profile["price_amount"], 49.0)
        self.assertEqual(profile["regular_monthly_price"], 49.0)
        self.assertEqual(profile["market_competition_intensity"], "high")

    def test_market_conditions_change_rule_probability_in_expected_direction(self) -> None:
        traits = {
            "innovation_adoption": 0.6,
            "price_sensitivity": 0.7,
            "privacy_concern": 0.5,
            "risk_aversion": 0.5,
            "trust_need": 0.5,
            "social_influence": 0.5,
        }
        favorable = self.parse("测试月费29元的AI工具，市场竞争较少，经济增长")
        pressured = self.parse("测试月费29元的AI工具，市场竞争激烈，经济衰退")
        favorable_score = calculate_scenario_score(
            traits, scenario_definition_to_profile(favorable), 0.4
        )
        pressured_score = calculate_scenario_score(
            traits, scenario_definition_to_profile(pressured), 0.4
        )

        self.assertGreater(
            favorable_score["adoption_probability"],
            pressured_score["adoption_probability"],
        )
        self.assertIn("high_market_competition", pressured_score["risk_flags"])
        self.assertIn("economic_demand_pressure", pressured_score["risk_flags"])

    def test_out_of_range_or_negative_values_are_rejected(self) -> None:
        definition = self.parse("测试月费29元的会员产品")
        definition["pricing"]["regular_amount"] = -1
        definition["privacy"]["privacy_intensity"] = 1.2

        with self.assertRaises(ScenarioValidationError) as context:
            normalize_scenario_definition(definition)

        self.assertIn("pricing.regular_amount cannot be negative", context.exception.errors)
        self.assertIn(
            "privacy.privacy_intensity must be between 0 and 1",
            context.exception.errors,
        )

    def test_create_update_clone_archive_preserves_version_history(self) -> None:
        definition = self.parse("测试正常月费29元、首月9.9元的会员产品")
        created = create_scenario(
            self.connection,
            name="会员价格测试",
            raw_text=definition["raw_text"],
            definition=definition,
            status="draft",
        )
        scenario_id = created["scenario_id"]
        first_version_id = created["current_version_id"]
        definition["pricing"]["regular_amount"] = 39
        updated = update_scenario(
            self.connection,
            scenario_id,
            name="会员价格测试",
            raw_text="测试正常月费39元、首月9.9元的会员产品",
            definition=definition,
            status="confirmed",
        )

        self.assertIsNotNone(updated)
        self.assertEqual(updated["status"], "confirmed")
        self.assertEqual(len(updated["versions"]), 2)
        self.assertNotEqual(updated["current_version_id"], first_version_id)
        resolved = resolve_scenario_reference(
            self.connection, scenario_id=scenario_id
        )
        self.assertEqual(resolved["profile"]["price_amount"], 39.0)

        cloned = clone_scenario(self.connection, scenario_id)
        self.assertIsNotNone(cloned)
        self.assertEqual(cloned["status"], "draft")
        self.assertNotEqual(cloned["scenario_id"], scenario_id)
        self.assertTrue(archive_scenario(self.connection, scenario_id))
        self.assertEqual(len(list_scenarios(self.connection)), 1)
        self.assertEqual(get_scenario(self.connection, scenario_id)["status"], "archived")

    def test_unchanged_confirmed_scenario_cannot_create_duplicate_version(self) -> None:
        definition = self.parse("测试正常月费29元的会员产品")
        created = create_scenario(
            self.connection,
            name="重复版本测试",
            raw_text=definition["raw_text"],
            definition=definition,
            status="confirmed",
        )

        with self.assertRaises(ScenarioValidationError) as context:
            update_scenario(
                self.connection,
                created["scenario_id"],
                name=created["name"],
                raw_text=created["current_version"]["raw_text"],
                definition=created["current_version"]["definition"],
                status="confirmed",
            )

        self.assertIn(
            "scenario has no changes; edit it before saving",
            context.exception.errors,
        )
        stored = get_scenario(self.connection, created["scenario_id"])
        self.assertEqual(len(stored["versions"]), 1)

    def test_unchanged_draft_can_be_promoted_to_confirmed(self) -> None:
        definition = self.parse("测试正常月费29元的会员产品")
        created = create_scenario(
            self.connection,
            name="待确认场景",
            raw_text=definition["raw_text"],
            definition=definition,
            status="draft",
        )

        confirmed = update_scenario(
            self.connection,
            created["scenario_id"],
            name=created["name"],
            raw_text=created["current_version"]["raw_text"],
            definition=created["current_version"]["definition"],
            status="confirmed",
        )

        self.assertEqual(confirmed["status"], "confirmed")
        self.assertEqual(len(confirmed["versions"]), 2)


class ScenarioApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "scenario-api.db"

        def connection_factory() -> sqlite3.Connection:
            connection = sqlite3.connect(self.database_path)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        connection.close()
        self.patch_connection = patch("main.get_connection", side_effect=connection_factory)
        self.patch_connection.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.patch_connection.stop()
        self.temp_dir.cleanup()

    def test_parse_create_update_clone_and_delete_api(self) -> None:
        parsed_response = self.client.post(
            "/scenarios/parse",
            json={
                "raw_text": "测试正常月费29元，首月9.9元的AI效率工具，不提供免费试用",
                "use_llm": False,
            },
        )
        self.assertEqual(parsed_response.status_code, 200)
        parsed = parsed_response.json()
        self.assertEqual(parsed["definition"]["trial"]["available"], "no")
        self.assertEqual(parsed["definition"]["pricing"]["regular_amount"], 29.0)

        create_response = self.client.post(
            "/scenarios",
            json={
                "name": "AI工具价格场景",
                "raw_text": parsed["definition"]["raw_text"],
                "definition": parsed["definition"],
                "status": "confirmed",
                "parser_source": parsed["parser_source"],
            },
        )
        self.assertEqual(create_response.status_code, 201)
        created = create_response.json()
        scenario_id = created["scenario_id"]
        self.assertEqual(created["status"], "confirmed")

        list_response = self.client.get("/scenarios")
        self.assertEqual(list_response.status_code, 200)
        self.assertEqual(len(list_response.json()), 1)

        update_payload = {
            "name": "AI工具价格场景 v2",
            "raw_text": parsed["definition"]["raw_text"],
            "definition": parsed["definition"],
            "status": "draft",
        }
        update_response = self.client.put(
            f"/scenarios/{scenario_id}", json=update_payload
        )
        self.assertEqual(update_response.status_code, 200)
        self.assertEqual(update_response.json()["current_version"]["version_number"], 2)

        clone_response = self.client.post(
            f"/scenarios/{scenario_id}/clone", json={"name": "副本"}
        )
        self.assertEqual(clone_response.status_code, 201)
        self.assertEqual(clone_response.json()["name"], "副本")

        delete_response = self.client.delete(f"/scenarios/{scenario_id}")
        self.assertEqual(delete_response.status_code, 200)
        self.assertTrue(delete_response.json()["history_preserved"])
        self.assertEqual(len(self.client.get("/scenarios").json()), 1)

    def test_draft_scenario_cannot_run_by_reference(self) -> None:
        parsed = self.client.post(
            "/scenarios/parse",
            json={"raw_text": "测试月费29元会员产品", "use_llm": False},
        ).json()
        created = self.client.post(
            "/scenarios",
            json={
                "name": "未确认场景",
                "raw_text": parsed["definition"]["raw_text"],
                "definition": parsed["definition"],
                "status": "draft",
            },
        ).json()

        response = self.client.post(
            "/simulations/run",
            json={"cohort_id": "missing", "scenario_id": created["scenario_id"]},
        )

        self.assertEqual(response.status_code, 409)
        self.assertIn("尚未确认", response.json()["detail"])

    def test_unchanged_scenario_update_is_rejected(self) -> None:
        parsed = self.client.post(
            "/scenarios/parse",
            json={"raw_text": "测试月费29元会员产品", "use_llm": False},
        ).json()
        payload = {
            "name": "重复保存测试",
            "raw_text": parsed["definition"]["raw_text"],
            "definition": parsed["definition"],
            "status": "confirmed",
        }
        created = self.client.post("/scenarios", json=payload).json()

        response = self.client.put(
            f"/scenarios/{created['scenario_id']}",
            json={
                "name": created["name"],
                "raw_text": created["current_version"]["raw_text"],
                "definition": created["current_version"]["definition"],
                "status": "confirmed",
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("scenario has no changes", response.text)
        detail = self.client.get(f"/scenarios/{created['scenario_id']}").json()
        self.assertEqual(len(detail["versions"]), 1)

    def test_confirmed_scenario_reference_is_frozen_on_simulation(self) -> None:
        connection = self.connection_factory()
        connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort-stage-2', 'Stage 2 QA', '', '{}', ?, 12, 10000, '2026-07-19')
            """,
            (
                json.dumps(
                    {
                        "average_traits": {
                            "innovation_adoption": 0.6,
                            "price_sensitivity": 0.55,
                            "privacy_concern": 0.5,
                            "risk_aversion": 0.5,
                            "trust_need": 0.5,
                            "social_influence": 0.5,
                        },
                        "confidence_summary": {"overall": 0.65},
                        "distributions": {
                            "age_group": [{"value": "25-34", "share": 1.0}],
                            "education_level": [{"value": "high", "share": 1.0}],
                            "income_band": [{"value": "middle", "share": 1.0}],
                            "urban_rural": [{"value": "urban", "share": 1.0}],
                        },
                        "region_adjustments": [],
                        "city_tier_adjustments": [],
                        "total_weight": 10000,
                        "matched_agents": 12,
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        connection.commit()
        connection.close()
        parsed = self.client.post(
            "/scenarios/parse",
            json={
                "raw_text": "测试正常月费29元、首月9.9元的AI效率工具，经济下行",
                "use_llm": False,
            },
        ).json()
        created = self.client.post(
            "/scenarios",
            json={
                "name": "已确认场景",
                "raw_text": parsed["definition"]["raw_text"],
                "definition": parsed["definition"],
                "status": "confirmed",
            },
        ).json()

        response = self.client.post(
            "/simulations/run",
            json={
                "cohort_id": "cohort-stage-2",
                "scenario_id": created["scenario_id"],
                "scenario_version_id": created["current_version_id"],
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        simulation = response.json()
        self.assertEqual(simulation["scenario_id"], created["scenario_id"])
        self.assertEqual(
            simulation["scenario_version_id"], created["current_version_id"]
        )
        self.assertEqual(
            simulation["scenario_definition"]["schema_version"],
            "scenario_definition_v2",
        )
        connection = self.connection_factory()
        stored = connection.execute(
            "SELECT scenario_id, scenario_version_id FROM simulation_runs WHERE simulation_id = ?",
            (simulation["simulation_id"],),
        ).fetchone()
        connection.close()
        self.assertEqual(stored["scenario_id"], created["scenario_id"])
        self.assertEqual(
            stored["scenario_version_id"], created["current_version_id"]
        )


if __name__ == "__main__":
    unittest.main()
