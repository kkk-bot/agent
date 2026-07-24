import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from market_data import (
    MARKET_MIGRATION_ID,
    WORLD_BANK_INDICATORS,
    WORLD_BANK_SOURCE_ID,
    MarketDataValidationError,
    apply_market_context_to_profile,
    import_market_snapshots,
    list_market_snapshots,
    resolve_market_context,
    world_bank_records_from_payloads,
)
from population_db import (
    analyze_scenario_text,
    calculate_scenario_score,
    init_database,
    run_cohort_simulation,
)


def world_bank_payloads(year: int = 2025, *, values: dict[str, float] | None = None):
    defaults = {
        "NY.GDP.MKTP.KD.ZG": 5.0,
        "FP.CPI.TOTL.ZG": 1.5,
        "SL.UEM.TOTL.ZS": 5.0,
        "NE.CON.PRVT.KD.ZG": 4.0,
    }
    defaults.update(values or {})
    return [
        [
            {
                "page": 1,
                "pages": 1,
                "total": 1,
                "lastupdated": "2026-07-13",
            },
            [
                {
                    "indicator": {"id": external_code, "value": external_code},
                    "country": {"id": "CN", "value": "China"},
                    "countryiso3code": "CHN",
                    "date": str(year),
                    "value": value,
                    "unit": "",
                }
            ],
        ]
        for external_code, value in defaults.items()
    ]


def world_bank_data360_payloads(year: int = 2025):
    values = {
        "NY_GDP_MKTP_KD_ZG": 4.96,
        "FP_CPI_TOTL_ZG": 0.2,
        "SL_UEM_TOTL_ZS": 4.6,
        "NE_CON_PRVT_KD_ZG": 5.1,
    }
    return [
        {
            "count": 1,
            "value": [
                {
                    "OBS_VALUE": str(value),
                    "DATABASE_ID": "WB_WDI",
                    "INDICATOR": f"WB_WDI_{code}",
                    "REF_AREA": "CHN",
                    "TIME_PERIOD": str(year),
                    "FREQ": "A",
                    "UNIT_MEASURE": "PC_A",
                }
            ],
        }
        for code, value in values.items()
    ]


def insert_test_cohort(connection: sqlite3.Connection, cohort_id: str = "cohort-market"):
    result = {
        "average_traits": {
            "innovation_adoption": 0.6,
            "price_sensitivity": 0.7,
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
        "total_weight": 10_000,
        "matched_agents": 12,
    }
    connection.execute(
        """
        INSERT INTO cohorts (
            cohort_id, name, description, filters_json, result_json,
            matched_agents, total_weight, created_at
        ) VALUES (?, 'Market QA cohort', '', ?, ?, 12, 10000, '2026-07-20')
        """,
        (
            cohort_id,
            json.dumps(
                {
                    "country": "China",
                    "province": "福建省",
                    "city": "厦门市",
                    "year": 2020,
                },
                ensure_ascii=False,
            ),
            json.dumps(result, ensure_ascii=False),
        ),
    )
    connection.commit()


class MarketDataTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self):
        self.connection.close()

    def import_world_bank(self, year: int = 2025, values=None):
        records, metadata = world_bank_records_from_payloads(
            world_bank_payloads(year, values=values)
        )
        return import_market_snapshots(
            self.connection,
            source_id=WORLD_BANK_SOURCE_ID,
            file_name="world-bank.json",
            records=records,
            import_mode="api",
            metadata=metadata,
        )

    def test_schema_migration_is_idempotent_and_versioned(self):
        init_database(self.connection)
        migration = self.connection.execute(
            "SELECT * FROM schema_migrations WHERE migration_id = ?",
            (MARKET_MIGRATION_ID,),
        ).fetchone()
        columns = {
            row[1]
            for row in self.connection.execute("PRAGMA table_info(simulation_runs)")
        }

        self.assertIsNotNone(migration)
        self.assertGreaterEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0], 3
        )
        self.assertIn("market_context_id", columns)
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM market_indicators").fetchone()[0],
            4,
        )

    def test_data360_payloads_map_to_existing_wdi_indicators(self):
        records, metadata = world_bank_records_from_payloads(
            world_bank_data360_payloads()
        )
        self.assertEqual(len(records), 4)
        self.assertEqual(
            {record["indicator_id"] for record in records},
            set(WORLD_BANK_INDICATORS),
        )
        self.assertTrue(all("data360_api" in record["quality_flags"] for record in records))
        self.assertEqual(metadata["response_count"], 4)

    def test_import_is_atomic_and_rejects_out_of_range_values(self):
        records, _ = world_bank_records_from_payloads(world_bank_payloads())
        records[1]["value"] = 500

        with self.assertRaises(MarketDataValidationError) as context:
            import_market_snapshots(
                self.connection,
                source_id=WORLD_BANK_SOURCE_ID,
                file_name="invalid.json",
                records=records,
            )

        self.assertTrue(any(error.get("field") == "value" for error in context.exception.errors))
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM market_snapshots").fetchone()[0],
            0,
        )
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM market_import_batches").fetchone()[0],
            0,
        )

    def test_snapshots_are_immutable_and_exact_duplicates_are_deduplicated(self):
        first = self.import_world_bank()
        second = self.import_world_bank()

        self.assertEqual(first["inserted_count"], 4)
        self.assertEqual(second["inserted_count"], 0)
        self.assertEqual(second["duplicate_count"], 4)
        self.assertEqual(len(list_market_snapshots(self.connection)), 4)

    def test_context_resolves_country_fallback_and_preserves_explicit_outlook(self):
        self.import_world_bank()
        insert_test_cohort(self.connection)
        cohort = {
            "cohort_id": "cohort-market",
            "filters": {"country": "China", "province": "福建省", "city": "厦门市"},
        }
        profile = analyze_scenario_text("测试月费29元的AI效率工具，经济下行")
        profile.update(
            {
                "economic_outlook": "slowdown",
                "economic_pressure": 0.65,
                "economic_tailwind": 0.0,
            }
        )
        context = resolve_market_context(
            self.connection,
            scenario_profile=profile,
            cohort=cohort,
            as_of_date="2026-07-20",
        )
        enriched = apply_market_context_to_profile(profile, context)

        self.assertEqual(context["coverage"], 1.0)
        self.assertEqual(context["freshness_status"], "fresh")
        self.assertTrue(all(item["geography_level"] == "country" for item in context["snapshots"]))
        self.assertEqual(enriched["economic_outlook"], "slowdown")
        self.assertEqual(enriched["economic_outlook_source"], "scenario_text")
        self.assertTrue(enriched["market_data_active"])

        unknown_profile = analyze_scenario_text("测试月费29元的AI效率工具")
        filled = apply_market_context_to_profile(unknown_profile, context)
        self.assertEqual(filled["economic_outlook"], "stable")
        self.assertEqual(filled["economic_outlook_source"], "market_context")

    def test_stale_market_values_are_visible_and_confidence_is_discounted(self):
        self.import_world_bank(year=2020)
        profile = analyze_scenario_text("测试月费29元的AI工具")
        context = resolve_market_context(
            self.connection,
            scenario_profile=profile,
            cohort=None,
            as_of_date="2026-07-20",
        )

        self.assertEqual(context["freshness_status"], "stale")
        self.assertLess(context["confidence"], 0.85)
        self.assertTrue(any("stale" in warning for warning in context["warnings"]))

    def test_market_pressures_change_probability_in_expected_direction(self):
        traits = {
            "innovation_adoption": 0.6,
            "price_sensitivity": 0.8,
            "privacy_concern": 0.5,
            "risk_aversion": 0.5,
            "trust_need": 0.5,
            "social_influence": 0.5,
        }
        base = analyze_scenario_text("测试月费29元的AI工具")
        favorable = {
            **base,
            "market_data_active": True,
            "macro_demand_signal": 0.8,
            "inflation_pressure": 0.0,
            "labor_market_pressure": 0.0,
        }
        pressured = {
            **base,
            "market_data_active": True,
            "macro_demand_signal": 0.25,
            "inflation_pressure": 0.8,
            "labor_market_pressure": 0.7,
        }

        favorable_score = calculate_scenario_score(traits, favorable, 0.4)
        pressured_score = calculate_scenario_score(traits, pressured, 0.4)

        self.assertGreater(
            favorable_score["adoption_probability"],
            pressured_score["adoption_probability"],
        )
        self.assertIn("market_data_inflation_pressure", pressured_score["risk_flags"])
        self.assertIn("market_data_labor_pressure", pressured_score["risk_flags"])

    def test_simulation_freezes_market_context_reference(self):
        self.import_world_bank()
        insert_test_cohort(self.connection)
        result = run_cohort_simulation(
            self.connection,
            "cohort-market",
            "测试月费29元的AI效率工具",
            market_as_of="2026-07-20",
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["market_context"]["coverage"], 1.0)
        stored = self.connection.execute(
            "SELECT market_context_id FROM simulation_runs WHERE simulation_id = ?",
            (result["simulation_id"],),
        ).fetchone()
        self.assertEqual(stored["market_context_id"], result["market_context_id"])
        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM market_contexts WHERE market_context_id = ?",
                (result["market_context_id"],),
            ).fetchone()[0],
            1,
        )


class MarketDataApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "market-api.db"

        def connection_factory():
            connection = sqlite3.connect(self.database_path)
            connection.row_factory = sqlite3.Row
            return connection

        self.connection_factory = connection_factory
        connection = connection_factory()
        init_database(connection)
        insert_test_cohort(connection)
        connection.close()
        self.connection_patch = patch("main.get_connection", side_effect=connection_factory)
        self.connection_patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.connection_patch.stop()
        self.temp_dir.cleanup()

    def test_catalog_sync_snapshot_and_context_api(self):
        async def fake_fetch(start_year, end_year):
            return world_bank_payloads()

        sources = self.client.get("/market/sources")
        self.assertEqual(sources.status_code, 200)
        self.assertEqual(sources.json()[0]["source_id"], WORLD_BANK_SOURCE_ID)
        self.assertEqual(len(self.client.get("/market/indicators").json()), 4)

        with patch("main.fetch_world_bank_payloads", side_effect=fake_fetch):
            synced = self.client.post(
                "/market/world-bank/sync",
                json={"start_year": 2020, "end_year": 2026},
            )
        self.assertEqual(synced.status_code, 201, synced.text)
        self.assertEqual(synced.json()["inserted_count"], 4)
        self.assertEqual(len(self.client.get("/market/snapshots").json()), 4)

        preview = self.client.post(
            "/market/context/preview",
            json={
                "cohort_id": "cohort-market",
                "scenario": "测试月费29元的AI效率工具",
                "market_as_of": "2026-07-20",
            },
        )
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["coverage"], 1.0)

        simulation = self.client.post(
            "/simulations/run",
            json={
                "cohort_id": "cohort-market",
                "scenario": "测试月费29元的AI效率工具",
                "market_as_of": "2026-07-20",
            },
        )
        self.assertEqual(simulation.status_code, 200, simulation.text)
        context_id = simulation.json()["market_context_id"]
        detail = self.client.get(f"/market/contexts/{context_id}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["market_context_id"], context_id)

    def test_invalid_import_returns_row_level_errors_without_writes(self):
        indicator = next(iter(WORLD_BANK_INDICATORS))
        response = self.client.post(
            "/market/snapshots/import",
            json={
                "source_id": WORLD_BANK_SOURCE_ID,
                "file_name": "invalid.json",
                "records": [
                    {
                        "indicator_id": indicator,
                        "country": "China",
                        "period_start": "2025-01-01",
                        "period_end": "2025-12-31",
                        "value": "not-a-number",
                        "unit": "percent",
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"][0]["field"], "value")
        connection = self.connection_factory()
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM market_snapshots").fetchone()[0], 0)
        connection.close()


if __name__ == "__main__":
    unittest.main()
