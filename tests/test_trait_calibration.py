import json
import sqlite3
import unittest

from population_db import (
    ACTIVE_TRAIT_CALIBRATION_VERSION,
    apply_source_trait_calibration,
    apply_trait_adjustment,
    build_traits,
    combine_adjustments,
    get_cohort,
    get_active_trait_calibration,
    get_trait_calibration_overview,
    init_database,
    migrate_agents_to_active_trait_calibration,
    query_cohort,
    save_cohort,
)


class TraitCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_active_wvs_proxy_measurements_produce_bounded_deltas(self) -> None:
        calibration = get_active_trait_calibration(self.connection)

        self.assertEqual(
            calibration["trait_calibration_version_id"],
            ACTIVE_TRAIT_CALIBRATION_VERSION,
        )
        self.assertEqual(
            calibration["source_measurement_ids"],
            [
                "wvs2018_china_innovation_proxy",
                "wvs2018_china_privacy_proxy",
                "wvs2018_china_trust_need_proxy",
            ],
        )
        self.assertEqual(
            calibration["trait_delta"],
            {
                "innovation_adoption": 0.0595,
                "privacy_concern": -0.0346,
                "trust_need": -0.0391,
            },
        )
        self.assertTrue(
            all(abs(value) <= 0.08 for value in calibration["trait_delta"].values())
        )

    def test_source_registry_keeps_restricted_sources_inactive(self) -> None:
        overview = get_trait_calibration_overview(self.connection)
        source_status = {
            item["source_id"]: item for item in overview["sources"]
        }

        self.assertEqual(
            source_status["cfps_china_2018"]["commercial_use"], "prohibited"
        )
        self.assertEqual(
            source_status["gps_2012"]["status"],
            "excluded_from_commercial_calibration",
        )
        self.assertIn("price_sensitivity", overview["pending_traits"])
        self.assertEqual(
            overview["calibrated_traits"],
            ["innovation_adoption", "privacy_concern", "trust_need"],
        )

    def test_existing_agent_migration_is_idempotent(self) -> None:
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, source_file, created_at
            ) VALUES (
                'cell-1', 'China', 'city', '广东省', '广州市', NULL,
                'urban', 2020, 100000, 'public-census.csv', '2026-07-14'
            )
            """
        )
        rule_traits = build_traits("25-34", "female", "urban", "high", "high")
        region_city = combine_adjustments(
            {
                "adjustment": {
                    "innovation_adoption": 0.04,
                    "price_sensitivity": -0.03,
                    "privacy_concern": 0.02,
                    "social_influence": 0.03,
                }
            },
            {
                "adjustment": {
                    "innovation_adoption": 0.035,
                    "price_sensitivity": -0.025,
                    "privacy_concern": 0.02,
                    "social_influence": 0.025,
                }
            },
        )
        old_traits = apply_trait_adjustment(rule_traits, region_city)
        self.connection.execute(
            """
            INSERT INTO synthetic_agents (
                agent_id, cell_id, country, region_level, province, city, county,
                year, age_group, gender, urban_rural, education_level, income_band,
                weight, traits_json, trait_confidence_json, confidence, tags_json,
                sources_json, lineage_json, version, created_at
            ) VALUES (
                'agent-1', 'cell-1', 'China', 'city', '广东省', '广州市', NULL,
                2020, '25-34', 'female', 'urban', 'high', 'high', 100000,
                ?, '{}', 0.4, '[]', '["public-census.csv"]', '{}',
                'v1_rule_based', '2026-07-14'
            )
            """,
            (json.dumps(old_traits),),
        )
        self.connection.commit()

        first = migrate_agents_to_active_trait_calibration(self.connection)
        second = migrate_agents_to_active_trait_calibration(self.connection)
        row = self.connection.execute(
            "SELECT * FROM synthetic_agents WHERE agent_id = 'agent-1'"
        ).fetchone()
        traits = json.loads(row["traits_json"])
        lineage = json.loads(row["lineage_json"])
        expected = apply_source_trait_calibration(
            old_traits, get_active_trait_calibration(self.connection)
        )

        self.assertEqual(first["updated_agents"], 1)
        self.assertEqual(second["updated_agents"], 0)
        self.assertEqual(traits, expected)
        self.assertEqual(
            row["trait_calibration_version_id"], ACTIVE_TRAIT_CALIBRATION_VERSION
        )
        self.assertEqual(
            lineage["source_trait_calibration"]["trait_delta"],
            {
                "innovation_adoption": 0.0595,
                "privacy_concern": -0.0346,
                "trust_need": -0.0391,
            },
        )

    def test_saved_cohort_is_refreshed_when_trait_calibration_is_stale(self) -> None:
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, source_file, created_at
            ) VALUES (
                'cell-refresh', 'China', 'city', '福建省', '厦门市', NULL,
                'urban', 2020, 80000, 'public-census.csv', '2026-07-14'
            )
            """
        )
        self.connection.execute(
            """
            INSERT INTO synthetic_agents (
                agent_id, cell_id, country, region_level, province, city, county,
                year, age_group, gender, urban_rural, education_level, income_band,
                weight, traits_json, trait_confidence_json, confidence, tags_json,
                sources_json, lineage_json, version, trait_calibration_version_id,
                created_at
            ) VALUES (
                'agent-refresh', 'cell-refresh', 'China', 'city', '福建省', '厦门市', NULL,
                2020, '25-34', 'female', 'urban', 'high', 'high', 80000,
                ?, '{}', 0.4, '[]', '["public-census.csv"]', '{}',
                'v2_source_calibrated', ?, '2026-07-14'
            )
            """,
            (
                json.dumps(
                    {
                        "risk_aversion": 0.5,
                        "price_sensitivity": 0.4,
                        "privacy_concern": 0.5,
                        "innovation_adoption": 0.7,
                        "trust_need": 0.4,
                        "social_influence": 0.5,
                    }
                ),
                ACTIVE_TRAIT_CALIBRATION_VERSION,
            ),
        )
        self.connection.commit()
        filters = {"province": "福建省", "city": "厦门市", "limit": 20}
        fresh_result = query_cohort(self.connection, filters)
        stale_result = dict(fresh_result)
        stale_result.pop("trait_calibration", None)
        saved = save_cohort(
            self.connection,
            "stale cohort",
            "created before source calibration",
            filters,
            stale_result,
        )

        refreshed = get_cohort(self.connection, saved["cohort_id"])
        stored_result = json.loads(
            self.connection.execute(
                "SELECT result_json FROM cohorts WHERE cohort_id = ?",
                (saved["cohort_id"],),
            ).fetchone()["result_json"]
        )

        self.assertEqual(
            refreshed["result"]["trait_calibration"][
                "trait_calibration_version_id"
            ],
            ACTIVE_TRAIT_CALIBRATION_VERSION,
        )
        self.assertEqual(
            stored_result["trait_calibration"]["trait_calibration_version_id"],
            ACTIVE_TRAIT_CALIBRATION_VERSION,
        )


if __name__ == "__main__":
    unittest.main()
