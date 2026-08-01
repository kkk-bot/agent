import sqlite3
import unittest

from population_db import (
    ACTIVE_POPULATION_BASE_VERSION,
    generate_synthetic_agents,
    get_location_options,
    init_database,
    query_cohort,
    resolve_population_scope,
)


class PopulationBasisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def insert_cell(
        self,
        cell_id: str,
        region_level: str,
        province: str,
        city: str,
        county: str | None,
        urban_rural: str,
        population: float,
        include_demographics: bool = True,
    ) -> None:
        profile = (
            (105.0, 18.0, 64.0, 18.0, 13.0)
            if include_demographics
            else (None, None, None, None, None)
        )
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, male_female_ratio,
                age_0_14_pct, age_15_59_pct, age_60_pct, age_65_pct,
                source_file, created_at
            ) VALUES (?, 'China', ?, ?, ?, ?, ?, 2020, ?, ?, ?, ?, ?, ?,
                      'public-census.csv', '2026-07-15')
            """,
            (
                cell_id,
                region_level,
                province,
                city,
                county,
                urban_rural,
                population,
                *profile,
            ),
        )
        self.connection.commit()

    def add_standard_geography(
        self,
        province: str = "测试省",
        city: str = "测试市",
        county: str = "测试区",
    ) -> None:
        self.insert_cell("city-total", "city", province, city, None, "total", 100000)
        self.insert_cell("city-urban", "city", province, city, None, "urban", 60000)
        self.insert_cell("city-rural", "city", province, city, None, "rural", 40000)
        self.insert_cell(
            "county-total",
            "county",
            province,
            city,
            county,
            "total",
            25000,
            include_demographics=False,
        )

    def test_scope_resolution_never_combines_city_and_county_layers(self) -> None:
        self.assertEqual(resolve_population_scope({})["scope_key"], "county_total")
        self.assertEqual(
            resolve_population_scope({"province": "测试省"})["scope_key"],
            "county_total",
        )
        self.assertEqual(
            resolve_population_scope({"province": "测试省", "city": "测试市"})[
                "scope_key"
            ],
            "city_urban_plus_rural_or_total_fallback",
        )
        self.assertEqual(
            resolve_population_scope({"urban_rural": "urban"})["scope_key"],
            "city_urban",
        )
        self.assertEqual(
            resolve_population_scope({"county": "测试区", "urban_rural": "urban"})[
                "effective_urban_rural"
            ],
            "total",
        )

    def test_generation_imputes_missing_profile_and_balances_each_cell(self) -> None:
        self.add_standard_geography()
        count = generate_synthetic_agents(
            self.connection, version="population-test", min_weight=5000
        )
        rows = self.connection.execute(
            """
            SELECT cell_id, COUNT(*) AS agents, ROUND(SUM(weight), 3) AS weight
            FROM synthetic_agents
            GROUP BY cell_id
            ORDER BY cell_id
            """
        ).fetchall()
        weights = {row["cell_id"]: row for row in rows}
        county_lineage = self.connection.execute(
            """
            SELECT json_extract(lineage_json, '$.population_base.demographic_profile_sources.age') AS source,
                   population_base_version_id
            FROM synthetic_agents
            WHERE cell_id = 'county-total'
            LIMIT 1
            """
        ).fetchone()

        self.assertEqual(count, 36)
        self.assertEqual(weights["city-urban"]["weight"], 60000.0)
        self.assertEqual(weights["city-rural"]["weight"], 40000.0)
        self.assertEqual(weights["county-total"]["weight"], 25000.0)
        self.assertGreaterEqual(weights["county-total"]["agents"], 12)
        self.assertEqual(county_lineage["source"], "parent_city_total")
        self.assertEqual(
            county_lineage["population_base_version_id"],
            ACTIVE_POPULATION_BASE_VERSION,
        )

    def test_queries_use_one_canonical_population_universe(self) -> None:
        self.add_standard_geography()
        generate_synthetic_agents(
            self.connection, version="population-test", min_weight=5000
        )

        province = query_cohort(
            self.connection,
            {"country": "China", "province": "测试省", "year": 2020},
        )
        city = query_cohort(
            self.connection,
            {
                "country": "China",
                "province": "测试省",
                "city": "测试市",
                "year": 2020,
            },
        )
        urban = query_cohort(
            self.connection,
            {
                "country": "China",
                "province": "测试省",
                "urban_rural": "urban",
                "year": 2020,
            },
        )
        county = query_cohort(
            self.connection,
            {
                "country": "China",
                "province": "测试省",
                "city": "测试市",
                "county": "测试区",
                "urban_rural": "urban",
                "year": 2020,
            },
        )

        self.assertEqual(province["total_weight"], 25000.0)
        self.assertEqual(province["population_basis"]["scope_key"], "county_total")
        self.assertEqual(city["total_weight"], 100000.0)
        self.assertEqual(city["population_basis"]["agent_generation_coverage"], 1.0)
        self.assertEqual(urban["total_weight"], 60000.0)
        self.assertEqual(urban["population_basis"]["scope_key"], "city_urban")
        self.assertEqual(county["total_weight"], 25000.0)
        self.assertEqual(county["applied_filters"]["urban_rural"], "total")
        self.assertTrue(county["population_basis"]["warnings"])

    def test_direct_municipality_city_and_county_queries(self) -> None:
        self.add_standard_geography("北京市", "北京市", "朝阳区")
        generate_synthetic_agents(
            self.connection, version="population-test", min_weight=5000
        )
        city = query_cohort(
            self.connection,
            {"country": "China", "province": "北京市", "city": "北京市", "year": 2020},
        )
        county = query_cohort(
            self.connection,
            {
                "country": "China",
                "province": "北京市",
                "city": "北京市",
                "county": "朝阳区",
                "year": 2020,
            },
        )

        self.assertEqual(city["total_weight"], 100000.0)
        self.assertEqual(city["population_basis"]["region_level"], "city")
        self.assertEqual(county["total_weight"], 25000.0)
        self.assertEqual(county["population_basis"]["region_level"], "county")

    def test_location_options_follow_province_city_and_municipality(self) -> None:
        self.add_standard_geography("广东省", "广州市", "天河区")
        self.insert_cell(
            "shenzhen-total",
            "city",
            "广东省",
            "深圳市",
            None,
            "total",
            80000,
        )
        self.insert_cell(
            "beijing-city-total",
            "city",
            "北京市",
            "北京市",
            None,
            "total",
            100000,
        )
        self.insert_cell(
            "beijing-county-total",
            "county",
            "北京市",
            "北京市",
            "朝阳区",
            "total",
            25000,
            include_demographics=False,
        )

        province = get_location_options(self.connection, province="广东省")
        city = get_location_options(
            self.connection,
            province="广东省",
            city="广州市",
        )
        municipality = get_location_options(self.connection, province="北京市")

        self.assertEqual(province["cities"], ["广州市", "深圳市"])
        self.assertIsNone(province["selected_city"])
        self.assertEqual(city["counties"], ["天河区"])
        self.assertEqual(municipality["cities"], ["北京市"])
        self.assertEqual(municipality["selected_city"], "北京市")
        self.assertEqual(municipality["counties"], ["朝阳区"])


if __name__ == "__main__":
    unittest.main()
