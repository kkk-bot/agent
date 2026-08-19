import json
import sqlite3
import unittest

from model_benchmark import MODEL_BENCHMARK_SCHEMA_VERSION

from joint_traits import (
    JOINT_TRAIT_MODEL_VERSION,
    JOINT_TRAIT_NAMES,
    apply_joint_trait_model,
    get_active_joint_trait_model,
    validate_correlation_matrix,
)
from population_db import (
    get_joint_trait_model_overview,
    init_database,
    migrate_agents_to_active_joint_trait_model,
)


def weighted_means(records: list[dict]) -> dict[str, float]:
    total = sum(record["weight"] for record in records)
    return {
        trait: sum(
            record["weight"] * record["traits"][trait] for record in records
        )
        / total
        for trait in JOINT_TRAIT_NAMES
    }


class JointTraitModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def build_records(self) -> list[dict]:
        records = []
        for index in range(80):
            records.append(
                {
                    "agent_id": f"agent-{index:03d}",
                    "weight": float(100 + (index % 7) * 13),
                    "age_group": "25-34" if index < 40 else "35-44",
                    "gender": "female",
                    "urban_rural": "urban",
                    "education_level": "high",
                    "income_band": "middle",
                    "traits": {
                        trait: 0.30
                        + 0.05 * trait_index
                        + 0.004 * ((index * (trait_index + 3)) % 31)
                        for trait_index, trait in enumerate(JOINT_TRAIT_NAMES)
                    },
                }
            )
        return records

    def test_model_matrix_is_valid_and_invalid_matrix_is_rejected(self) -> None:
        model = get_active_joint_trait_model(self.connection)
        validate_correlation_matrix(model["correlation_matrix"])
        invalid = [list(row) for row in model["correlation_matrix"]]
        invalid[0][1] = 1.5
        with self.assertRaises(ValueError):
            validate_correlation_matrix(invalid)

    def test_application_is_deterministic_bounded_and_preserves_group_means(
        self,
    ) -> None:
        model = get_active_joint_trait_model(self.connection)
        records = self.build_records()
        first = apply_joint_trait_model(records, model)
        second = apply_joint_trait_model(records, model)

        self.assertEqual(first, second)
        self.assertTrue(
            all(
                0.0 <= record["traits"][trait] <= 1.0
                for record in first
                for trait in JOINT_TRAIT_NAMES
            )
        )
        for age_group in ("25-34", "35-44"):
            before = [
                record for record in records if record["age_group"] == age_group
            ]
            after = [
                record for record in first if record["age_group"] == age_group
            ]
            before_means = weighted_means(before)
            after_means = weighted_means(after)
            for trait in JOINT_TRAIT_NAMES:
                self.assertAlmostEqual(
                    before_means[trait], after_means[trait], places=6
                )

    def test_database_migration_is_idempotent_and_preserves_weight(self) -> None:
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, source_file, created_at
            ) VALUES (
                'cell-joint', 'China', 'city', '福建省', '厦门市', NULL,
                'urban', 2020, 100000, 'public-census.csv', '2026-07-23'
            )
            """
        )
        records = self.build_records()[:36]
        rows = []
        for index, record in enumerate(records):
            rows.append(
                (
                    record["agent_id"],
                    "cell-joint",
                    "China",
                    "city",
                    "福建省",
                    "厦门市",
                    None,
                    2020,
                    record["age_group"],
                    record["gender"],
                    record["urban_rural"],
                    record["education_level"],
                    record["income_band"],
                    record["weight"],
                    json.dumps(record["traits"]),
                    "{}",
                    0.4,
                    "[]",
                    '["public-census.csv"]',
                    "{}",
                    "v2_source_calibrated",
                    "2026-07-23",
                )
            )
        self.connection.executemany(
            """
            INSERT INTO synthetic_agents (
                agent_id, cell_id, country, region_level, province, city, county,
                year, age_group, gender, urban_rural, education_level, income_band,
                weight, traits_json, trait_confidence_json, confidence, tags_json,
                sources_json, lineage_json, version, created_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            rows,
        )
        self.connection.commit()
        before_weight = self.connection.execute(
            "SELECT SUM(weight) FROM synthetic_agents"
        ).fetchone()[0]

        first = migrate_agents_to_active_joint_trait_model(self.connection)
        second = migrate_agents_to_active_joint_trait_model(self.connection)
        after_weight = self.connection.execute(
            "SELECT SUM(weight) FROM synthetic_agents"
        ).fetchone()[0]
        versions = self.connection.execute(
            """
            SELECT DISTINCT trait_joint_model_version_id
            FROM synthetic_agents
            """
        ).fetchall()
        overview = get_joint_trait_model_overview(self.connection)

        self.assertEqual(first["updated_agents"], len(records))
        self.assertEqual(second["updated_agents"], 0)
        self.assertEqual(before_weight, after_weight)
        self.assertEqual(
            [row["trait_joint_model_version_id"] for row in versions],
            [JOINT_TRAIT_MODEL_VERSION],
        )
        self.assertEqual(overview["application"]["coverage"], 1.0)
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            MODEL_BENCHMARK_SCHEMA_VERSION,
        )
        for trait in JOINT_TRAIT_NAMES:
            self.assertAlmostEqual(
                first["before_statistics"]["means"][trait],
                first["after_statistics"]["means"][trait],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
