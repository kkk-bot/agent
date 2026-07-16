import sqlite3
import unittest

from population_db import (
    add_cohort_to_comparison,
    build_comparison_analysis,
    comparison_filters_may_overlap,
    generate_comparison_report,
    generate_synthetic_agents,
    get_cohort_comparison,
    get_cohort,
    init_database,
    list_comparison_cohorts,
    query_cohort,
    refresh_cohort_comparison,
    remove_cohort_from_comparison,
    run_cohort_comparison,
    save_cohort,
)


class CohortComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        init_database(self.connection)
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, city, county,
                urban_rural, year, population, male_female_ratio,
                age_0_14_pct, age_15_59_pct, age_60_pct, age_65_pct,
                source_file, created_at
            ) VALUES (
                'qa-city-total', 'China', 'city', '测试省', '测试市', NULL,
                'total', 2020, 120000, 104, 16, 66, 18, 13,
                'public-census.csv', '2026-07-15'
            )
            """
        )
        self.connection.commit()
        generate_synthetic_agents(
            self.connection, version="comparison-test", min_weight=3000
        )
        base_filters = {
            "country": "China",
            "province": "测试省",
            "city": "测试市",
            "year": 2020,
            "limit": 20,
        }
        self.female = self._save(
            "Female cohort", {**base_filters, "gender": "female"}
        )
        self.male = self._save(
            "Male cohort", {**base_filters, "gender": "male"}
        )
        self.all_people = self._save("All cohort", base_filters)

    def tearDown(self) -> None:
        self.connection.close()

    def _save(self, name: str, filters: dict) -> dict:
        result = query_cohort(self.connection, filters)
        self.assertGreater(result["matched_agents"], 0)
        return save_cohort(self.connection, name, "QA", filters, result)

    def test_rejects_invalid_cohort_sets(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 2 and 6"):
            run_cohort_comparison(
                self.connection,
                "bad",
                [self.female["cohort_id"]],
                "AI product",
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            run_cohort_comparison(
                self.connection,
                "bad",
                [self.female["cohort_id"], self.female["cohort_id"]],
                "AI product",
            )
        with self.assertRaisesRegex(ValueError, "not found"):
            run_cohort_comparison(
                self.connection,
                "bad",
                [self.female["cohort_id"], "missing"],
                "AI product",
            )

    def test_comparison_pool_starts_empty_and_remove_preserves_cohort(self) -> None:
        self.assertEqual(list_comparison_cohorts(self.connection), [])
        filters = {
            "country": "China",
            "province": "测试省",
            "city": "测试市",
            "year": 2020,
            "age_group": "25-34",
            "limit": 20,
        }
        result = query_cohort(self.connection, filters)
        comparison_cohort = save_cohort(
            self.connection,
            "Comparison pool cohort",
            "QA",
            filters,
            result,
            add_to_comparison=True,
        )
        pool = list_comparison_cohorts(self.connection)
        self.assertEqual(
            [item["cohort_id"] for item in pool],
            [comparison_cohort["cohort_id"]],
        )
        self.assertTrue(pool[0]["in_comparison_pool"])

        self.assertTrue(
            remove_cohort_from_comparison(
                self.connection, comparison_cohort["cohort_id"]
            )
        )
        self.assertEqual(list_comparison_cohorts(self.connection), [])
        preserved = get_cohort(self.connection, comparison_cohort["cohort_id"])
        self.assertIsNotNone(preserved)
        self.assertFalse(preserved["in_comparison_pool"])
        self.assertFalse(
            remove_cohort_from_comparison(
                self.connection, comparison_cohort["cohort_id"]
            )
        )

    def test_existing_cohort_can_be_added_without_creating_a_duplicate(self) -> None:
        self.assertEqual(list_comparison_cohorts(self.connection), [])
        cohort_count = self.connection.execute(
            "SELECT COUNT(*) FROM cohorts"
        ).fetchone()[0]

        self.assertTrue(
            add_cohort_to_comparison(self.connection, self.female["cohort_id"])
        )
        self.assertTrue(
            add_cohort_to_comparison(self.connection, self.female["cohort_id"])
        )

        pool = list_comparison_cohorts(self.connection)
        self.assertEqual([item["cohort_id"] for item in pool], [self.female["cohort_id"]])
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM cohorts").fetchone()[0],
            cohort_count,
        )
        self.assertFalse(add_cohort_to_comparison(self.connection, "missing"))

    def test_rule_comparison_persists_common_scenario_and_versions(self) -> None:
        comparison = run_cohort_comparison(
            self.connection,
            "Gender comparison",
            [self.female["cohort_id"], self.male["cohort_id"]],
            "测试一个月费29元并提供7天试用的AI效率产品",
        )
        stored = get_cohort_comparison(
            self.connection, comparison["comparison_id"]
        )
        self.assertIsNotNone(stored)
        self.assertEqual(len(comparison["cohorts"]), 2)
        self.assertEqual(len(comparison["simulation_ids"]), 2)
        self.assertTrue(comparison["compatibility"]["is_comparable"])
        self.assertTrue(comparison["compatibility"]["same_scenario"])
        self.assertEqual(
            {item["final_source"] for item in comparison["cohorts"]},
            {"rule_calibrated"},
        )
        self.assertEqual(len(comparison["pairwise_differences"]), 1)
        self.assertEqual(len(comparison["rankings"]["adoption"]), 2)

    def test_overlap_detection_distinguishes_disjoint_and_nested_cohorts(self) -> None:
        self.assertFalse(
            comparison_filters_may_overlap(
                self.female["filters"], self.male["filters"]
            )
        )
        self.assertTrue(
            comparison_filters_may_overlap(
                self.female["filters"], self.all_people["filters"]
            )
        )
        comparison = run_cohort_comparison(
            self.connection,
            "Overlap QA",
            [self.female["cohort_id"], self.all_people["cohort_id"]],
            "免费AI产品",
        )
        self.assertTrue(comparison["overlap"]["may_overlap"])
        self.assertFalse(comparison["overlap"]["population_total_is_additive"])

    def test_refresh_switches_to_persisted_hybrid_prediction(self) -> None:
        comparison = run_cohort_comparison(
            self.connection,
            "Hybrid QA",
            [self.female["cohort_id"], self.male["cohort_id"]],
            "AI会员产品",
        )
        first_simulation = comparison["simulation_ids"][0]
        row = self.connection.execute(
            "SELECT result_json FROM simulation_runs WHERE simulation_id = ?",
            (first_simulation,),
        ).fetchone()
        import json

        result = json.loads(row["result_json"])
        result["llm_agent_simulation"] = {
            "requested_sample_size": 8,
            "actual_sample_size": 8,
            "llm_success_count": 8,
            "llm_probability": 0.71,
            "hybrid_probability": 0.66,
            "weighted_confidence": 0.72,
            "convergence": {"is_converged": True},
        }
        self.connection.execute(
            "UPDATE simulation_runs SET result_json = ? WHERE simulation_id = ?",
            (json.dumps(result), first_simulation),
        )
        self.connection.commit()
        refreshed = refresh_cohort_comparison(
            self.connection, comparison["comparison_id"]
        )
        first = refreshed["cohorts"][0]
        self.assertEqual(first["final_source"], "llm_hybrid")
        self.assertEqual(first["llm_probability"], 0.71)
        self.assertEqual(first["final_probability"], 0.66)

    def test_report_contains_unified_results_and_non_additivity_warning(self) -> None:
        comparison = run_cohort_comparison(
            self.connection,
            "Report QA",
            [self.female["cohort_id"], self.male["cohort_id"]],
            "月费10元会员产品",
        )
        report = generate_comparison_report(
            self.connection, comparison["comparison_id"]
        )
        markdown = report["report_markdown"]
        self.assertIn("Female cohort", markdown)
        self.assertIn("Male cohort", markdown)
        self.assertIn("Rule", markdown)
        self.assertIn("LLM", markdown)
        self.assertIn("must not be summed", markdown)
        self.assertIn("planning heuristic", markdown)

    def test_analysis_returns_trait_and_factor_deltas(self) -> None:
        comparison = run_cohort_comparison(
            self.connection,
            "Delta QA",
            [self.female["cohort_id"], self.male["cohort_id"]],
            "高隐私要求的AI产品",
        )
        pair = comparison["pairwise_differences"][0]
        self.assertIn("privacy_concern", pair["trait_deltas"])
        self.assertIn("隐私阻力", pair["factor_deltas"])
        self.assertIn("priority", comparison["rankings"])


if __name__ == "__main__":
    unittest.main()
