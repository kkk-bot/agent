import unittest
from copy import deepcopy

from study_comparison import build_comparison
from main import _study_result_summary


class ComparisonTests(unittest.TestCase):
    def fixture(self):
        cells, tasks = [], []
        for cohort in ('a', 'b'):
            for scenario, p in [('base', .2), ('experiment', .3)]:
                key = cohort + scenario
                cells.append(dict(study_cell_id=key, cohort_id=cohort, cohort_name=cohort,
                                  scenario_version_id=scenario, scenario_name=scenario,
                                  execution_mode='rule', model_name=None, repeats=1,
                                  cohort_snapshot={'total_weight': 100}, scenario_snapshot={}))
                tasks.append(dict(study_cell_id=key, study_run_cell_id=key, status='completed',
                                  result={'primary_probability': p}))
        return cells, tasks

    def test_two_by_two_and_reproducible_no_mutation(self):
        cells, tasks = self.fixture()
        before = deepcopy((cells, tasks))
        result = build_comparison(cells, tasks, 'purchase')
        self.assertEqual(len(result['rows']), 4)
        for row in result['rows'][1::2]:
            self.assertAlmostEqual(row['absolute_difference'], .1)
            self.assertAlmostEqual(row['relative_change'], .5)
            self.assertEqual(row['covered_weight'], 100)
        self.assertEqual(result, build_comparison(cells, tasks, 'purchase'))
        self.assertEqual(before, (cells, tasks))

    def test_invalid_missing_failed_zero(self):
        for invalid in [None, float('nan'), float('inf'), True, -1, 2, '0.2']:
            cells, tasks = self.fixture()
            tasks[0]['result']['primary_probability'] = invalid
            result = build_comparison(cells, tasks, 'purchase')['rows']
            self.assertIsNone(result[0]['primary_probability'])
            self.assertIsNone(result[1]['absolute_difference'])
        cells, tasks = self.fixture()
        tasks[0]['result']['primary_probability'] = 0
        rows = build_comparison(cells, tasks, 'purchase')['rows']
        self.assertEqual(rows[1]['absolute_difference'], .3)
        self.assertIsNone(rows[1]['relative_change'])
        tasks[1]['status'] = 'failed'
        rows = build_comparison(cells, tasks[:2], 'purchase')['rows']
        self.assertEqual(rows[1]['failed_repeats'], 1)
        self.assertIsNone(rows[1]['primary_probability'])
        self.assertIsNone(rows[2]['primary_probability'])

    def test_incomplete_repeats_and_not_applicable(self):
        cells, tasks = self.fixture()
        cells[0]['repeats'] = 2
        cells[1]['scenario_snapshot'] = {'definition': {'consumer_product': {'behaviors': {'purchase': {'state': 'not_applicable'}}}}}
        rows = build_comparison(cells, tasks, 'purchase')['rows']
        self.assertEqual(rows[0]['coverage_fraction'], .5)
        self.assertIsNone(rows[0]['primary_probability'])
        self.assertIsNone(rows[0]['covered_weight'])
        self.assertIsNone(rows[1]['primary_probability'])

    def test_llm_missing_stage_does_not_use_rule_or_zero(self):
        payload = {'behavior_journey': {'stage_results': [{'stage':'awareness','rule_conditional_probability': .9}]}}
        self.assertIsNone(_study_result_summary(payload, execution_mode='llm', outcome_stage='awareness')[2]['primary_probability'])
        payload['behavior_journey']['stage_results'] = [{'stage': 'churn'}]
        self.assertIsNone(_study_result_summary(payload, execution_mode='llm', outcome_stage='churn')[2]['primary_probability'])
