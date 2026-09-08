import asyncio
import unittest
import json

from tests.test_behavior_journey_api import BehaviorJourneyApiTests
from main import execute_study_run
from population_db import analyze_scenario_text
from population_db import get_active_trait_calibration, get_active_population_base, get_active_joint_trait_model
from scenario_builder import build_scenario_definition, create_scenario
from study_builder import create_study, confirm_study, create_study_run, get_study_run, export_study_package


class StudyComparisonIntegrationTests(unittest.TestCase):
    setUp = BehaviorJourneyApiTests.setUp
    tearDown = BehaviorJourneyApiTests.tearDown
    def test_cross_category_rule_matrix_and_repeatability(self):
        c = self.connection_factory()
        self.addCleanup(c.close)
        row = c.execute("SELECT result_json FROM cohorts WHERE cohort_id='cohort-journey-api'").fetchone()
        result = json.loads(row[0])
        result.update(trait_calibration=get_active_trait_calibration(c),
                      population_basis=get_active_population_base(c), joint_trait_model=get_active_joint_trait_model(c))
        c.execute("UPDATE cohorts SET result_json=?", (json.dumps(result),))
        c.execute("""INSERT INTO cohorts (cohort_id,name,description,filters_json,result_json,matched_agents,total_weight,created_at)
                  SELECT 'cohort-second', '第二验收人群', description,
                  filters_json, result_json, matched_agents, total_weight, created_at
                  FROM cohorts WHERE cohort_id='cohort-journey-api'""")
        c.commit()
        for kind in ('订阅服务', '实体商品', '生活服务'):
            refs = []
            for price in (29, 35):
                text = f'产品类型：{kind}；产品名称：隔离验收产品；价格{price}元；价值主张：节省时间。'
                scenario = create_scenario(c, name=f'隔离-{kind}-{price}', raw_text=text,
                                          definition=build_scenario_definition(text, analyze_scenario_text(text)), status='confirmed')
                refs.append({'scenario_id': scenario['scenario_id'], 'scenario_version_id': scenario['current_version']['scenario_version_id']})
            study = create_study(c, name=f'隔离-{kind}', description='', project_id='stage16-test', protocol={
                'study_type':'synthetic_exploratory', 'research_question':'比较价格方案', 'outcome_stage':'purchase',
                'cohort_ids':['cohort-journey-api','cohort-second'], 'scenario_refs':refs,
                'model_types':['rule'], 'model_names':[], 'sample_size':2, 'repeats':1, 'random_seed':'stage16-fixed',
            })
            confirm_study(c, study['study_id'])
            results = []
            for _ in range(2):
                run = create_study_run(c, study['study_id'])
                asyncio.run(execute_study_run(run['study_run_id']))
                detail = get_study_run(c, run['study_run_id'])
                self.assertEqual(detail['status'], 'completed', detail)
                rows = detail['comparison']['rows']
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(r['primary_probability'] is not None for r in rows))
                results.append([r['primary_probability'] for r in rows])
            self.assertEqual(*results)
            exported = export_study_package(c, study['study_id'])
            self.assertEqual(len(exported['run_details'][-1]['comparison']['rows']), 4)
            report = self.client.get(f'/studies/{study["study_id"]}/report.html')
            self.assertEqual(report.status_code, 200)
            self.assertIn('attachment', report.headers['content-disposition'])
            self.assertIn('text/html', report.headers['content-type'])
            self.assertIn('合成探索结果', report.text)
            self.assertIn('default-src', report.headers['content-security-policy'])
