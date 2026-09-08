import unittest
from copy import deepcopy

from study_comparison import build_comparison
from study_report import render_study_report
from tests.test_study_comparison import ComparisonTests


class StudyReportTests(unittest.TestCase):
    def fixture(self):
        cells, tasks = ComparisonTests().fixture()
        for c in cells:
            c['scenario_snapshot'] = {'definition': {}, 'raw_text': '测试产品'}
        return {'exported_at':'2026-09-08', 'study': {'name':'测试研究', 'current_version': {
            'study_version_id':'v2', 'cells':cells, 'outcome_stage':'purchase',
            'research_question':'价格比较', 'hypothesis':'待验证'}}, 'run_details': [{
                'study_version_id':'v2','created_at':'2026-09-08','study_run_id':'run2', 'status':'completed',
                'comparison':build_comparison(cells,tasks,'purchase')}]}

    def test_sections_evidence_portability_and_no_mutation(self):
        package = self.fixture()
        before = deepcopy(package)
        report = render_study_report(package)
        for text in ['Executive Summary','研究问题','目标人群','产品方案','比较矩阵','决策建议','限制',
                     '合成探索结果','+10.0 个百分点','href="#evidence-2"','@media print','charset="utf-8"']:
            self.assertIn(text,report)
        self.assertNotIn('<script',report)
        self.assertIn('h2,h3,dt{break-after:avoid}', report)
        self.assertIn('counter(pages)', report)
        self.assertNotIn('https://',report)
        self.assertEqual(package,before)

    def test_html_escape_all_untrusted_sections(self):
        p = self.fixture()
        attack = '<img src=x onerror="alert(1)">'
        p['study']['name'] = attack
        p['study']['current_version']['research_question'] = attack
        p['study']['current_version']['cells'][0]['scenario_snapshot']['raw_text'] = attack
        p['run_details'][0]['comparison']['rows'][0]['cohort_name'] = attack
        report = render_study_report(p)
        self.assertNotIn('<img',report)
        self.assertIn('&lt;img',report)

    def test_old_version_not_used_and_missing_stays_unknown(self):
        p = self.fixture()
        p['run_details'][0]['study_version_id'] = 'v1'
        report = render_study_report(p)
        self.assertIn('尚无当前版本运行',report)
        self.assertNotIn('+10.0 个百分点',report)
        p = self.fixture()
        row = p['run_details'][0]['comparison']['rows'][1]
        row.update(primary_probability=None,absolute_difference=None,relative_change=None,
                   status='unknown',failed_repeats=1,failures=[{'message':'失败原因'}])
        report = render_study_report(p)
        self.assertIn('比较证据不完整',report)
        self.assertIn('失败原因',report)

    def test_negative_change_is_not_called_improvement(self):
        p = self.fixture()
        p['study']['current_version']['outcome_stage'] = 'churn'
        report = render_study_report(p)
        self.assertIn('流失率上升需要警惕',report)
        self.assertNotIn('优胜方案为',report)
