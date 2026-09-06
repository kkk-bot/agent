import sqlite3
import unittest
from copy import deepcopy

from consumer_product import normalize_consumer_product, parse_consumer_product
from population_db import analyze_scenario_text, init_database
from scenario_builder import (
    build_scenario_definition, normalize_scenario_definition, scenario_definition_to_profile,
    create_scenario, update_scenario, get_scenario, ScenarioValidationError,
)


class ConsumerProductTests(unittest.TestCase):
    def parse(self, text):
        return build_scenario_definition(text, analyze_scenario_text(text))

    def test_cross_category_and_unknown_factors(self):
        for label, kind in [('订阅服务','subscription'),('实体商品','physical'),('生活服务','service')]:
            with self.subTest(kind=kind):
                d = self.parse(f'产品类型：{label}；产品名称：测试产品；价值主张：减少整理时间；价格99元；售后：一年保修。')
                c = d['consumer_product']
                self.assertEqual(c['type'], kind)
                self.assertEqual(c['name'], '测试产品')
                self.assertEqual(c['factors']['after_sales']['detail'], '一年保修')
                self.assertEqual(c['factors']['data_authorization']['state'], 'unknown')
                p = scenario_definition_to_profile(d)
                self.assertEqual(p['consumer_factors_use'], 'descriptive_only_no_additional_rule_coefficients')
                self.assertFalse(p['financial_context_active'])

    def test_factor_validation_and_no_invented_score(self):
        d = self.parse('家用收纳架，价格99元。')
        original = scenario_definition_to_profile(d)
        changed = deepcopy(d)
        changed['consumer_product']['factors']['durability'] = {'state':'declared','detail':'五年质保'}
        profile = scenario_definition_to_profile(changed)
        for key in original:
            if key != 'consumer_product':
                self.assertEqual(original[key], profile[key], key)
        changed['consumer_product']['factors']['durability']['detail'] = ''
        with self.assertRaises(ScenarioValidationError):
            normalize_scenario_definition(changed)
        with self.assertRaises(ValueError):
            normalize_consumer_product({'type':'invented'})

    def test_behavior_not_applicable_and_unknown_are_distinct(self):
        d = self.parse('产品类型：实体商品；产品名称：收纳架。')
        d['target_behavior']['stage'] = 'renewal'
        self.assertEqual(normalize_scenario_definition(d)['consumer_product']['behaviors']['renewal']['state'], 'unknown')
        d['consumer_product']['behaviors']['renewal'] = {'state':'not_applicable','detail':'一次性商品'}
        with self.assertRaises(ScenarioValidationError):
            normalize_scenario_definition(d)

    def test_old_definition_and_stored_version_unchanged(self):
        connection = sqlite3.connect(':memory:')
        connection.row_factory = sqlite3.Row
        self.addCleanup(connection.close)
        init_database(connection)
        old = self.parse('购买价格99元的家用收纳架。')
        old.pop('consumer_product')
        original = deepcopy(old)
        self.assertNotIn('consumer_product', normalize_scenario_definition(old))
        self.assertEqual(old, original)
        saved = create_scenario(connection, name='历史场景', raw_text=old['raw_text'], definition=old)
        before = connection.execute('SELECT scenario_version_id, definition_json FROM scenario_versions').fetchall()
        updated = deepcopy(old)
        updated['consumer_product'] = parse_consumer_product('产品类型：实体商品；产品名称：收纳架。')
        update_scenario(connection, saved['scenario_id'], name='新版场景', raw_text=old['raw_text'], definition=updated, status='confirmed')
        for row in before:
            self.assertEqual(connection.execute('SELECT definition_json FROM scenario_versions WHERE scenario_version_id=?',(row['scenario_version_id'],)).fetchone()[0],row['definition_json'])
        self.assertEqual(get_scenario(connection,saved['scenario_id'])['current_version']['definition']['consumer_product']['type'], 'physical')


if __name__ == '__main__':
    unittest.main()
