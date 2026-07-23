import unittest

from population_db import analyze_scenario_text, calculate_scenario_score


class FinancialPromotionScenarioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.traits = {
            "innovation_adoption": 0.55,
            "price_sensitivity": 0.65,
            "privacy_concern": 0.50,
            "risk_aversion": 0.70,
            "trust_need": 0.68,
            "social_influence": 0.50,
        }

    def test_introductory_price_is_separate_from_long_term_price(self) -> None:
        profile = analyze_scenario_text(
            "测试会员产品，正常月费29元，新用户首月9.9元，之后每月29元，7天无理由退款"
        )

        self.assertEqual(profile["introductory_price_amount"], 9.9)
        self.assertEqual(profile["regular_monthly_price"], 29.0)
        self.assertEqual(profile["effective_first_year_monthly_price"], 27.41)
        self.assertEqual(profile["initial_price_intensity"], 0.2)
        self.assertEqual(profile["long_term_price_intensity"], 0.45)
        self.assertEqual(profile["price_intensity"], 0.45)
        self.assertIn("introductory_price", profile["promotion_types"])
        self.assertIn("refund_guarantee", profile["promotion_types"])

    def test_percentage_discount_uses_duration_and_regular_price(self) -> None:
        profile = analyze_scenario_text(
            "测试订阅产品，正常月费60元，前三个月五折，之后每月60元"
        )

        self.assertEqual(profile["discount_rate"], 0.5)
        self.assertEqual(profile["promotion_duration_months"], 3.0)
        self.assertEqual(profile["introductory_price_amount"], 30.0)
        self.assertEqual(profile["regular_monthly_price"], 60.0)
        self.assertEqual(profile["effective_first_year_monthly_price"], 52.5)

    def test_promotion_raises_entry_appeal_without_erasing_long_term_pressure(self) -> None:
        regular = analyze_scenario_text("测试一个正常月费29元的会员产品")
        promoted = analyze_scenario_text(
            "测试一个正常月费29元的会员产品，新用户首月9.9元，之后每月29元"
        )

        regular_score = calculate_scenario_score(self.traits, regular, 0.40)
        promoted_score = calculate_scenario_score(self.traits, promoted, 0.40)

        self.assertEqual(regular["price_intensity"], promoted["price_intensity"])
        self.assertGreater(
            promoted_score["adoption_probability"],
            regular_score["adoption_probability"],
        )

    def test_financial_market_context_is_structured(self) -> None:
        profile = analyze_scenario_text(
            "测试一款持牌且银行托管的高波动非保本理财产品，"
            "预期年化收益率8%，锁定期6个月，使用3倍杠杆"
        )

        self.assertTrue(profile["financial_context_active"])
        self.assertEqual(profile["financial_product_type"], "investment")
        self.assertEqual(
            profile["financial_context_scope"], "financial_product"
        )
        self.assertEqual(profile["expected_annual_return_pct"], 8.0)
        self.assertFalse(profile["principal_protection"])
        self.assertEqual(profile["financial_market_risk"], 0.85)
        self.assertEqual(profile["liquidity_constraint"], 0.8)
        self.assertEqual(profile["leverage_intensity"], 0.5)
        self.assertGreaterEqual(profile["financial_assurance"], 0.6)

    def test_financial_management_app_is_not_treated_as_investment_product(self) -> None:
        profile = analyze_scenario_text(
            "测试一款AI个人财务管理App，读取银行卡账单和消费记录，"
            "生成预算、识别异常支出并提供储蓄建议，但不会执行转账或投资操作"
        )

        self.assertTrue(profile["financial_context_active"])
        self.assertEqual(
            profile["financial_product_type"], "financial_management"
        )
        self.assertEqual(
            profile["financial_context_scope"], "financial_management_tool"
        )
        self.assertEqual(profile["financial_market_risk"], 0.0)
        self.assertEqual(profile["liquidity_constraint"], 0.0)

    def test_safer_financial_terms_raise_acceptance_for_risk_averse_agents(self) -> None:
        risky = analyze_scenario_text(
            "测试一款非保本高风险理财产品，锁定期12个月，使用3倍杠杆"
        )
        safer = analyze_scenario_text(
            "测试一款持牌、受监管、银行托管、本金保障、低风险、高流动性的理财产品"
        )

        risky_score = calculate_scenario_score(self.traits, risky, 0.40)
        safer_score = calculate_scenario_score(self.traits, safer, 0.40)

        self.assertGreater(
            safer_score["adoption_probability"],
            risky_score["adoption_probability"],
        )
        self.assertIn("financial_market_risk", risky_score["risk_flags"])
        self.assertIn("financial_assurance", safer_score["risk_flags"])

    def test_stated_return_is_context_not_a_guaranteed_score_boost(self) -> None:
        low_claim = analyze_scenario_text("测试一款理财产品，预期年化收益率3%")
        high_claim = analyze_scenario_text("测试一款理财产品，预期年化收益率15%")

        low_score = calculate_scenario_score(self.traits, low_claim, 0.40)
        high_score = calculate_scenario_score(self.traits, high_claim, 0.40)

        self.assertEqual(low_claim["expected_annual_return_pct"], 3.0)
        self.assertEqual(high_claim["expected_annual_return_pct"], 15.0)
        self.assertEqual(
            low_score["adoption_probability"],
            high_score["adoption_probability"],
        )


if __name__ == "__main__":
    unittest.main()
