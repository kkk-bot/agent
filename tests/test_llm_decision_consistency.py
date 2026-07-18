import unittest

from population_db import (
    calculate_quality_gated_blend,
    classify_adoption_probability,
    detect_reason_trait_direction_warnings,
    normalize_factor_attributions,
    normalize_llm_agent_simulation_result,
    normalize_llm_decision_record,
)


class LlmDecisionConsistencyTests(unittest.TestCase):
    def test_probability_thresholds_are_shared_by_all_decision_layers(self) -> None:
        self.assertEqual(classify_adoption_probability(0.549), "uncertain")
        self.assertEqual(classify_adoption_probability(0.55), "adopt")
        self.assertEqual(classify_adoption_probability(0.45), "uncertain")
        self.assertEqual(classify_adoption_probability(0.449), "reject")

    def test_conflicting_raw_label_uses_hybrid_final_decision(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-qa",
                "represented_weight": 100.0,
                "deterministic_probability": 0.408,
                "llm_probability": 0.2,
                "hybrid_probability": 0.314,
                "decision": "adopt",
                "confidence": 0.8,
                "traits": {
                    "price_sensitivity": 0.569,
                    "risk_aversion": 0.455,
                    "privacy_concern": 0.634,
                    "innovation_adoption": 0.564,
                },
                "reason": (
                    "风险厌恶程度较高，为0.455；"
                    "价格敏感性较低，为0.569。"
                ),
                "raw_response": {"decision": "adopt"},
            }
        )

        self.assertEqual(decision["rule_decision"], "reject")
        self.assertEqual(decision["llm_decision"], "reject")
        self.assertEqual(decision["llm_raw_decision"], "adopt")
        self.assertEqual(decision["final_decision"], "reject")
        self.assertEqual(decision["decision"], "reject")
        self.assertEqual(
            decision["decision_consistency"], "probability_label_mismatch"
        )
        self.assertIn("LLM 20.0%", decision["decision_warning"])
        self.assertIn("LLM 权重已降至 10.8%", decision["decision_warning"])
        self.assertIn("Hybrid 38.6%", decision["decision_warning"])
        self.assertEqual(len(decision["reason_warnings"]), 2)
        self.assertEqual(decision["llm_reported_confidence"], 0.8)
        self.assertEqual(decision["confidence"], 0.347)
        self.assertEqual(decision["blend_llm_weight"], 0.108)
        self.assertEqual(decision["blend_rule_weight"], 0.892)
        self.assertEqual(decision["hybrid_probability"], 0.386)
        self.assertIn("Hybrid 38.6%", decision["final_reason"])

    def test_quality_gated_blend_preserves_clean_and_removes_fallback(self) -> None:
        clean = calculate_quality_gated_blend("ok", "consistent", 0, 0)
        warning = calculate_quality_gated_blend("ok", "consistent", 1, 0)
        fallback = calculate_quality_gated_blend(
            "fallback", "consistent", 0, 0
        )

        self.assertEqual(clean["llm_weight"], 0.45)
        self.assertEqual(warning["llm_weight"], 0.255)
        self.assertEqual(fallback["llm_weight"], 0.0)

    def test_reason_direction_check_does_not_cross_trait_clauses(self) -> None:
        warnings = detect_reason_trait_direction_warnings(
            {
                "risk_aversion": 0.279,
                "price_sensitivity": 0.409,
            },
            "风险厌恶程度较低且价格敏感性较高。",
        )

        self.assertEqual(
            warnings,
            ["价格敏感度的文字方向与数值 0.409 不一致。"],
        )

    def test_reason_direction_check_ignores_outcome_direction(self) -> None:
        warnings = detect_reason_trait_direction_warnings(
            {
                "price_sensitivity": 0.737,
                "privacy_concern": 0.629,
            },
            "高价格敏感性和高隐私关注导致了较低的采用意愿。",
        )

        self.assertEqual(warnings, [])

    def test_driver_barrier_labels_are_moved_to_the_correct_side(self) -> None:
        drivers, barriers, corrections = normalize_factor_attributions(
            {
                "risk_aversion": 0.336,
                "price_sensitivity": 0.737,
                "privacy_concern": 0.629,
            },
            ["high_price_sensitivity", "high_privacy_concern"],
            ["low_risk_aversion", "affordable_price", "free_trial"],
        )

        self.assertEqual(
            drivers,
            ["low_risk_aversion", "affordable_price", "free_trial"],
        )
        self.assertEqual(
            barriers,
            ["high_price_sensitivity", "high_privacy_concern"],
        )
        self.assertEqual(len(corrections), 5)

    def test_suffix_factor_alias_is_validated_against_trait_value(self) -> None:
        drivers, barriers, corrections = normalize_factor_attributions(
            {
                "innovation_adoption": 0.496,
                "price_sensitivity": 0.737,
                "privacy_concern": 0.589,
                "social_influence": 0.396,
            },
            ["innovation_adoption_high"],
            [],
        )

        self.assertEqual(drivers, [])
        self.assertEqual(
            barriers,
            [
                "high_price_sensitivity",
                "low_social_influence",
                "high_privacy_concern",
            ],
        )
        self.assertTrue(
            any(
                item["to"] == "excluded_trait_level_mismatch"
                for item in corrections
            )
        )

    def test_invalid_factor_is_exposed_as_quality_warning(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-6",
                "deterministic_probability": 0.428,
                "llm_probability": 0.42,
                "hybrid_probability": 0.424,
                "decision": "adopt",
                "confidence": 0.8,
                "traits": {
                    "innovation_adoption": 0.496,
                    "price_sensitivity": 0.737,
                    "privacy_concern": 0.589,
                    "social_influence": 0.396,
                },
                "drivers": ["innovation_adoption_high"],
                "barriers": [],
                "reason": "创新接受度较高，所以愿意采用。",
            }
        )

        self.assertEqual(decision["drivers"], [])
        self.assertIn("high_price_sensitivity", decision["barriers"])
        self.assertEqual(len(decision["factor_warnings"]), 1)
        self.assertEqual(decision["confidence"], 0.347)

    def test_scenario_mismatched_factors_are_removed_and_reason_is_flagged(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-finance-context",
                "deterministic_probability": 0.41,
                "llm_probability": 0.42,
                "decision": "reject",
                "confidence": 0.8,
                "traits": {
                    "price_sensitivity": 0.67,
                    "privacy_concern": 0.62,
                    "risk_aversion": 0.58,
                },
                "drivers": ["free_trial"],
                "barriers": ["high_privacy_concern"],
                "reason": "该Agent价格敏感度较高，因此更谨慎。",
                "scenario_profile": {
                    "trial_available": False,
                    "promotion_strength": 0.4,
                    "introductory_price_amount": 9.9,
                    "regular_monthly_price": 29.0,
                    "promotion_types": ["introductory_price", "refund_guarantee"],
                    "refund_guarantee_days": 7.0,
                    "privacy_intensity": 0.0,
                    "financial_context_active": True,
                    "financial_market_risk": 0.85,
                    "liquidity_constraint": 0.8,
                    "leverage_intensity": 0.0,
                    "financial_assurance": 0.67,
                },
            }
        )

        self.assertNotIn("free_trial", decision["drivers"])
        self.assertNotIn("high_privacy_concern", decision["barriers"])
        self.assertEqual(len(decision["factor_warnings"]), 2)
        self.assertTrue(
            any("金融场景理由" in warning for warning in decision["reason_warnings"])
        )
        self.assertTrue(
            any("促销场景理由" in warning for warning in decision["reason_warnings"])
        )

    def test_financial_and_promotion_evidence_passes_scenario_reason_check(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-finance-evidence",
                "deterministic_probability": 0.41,
                "llm_probability": 0.42,
                "decision": "reject",
                "confidence": 0.8,
                "traits": {"risk_aversion": 0.58, "price_sensitivity": 0.67},
                "drivers": ["refund_guarantee", "financial_assurance"],
                "barriers": ["financial_market_risk", "liquidity_constraint"],
                "reason": (
                    "风险规避0.58会放大高波动和6个月锁定期的阻力；"
                    "持牌银行托管与7天退款缓解信任门槛，首月9.9元后恢复29元。"
                ),
                "scenario_profile": {
                    "trial_available": False,
                    "promotion_strength": 0.4,
                    "introductory_price_amount": 9.9,
                    "regular_monthly_price": 29.0,
                    "promotion_types": ["introductory_price", "refund_guarantee"],
                    "refund_guarantee_days": 7.0,
                    "privacy_intensity": 0.0,
                    "financial_context_active": True,
                    "financial_market_risk": 0.85,
                    "liquidity_constraint": 0.8,
                    "leverage_intensity": 0.0,
                    "financial_assurance": 0.67,
                },
            }
        )

        self.assertEqual(decision["reason_warnings"], [])
        self.assertEqual(decision["factor_warnings"], [])
        self.assertIn("refund_guarantee", decision["drivers"])
        self.assertIn("financial_market_risk", decision["barriers"])

    def test_run_level_rule_copy_is_flagged_and_penalized(self) -> None:
        decisions = [
            {
                "agent_id": f"agent-{index}",
                "represented_weight": 1.0,
                "deterministic_probability": 0.5,
                "llm_probability": 0.5,
                "hybrid_probability": 0.5,
                "decision": "uncertain",
                "confidence": 1.0,
                "traits": {},
                "reason": "中性判断。",
                "raw_response": {"decision": "uncertain"},
            }
            for index in range(3)
        ]

        result = normalize_llm_agent_simulation_result(
            {"completed_decisions": 3, "decisions": decisions}
        )

        self.assertEqual(result["rule_llm_identical_count"], 3)
        self.assertEqual(result["rule_llm_identical_rate"], 1.0)
        self.assertEqual(result["llm_signal_quality"], "non_independent_rule_copy")
        self.assertEqual(result["llm_output_quality"], "clean")
        self.assertIsNotNone(result["independence_warning"])
        self.assertEqual(result["weighted_confidence"], 0.7)
        self.assertTrue(
            all(item["independence_penalty"] == 0.7 for item in result["decisions"])
        )

    def test_output_quality_requires_review_when_most_labels_conflict(self) -> None:
        decisions = [
            {
                "agent_id": f"agent-quality-{index}",
                "represented_weight": 1.0,
                "deterministic_probability": 0.5,
                "llm_probability": 0.4,
                "hybrid_probability": 0.455,
                "decision": "adopt",
                "confidence": 0.8,
                "traits": {},
                "reason": "中性判断。",
                "status": "ok",
            }
            for index in range(3)
        ]

        result = normalize_llm_agent_simulation_result(
            {"completed_decisions": 3, "decisions": decisions}
        )

        self.assertEqual(result["llm_output_quality"], "review_required")
        self.assertEqual(result["llm_output_quality_issue_count"], 3)
        self.assertEqual(result["llm_output_quality_issue_rate"], 1.0)
        self.assertIsNotNone(result["output_quality_warning"])

    def test_fallback_is_excluded_from_rule_llm_copy_check(self) -> None:
        decision = {
            "agent_id": "agent-fallback",
            "represented_weight": 1.0,
            "deterministic_probability": 0.5,
            "llm_probability": 0.5,
            "hybrid_probability": 0.5,
            "decision": "uncertain",
            "confidence": 0.4,
            "traits": {},
            "reason": "规则回退。",
            "status": "fallback",
        }

        result = normalize_llm_agent_simulation_result(
            {"completed_decisions": 1, "decisions": [decision]}
        )

        self.assertEqual(result["rule_llm_identical_count"], 0)
        self.assertEqual(result["rule_llm_compared_count"], 0)
        self.assertEqual(result["llm_output_quality"], "unavailable")

if __name__ == "__main__":
    unittest.main()
