import unittest

from population_db import (
    LLM_RESIDUAL_BLEND_VERSION,
    apply_llm_residual,
    build_reason_quality_requirements,
    calculate_quality_gated_blend,
    classify_adoption_probability,
    detect_stance_factor_warnings,
    detect_reason_scenario_context_warnings,
    detect_reason_agent_evidence_warnings,
    detect_reason_structure_warnings,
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
            decision["decision_consistency"], "raw_label_ignored"
        )
        self.assertIn("LLM 20.0%", decision["decision_warning"])
        self.assertIn("原始标签不参与权重或最终决策", decision["decision_warning"])
        self.assertEqual(len(decision["reason_warnings"]), 2)
        self.assertEqual(decision["llm_reported_confidence"], 0.8)
        self.assertEqual(decision["confidence"], 0.578)
        self.assertEqual(decision["blend_llm_weight"], 0.217)
        self.assertEqual(decision["blend_rule_weight"], 0.783)
        self.assertEqual(decision["hybrid_probability"], 0.363)
        self.assertIn("Hybrid 36.3%", decision["final_reason"])
        self.assertEqual(
            decision["blend_version"],
            "quality_gated_blend_v2_probability_source",
        )

    def test_raw_label_conflict_does_not_reduce_clean_llm_weight(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-label-audit",
                "deterministic_probability": 0.4,
                "llm_probability": 0.42,
                "llm_raw_decision": "uncertain",
                "confidence": 0.8,
                "traits": {},
                "reason": "中性判断。",
                "status": "ok",
            }
        )

        self.assertEqual(decision["llm_decision"], "reject")
        self.assertEqual(decision["decision_consistency"], "raw_label_ignored")
        self.assertEqual(decision["blend_llm_weight"], 0.45)
        self.assertEqual(decision["confidence"], 0.8)

    def test_missing_raw_label_uses_probability_without_quality_penalty(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-probability-only",
                "deterministic_probability": 0.4,
                "llm_probability": 0.56,
                "llm_raw_decision": "",
                "confidence": 0.8,
                "traits": {},
                "reason": "中性判断。",
                "status": "ok",
            }
        )

        self.assertEqual(decision["llm_raw_decision"], "missing")
        self.assertEqual(decision["llm_decision"], "adopt")
        self.assertEqual(
            decision["decision_consistency"], "probability_derived"
        )
        self.assertEqual(decision["blend_llm_weight"], 0.45)
        self.assertEqual(decision["confidence"], 0.8)
        self.assertEqual(decision["decision_warning"], "")

    def test_quality_gated_blend_preserves_clean_and_removes_fallback(self) -> None:
        clean = calculate_quality_gated_blend("ok", "consistent", 0, 0)
        warning = calculate_quality_gated_blend("ok", "consistent", 1, 0)
        fallback = calculate_quality_gated_blend(
            "fallback", "consistent", 0, 0
        )

        self.assertEqual(clean["llm_weight"], 0.45)
        self.assertEqual(warning["llm_weight"], 0.255)
        self.assertEqual(fallback["llm_weight"], 0.0)

    def test_baseline_residual_is_bounded_and_quality_weighted(self) -> None:
        full_residual = apply_llm_residual(0.471, -1, 1.0)
        weighted_residual = apply_llm_residual(0.471, -1, 0.45)

        self.assertEqual(full_residual, 0.386)
        self.assertEqual(weighted_residual, 0.432)
        self.assertGreater(weighted_residual, full_residual)

    def test_residual_decision_uses_stance_instead_of_absolute_probability(self) -> None:
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-residual",
                "deterministic_probability": 0.471,
                "llm_adjustment_level": -1,
                "llm_stance": "negative",
                "confidence": 0.8,
                "traits": {
                    "innovation_adoption": 0.68,
                    "privacy_concern": 0.58,
                },
                "drivers": ["high_innovation_adoption"],
                "barriers": ["high_privacy_concern"],
                "reason": (
                    "创新接受度0.68支持尝试，但隐私担忧0.58形成数据授权阻力。"
                ),
                "status": "ok",
            }
        )

        self.assertEqual(decision["blend_version"], LLM_RESIDUAL_BLEND_VERSION)
        self.assertEqual(decision["decision_consistency"], "stance_derived")
        self.assertEqual(decision["llm_probability"], 0.386)
        self.assertEqual(decision["hybrid_probability"], 0.432)
        self.assertEqual(decision["final_decision"], "reject")
        self.assertEqual(decision["coherence_warnings"], [])
        self.assertIn("LLM stance negative", decision["final_reason"])

    def test_stance_factor_mismatch_caps_llm_weight(self) -> None:
        self.assertTrue(
            detect_stance_factor_warnings(
                -2,
                ["high_innovation_adoption", "free_trial"],
                ["high_privacy_concern"],
            )
        )
        decision = normalize_llm_decision_record(
            {
                "agent_id": "agent-incoherent-residual",
                "deterministic_probability": 0.5,
                "llm_adjustment_level": -2,
                "confidence": 0.8,
                "traits": {},
                "drivers": ["high_innovation_adoption", "free_trial"],
                "barriers": ["high_privacy_concern"],
                "reason": "创新倾向与免费试用支持采用，但隐私仍形成阻力。",
                "status": "ok",
            }
        )

        self.assertEqual(decision["blend_quality"], "coherence_warning_reduced")
        self.assertEqual(decision["blend_llm_weight"], 0.1)
        self.assertEqual(decision["hybrid_probability"], 0.48)
        self.assertEqual(len(decision["coherence_warnings"]), 1)
        self.assertLess(decision["confidence"], 0.8)

    def test_missing_label_is_idempotent_after_normalization(self) -> None:
        first = normalize_llm_decision_record(
            {
                "agent_id": "agent-idempotent",
                "deterministic_probability": 0.5,
                "llm_adjustment_level": 0,
                "confidence": 0.8,
                "traits": {},
                "reason": "驱动与阻力大致平衡。",
                "status": "ok",
            }
        )
        second = normalize_llm_decision_record(first)

        self.assertEqual(second["llm_raw_decision"], "missing")
        self.assertEqual(second["decision_consistency"], "stance_derived")
        self.assertEqual(second["decision_warning"], "")
        self.assertEqual(second["hybrid_probability"], 0.5)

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

    def test_label_only_reason_is_flagged_but_short_sentence_is_allowed(self) -> None:
        self.assertEqual(
            detect_reason_structure_warnings(
                "agent_urban_total, trait_innovation_adoption_high"
            ),
            ["理由过短或仅包含标签，未形成可解释的自然语言判断。"],
        )
        self.assertEqual(detect_reason_structure_warnings("中性判断。"), [])

    def test_agent_reason_requires_two_named_trait_values_when_enabled(self) -> None:
        traits = {
            "innovation_adoption": 0.72,
            "price_sensitivity": 0.61,
            "privacy_concern": 0.66,
        }

        self.assertEqual(
            detect_reason_agent_evidence_warnings(
                traits,
                "创新接受度0.72提高尝试意愿，但隐私担忧0.66形成阻力。",
            ),
            [],
        )
        self.assertEqual(
            detect_reason_agent_evidence_warnings(
                traits,
                "创新程度较高且隐私值得关注。",
            ),
            ["理由未引用至少两个本 Agent 的具体 trait 名称与数值。"],
        )

    def test_financial_management_reason_uses_privacy_not_market_risk(self) -> None:
        profile = {
            "financial_context_active": True,
            "financial_product_type": "financial_management",
            "financial_context_scope": "financial_management_tool",
            "privacy_intensity": 0.81,
            "promotion_strength": 0.0,
        }
        traits = {"privacy_concern": 0.62, "trust_need": 0.58}

        requirements = build_reason_quality_requirements(profile, traits)
        warnings = detect_reason_scenario_context_warnings(
            profile,
            "隐私担忧0.62会放大银行卡账单授权带来的数据安全顾虑。",
            traits,
        )

        self.assertEqual(
            [item["code"] for item in requirements],
            ["financial_data_privacy"],
        )
        self.assertEqual(warnings, [])

    def test_investment_reason_requirements_follow_active_conditions(self) -> None:
        profile = {
            "financial_context_active": True,
            "financial_product_type": "investment",
            "financial_context_scope": "financial_product",
            "financial_market_risk": 0.85,
            "liquidity_constraint": 0.8,
            "leverage_intensity": 0.0,
            "financial_assurance": 0.67,
            "promotion_strength": 0.0,
        }
        traits = {"risk_aversion": 0.7, "trust_need": 0.68}

        requirements = build_reason_quality_requirements(profile, traits)

        self.assertEqual(
            [item["code"] for item in requirements],
            [
                "financial_market_risk",
                "liquidity_constraint",
                "financial_assurance",
            ],
        )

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
        self.assertEqual(decision["confidence"], 0.578)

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

    def test_raw_label_conflicts_are_audited_without_failing_quality(self) -> None:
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

        self.assertEqual(result["decision_mismatch_count"], 3)
        self.assertEqual(result["llm_output_quality"], "clean")
        self.assertEqual(result["llm_output_quality_issue_count"], 0)
        self.assertEqual(result["llm_output_quality_issue_rate"], 0.0)
        self.assertIsNone(result["output_quality_warning"])

    def test_quality_warning_separates_reason_factor_and_stability_counts(self) -> None:
        decisions = [
            {
                "agent_id": f"agent-breakdown-{index}",
                "represented_weight": 1.0,
                "deterministic_probability": 0.5,
                "llm_probability": 0.4,
                "confidence": 0.8,
                "traits": {},
                "reason": (
                    "agent_trait_high, agent_price_low"
                    if index < 2
                    else "中性判断。"
                ),
                "drivers": ["free_trial"] if index == 2 else [],
                "scenario_profile": {"trial_available": False},
                "status": "ok",
            }
            for index in range(3)
        ]

        result = normalize_llm_agent_simulation_result(
            {
                "completed_decisions": 3,
                "llm_stability": {"repeats": 1, "quality": "unavailable"},
                "decisions": decisions,
            }
        )

        self.assertEqual(result["reason_issue_agent_count"], 2)
        self.assertEqual(result["factor_issue_agent_count"], 1)
        self.assertEqual(result["stability_issue_agent_count"], 0)
        self.assertEqual(result["stability_assessment"], "unavailable")
        self.assertIn("原因问题 2/3", result["output_quality_warning"])
        self.assertIn("因素问题 1/3", result["output_quality_warning"])
        self.assertIn("稳定性未验证", result["output_quality_warning"])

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
