import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from typing import Any

from evidence_calibration import create_observed_source, submit_calibration_candidate


BEHAVIOR_JOURNEY_SCHEMA_VERSION = 5
BEHAVIOR_JOURNEY_MIGRATION_ID = "stage_6_behavior_journey_v1"
BEHAVIOR_JOURNEY_VERSION = "behavior_journey_rule_v1"
BEHAVIOR_JOURNEY_LLM_VERSION = "behavior_journey_residual_v1"

CORE_STAGES = (
    "awareness",
    "consideration",
    "trial",
    "purchase",
    "renewal",
    "retention",
)
STAGE_LABELS = {
    "awareness": "认知",
    "consideration": "考虑",
    "trial": "试用",
    "purchase": "购买",
    "renewal": "续费",
    "retention": "留存",
    "churn": "流失",
}
TARGET_STAGE_ALIASES = {
    "adoption": "purchase",
    "unknown": "purchase",
}
STAGE_BASELINE_PRIORS = {
    "awareness": 0.72,
    "consideration": 0.68,
    "trial": 0.60,
    "purchase": 0.48,
    "renewal": 0.62,
    "retention": 0.68,
}
STAGE_CONFIDENCE_FACTORS = {
    "awareness": 0.78,
    "consideration": 0.76,
    "trial": 0.74,
    "purchase": 0.72,
    "renewal": 0.60,
    "retention": 0.54,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _clamp(value: Any, minimum: float = 0.0, maximum: float = 1.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = minimum
    return min(max(numeric, minimum), maximum)


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _ensure_column(
    connection: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    if column not in _table_columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_behavior_journey_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS behavior_journey_runs (
            journey_id TEXT PRIMARY KEY,
            simulation_id TEXT NOT NULL UNIQUE,
            cohort_id TEXT NOT NULL,
            schema_version INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            target_stage TEXT NOT NULL,
            active_stages_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS behavior_stage_results (
            journey_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            sequence_index INTEGER NOT NULL,
            parent_stage TEXT,
            rule_conditional_probability REAL NOT NULL,
            rule_unconditional_probability REAL NOT NULL,
            llm_adjustment_level REAL,
            llm_full_conditional_probability REAL,
            hybrid_conditional_probability REAL,
            hybrid_unconditional_probability REAL,
            entrants_population REAL NOT NULL,
            reached_population REAL NOT NULL,
            drop_off_population REAL NOT NULL,
            confidence REAL NOT NULL,
            result_json TEXT NOT NULL,
            PRIMARY KEY (journey_id, stage),
            FOREIGN KEY (journey_id) REFERENCES behavior_journey_runs(journey_id),
            CHECK (rule_conditional_probability >= 0 AND rule_conditional_probability <= 1),
            CHECK (rule_unconditional_probability >= 0 AND rule_unconditional_probability <= 1),
            CHECK (confidence >= 0 AND confidence <= 1)
        );

        CREATE TABLE IF NOT EXISTS behavior_stage_feedback (
            stage_feedback_id TEXT PRIMARY KEY,
            journey_id TEXT NOT NULL,
            simulation_id TEXT NOT NULL,
            cohort_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            denominator_count REAL NOT NULL,
            observed_count REAL NOT NULL,
            actual_rate REAL NOT NULL,
            predicted_rate REAL NOT NULL,
            prediction_error REAL NOT NULL,
            source_name TEXT NOT NULL,
            notes TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (journey_id) REFERENCES behavior_journey_runs(journey_id),
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
            CHECK (denominator_count > 0),
            CHECK (observed_count >= 0),
            CHECK (actual_rate >= 0 AND actual_rate <= 1),
            CHECK (predicted_rate >= 0 AND predicted_rate <= 1)
        );

        CREATE INDEX IF NOT EXISTS idx_behavior_journeys_cohort
            ON behavior_journey_runs(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_behavior_stages_stage
            ON behavior_stage_results(stage, journey_id);
        CREATE INDEX IF NOT EXISTS idx_behavior_feedback_stage
            ON behavior_stage_feedback(stage, created_at);
        CREATE INDEX IF NOT EXISTS idx_behavior_feedback_simulation
            ON behavior_stage_feedback(simulation_id, created_at);
        """
    )
    _ensure_column(connection, "simulation_runs", "journey_id", "TEXT")
    _ensure_column(connection, "llm_agent_runs", "journey_id", "TEXT")
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            BEHAVIOR_JOURNEY_MIGRATION_ID,
            "Stage 6 - Multi-stage Behavior Journey",
            _json_dump(
                {
                    "schema_version": BEHAVIOR_JOURNEY_SCHEMA_VERSION,
                    "journey_version": BEHAVIOR_JOURNEY_VERSION,
                    "tables": [
                        "behavior_journey_runs",
                        "behavior_stage_results",
                        "behavior_stage_feedback",
                    ],
                    "compatibility": "single adoption output remains available",
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < BEHAVIOR_JOURNEY_SCHEMA_VERSION:
        connection.execute(
            f"PRAGMA user_version = {BEHAVIOR_JOURNEY_SCHEMA_VERSION}"
        )
    connection.commit()


def active_journey_stages(scenario_profile: dict[str, Any]) -> list[str]:
    stages = list(CORE_STAGES)
    if not bool(scenario_profile.get("trial_available")):
        stages.remove("trial")
    return stages


def normalize_target_stage(value: Any, active_stages: list[str]) -> str:
    stage = TARGET_STAGE_ALIASES.get(str(value or "unknown"), str(value or ""))
    if stage in active_stages:
        return stage
    if stage == "trial" and "trial" not in active_stages:
        return "consideration"
    if stage in {"renewal", "retention"}:
        return stage
    return "purchase"


def _factor(
    key: str,
    value: float,
    explanation: str,
    source: str,
) -> dict[str, Any]:
    return {
        "factor": key,
        "contribution": round(value, 4),
        "explanation": explanation,
        "source": source,
    }


def _stage_factors(
    stage: str,
    traits: dict[str, float],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    innovation = _clamp(traits.get("innovation_adoption", 0.5))
    price = _clamp(traits.get("price_sensitivity", 0.5))
    privacy = _clamp(traits.get("privacy_concern", 0.5))
    risk = _clamp(traits.get("risk_aversion", 0.5))
    trust = _clamp(traits.get("trust_need", 0.5))
    social = _clamp(traits.get("social_influence", 0.5))
    innovation_fit = _clamp(profile.get("innovation_fit", 0.0))
    social_spread = _clamp(profile.get("social_spread", 0.0))
    privacy_intensity = _clamp(profile.get("privacy_intensity", 0.0))
    trust_requirement = _clamp(profile.get("trust_requirement", 0.0))
    data_action = _clamp(profile.get("data_action_intensity", 0.0))
    price_intensity = _clamp(
        profile.get("long_term_price_intensity", profile.get("price_intensity", 0.0))
    )
    initial_price = _clamp(profile.get("initial_price_intensity", price_intensity))
    promotion = _clamp(profile.get("promotion_strength", 0.0))
    trial_strength = _clamp(profile.get("trial_strength", 0.0))
    competition = _clamp(profile.get("market_competition_pressure", 0.0))
    assurance = _clamp(profile.get("financial_assurance", 0.0))
    economic_pressure = _clamp(profile.get("economic_pressure", 0.0))
    macro_demand = _clamp(profile.get("macro_demand_signal", 0.5))
    regular_price = profile.get("regular_monthly_price")
    intro_price = profile.get("introductory_price_amount")
    price_gap = 0.0
    if isinstance(regular_price, (int, float)) and regular_price > 0 and isinstance(
        intro_price, (int, float)
    ):
        price_gap = _clamp((regular_price - intro_price) / regular_price)

    common_positive = [
        _factor(
            "innovation_adoption",
            0.10 * (innovation - 0.5),
            "创新接受度高于中性时提高前进概率。",
            "trait",
        ),
        _factor(
            "innovation_fit",
            0.08 * innovation_fit,
            "场景与创新价值的匹配形成阶段驱动。",
            "scenario",
        ),
    ]
    if stage == "awareness":
        return [
            _factor(
                "social_influence",
                0.12 * social * social_spread,
                "社会影响与传播强度共同提高产品认知。",
                "trait_scenario_interaction",
            ),
            _factor(
                "macro_demand",
                0.06 * (macro_demand - 0.5),
                "宏观需求只对认知形成有界背景调节。",
                "market_context",
            ),
            _factor(
                "market_competition",
                -0.04 * competition,
                "竞争提高注意力争夺和触达难度。",
                "scenario",
            ),
            *common_positive,
        ]
    if stage == "consideration":
        return [
            *common_positive,
            _factor(
                "privacy_pressure",
                -0.10 * privacy * privacy_intensity,
                "隐私担忧降低进一步了解和比较的意愿。",
                "trait_scenario_interaction",
            ),
            _factor(
                "trust_pressure",
                -0.10 * trust * trust_requirement,
                "信任需求与场景信任门槛共同形成阻力。",
                "trait_scenario_interaction",
            ),
            _factor(
                "risk_aversion",
                -0.04 * risk,
                "风险规避降低从认知进入考虑的概率。",
                "trait",
            ),
            _factor(
                "market_competition",
                -0.04 * competition,
                "高竞争增加替代选择和比较流失。",
                "scenario",
            ),
        ]
    if stage == "trial":
        return [
            *common_positive,
            _factor(
                "free_trial",
                0.18 * trial_strength,
                "免费试用直接降低首次体验门槛。",
                "scenario",
            ),
            _factor(
                "promotion",
                0.05 * promotion,
                "首期优惠提高试用阶段的进入意愿。",
                "scenario",
            ),
            _factor(
                "privacy_pressure",
                -0.14 * privacy * privacy_intensity,
                "试用所需数据授权会放大隐私顾虑。",
                "trait_scenario_interaction",
            ),
            _factor(
                "data_access_friction",
                -0.07 * data_action,
                "数据读取或上传要求增加试用摩擦。",
                "scenario",
            ),
            _factor(
                "risk_aversion",
                -0.05 * risk,
                "风险规避降低开始试用的概率。",
                "trait",
            ),
            _factor(
                "financial_assurance",
                0.05 * assurance * (risk + trust) / 2,
                "合规与安全保障降低试用门槛。",
                "trait_scenario_interaction",
            ),
        ]
    if stage == "purchase":
        return [
            *common_positive,
            _factor(
                "initial_price_pressure",
                -0.12 * price * initial_price,
                "首期价格与价格敏感度共同影响首次购买。",
                "trait_scenario_interaction",
            ),
            _factor(
                "long_term_price_pressure",
                -0.08 * price * price_intensity,
                "购买决策也会考虑优惠结束后的正常价格。",
                "trait_scenario_interaction",
            ),
            _factor(
                "promotion",
                0.08 * promotion,
                "首期优惠提高首次购买概率。",
                "scenario",
            ),
            _factor(
                "privacy_pressure",
                -0.10 * privacy * privacy_intensity,
                "持续数据授权影响购买决策。",
                "trait_scenario_interaction",
            ),
            _factor(
                "trust_pressure",
                -0.09 * trust * trust_requirement,
                "付费前的信任门槛形成阻力。",
                "trait_scenario_interaction",
            ),
            _factor(
                "financial_assurance",
                0.06 * assurance * (risk + trust) / 2,
                "明确保障可以降低购买阶段的风险感知。",
                "trait_scenario_interaction",
            ),
        ]
    if stage == "renewal":
        return [
            *common_positive,
            _factor(
                "regular_price_pressure",
                -0.22 * price * price_intensity,
                "续费使用恢复后的正常价格，而不是首期优惠价格。",
                "trait_scenario_interaction",
            ),
            _factor(
                "introductory_price_gap",
                -0.08 * price_gap * price,
                "首期价格与恢复价差距会增加续费流失。",
                "scenario",
            ),
            _factor(
                "privacy_pressure",
                -0.08 * privacy * privacy_intensity,
                "长期授权使隐私顾虑继续影响续费。",
                "trait_scenario_interaction",
            ),
            _factor(
                "trust_pressure",
                -0.08 * trust * trust_requirement,
                "长期付费需要持续信任。",
                "trait_scenario_interaction",
            ),
            _factor(
                "market_competition",
                -0.04 * competition,
                "免费或更低价替代品增加续费流失。",
                "scenario",
            ),
            _factor(
                "economic_pressure",
                -0.05 * economic_pressure * price,
                "经济压力会放大长期价格敏感度。",
                "market_context",
            ),
        ]
    return [
        *common_positive,
        _factor(
            "regular_price_pressure",
            -0.16 * price * price_intensity,
            "持续价格负担影响长期留存。",
            "trait_scenario_interaction",
        ),
        _factor(
            "privacy_pressure",
            -0.05 * privacy * privacy_intensity,
            "长期数据使用仍会影响留存。",
            "trait_scenario_interaction",
        ),
        _factor(
            "trust_pressure",
            -0.07 * trust * trust_requirement,
            "持续信任不足会增加流失风险。",
            "trait_scenario_interaction",
        ),
        _factor(
            "market_competition",
            -0.03 * competition,
            "替代品持续存在会降低长期留存。",
            "scenario",
        ),
        _factor(
            "economic_pressure",
            -0.04 * economic_pressure * price,
            "经济压力会提高长期流失风险。",
            "market_context",
        ),
    ]


def _stage_baseline(
    stage: str,
    adoption_baseline: float,
    baseline_profile: dict[str, Any] | None = None,
) -> float:
    profile = baseline_profile or {}
    stage_model = profile.get("stage_models", {}).get(stage, {})
    anchor = float(
        stage_model.get("posterior_value", STAGE_BASELINE_PRIORS[stage])
    )
    adoption_anchor = float(profile.get("category_prior_value", 0.36))
    sensitivities = {
        "awareness": 0.22,
        "consideration": 0.28,
        "trial": 0.35,
        "purchase": 0.80,
        "renewal": 0.55,
        "retention": 0.45,
    }
    return _clamp(
        anchor + sensitivities[stage] * (adoption_baseline - adoption_anchor)
    )


def calculate_rule_journey(
    traits: dict[str, float],
    scenario_profile: dict[str, Any],
    baseline_profile: dict[str, Any],
    total_weight: float,
    confidence_summary: dict[str, Any] | None = None,
    target_stage: str | None = None,
) -> dict[str, Any]:
    active_stages = active_journey_stages(scenario_profile)
    target = normalize_target_stage(
        target_stage or scenario_profile.get("target_behavior_stage"),
        active_stages,
    )
    adoption_baseline = _clamp(baseline_profile.get("value", 0.36))
    base_confidence = _clamp(
        (confidence_summary or {}).get("overall", 0.45)
    )
    stage_results: list[dict[str, Any]] = []
    unconditional = 1.0
    entrants = float(total_weight)
    previous_stage: str | None = None
    for index, stage in enumerate(active_stages):
        baseline = _stage_baseline(stage, adoption_baseline, baseline_profile)
        stage_model = baseline_profile.get("stage_models", {}).get(stage, {})
        factors = _stage_factors(stage, traits, scenario_profile)
        contribution = sum(float(item["contribution"]) for item in factors)
        conditional = round(_clamp(baseline + contribution), 4)
        unconditional = round(unconditional * conditional, 4)
        reached = round(float(total_weight) * unconditional, 1)
        drop_off = round(max(entrants - reached, 0.0), 1)
        confidence = round(
            _clamp(
                base_confidence
                * STAGE_CONFIDENCE_FACTORS[stage]
                * (0.75 + 0.25 * _clamp(baseline_profile.get("confidence", 0.3)))
            ),
            3,
        )
        stage_results.append(
            {
                "stage": stage,
                "label": STAGE_LABELS[stage],
                "sequence_index": index,
                "parent_stage": previous_stage,
                "baseline_probability": round(baseline, 4),
                "rule_conditional_probability": conditional,
                "rule_unconditional_probability": unconditional,
                "entrants_population": round(entrants, 1),
                "reached_population": reached,
                "drop_off_population": drop_off,
                "drop_off_rate": round(1.0 - conditional, 4),
                "confidence": confidence,
                "factors": factors,
                "top_drivers": sorted(
                    [item for item in factors if item["contribution"] > 0],
                    key=lambda item: item["contribution"],
                    reverse=True,
                )[:3],
                "top_barriers": sorted(
                    [item for item in factors if item["contribution"] < 0],
                    key=lambda item: item["contribution"],
                )[:3],
                "source": (
                    stage_model.get("baseline_model_id")
                    or "legacy_rule_stage_prior"
                ),
                "baseline_model": stage_model,
                "scientific_status": stage_model.get(
                    "validation_status", "unvalidated"
                ),
            }
        )
        entrants = reached
        previous_stage = stage

    retention = next(
        item for item in stage_results if item["stage"] == "retention"
    )
    renewal = next(
        item for item in stage_results if item["stage"] == "renewal"
    )
    churn_conditional = round(
        1.0 - float(retention["rule_conditional_probability"]), 4
    )
    churn_unconditional = round(
        float(renewal["rule_unconditional_probability"]) * churn_conditional, 4
    )
    churn_population = round(float(total_weight) * churn_unconditional, 1)
    churn = {
        "stage": "churn",
        "label": STAGE_LABELS["churn"],
        "sequence_index": len(stage_results),
        "parent_stage": "renewal",
        "baseline_probability": round(
            1.0
            - _stage_baseline(
                "retention", adoption_baseline, baseline_profile
            ),
            4,
        ),
        "rule_conditional_probability": churn_conditional,
        "rule_unconditional_probability": churn_unconditional,
        "entrants_population": renewal["reached_population"],
        "reached_population": churn_population,
        "drop_off_population": retention["reached_population"],
        "drop_off_rate": round(1.0 - churn_conditional, 4),
        "confidence": retention["confidence"],
        "factors": [
            {
                **item,
                "contribution": round(-float(item["contribution"]), 4),
            }
            for item in retention["factors"]
        ],
        "top_drivers": retention["top_barriers"],
        "top_barriers": retention["top_drivers"],
        "source": "complement_of_retention",
        "baseline_model": baseline_profile.get("stage_models", {}).get(
            "retention", {}
        ),
        "scientific_status": baseline_profile.get("stage_models", {})
        .get("retention", {})
        .get("validation_status", "unvalidated"),
    }
    stages = [*stage_results, churn]
    target_result = next(
        item for item in stages if item["stage"] == target
    )
    stage_statuses = [
        item.get("scientific_status", "unvalidated")
        for item in stage_results
    ]
    journey_status = (
        "validated"
        if stage_statuses and all(status == "validated" for status in stage_statuses)
        else "partially_calibrated"
        if any(status in {"provisional", "validated"} for status in stage_statuses)
        else "unvalidated_until_observed_stage_outcomes"
    )
    bottleneck = min(
        stage_results,
        key=lambda item: float(item["rule_conditional_probability"]),
    )
    return {
        "schema_version": BEHAVIOR_JOURNEY_SCHEMA_VERSION,
        "version": BEHAVIOR_JOURNEY_VERSION,
        "mode": "behavior_journey",
        "target_stage": target,
        "target_stage_label": STAGE_LABELS[target],
        "active_stages": active_stages,
        "trial_skipped": "trial" not in active_stages,
        "total_population": round(float(total_weight), 1),
        "stage_results": stages,
        "target_rule_probability": target_result[
            "rule_unconditional_probability"
        ],
        "target_rule_population": target_result["reached_population"],
        "bottleneck_stage": bottleneck["stage"],
        "bottleneck_label": bottleneck["label"],
        "bottleneck_conditional_probability": bottleneck[
            "rule_conditional_probability"
        ],
        "baseline_source": baseline_profile.get("source", "unknown"),
        "baseline_confidence": _clamp(baseline_profile.get("confidence", 0.0)),
        "probability_definition": (
            "conditional_probability is the chance of advancing among entrants to "
            "that stage; unconditional_probability is the share of the original "
            "population reaching the stage."
        ),
        "scientific_status": journey_status,
        "limitations": [
            (
                "Stage priors are versioned and source-traceable; any stage "
                "without explicit observed trials remains an MVP assumption."
            ),
            "Renewal and retention have lower confidence without observed product usage.",
            (
                "The journey is stateless by default; versioned Episode state and "
                "longitudinal replay are reserved for Stage 8."
            ),
        ],
    }


def _logit(probability: float) -> float:
    bounded = _clamp(probability, 0.001, 0.999)
    return math.log(bounded / (1.0 - bounded))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def adjustment_logit(level: Any) -> float:
    bounded = _clamp(level, -2.0, 2.0)
    sign = -1.0 if bounded < 0 else 1.0
    magnitude = abs(bounded)
    if magnitude <= 1.0:
        return sign * magnitude * 0.35
    return sign * (0.35 + (magnitude - 1.0) * 0.45)


def apply_stage_residual(
    rule_probability: float,
    adjustment_level: Any,
    quality_weight: float,
) -> dict[str, float]:
    level = _clamp(adjustment_level, -2.0, 2.0)
    weight = _clamp(quality_weight)
    full_probability = _sigmoid(
        _logit(rule_probability) + adjustment_logit(level)
    )
    hybrid = _sigmoid(
        _logit(rule_probability) + adjustment_logit(level) * weight
    )
    return {
        "adjustment_level": round(level, 3),
        "full_conditional_probability": round(full_probability, 4),
        "hybrid_conditional_probability": round(hybrid, 4),
        "full_residual_delta": round(full_probability - rule_probability, 4),
        "effective_residual_delta": round(hybrid - rule_probability, 4),
        "quality_weight": round(weight, 4),
    }


def apply_journey_residuals(
    rule_journey: dict[str, Any],
    stage_adjustments: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    stages: list[dict[str, Any]] = []
    unconditional = 1.0
    total = float(rule_journey.get("total_population", 0.0))
    reached_by_stage: dict[str, float] = {}
    for stage in rule_journey.get("stage_results", []):
        name = stage["stage"]
        if name == "churn":
            continue
        signal = stage_adjustments.get(name, {})
        residual = apply_stage_residual(
            float(stage["rule_conditional_probability"]),
            signal.get("adjustment_level", 0.0),
            signal.get("quality_weight", 0.0),
        )
        unconditional = round(
            unconditional * residual["hybrid_conditional_probability"], 4
        )
        entrants = (
            total
            if not stages
            else float(stages[-1]["hybrid_reached_population"])
        )
        reached = round(total * unconditional, 1)
        merged = {
            **stage,
            "llm_adjustment_level": residual["adjustment_level"],
            "llm_stance": signal.get("stance", "neutral"),
            "llm_full_conditional_probability": residual[
                "full_conditional_probability"
            ],
            "hybrid_conditional_probability": residual[
                "hybrid_conditional_probability"
            ],
            "hybrid_unconditional_probability": unconditional,
            "llm_full_residual_delta": residual["full_residual_delta"],
            "llm_effective_residual_delta": residual[
                "effective_residual_delta"
            ],
            "llm_quality_weight": residual["quality_weight"],
            "llm_reason": signal.get("reason", ""),
            "llm_drivers": signal.get("drivers", []),
            "llm_barriers": signal.get("barriers", []),
            "llm_warnings": signal.get("warnings", []),
            "hybrid_entrants_population": round(entrants, 1),
            "hybrid_reached_population": reached,
            "hybrid_drop_off_population": round(max(entrants - reached, 0.0), 1),
        }
        stages.append(merged)
        reached_by_stage[name] = reached
    retention = next(item for item in stages if item["stage"] == "retention")
    renewal = next(item for item in stages if item["stage"] == "renewal")
    churn_conditional = round(
        1.0 - float(retention["hybrid_conditional_probability"]), 4
    )
    churn_unconditional = round(
        float(renewal["hybrid_unconditional_probability"]) * churn_conditional,
        4,
    )
    rule_churn = next(
        item
        for item in rule_journey.get("stage_results", [])
        if item["stage"] == "churn"
    )
    stages.append(
        {
            **rule_churn,
            "llm_adjustment_level": round(
                -float(retention["llm_adjustment_level"]), 3
            ),
            "llm_stance": (
                "positive"
                if float(retention["llm_adjustment_level"]) < 0
                else "negative"
                if float(retention["llm_adjustment_level"]) > 0
                else "neutral"
            ),
            "hybrid_conditional_probability": churn_conditional,
            "hybrid_unconditional_probability": churn_unconditional,
            "hybrid_entrants_population": renewal[
                "hybrid_reached_population"
            ],
            "hybrid_reached_population": round(total * churn_unconditional, 1),
            "hybrid_drop_off_population": retention[
                "hybrid_reached_population"
            ],
            "llm_reason": "流失率按留存率的互补结果计算。",
            "llm_drivers": retention["llm_barriers"],
            "llm_barriers": retention["llm_drivers"],
            "llm_warnings": retention["llm_warnings"],
            "llm_quality_weight": retention["llm_quality_weight"],
        }
    )
    target = rule_journey.get("target_stage", "purchase")
    target_result = next(item for item in stages if item["stage"] == target)
    return {
        **rule_journey,
        "version": BEHAVIOR_JOURNEY_LLM_VERSION,
        "stage_results": stages,
        "target_hybrid_probability": target_result[
            "hybrid_unconditional_probability"
        ],
        "target_hybrid_population": target_result[
            "hybrid_reached_population"
        ],
        "llm_stage_adjustments": stage_adjustments,
    }


def save_behavior_journey(
    connection: sqlite3.Connection,
    simulation_id: str,
    cohort_id: str,
    journey: dict[str, Any],
    model_version: str,
) -> dict[str, Any]:
    now = _now()
    journey_id = _stable_id("journey", simulation_id)
    stored = {
        **journey,
        "journey_id": journey_id,
        "simulation_id": simulation_id,
        "cohort_id": cohort_id,
        "created_at": now,
    }
    connection.execute(
        """
        INSERT INTO behavior_journey_runs (
            journey_id, simulation_id, cohort_id, schema_version,
            model_version, target_stage, active_stages_json, result_json,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(simulation_id) DO UPDATE SET
            schema_version = excluded.schema_version,
            model_version = excluded.model_version,
            target_stage = excluded.target_stage,
            active_stages_json = excluded.active_stages_json,
            result_json = excluded.result_json,
            updated_at = excluded.updated_at
        """,
        (
            journey_id,
            simulation_id,
            cohort_id,
            BEHAVIOR_JOURNEY_SCHEMA_VERSION,
            model_version,
            stored["target_stage"],
            _json_dump(stored["active_stages"]),
            _json_dump(stored),
            now,
            now,
        ),
    )
    connection.execute(
        "DELETE FROM behavior_stage_results WHERE journey_id = ?",
        (journey_id,),
    )
    connection.executemany(
        """
        INSERT INTO behavior_stage_results (
            journey_id, stage, sequence_index, parent_stage,
            rule_conditional_probability, rule_unconditional_probability,
            llm_adjustment_level, llm_full_conditional_probability,
            hybrid_conditional_probability, hybrid_unconditional_probability,
            entrants_population, reached_population, drop_off_population,
            confidence, result_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                journey_id,
                item["stage"],
                item["sequence_index"],
                item.get("parent_stage"),
                item["rule_conditional_probability"],
                item["rule_unconditional_probability"],
                item.get("llm_adjustment_level"),
                item.get("llm_full_conditional_probability"),
                item.get("hybrid_conditional_probability"),
                item.get("hybrid_unconditional_probability"),
                item.get(
                    "hybrid_entrants_population",
                    item["entrants_population"],
                ),
                item.get(
                    "hybrid_reached_population",
                    item["reached_population"],
                ),
                item.get(
                    "hybrid_drop_off_population",
                    item["drop_off_population"],
                ),
                item["confidence"],
                _json_dump(item),
            )
            for item in stored["stage_results"]
        ],
    )
    connection.execute(
        "UPDATE simulation_runs SET journey_id = ? WHERE simulation_id = ?",
        (journey_id, simulation_id),
    )
    connection.commit()
    return stored


def get_behavior_journey(
    connection: sqlite3.Connection,
    *,
    journey_id: str | None = None,
    simulation_id: str | None = None,
) -> dict[str, Any] | None:
    if journey_id:
        row = connection.execute(
            "SELECT result_json FROM behavior_journey_runs WHERE journey_id = ?",
            (journey_id,),
        ).fetchone()
    elif simulation_id:
        row = connection.execute(
            "SELECT result_json FROM behavior_journey_runs WHERE simulation_id = ?",
            (simulation_id,),
        ).fetchone()
    else:
        return None
    return json.loads(row[0]) if row else None


def save_journey_llm_run(
    connection: sqlite3.Connection,
    *,
    simulation_id: str,
    model_name: str,
    requested_sample_size: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    simulation_row = connection.execute(
        """
        SELECT cohort_id, result_json, journey_id
        FROM simulation_runs
        WHERE simulation_id = ?
        """,
        (simulation_id,),
    ).fetchone()
    if simulation_row is None:
        raise ValueError("simulation does not exist")
    journey_id = result.get("journey_id") or simulation_row["journey_id"]
    if not journey_id:
        raise ValueError("simulation has no behavior journey")
    created_at = _now()
    llm_run_id = _stable_id(
        "llmrun",
        simulation_id,
        model_name,
        created_at,
    )
    stored = {
        **result,
        "llm_run_id": llm_run_id,
        "simulation_id": simulation_id,
        "cohort_id": simulation_row["cohort_id"],
        "model_name": model_name,
        "requested_sample_size": requested_sample_size,
        "created_at": created_at,
    }
    existing = connection.execute(
        "SELECT llm_run_id FROM llm_agent_runs WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    if existing:
        connection.execute(
            "DELETE FROM llm_agent_decisions WHERE llm_run_id = ?",
            (existing["llm_run_id"],),
        )
        connection.execute(
            "DELETE FROM llm_agent_runs WHERE simulation_id = ?",
            (simulation_id,),
        )
    connection.execute(
        """
        INSERT INTO llm_agent_runs (
            llm_run_id, simulation_id, cohort_id, model_name,
            requested_sample_size, completed_decisions, result_json,
            created_at, journey_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            llm_run_id,
            simulation_id,
            simulation_row["cohort_id"],
            model_name,
            requested_sample_size,
            len(stored.get("agent_journeys", [])),
            _json_dump(stored),
            created_at,
            journey_id,
        ),
    )
    simulation_result = json.loads(simulation_row["result_json"])
    simulation_result["behavior_journey"] = stored["behavior_journey"]
    simulation_result["journey_llm_simulation"] = stored
    simulation_result["final_prediction"] = {
        **simulation_result.get("final_prediction", {}),
        "source": "journey_target_hybrid",
        "target_stage": stored["behavior_journey"]["target_stage"],
        "adoption_probability": stored["behavior_journey"][
            "target_hybrid_probability"
        ],
        "estimated_adopters": stored["behavior_journey"][
            "target_hybrid_population"
        ],
        "estimated_resistant": round(
            float(simulation_result.get("total_weight", 0.0))
            - float(stored["behavior_journey"]["target_hybrid_population"]),
            1,
        ),
        "rule_baseline_probability": stored["behavior_journey"][
            "target_rule_probability"
        ],
    }
    connection.execute(
        "UPDATE simulation_runs SET result_json = ? WHERE simulation_id = ?",
        (_json_dump(simulation_result), simulation_id),
    )
    connection.commit()
    return stored


def save_stage_feedback(
    connection: sqlite3.Connection,
    *,
    journey_id: str,
    stage: str,
    denominator_count: float,
    observed_count: float,
    source_name: str,
    notes: str = "",
) -> dict[str, Any]:
    journey_row = connection.execute(
        """
        SELECT simulation_id, cohort_id, result_json
        FROM behavior_journey_runs
        WHERE journey_id = ?
        """,
        (journey_id,),
    ).fetchone()
    if journey_row is None:
        raise ValueError("behavior journey does not exist")
    if stage not in (*CORE_STAGES, "churn"):
        raise ValueError("unsupported behavior stage")
    denominator = float(denominator_count)
    observed = float(observed_count)
    if denominator <= 0:
        raise ValueError("denominator_count must be greater than zero")
    if observed < 0 or observed > denominator:
        raise ValueError("observed_count must be between zero and denominator_count")
    journey = json.loads(journey_row["result_json"])
    stage_result = next(
        (item for item in journey.get("stage_results", []) if item["stage"] == stage),
        None,
    )
    if stage_result is None:
        raise ValueError("stage is not active in this journey")
    predicted = float(
        stage_result.get(
            "hybrid_conditional_probability",
            stage_result["rule_conditional_probability"],
        )
    )
    actual = observed / denominator
    created_at = _now()
    feedback_id = _stable_id(
        "stagefeedback",
        journey_id,
        stage,
        denominator,
        observed,
        source_name,
        created_at,
    )
    result = {
        "stage_feedback_id": feedback_id,
        "journey_id": journey_id,
        "simulation_id": journey_row["simulation_id"],
        "cohort_id": journey_row["cohort_id"],
        "stage": stage,
        "denominator_count": denominator,
        "observed_count": observed,
        "actual_rate": round(actual, 6),
        "predicted_rate": round(predicted, 6),
        "prediction_error": round(actual - predicted, 6),
        "source_name": source_name,
        "notes": notes,
        "created_at": created_at,
        "scientific_status": "observed_stage_feedback_not_yet_promoted_to_model",
    }
    connection.execute(
        """
        INSERT INTO behavior_stage_feedback (
            stage_feedback_id, journey_id, simulation_id, cohort_id, stage,
            denominator_count, observed_count, actual_rate, predicted_rate,
            prediction_error, source_name, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            feedback_id,
            journey_id,
            journey_row["simulation_id"],
            journey_row["cohort_id"],
            stage,
            denominator,
            observed,
            actual,
            predicted,
            actual - predicted,
            source_name,
            notes,
            created_at,
        ),
    )
    simulation_row = connection.execute(
        "SELECT result_json FROM simulation_runs WHERE simulation_id = ?",
        (journey_row["simulation_id"],),
    ).fetchone()
    simulation = json.loads(simulation_row["result_json"]) if simulation_row else {}
    product_category = (
        simulation.get("scenario_profile", {}).get("product_category")
        or "generic"
    )
    evidence_source = create_observed_source(
        connection,
        name=source_name,
        provider="User-submitted observed source",
        source_uri=None,
        license_text="Authorization and reuse terms require reviewer confirmation.",
        source_version=None,
        geography=None,
        methodology=(
            notes.strip()
            or "Observed stage counts submitted through Journey stage feedback."
        ),
        confidence=0.40,
        metadata={"journey_id": journey_id, "verification_required": True},
    )
    calibration_candidate = submit_calibration_candidate(
        connection,
        evidence_source_id=evidence_source["evidence_source_id"],
        product_category=product_category,
        behavior_stage=stage,
        successes=observed,
        trials=denominator,
        submitted_by="journey_feedback_ui",
        stage_feedback_id=feedback_id,
        simulation_id=journey_row["simulation_id"],
        cohort_id=journey_row["cohort_id"],
        observed_end=created_at,
        metadata={
            "journey_id": journey_id,
            "notes": notes,
        },
    )
    result["scientific_status"] = "pending_evidence_review"
    result["calibration_candidate"] = calibration_candidate
    result["baseline_model"] = None
    connection.commit()
    return result


def list_stage_feedback(
    connection: sqlite3.Connection,
    journey_id: str,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT *
        FROM behavior_stage_feedback
        WHERE journey_id = ?
        ORDER BY created_at
        """,
        (journey_id,),
    ).fetchall()
    return [dict(row) for row in rows]
