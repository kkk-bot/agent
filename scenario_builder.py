import hashlib
import json
import re
import sqlite3
from copy import deepcopy
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any

from consumer_product import normalize_consumer_product, parse_consumer_product, behavior_applicability


SCENARIO_MIGRATION_ID = "stage_2_scenario_definition_v2"
SCENARIO_SCHEMA_VERSION = 2
SCENARIO_DEFINITION_VERSION = "scenario_definition_v2"
SCENARIO_STATUSES = {"draft", "confirmed", "archived"}
TRI_STATE_VALUES = {"yes", "no", "unknown"}
PRODUCT_CATEGORIES = {
    "ai_learning",
    "ai_productivity",
    "consumer_subscription",
    "ecommerce",
    "social_community",
    "financial_service",
    "health_service",
    "generic",
}
PRODUCT_CATEGORY_LABELS = {
    "ai_learning": "AI 学习产品",
    "ai_productivity": "AI 效率工具",
    "consumer_subscription": "消费订阅产品",
    "ecommerce": "电商消费产品",
    "social_community": "社交社区产品",
    "financial_service": "金融服务",
    "health_service": "医疗健康服务",
    "generic": "通用产品",
}
BILLING_PERIODS = {"monthly", "yearly", "daily", "one_time", "unknown"}
TARGET_STAGES = {"awareness", "consideration", "trial", "adoption", "purchase", "renewal", "retention", "churn", "unknown"}
MARKET_LEVELS = {"low", "medium", "high", "unknown"}
ECONOMIC_OUTLOOKS = {"expansion", "stable", "slowdown", "recession", "unknown"}
FINANCIAL_CONTEXT_SCOPES = {
    "not_financial",
    "financial_management_tool",
    "financial_product",
    "payment_service",
    "general_financial_service",
}


class ScenarioValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _ensure_column(
    connection: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    if column not in _table_columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_scenario_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            migration_id TEXT PRIMARY KEY,
            stage_name TEXT NOT NULL,
            details_json TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS scenarios (
            scenario_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            current_version_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived_at TEXT
        );

        CREATE TABLE IF NOT EXISTS scenario_versions (
            scenario_version_id TEXT PRIMARY KEY,
            scenario_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            definition_json TEXT NOT NULL,
            parser_source TEXT NOT NULL,
            parser_model TEXT,
            created_at TEXT NOT NULL,
            UNIQUE (scenario_id, version_number),
            FOREIGN KEY (scenario_id) REFERENCES scenarios(scenario_id)
        );

        CREATE INDEX IF NOT EXISTS idx_scenarios_updated
            ON scenarios(status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_scenario_versions_scenario
            ON scenario_versions(scenario_id, version_number);
        """
    )
    if "simulation_runs" in {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }:
        _ensure_column(connection, "simulation_runs", "scenario_id", "TEXT")
        _ensure_column(connection, "simulation_runs", "scenario_version_id", "TEXT")
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            SCENARIO_MIGRATION_ID,
            "Stage 2 - Structured Scenario Builder",
            _json_dump(
                {
                    "schema_version": SCENARIO_SCHEMA_VERSION,
                    "definition_version": SCENARIO_DEFINITION_VERSION,
                    "description": "Versioned ScenarioDefinitionV2 records and simulation references.",
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < SCENARIO_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {SCENARIO_SCHEMA_VERSION}")
    connection.commit()


def _contains_negation(text: str, subject_patterns: tuple[str, ...]) -> bool:
    for subject in subject_patterns:
        patterns = (
            rf"(?:不|无|没有|无需|不会|未)\s*(?:提供|包含|要求|需要|支持|进行)?\s*{subject}",
            rf"{subject}\s*(?:不可用|不提供|没有|为无|为否)",
            rf"(?:no|without|does not|doesn't)\s+[^,.，。]{{0,18}}{subject}",
        )
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
            return True
    return False


def _detect_target_behavior(text: str) -> tuple[str, str, list[str]]:
    stages = (
        ("renewal", ("续费", "续订", "renew")),
        ("retention", ("留存", "持续使用", "retention")),
        ("purchase", ("购买", "付费", "下单", "purchase", "pay")),
        ("trial", ("试用", "体验", "trial")),
        ("awareness", ("认知", "知晓", "awareness")),
        ("adoption", ("采纳", "采用", "注册", "开通", "使用", "adopt")),
    )
    for stage, keywords in stages:
        if stage == "trial" and _contains_negation(
            text, ("免费试用", "试用", "free trial")
        ):
            continue
        hits = [keyword for keyword in keywords if keyword in text]
        if hits:
            labels = {
                "renewal": "续费",
                "retention": "持续使用",
                "purchase": "购买或付费",
                "trial": "开始试用",
                "awareness": "形成认知",
                "adoption": "采纳或使用",
            }
            return stage, labels[stage], hits[:5]
    return "unknown", "未明确目标行为", []


def _detect_data_types(text: str) -> list[str]:
    mapping = {
        "identity": ("实名", "身份证", "身份信息", "identity"),
        "location": ("定位", "位置", "location"),
        "contacts": ("通讯录", "联系人", "contacts"),
        "financial_records": ("交易记录", "支付记录", "账单", "流水", "银行卡", "financial data"),
        "documents": ("文件", "文档", "资料", "document", "file"),
        "photos": ("照片", "相册", "photo"),
        "conversation_history": ("聊天记录", "对话记录", "conversation"),
        "usage_history": ("学习记录", "使用记录", "浏览记录", "usage history"),
        "personal_information": ("个人信息", "个人数据", "personal data"),
    }
    return [key for key, terms in mapping.items() if any(term in text for term in terms)]


def _detect_market_context(text: str) -> dict[str, Any]:
    if any(term in text for term in ("竞争激烈", "红海", "高度竞争", "many competitors")):
        competition = "high"
    elif any(term in text for term in ("竞争较少", "蓝海", "缺少竞品", "few competitors")):
        competition = "low"
    elif any(term in text for term in ("竞争", "竞品", "competitor")):
        competition = "medium"
    else:
        competition = "unknown"
    if any(term in text for term in ("经济衰退", "衰退期", "recession")):
        outlook = "recession"
    elif any(term in text for term in ("经济下行", "消费降级", "增长放缓", "slowdown")):
        outlook = "slowdown"
    elif any(term in text for term in ("经济增长", "消费复苏", "扩张期", "expansion")):
        outlook = "expansion"
    elif any(term in text for term in ("经济稳定", "市场稳定", "stable economy")):
        outlook = "stable"
    else:
        outlook = "unknown"
    return {
        "competition_intensity": competition,
        "economic_outlook": outlook,
        "market_evidence": [
            term
            for term in (
                "竞争激烈", "红海", "蓝海", "竞争", "竞品", "经济衰退",
                "经济下行", "消费降级", "经济增长", "消费复苏", "经济稳定",
            )
            if term in text
        ][:8],
    }


def _confidence(value: Any, explicit: bool, fallback: float = 0.35) -> float:
    if value in (None, "", "unknown", []):
        return 0.0
    return 0.9 if explicit else fallback


def _infer_financial_context_scope(
    raw_text: str, finance: dict[str, Any]
) -> str:
    if not finance.get("active"):
        return "not_financial"
    product_type = str(finance.get("product_type") or "generic_finance")
    management_terms = (
        "财务管理", "记账", "预算", "消费记录", "账单分析",
        "异常支出", "支出分析", "储蓄建议", "财务助手",
    )
    explicit_financial_values = any(
        finance.get(key) not in (None, 0, 0.0, False)
        for key in (
            "expected_annual_return_pct",
            "principal_protection",
            "market_risk",
            "liquidity_constraint",
            "leverage_intensity",
            "assurance",
        )
    )
    if (
        product_type == "financial_management"
        or (
            any(term in raw_text.lower() for term in management_terms)
            and not explicit_financial_values
        )
    ):
        return "financial_management_tool"
    if product_type == "payment":
        return "payment_service"
    if product_type in {"investment", "loan", "savings", "insurance"}:
        return "financial_product"
    return "general_financial_service"


def build_scenario_definition(
    raw_text: str,
    legacy_profile: dict[str, Any],
    *,
    llm_fields: dict[str, Any] | None = None,
    parser_model: str | None = None,
) -> dict[str, Any]:
    text = raw_text.strip()
    lowered = text.lower()
    stage, action_label, behavior_evidence = _detect_target_behavior(lowered)
    market = _detect_market_context(lowered)
    data_types = _detect_data_types(lowered)
    trial_negated = _contains_negation(lowered, ("免费试用", "试用", "free trial"))
    trial_mentioned = trial_negated or bool(legacy_profile.get("trial_available"))
    if trial_negated:
        trial_state = "no"
        trial_days = None
    elif legacy_profile.get("trial_available"):
        trial_state = "yes"
        trial_days = legacy_profile.get("trial_days")
    else:
        trial_state = "unknown"
        trial_days = None
    data_negated = _contains_negation(
        lowered, ("读取.*数据", "上传.*数据", "访问.*数据", "个人信息", "data access")
    )
    if data_negated:
        data_access = "no"
    elif legacy_profile.get("data_action_intensity", 0) > 0 or data_types:
        data_access = "yes"
    else:
        data_access = "unknown"

    category = legacy_profile.get("product_category", "generic")
    category_confidence = float(
        legacy_profile.get("product_category_confidence", 0.2) or 0.2
    )
    promotions = []
    for promotion_type in legacy_profile.get("promotion_types", []):
        promotions.append(
            {
                "type": promotion_type,
                "source": "rule",
                "confidence": 0.85,
            }
        )
    definition = {
        "consumer_product": parse_consumer_product(text),
        "schema_version": SCENARIO_DEFINITION_VERSION,
        "raw_text": text,
        "product": {
            "name": None,
            "category": category,
            "category_label": legacy_profile.get(
                "product_category_label", PRODUCT_CATEGORY_LABELS.get(category, "通用产品")
            ),
            "confidence": round(category_confidence, 3),
            "evidence": legacy_profile.get("product_category_evidence", []),
        },
        "target_behavior": {
            "stage": stage,
            "action": action_label,
            "confidence": _confidence(stage, bool(behavior_evidence), 0.25),
            "evidence": behavior_evidence,
        },
        "pricing": {
            "currency": "CNY",
            "billing_period": legacy_profile.get("regular_price_period")
            or legacy_profile.get("price_period", "unknown"),
            "regular_amount": legacy_profile.get("regular_price_amount")
            if legacy_profile.get("regular_price_amount") is not None
            else legacy_profile.get("price_amount"),
            "regular_monthly_amount": legacy_profile.get("regular_monthly_price"),
            "introductory_amount": legacy_profile.get("introductory_price_amount"),
            "promotion_duration_months": legacy_profile.get("promotion_duration_months"),
            "effective_first_year_monthly_amount": legacy_profile.get(
                "effective_first_year_monthly_price"
            ),
            "long_term_price_intensity": legacy_profile.get("long_term_price_intensity")
            if legacy_profile.get("long_term_price_intensity") is not None
            else legacy_profile.get("price_intensity", 0.0),
            "initial_price_intensity": legacy_profile.get("initial_price_intensity", 0.0),
            "confidence": _confidence(
                legacy_profile.get("price_amount"),
                legacy_profile.get("price_amount") is not None,
            ),
        },
        "promotions": promotions,
        "trial": {
            "available": trial_state,
            "days": trial_days,
            "strength": 0.0 if trial_negated else legacy_profile.get("trial_strength", 0.0),
            "confidence": 0.95 if trial_mentioned else 0.0,
            "evidence": "explicit_negation" if trial_negated else ("explicit_offer" if trial_mentioned else "unknown"),
        },
        "privacy": {
            "data_access_required": data_access,
            "data_types": [] if data_negated else data_types,
            "privacy_intensity": 0.0 if data_negated else legacy_profile.get("privacy_intensity", 0.0),
            "data_action_intensity": 0.0 if data_negated else legacy_profile.get("data_action_intensity", 0.0),
            "confidence": 0.9 if data_access != "unknown" else 0.0,
            "evidence": "explicit_negation" if data_negated else ("explicit_data_action" if data_access == "yes" else "unknown"),
        },
        "finance": {
            "active": bool(legacy_profile.get("financial_context_active")),
            "product_type": legacy_profile.get("financial_product_type", "not_financial"),
            "context_scope": legacy_profile.get("financial_context_scope"),
            "expected_annual_return_pct": legacy_profile.get("expected_annual_return_pct"),
            "principal_protection": legacy_profile.get("principal_protection"),
            "market_risk": legacy_profile.get("financial_market_risk", 0.0),
            "liquidity_constraint": legacy_profile.get("liquidity_constraint", 0.0),
            "leverage_intensity": legacy_profile.get("leverage_intensity", 0.0),
            "assurance": legacy_profile.get("financial_assurance", 0.0),
            "confidence": legacy_profile.get("financial_context_confidence", 0.0),
        },
        "market": {
            **market,
            "confidence": 0.8 if market["market_evidence"] else 0.0,
        },
        "behavioral_signals": {
            "innovation_fit": legacy_profile.get("innovation_fit", 0.0),
            "trust_requirement": legacy_profile.get("trust_requirement", 0.0),
            "social_spread": legacy_profile.get("social_spread", 0.0),
        },
        "provenance": {
            "parser": "rules_v2" if not llm_fields else "rules_v2+ollama",
            "parser_model": parser_model,
            "parsed_at": _now(),
            "human_confirmed": False,
        },
        "field_sources": {
            "product.category": "rule",
            "target_behavior.stage": "rule" if behavior_evidence else "unknown",
            "pricing": "rule" if legacy_profile.get("price_amount") is not None else "unknown",
            "trial": "rule" if trial_mentioned else "unknown",
            "privacy": "rule" if data_access != "unknown" else "unknown",
            "finance": "rule" if legacy_profile.get("financial_context_active") else "unknown",
            "market": "rule" if market["market_evidence"] else "unknown",
        },
        "legacy_profile": deepcopy(legacy_profile),
    }
    if llm_fields:
        definition = merge_llm_fields(definition, llm_fields)
    return normalize_scenario_definition(definition)


def merge_llm_fields(
    definition: dict[str, Any], llm_fields: dict[str, Any]
) -> dict[str, Any]:
    merged = deepcopy(definition)
    field_sources = merged.setdefault("field_sources", {})
    product = merged["product"]
    if llm_fields.get("product_name"):
        product["name"] = str(llm_fields["product_name"])[:160]
        field_sources["product.name"] = "llm"
    llm_category = llm_fields.get("product_category")
    if product.get("category") == "generic" and llm_category in PRODUCT_CATEGORIES:
        product["category"] = llm_category
        product["category_label"] = PRODUCT_CATEGORY_LABELS[llm_category]
        product["confidence"] = 0.55
        field_sources["product.category"] = "llm"
    target = merged["target_behavior"]
    llm_stage = llm_fields.get("target_stage")
    if target.get("stage") == "unknown" and llm_stage in TARGET_STAGES:
        target["stage"] = llm_stage
        target["action"] = str(llm_fields.get("target_action") or llm_stage)[:160]
        target["confidence"] = 0.55
        field_sources["target_behavior.stage"] = "llm"
    market = merged["market"]
    llm_competition = llm_fields.get("competition_intensity")
    if market.get("competition_intensity") == "unknown" and llm_competition in MARKET_LEVELS:
        market["competition_intensity"] = llm_competition
        market["confidence"] = max(market.get("confidence", 0.0), 0.5)
        field_sources["market"] = "llm"
    llm_outlook = llm_fields.get("economic_outlook")
    if market.get("economic_outlook") == "unknown" and llm_outlook in ECONOMIC_OUTLOOKS:
        market["economic_outlook"] = llm_outlook
        market["confidence"] = max(market.get("confidence", 0.0), 0.5)
        field_sources["market"] = "llm"
    merged["provenance"]["llm_fields_received"] = sorted(llm_fields)
    return merged


def _number_or_none(value: Any, field: str, errors: list[str]) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        errors.append(f"{field} must be a number or null")
        return None
    if number < 0:
        errors.append(f"{field} cannot be negative")
    if number > 1_000_000_000:
        errors.append(f"{field} is unreasonably large")
    return round(number, 4)


def _bounded(value: Any, field: str, errors: list[str]) -> float:
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError):
        errors.append(f"{field} must be between 0 and 1")
        return 0.0
    if not 0 <= number <= 1:
        errors.append(f"{field} must be between 0 and 1")
    return round(min(max(number, 0.0), 1.0), 4)


def _rate_or_none(value: Any, field: str, errors: list[str]) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        errors.append(f"{field} must be a number or null")
        return None
    if not -100 <= number <= 1000:
        errors.append(f"{field} must be between -100 and 1000")
    return round(min(max(number, -100.0), 1000.0), 4)


def normalize_scenario_definition(definition: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(definition, dict):
        raise ScenarioValidationError(["definition must be an object"])
    normalized = deepcopy(definition)
    errors: list[str] = []
    normalized["schema_version"] = SCENARIO_DEFINITION_VERSION
    raw_text = str(normalized.get("raw_text") or "").strip()
    if not raw_text:
        errors.append("raw_text cannot be empty")
    if len(raw_text) > 20_000:
        errors.append("raw_text must be 20,000 characters or fewer")
    normalized["raw_text"] = raw_text

    product = normalized.setdefault("product", {})
    category = product.get("category", "generic")
    if category not in PRODUCT_CATEGORIES:
        errors.append("product.category is unsupported")
    product["category"] = category
    product["category_label"] = PRODUCT_CATEGORY_LABELS.get(category, "通用产品")
    product["confidence"] = _bounded(product.get("confidence"), "product.confidence", errors)

    target = normalized.setdefault("target_behavior", {})
    target_stage = target.get("stage", "unknown")
    if target_stage not in TARGET_STAGES:
        errors.append("target_behavior.stage is unsupported")
    target_labels = {
        "consideration": "考虑",
        "churn": "流失",
        "unknown": "未明确目标行为",
        "awareness": "形成认知",
        "trial": "开始试用",
        "purchase": "购买或付费",
        "adoption": "采纳或使用",
        "retention": "持续使用",
        "renewal": "续费",
    }
    target["action"] = target_labels.get(target_stage, "未明确目标行为")
    target["confidence"] = _bounded(target.get("confidence"), "target_behavior.confidence", errors)
    if "consumer_product" in normalized:
        try:
            normalized["consumer_product"] = normalize_consumer_product(normalized["consumer_product"])
            if behavior_applicability(normalized, target_stage) == "not_applicable":
                errors.append("target_behavior.stage is explicitly not applicable to this product")
        except ValueError as exc:
            errors.append(str(exc))

    pricing = normalized.setdefault("pricing", {})
    if pricing.get("billing_period", "unknown") not in BILLING_PERIODS:
        errors.append("pricing.billing_period is unsupported")
    for key in (
        "regular_amount", "regular_monthly_amount", "introductory_amount",
        "promotion_duration_months", "effective_first_year_monthly_amount",
    ):
        pricing[key] = _number_or_none(pricing.get(key), f"pricing.{key}", errors)
    for key in ("long_term_price_intensity", "initial_price_intensity", "confidence"):
        pricing[key] = _bounded(pricing.get(key), f"pricing.{key}", errors)
    regular_amount = pricing.get("regular_amount")
    if regular_amount is not None:
        billing_period = pricing.get("billing_period", "unknown")
        regular_monthly = (
            regular_amount / 12.0
            if billing_period == "yearly"
            else regular_amount * 30.0
            if billing_period == "daily"
            else regular_amount
        )
        pricing["regular_monthly_amount"] = round(regular_monthly, 4)
        pricing["long_term_price_intensity"] = _price_intensity(regular_monthly)
        intro_amount = pricing.get("introductory_amount")
        if intro_amount is not None:
            pricing["initial_price_intensity"] = _price_intensity(intro_amount)
            promotion_months = pricing.get("promotion_duration_months")
            if promotion_months is not None:
                bounded_months = min(max(promotion_months, 0.0), 12.0)
                pricing["effective_first_year_monthly_amount"] = round(
                    (intro_amount * bounded_months + regular_monthly * (12.0 - bounded_months)) / 12.0,
                    4,
                )
        else:
            pricing["initial_price_intensity"] = pricing["long_term_price_intensity"]

    trial = normalized.setdefault("trial", {})
    if trial.get("available", "unknown") not in TRI_STATE_VALUES:
        errors.append("trial.available must be yes, no, or unknown")
    trial["days"] = _number_or_none(trial.get("days"), "trial.days", errors)
    trial["strength"] = _bounded(trial.get("strength"), "trial.strength", errors)
    trial["confidence"] = _bounded(trial.get("confidence"), "trial.confidence", errors)
    if trial.get("available") == "no":
        trial["days"] = None
        trial["strength"] = 0.0
    elif trial.get("available") == "yes" and trial.get("days") is not None:
        trial["strength"] = round(min(max(float(trial["days"]) / 14.0, 0.25), 1.0), 4)

    privacy = normalized.setdefault("privacy", {})
    if privacy.get("data_access_required", "unknown") not in TRI_STATE_VALUES:
        errors.append("privacy.data_access_required must be yes, no, or unknown")
    for key in ("privacy_intensity", "data_action_intensity", "confidence"):
        privacy[key] = _bounded(privacy.get(key), f"privacy.{key}", errors)
    privacy["data_types"] = [str(item)[:80] for item in privacy.get("data_types", [])]
    if privacy.get("data_access_required") == "no":
        privacy["data_types"] = []
        privacy["privacy_intensity"] = 0.0
        privacy["data_action_intensity"] = 0.0

    finance = normalized.setdefault("finance", {})
    context_scope = finance.get("context_scope")
    if context_scope in (None, ""):
        context_scope = _infer_financial_context_scope(raw_text, finance)
    elif context_scope not in FINANCIAL_CONTEXT_SCOPES:
        errors.append("finance.context_scope is unsupported")
    finance["context_scope"] = context_scope
    finance["expected_annual_return_pct"] = _rate_or_none(
        finance.get("expected_annual_return_pct"),
        "finance.expected_annual_return_pct",
        errors,
    )
    for key in ("market_risk", "liquidity_constraint", "leverage_intensity", "assurance", "confidence"):
        finance[key] = _bounded(finance.get(key), f"finance.{key}", errors)

    market = normalized.setdefault("market", {})
    if market.get("competition_intensity", "unknown") not in MARKET_LEVELS:
        errors.append("market.competition_intensity is unsupported")
    if market.get("economic_outlook", "unknown") not in ECONOMIC_OUTLOOKS:
        errors.append("market.economic_outlook is unsupported")
    market["confidence"] = _bounded(market.get("confidence"), "market.confidence", errors)

    signals = normalized.setdefault("behavioral_signals", {})
    for key in ("innovation_fit", "trust_requirement", "social_spread"):
        signals[key] = _bounded(signals.get(key), f"behavioral_signals.{key}", errors)
    normalized.setdefault("promotions", [])
    normalized.setdefault("field_sources", {})
    normalized.setdefault("legacy_profile", {})
    normalized.setdefault("provenance", {})
    normalized["unknown_fields"] = collect_unknown_fields(normalized)
    normalized["confidence_summary"] = build_confidence_summary(normalized)
    if errors:
        raise ScenarioValidationError(errors)
    return normalized


def _price_intensity(monthly_amount: float) -> float:
    if monthly_amount <= 0:
        return 0.0
    if monthly_amount < 20:
        return 0.2
    if monthly_amount < 50:
        return 0.45
    if monthly_amount < 100:
        return 0.7
    return 0.9


def collect_unknown_fields(definition: dict[str, Any]) -> list[str]:
    checks = {
        "product.name": definition.get("product", {}).get("name"),
        "target_behavior.stage": definition.get("target_behavior", {}).get("stage"),
        "pricing.regular_amount": definition.get("pricing", {}).get("regular_amount"),
        "trial.available": definition.get("trial", {}).get("available"),
        "privacy.data_access_required": definition.get("privacy", {}).get("data_access_required"),
        "market.competition_intensity": definition.get("market", {}).get("competition_intensity"),
        "market.economic_outlook": definition.get("market", {}).get("economic_outlook"),
    }
    return [
        field
        for field, value in checks.items()
        if value in (None, "", "unknown")
    ]


def build_confidence_summary(definition: dict[str, Any]) -> dict[str, Any]:
    values = [
        definition.get("product", {}).get("confidence", 0.0),
        definition.get("target_behavior", {}).get("confidence", 0.0),
        definition.get("pricing", {}).get("confidence", 0.0),
        definition.get("trial", {}).get("confidence", 0.0),
        definition.get("privacy", {}).get("confidence", 0.0),
        definition.get("finance", {}).get("confidence", 0.0),
        definition.get("market", {}).get("confidence", 0.0),
    ]
    known = [float(value) for value in values if float(value or 0.0) > 0]
    overall = round(sum(known) / len(known), 3) if known else 0.0
    coverage = round(len(known) / len(values), 3)
    return {
        "overall": overall,
        "field_coverage": coverage,
        "known_sections": len(known),
        "total_sections": len(values),
        "level": "high" if overall >= 0.75 and coverage >= 0.7 else ("medium" if overall >= 0.5 else "low"),
    }


def scenario_definition_to_profile(definition: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_scenario_definition(definition)
    profile = deepcopy(normalized.get("legacy_profile", {}))
    product = normalized["product"]
    pricing = normalized["pricing"]
    trial = normalized["trial"]
    privacy = normalized["privacy"]
    finance = normalized["finance"]
    market = normalized["market"]
    signals = normalized["behavioral_signals"]
    profile.update(
        {
            "product_category": product["category"],
            "product_category_label": product["category_label"],
            "product_category_confidence": product["confidence"],
            "price_amount": pricing["regular_amount"],
            "price_period": pricing["billing_period"],
            "regular_price_amount": pricing["regular_amount"],
            "regular_price_period": pricing["billing_period"],
            "regular_monthly_price": pricing["regular_monthly_amount"],
            "introductory_price_amount": pricing["introductory_amount"],
            "promotion_duration_months": pricing["promotion_duration_months"],
            "effective_first_year_monthly_price": pricing["effective_first_year_monthly_amount"],
            "price_intensity": pricing["long_term_price_intensity"],
            "long_term_price_intensity": pricing["long_term_price_intensity"],
            "initial_price_intensity": pricing["initial_price_intensity"],
            "trial_available": trial["available"] == "yes",
            "trial_days": trial["days"],
            "trial_strength": trial["strength"] if trial["available"] == "yes" else 0.0,
            "privacy_intensity": privacy["privacy_intensity"],
            "data_action_intensity": privacy["data_action_intensity"],
            "financial_context_active": bool(finance.get("active")),
            "financial_product_type": finance.get("product_type", "not_financial"),
            "financial_context_scope": finance.get(
                "context_scope", "not_financial"
            ),
            "expected_annual_return_pct": finance["expected_annual_return_pct"],
            "principal_protection": finance.get("principal_protection"),
            "financial_market_risk": finance["market_risk"],
            "liquidity_constraint": finance["liquidity_constraint"],
            "leverage_intensity": finance["leverage_intensity"],
            "financial_assurance": finance["assurance"],
            "innovation_fit": signals["innovation_fit"],
            "trust_requirement": signals["trust_requirement"],
            "social_spread": signals["social_spread"],
            "market_competition_intensity": market["competition_intensity"],
            "economic_outlook": market["economic_outlook"],
            "market_competition_pressure": {
                "low": 0.15, "medium": 0.5, "high": 1.0, "unknown": 0.0,
            }[market["competition_intensity"]],
            "economic_pressure": {
                "expansion": 0.0, "stable": 0.2, "slowdown": 0.65,
                "recession": 1.0, "unknown": 0.0,
            }[market["economic_outlook"]],
            "economic_tailwind": 1.0 if market["economic_outlook"] == "expansion" else 0.0,
            "target_behavior_stage": normalized["target_behavior"]["stage"],
            "target_behavior_action": normalized["target_behavior"].get(
                "action",
                normalized["target_behavior"].get("action_label", "unknown"),
            ),
            "scenario_definition_version": SCENARIO_DEFINITION_VERSION,
            "scenario_unknown_fields": normalized["unknown_fields"],
            "scenario_confidence": normalized["confidence_summary"],
        }
    )
    if "consumer_product" in normalized:
        profile["consumer_product"] = deepcopy(normalized["consumer_product"])
        profile["consumer_factors_use"] = "descriptive_only_no_additional_rule_coefficients"
    return profile


def _version_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "scenario_version_id": row["scenario_version_id"],
        "scenario_id": row["scenario_id"],
        "version_number": row["version_number"],
        "raw_text": row["raw_text"],
        "definition": json.loads(row["definition_json"]),
        "parser_source": row["parser_source"],
        "parser_model": row["parser_model"],
        "created_at": row["created_at"],
    }


def get_scenario(
    connection: sqlite3.Connection,
    scenario_id: str,
    scenario_version_id: str | None = None,
    *,
    include_versions: bool = True,
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM scenarios WHERE scenario_id = ?", (scenario_id,)
    ).fetchone()
    if row is None:
        return None
    version_id = scenario_version_id or row["current_version_id"]
    version_row = connection.execute(
        "SELECT * FROM scenario_versions WHERE scenario_id = ? AND scenario_version_id = ?",
        (scenario_id, version_id),
    ).fetchone()
    if version_row is None:
        return None
    result = {
        "scenario_id": row["scenario_id"],
        "name": row["name"],
        "status": row["status"],
        "current_version_id": row["current_version_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "archived_at": row["archived_at"],
        "current_version": _version_record(version_row),
    }
    if include_versions:
        result["versions"] = [
            _version_record(item)
            for item in connection.execute(
                "SELECT * FROM scenario_versions WHERE scenario_id = ? ORDER BY version_number DESC",
                (scenario_id,),
            ).fetchall()
        ]
    return result


def list_scenarios(
    connection: sqlite3.Connection, *, include_archived: bool = False
) -> list[dict[str, Any]]:
    where = "" if include_archived else "WHERE s.status != 'archived'"
    rows = connection.execute(
        f"""
        SELECT s.*, v.version_number, v.raw_text, v.definition_json,
               v.parser_source, v.parser_model, v.created_at AS version_created_at
        FROM scenarios s
        JOIN scenario_versions v ON v.scenario_version_id = s.current_version_id
        {where}
        ORDER BY s.updated_at DESC
        """
    ).fetchall()
    return [
        {
            "scenario_id": row["scenario_id"],
            "name": row["name"],
            "status": row["status"],
            "current_version_id": row["current_version_id"],
            "version_number": row["version_number"],
            "raw_text": row["raw_text"],
            "definition": json.loads(row["definition_json"]),
            "parser_source": row["parser_source"],
            "parser_model": row["parser_model"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def create_scenario(
    connection: sqlite3.Connection,
    *,
    name: str,
    raw_text: str,
    definition: dict[str, Any],
    status: str = "draft",
    parser_source: str = "rules_v2",
    parser_model: str | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ScenarioValidationError(["name cannot be empty"])
    if len(clean_name) > 160:
        raise ScenarioValidationError(["name must be 160 characters or fewer"])
    if status not in {"draft", "confirmed"}:
        raise ScenarioValidationError(["status must be draft or confirmed"])
    normalized = normalize_scenario_definition({**definition, "raw_text": raw_text})
    normalized["provenance"]["human_confirmed"] = status == "confirmed"
    timestamp = _now()
    scenario_id = _stable_id("scenario", clean_name, timestamp)
    version_id = _stable_id("scenario_version", scenario_id, 1, timestamp)
    with (connection if commit else nullcontext()):
        connection.execute(
            "INSERT INTO scenarios VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (scenario_id, clean_name, status, version_id, timestamp, timestamp),
        )
        connection.execute(
            """
            INSERT INTO scenario_versions (
                scenario_version_id, scenario_id, version_number, raw_text,
                definition_json, parser_source, parser_model, created_at
            ) VALUES (?, ?, 1, ?, ?, ?, ?, ?)
            """,
            (
                version_id, scenario_id, raw_text.strip(), _json_dump(normalized),
                parser_source, parser_model, timestamp,
            ),
        )
    return get_scenario(connection, scenario_id)  # type: ignore[return-value]


def update_scenario(
    connection: sqlite3.Connection,
    scenario_id: str,
    *,
    name: str,
    raw_text: str,
    definition: dict[str, Any],
    status: str,
    parser_source: str = "human_edit",
    parser_model: str | None = None,
) -> dict[str, Any] | None:
    existing = get_scenario(connection, scenario_id, include_versions=False)
    if existing is None:
        return None
    if existing["status"] == "archived":
        raise ScenarioValidationError(["archived scenarios cannot be edited"])
    clean_name = name.strip()
    if not clean_name or len(clean_name) > 160:
        raise ScenarioValidationError(["name must contain 1 to 160 characters"])
    if status not in {"draft", "confirmed"}:
        raise ScenarioValidationError(["status must be draft or confirmed"])
    normalized = normalize_scenario_definition({**definition, "raw_text": raw_text})
    normalized["provenance"]["human_confirmed"] = status == "confirmed"
    existing_definition = deepcopy(existing["current_version"]["definition"])
    candidate_definition = deepcopy(normalized)
    for comparable in (existing_definition, candidate_definition):
        provenance = comparable.get("provenance")
        if isinstance(provenance, dict):
            provenance.pop("human_confirmed", None)
    content_unchanged = (
        clean_name == existing["name"]
        and raw_text.strip() == existing["current_version"]["raw_text"]
        and _json_dump(candidate_definition) == _json_dump(existing_definition)
    )
    status_is_meaningful_promotion = (
        existing["status"] == "draft" and status == "confirmed"
    )
    if content_unchanged and not status_is_meaningful_promotion:
        raise ScenarioValidationError(
            ["scenario has no changes; edit it before saving"]
        )
    next_version = int(existing["current_version"]["version_number"]) + 1
    timestamp = _now()
    version_id = _stable_id("scenario_version", scenario_id, next_version, timestamp)
    with connection:
        connection.execute(
            """
            INSERT INTO scenario_versions (
                scenario_version_id, scenario_id, version_number, raw_text,
                definition_json, parser_source, parser_model, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version_id, scenario_id, next_version, raw_text.strip(),
                _json_dump(normalized), parser_source, parser_model, timestamp,
            ),
        )
        connection.execute(
            "UPDATE scenarios SET name = ?, status = ?, current_version_id = ?, updated_at = ? WHERE scenario_id = ?",
            (clean_name, status, version_id, timestamp, scenario_id),
        )
    return get_scenario(connection, scenario_id)


def archive_scenario(connection: sqlite3.Connection, scenario_id: str) -> bool:
    timestamp = _now()
    with connection:
        cursor = connection.execute(
            "UPDATE scenarios SET status = 'archived', archived_at = ?, updated_at = ? WHERE scenario_id = ? AND status != 'archived'",
            (timestamp, timestamp, scenario_id),
        )
    return cursor.rowcount > 0


def clone_scenario(
    connection: sqlite3.Connection, scenario_id: str, *, name: str | None = None
) -> dict[str, Any] | None:
    existing = get_scenario(connection, scenario_id, include_versions=False)
    if existing is None:
        return None
    version = existing["current_version"]
    cloned_definition = deepcopy(version["definition"])
    cloned_definition["provenance"]["human_confirmed"] = False
    cloned_definition["provenance"]["cloned_from"] = {
        "scenario_id": scenario_id,
        "scenario_version_id": version["scenario_version_id"],
    }
    return create_scenario(
        connection,
        name=(name or f"{existing['name']} copy").strip(),
        raw_text=version["raw_text"],
        definition=cloned_definition,
        status="draft",
        parser_source="clone",
        parser_model=version["parser_model"],
    )


def resolve_scenario_reference(
    connection: sqlite3.Connection,
    *,
    scenario_id: str,
    scenario_version_id: str | None = None,
) -> dict[str, Any] | None:
    scenario = get_scenario(
        connection,
        scenario_id,
        scenario_version_id,
        include_versions=False,
    )
    if scenario is None or scenario["status"] == "archived":
        return None
    version = scenario["current_version"]
    return {
        "scenario_id": scenario_id,
        "scenario_version_id": version["scenario_version_id"],
        "scenario_name": scenario["name"],
        "scenario_status": scenario["status"],
        "raw_text": version["raw_text"],
        "definition": version["definition"],
        "profile": scenario_definition_to_profile(version["definition"]),
    }
