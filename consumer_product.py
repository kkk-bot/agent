"""Additive consumer-product contract; does not invent simulation coefficients."""

import re
from copy import deepcopy

VERSION = "consumer_product_v1"
PRODUCT_TYPES = {
    "digital": "数字产品", "subscription": "订阅服务", "physical": "实体商品",
    "service": "生活服务", "platform": "平台型产品", "hybrid": "混合产品",
    "other": "其他",
}
FACTORS = {
    "data_authorization": "数据授权", "delivery": "配送", "safety": "安全",
    "durability": "耐用性", "after_sales": "售后", "learning_cost": "学习成本",
    "quality": "质量", "convenience": "便利性",
}
STAGES = ("awareness", "consideration", "trial", "adoption", "purchase", "renewal", "retention", "churn")
TEXT_FIELDS = ("name", "value_proposition", "usage_context", "purchase_barriers", "alternatives", "risks")


def parse_consumer_product(text):
    """Conservative extraction: copy labelled clauses, never infer absent terms."""
    result = {"version": VERSION, "type": "other", "factors": {}, "behaviors": {}}
    labels = dict(zip(TEXT_FIELDS, ("产品名称", "价值主张", "使用场景", "购买阻力", "替代方案", "风险")))
    for key, label in labels.items():
        match = re.search(rf"(?:^|[\n；;。])\s*{label}\s*[:：]\s*([^\n；;。]+)", text)
        result[key] = match.group(1).strip() if match else ""
    for key, label in PRODUCT_TYPES.items():
        if re.search(rf"产品类型\s*[:：]\s*{label}(?=$|[\s；;。])", text):
            result["type"] = key
            break
    for key, label in FACTORS.items():
        match = re.search(rf"(?:^|[\n；;。])\s*{label}\s*[:：]\s*([^\n；;。]+)", text)
        detail = match.group(1).strip() if match else ""
        state = "not_applicable" if detail == "不适用" else "unknown" if detail in ("", "未知", "未说明") else "declared"
        result["factors"][key] = {"state": state, "detail": detail if state == "declared" else ""}
    return result


def normalize_consumer_product(value):
    if not isinstance(value, dict):
        raise ValueError("consumer_product must be an object")
    result = deepcopy(value)
    if result.get("version", VERSION) != VERSION:
        raise ValueError("consumer_product.version is unsupported")
    result["version"] = VERSION
    result.setdefault("type", "other")
    if not isinstance(result["type"], str) or result["type"] not in PRODUCT_TYPES:
        raise ValueError("consumer_product.type is unsupported")
    for key in TEXT_FIELDS:
        val = result.get(key, "")
        if not isinstance(val, str) or len(val) > 4000:
            raise ValueError(f"consumer_product.{key} must be text of at most 4000 characters")
        result[key] = val.strip()
    for group, keys, states in (
        ("factors", FACTORS, {"declared", "not_applicable", "unknown"}),
        ("behaviors", STAGES, {"applicable", "not_applicable", "unknown"}),
    ):
        entries = result.setdefault(group, {})
        if not isinstance(entries, dict) or set(entries) - set(keys):
            raise ValueError(f"consumer_product.{group} contains unsupported entries")
        for key in keys:
            entry = entries.setdefault(key, {"state": "unknown", "detail": ""})
            if not isinstance(entry, dict) or not isinstance(entry.get("state"), str) or entry.get("state") not in states:
                raise ValueError(f"consumer_product.{group}.{key}.state is unsupported")
            detail = entry.get("detail", "")
            if not isinstance(detail, str) or len(detail) > 4000:
                raise ValueError(f"consumer_product.{group}.{key}.detail is invalid")
            if entry["state"] == "declared" and not detail.strip():
                raise ValueError(f"consumer_product.{group}.{key} requires a description")
            entry["detail"] = detail.strip() if entry["state"] != "unknown" else ""
    return result


def behavior_applicability(definition, stage):
    contract = definition.get("consumer_product")
    if contract is None:
        return "unknown"
    return normalize_consumer_product(contract)["behaviors"].get(stage, {}).get("state", "unknown")
