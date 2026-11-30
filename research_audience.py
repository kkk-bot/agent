"""Resolve explicit audience descriptions against the local population database."""
from __future__ import annotations

import re

from population_db import AGE_GROUPS, DEFAULT_COUNTRY, get_cohort_options

LEVELS = ("province", "city", "county")
LOCATION_LABELS = {"province": "省份", "city": "城市", "county": "区县"}
ATTRIBUTES = {
    "gender": {"female": ("女性", "女生", "女用户"), "male": ("男性", "男生", "男用户")},
    "urban_rural": {"urban": ("城镇", "城市地区", "城区"), "rural": ("农村", "乡村")},
    "income_band": {"high": ("高收入",), "middle": ("中等收入", "中收入"), "low": ("低收入",)},
}


def _contains_name(text: str, name: str) -> bool:
    if not name:
        return False
    alias = re.sub(r"[省市]$", "", name)
    return name in text or (len(alias) >= 2 and alias in text)


def _location_filters(connection, text: str, previous: dict) -> tuple[dict, str]:
    rows = connection.execute(
        "SELECT DISTINCT province, city, county FROM population_cells WHERE country = ?",
        (DEFAULT_COUNTRY,),
    )
    locations = [tuple(row[name] or "" for name in LEVELS) for row in rows]
    names = {
        level: {location[index] for location in locations
                if _contains_name(text, location[index])}
        for index, level in enumerate(LEVELS)
    }
    # A municipal province and its same-named city are one selection.
    if not names["county"]:
        district_text = re.sub(r"地区|区域|城区|市区|辖区|全区", "", text)
        if re.search(r"(某个|某一|一个|哪个|某)\s*(区|县)|[\u4e00-\u9fff]{2,}(?:区|县)(?!级|域)", district_text):
            return {}, "请提供数据库中可识别的区县全名，并注明所属省市。"
    if (not any(names.values()) and
            re.search(r"[\u4e00-\u9fff]{2,}(?:省|市)(?!场|民)", text)):
        return {}, "请核对省市名称，或提供数据库中的完整地名。"
    if not any(names.values()):
        if any(word in text for word in ("全国", "全部人群", "地区不限")):
            return {}, ""
        return {key: previous[key] for key in LEVELS if key in previous}, ""

    selected = {key: values for key, values in names.items() if values}
    if "county" in selected and "city" not in selected and "province" not in selected:
        selected.update({key: {previous[key]} for key in ("province", "city") if key in previous})
    candidates = [location for location in locations if all(
        location[LEVELS.index(key)] in values for key, values in selected.items()
    )]
    level = max(LEVELS.index(key) for key, values in names.items() if values)
    choices = sorted({location[:level + 1] for location in candidates})
    if len(choices) != 1 or any(len(values) > 1 for values in names.values()):
        suffix = "、".join(" / ".join(dict.fromkeys(value for value in row if value))
                          for row in choices[:6])
        return {}, "请确认一个明确的省市区。" + (f"候选：{suffix}" if suffix else "当前地名不属于同一范围。")
    return {key: value for key, value in zip(LEVELS, choices[0]) if value}, ""


def resolve_audience(connection, text: str, previous: dict | None = None) -> dict:
    previous = previous or {}
    text = text.strip()
    location, issue = _location_filters(connection, text, previous)
    if issue:
        return {"issue": issue, "filters": previous}
    options = get_cohort_options(connection)
    years = options["years"]
    requested_years = {int(year) for year in re.findall(r"(20\d{2})\s*年", text)}
    if not years or len(requested_years) > 1 or requested_years.difference(years):
        return {"issue": "请指定一个本地人口库支持的数据年份。", "filters": previous}
    year = next(iter(requested_years), previous.get("year") or max(years))
    filters = {"country": DEFAULT_COUNTRY, "year": year, "limit": 20, **location}
    if "county" in location:
        filters["region_level"] = "county"
    elif "city" in location:
        filters["region_level"] = "city"

    ages = {
        f"{start}-{end}" for start, end in
        re.findall(r"(?<!\d)(\d{1,2})\s*(?:[-–—~～至到])\s*(\d{1,2})\s*岁?", text)
    }
    ages.update(f"{age}+" for age in re.findall(r"(?<!\d)(\d{1,2})\s*(?:\+\s*岁?|岁及以上)", text))
    if (len(ages) > 1 or ages.difference(AGE_GROUPS)
            or (not ages and re.search(r"(?<!\d)\d{1,2}\s*岁|年轻人|青年人|中年人|老年人", text))):
        return {"issue": f"请使用一个现有年龄组，例如 {'、'.join(AGE_GROUPS[:5])} 岁。", "filters": previous}
    if ages:
        filters["age_group"] = next(iter(ages))
    elif previous.get("age_group") and "年龄不限" not in text:
        filters["age_group"] = previous["age_group"]

    for field, choices in ATTRIBUTES.items():
        matched = [value for value, aliases in choices.items() if any(alias in text for alias in aliases)]
        if len(matched) > 1:
            return {"issue": "描述里有互相冲突的人群条件，请明确每项取值。", "filters": previous}
        if matched:
            filters[field] = matched[0]
        elif previous.get(field):
            filters[field] = previous[field]
    if not location and not any(key in filters for key in (*ATTRIBUTES, "age_group")) and not any(
        word in text for word in ("全国", "全部人群", "地区不限")
    ):
        return {"issue": "请说明目标地区、年龄或其他人群条件，也可以输入「全国」。", "filters": previous}
    return {"filters": filters}
