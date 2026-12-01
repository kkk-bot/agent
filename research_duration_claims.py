"""Check duration statements against the corresponding product measurement."""

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from research_sources import PRODUCT_EVIDENCE, model_excerpt

DURATION_CHECK_VERSION = "duration_v1"
_METRICS = {"insulation_duration": "保温时长", "cleaning_soak_duration": "清洗浸泡时长"}
_METRIC = re.compile(r"(?P<cleaning_soak_duration>浸泡|泡洗|soak(?:ing)?)|"
                     r"(?P<insulation_duration>保温(?!\s*(?:午餐|便当)?[袋包杯瓶壶箱桶盒套层])|保热|"
                     r"heat retention|thermal retention|insulation duration|keeps?\s+(?:food\s+)?warm)", re.I)
_NUMBER = r"(?:\d+(?:\.\d+)?|[零〇一二两兩三四五六七八九十百千]+(?:点[零〇一二两兩三四五六七八九]+)?|半)"
_UNIT = r"(?:小时|钟头|分钟|秒钟|秒|hours?\b|hrs?\b|h\b|minutes?\b|mins?\b|seconds?\b|secs?\b|s\b)"
_LOWER = r"至少|起码|不少于|不低于|不短于|at least|>=|≥"
_UPPER = r"最长|最多|至多|不超过|不高于|不长于|up to|<=|≤"
_APPROXIMATE = r"大约|约莫|约|approximately|about"
_DURATION = re.compile(
    rf"(?<![\d.点])(?P<limit>{_LOWER}|{_UPPER}|{_APPROXIMATE}|超过|不足|小于|大于|[<>])?\s*"
    rf"(?P<first>{_NUMBER})\s*[个個]?\s*(?P<first_unit>{_UNIT})?"
    rf"(?:\s*(?:到|至|[-–—~～])\s*(?P<last>{_NUMBER})\s*[个個]?\s*(?P<last_unit>{_UNIT}))?"
    rf"(?(first_unit)|(?(last_unit)|(?!)))\s*(?P<around>左右)?", re.I,
)
_SENTENCE = re.compile(r"(?:[^。！？!?；;.\r\n]|(?<=\d)\.(?=\d))+[。！？!?；;.]?", re.I)
_CUT = re.compile(r"[,，、|｜]")
_METRIC_HEADER = re.compile(r"\s*(?:[-*|]\s*)?(?:保温|保热|清洗浸泡|浸泡)(?:时长|时间)?(?:如下)?\s*[:：。.]?\s*")
_NOT_A_FACT = re.compile(r"尚未|未测|未经测试|未能|未达到|没有|从未|无法|不能|假设|假定|假如|"
                          r"测试计划|待(?:另行)?(?:测试|验证)|(?:另行|另做|须|需|计划|建议)(?:进行)?(?:测试|验证)|"
                          r"(?:测试|试验|实验)(?:准备|耗时|用时|时长)|"
                          r"(?:能否|是否|能不能).{0,8}保温|"
                          r"想知道|希望|作为例子|举例|for example|not tested", re.I)
_OTHER_TIME = re.compile(rf"{_NUMBER}\s*[个個]?\s*(?:天|周|个月|日)|\d+\s*[:：]\s*\d+|"
                         r"(?:几|数|若干)\s*[个個]?\s*(?:小时|分钟|秒)")
_TEMPERATURE = r"-?\d+(?:\.\d+)?\s*(?:°\s*c|摄氏度)"
_TEMPERATURE_NAMES = {
    "ambient": ("室温", "环境温度", "室内温度", "ambient temperature"),
    "initial": ("初始水温", "初始内容物温度", "初始温度", "起始水温", "起始温度", "initial temperature"),
}
_STARTING_CONTENTS = re.compile(rf"(?:装入|加入|倒入)\s*(?:初始|温度为|水温为)?\s*(?P<temp>{_TEMPERATURE})\s*(?:的)?\s*(?:水|液体|食物)", re.I)
_SCENARIO = re.compile(r"(?:适用于|适用场景\s*[:：]|在)\s*(?P<scene>通勤途中|通勤|室内|室外|户外|冷藏)(?:下|时|条件下)?")
_DIGITS = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2, "兩": 2}


@dataclass(frozen=True)
class DurationClaim:
    metric: str
    statement: str
    line: int
    relation: str
    minutes: tuple[str, ...]
    conditions: tuple[tuple[str, str], ...]
    span: tuple[int, int] | None
    context: str = ""


def _number(value: str) -> Decimal:
    if value == "半":
        return Decimal("0.5")
    if value[0].isascii():
        return Decimal(value)
    integer, separator, fraction = value.partition("点")
    if all(part in _DIGITS for part in integer):
        total = int("".join(str(_DIGITS[part]) for part in integer))
    else:
        total, digit = 0, None
        for part in integer:
            if part in "十百千":
                total += (1 if digit is None else digit) * {"十": 10, "百": 100, "千": 1000}[part]
                digit = None
            else:
                digit = _DIGITS[part]
        total += digit or 0
    return Decimal(f"{total}." + "".join(str(_DIGITS[part]) for part in fraction)) if separator else Decimal(total)


def _decimal_text(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _minutes(number: str, unit: str) -> str:
    factor = 60 if unit in {"小时", "钟头", "h", "hr", "hrs", "hour", "hours"} else 1
    amount = _number(number)
    if unit.startswith(("秒", "sec")) or unit == "s":
        return _decimal_text(amount / 60)
    return _decimal_text(amount * factor)


def _conditions(text: str) -> tuple[tuple[str, str], ...]:
    found = set()
    for kind, labels in _TEMPERATURE_NAMES.items():
        names = "|".join(labels)
        matches = re.finditer(rf"(?:{names})\s*(?:为|是|[:：])?\s*(?P<temp>{_TEMPERATURE})|"
                              rf"(?P<reverse>{_TEMPERATURE})\s*(?:的\s*)?(?:{names})", text, re.I)
        for match in matches:
            value = re.match(r"-?\d+(?:\.\d+)?", match["temp"] or match["reverse"]).group()
            found.add((kind, _decimal_text(Decimal(value)) + "℃"))
    for match in _STARTING_CONTENTS.finditer(text):
        value = re.match(r"-?\d+(?:\.\d+)?", match["temp"]).group()
        found.add(("initial", _decimal_text(Decimal(value)) + "℃"))
    temperatures = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*c|摄氏度)", text, re.I)
    observed = {_decimal_text(Decimal(value)) + "℃" for value in temperatures}
    found.update(("unclassified_temperature", value) for value in observed - {value for _, value in found})
    for match in _SCENARIO.finditer(text):
        found.add(("scene", "通勤" if match["scene"].startswith("通勤") else match["scene"]))
    return tuple(sorted(found))


def _comparison(match: re.Match, prefix: str) -> tuple[str, tuple[str, ...]]:
    first = _minutes(match["first"], match["first_unit"] or match["last_unit"])
    limit = (match["limit"] or "").strip()
    if not limit:
        # Covers Chinese qualifiers placed before the metric label.
        qualifier = re.search(rf"({_LOWER}|{_UPPER}|{_APPROXIMATE})\s*(?:可|能)?\s*(?:保温|浸泡)\s*(?:时长)?\s*$", prefix)
        limit = qualifier[1] if qualifier else ""
    if match["last"]:
        last = _minutes(match["last"], match["last_unit"])
        if limit or match["around"] or Decimal(first) > Decimal(last):
            return "unresolved", ()
        return "range", (first, last)
    for pattern, relation in ((_LOWER, "minimum"), (_UPPER, "maximum"),
                              (_APPROXIMATE, "approximate"), (r"超过|大于|>", "greater"),
                              (r"不足|小于|<", "less")):
        if re.fullmatch(pattern, limit):
            return relation, (first,)
    return ("approximate" if match["around"] else "exact"), (first,)


def _extract(text: str, visible_source: str | None = None) -> tuple[str, list[DurationClaim]]:
    def normalize(value):
        return unicodedata.normalize("NFKC", value).casefold()

    pieces = []
    offset = cursor = 0
    claims = []
    pending_conditions = ()
    pending_context = pending_metric = ""
    previous_line = 0
    for sentence in _SENTENCE.finditer(text):
        line = text.count("\n", 0, sentence.start()) + 1
        if line != previous_line:
            pending_conditions = ()
            pending_context = pending_metric = ""
        previous_line = line
        gap = normalize(text[cursor:sentence.start()])
        body = normalize(sentence.group())
        start = offset + len(gap)
        offset = start + len(body)
        cursor = sentence.end()
        pieces.extend((gap, body))
        raw = sentence.group().strip()
        if visible_source is not None and (raw not in visible_source or model_excerpt(raw) != raw):
            pending_conditions = ()
            pending_context = pending_metric = ""
            continue
        labels = list(_METRIC.finditer(body))
        times = list(_DURATION.finditer(body))
        if not labels and not pending_metric:
            pending_conditions = _conditions(body) if not times else ()
            pending_context = raw if pending_conditions else ""
            continue
        if not times:
            is_question = body.endswith(("?", "？"))
            if _OTHER_TIME.search(body) and not _NOT_A_FACT.search(body) and not is_question:
                metric = labels[-1].lastgroup if labels else pending_metric
                claims.append(DurationClaim(metric, raw, line, "unresolved", (), (), None))
            pending_metric = labels[-1].lastgroup if labels and _METRIC_HEADER.fullmatch(body) else ""
            if pending_metric:
                pending_context += raw
            continue
        previous = 0
        carried = pending_conditions
        context = pending_context
        metric = pending_metric
        pending_conditions = ()
        pending_context = pending_metric = ""
        for match in times:
            limit_before = body[previous:match.start()]
            preceding = [label for label in labels if previous <= label.start() < match.start()]
            # A repeated number with no new metric is only supported as an explicit range.
            if not preceding and previous == 0:
                following = next((label for label in labels if label.start() >= match.end()), None)
                if following and not _CUT.search(body[match.end():following.start()]):
                    preceding = [following]
            new_metric = preceding[-1].lastgroup if preceding else ""
            missing_label = not new_metric and bool(previous and metric)
            metric = new_metric or metric
            clause = _CUT.split(limit_before)[-1]
            suffix = _CUT.split(body[match.end():], maxsplit=1)[0]
            if (not metric or body.endswith(("?", "？")) or _NOT_A_FACT.search(clause + suffix)
                    or (not limit_before.strip() and re.match(r"保温(?:测试|试验)", suffix))):
                previous = match.end()
                continue
            relation, minutes = _comparison(match, limit_before)
            attached_half = (match["first"] == "半" and re.search(r"\d\s*[个個]?\s*$", limit_before)) or suffix.startswith("半")
            if missing_label or attached_half or len({label.lastgroup for label in preceding}) > 1:
                relation, minutes = "unresolved", ()
            condition_text = limit_before
            tail = body[match.end():]
            if not _METRIC.search(tail) and not _DURATION.search(tail):
                condition_text += " " + tail
            conditions = tuple(sorted(set(carried) | set(_conditions(condition_text))))
            if any(kind == "unclassified_temperature" for kind, _ in conditions):
                relation, minutes = "unresolved", ()
            claims.append(DurationClaim(metric, raw, line, relation, minutes, conditions,
                                        (start + match.start(), start + match.end()), context))
            carried, context = (), ""
            previous = match.end()
    return "".join(pieces) + normalize(text[cursor:]), claims


def non_duration_text(text: str) -> str:
    """Leave the other numeric values to the existing product checks."""
    normalized, claims = _extract(text)
    for claim in reversed(claims):
        if claim.span:
            start, end = claim.span
            normalized = normalized[:start] + " " + normalized[end:]
    return normalized


def verify_duration_claims(copy: str, shared_facts: str, sources: list[dict]) -> dict:
    """Match each assertion to one scoped fact or source sentence, including its conditions."""
    _, claims = _extract(copy)
    if not claims:
        return {"version": DURATION_CHECK_VERSION, "claims": []}

    evidence = []
    for claim in _extract(shared_facts)[1]:
        evidence.append((claim, {"source_type": "product_facts", "title": "已确认商品信息",
                                 "statement": claim.context + claim.statement}))
    for source in sources:
        if source["source_type"] not in PRODUCT_EVIDENCE:
            continue
        excerpt = model_excerpt(source["content"])
        for claim in _extract(source["content"], visible_source=excerpt)[1]:
            # Bind positions to the raw chunk and restrict evidence to model-visible sentences.
            evidence.append((claim, {**{key: source[key] for key in ("source_type", "title", "version", "version_id", "chunk_id")},
                                    "line": source["start_line"] + claim.line - 1, "statement": claim.context + claim.statement}))

    checks = []
    for claim in claims:
        result = {"metric": claim.metric, "label": _METRICS[claim.metric], "statement": claim.statement,
                  "relation": claim.relation, "minutes": list(claim.minutes), "conditions": dict(claim.conditions)}
        relevant = [(fact, origin) for fact, origin in evidence if fact.metric == claim.metric and fact.minutes
                    and len(dict(fact.conditions)) == len(fact.conditions)]
        exact = [(fact, origin) for fact, origin in relevant if fact.relation == claim.relation and fact.minutes == claim.minutes]
        matched = next(((fact, origin) for fact, origin in exact if fact.conditions == claim.conditions), None)
        conflict = next((origin for fact, origin in relevant if fact.minutes != claim.minutes
                         and fact.relation == claim.relation and (fact.conditions == claim.conditions
                         or (not fact.conditions and origin["source_type"] == "product_facts"))), None)
        if not claim.minutes or len(dict(claim.conditions)) != len(claim.conditions):
            result.update(issue="unresolved", message="这句的时长或测试条件有歧义，请改写为明确的测量声明。")
        elif matched and conflict:
            result.update(issue="conflict", message="同一指标和测试条件有不同的时长记录，请核对本次适用的依据。", reference=conflict)
        elif matched:
            result["evidence"] = matched[1]
        elif exact:
            fact, origin = exact[0]
            condition_text = "、".join({"ambient": "室温", "initial": "初始温度", "scene": "适用场景"}[key] + " " + value
                                      for key, value in fact.conditions)
            result.update(issue="conditions", message=f"请按引用原文核对测试条件{('（' + condition_text + '）') if condition_text else ''}。", reference=origin)
        elif relevant:
            result.update(issue="measurement", message="同一指标的时长数值或限定方式与依据不一致。", reference=relevant[0][1])
        else:
            result.update(issue="missing", message=f"缺少{_METRICS[claim.metric]}依据，请补充对应的测试或规格资料。")
        checks.append(result)
    return {"version": DURATION_CHECK_VERSION, "claims": checks}
