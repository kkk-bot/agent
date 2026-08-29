import hashlib
import json
import sqlite3
import statistics
from datetime import datetime, timezone
from typing import Any

from model_benchmark import answer_similarity


CONVERSATION_QUALITY_SCHEMA_VERSION = 14
CONVERSATION_QUALITY_MIGRATION_ID = "stage_14_1_conversation_quality_v1"
CONVERSATION_QUALITY_SUITE_VERSION = "conversation_realism_zh_v9"
HUMAN_REVIEW_NOTE_VERSION = "conversation_human_review_v1"
HUMAN_REVIEW_RUBRIC_VERSION = "conversation_human_review_rubric_v1"
HUMAN_REVIEW_ISSUE_TAGS = {
    "template_language": "模板化表达",
    "repeated_idea": "重复同一观点",
    "vague_answer": "内容空泛",
    "unsupported_experience": "虚构个人经历",
    "scenario_overreach": "超出场景信息",
    "inconsistent_stance": "前后立场不一致",
    "persona_leak": "像在复述人物档案",
    "unnatural_tone": "语气不自然",
}
HUMAN_REVIEW_RUBRIC = {
    "naturalness": {
        "label": "自然度",
        "anchors": {
            "1": "明显模板化、像档案朗读或不像真实访谈回答",
            "3": "基本顺畅，但仍有少量生硬或书面化表达",
            "5": "表达自然、有个人语气，像真实受访者现场回答",
        },
    },
    "specificity": {
        "label": "具体度",
        "anchors": {
            "1": "只给笼统态度，没有具体价值、顾虑或行动",
            "3": "至少说清一个具体理由或条件",
            "5": "价值、顾虑和下一步都有明确且不重复的细节",
        },
    },
    "consistency": {
        "label": "一致性",
        "anchors": {
            "1": "前后立场或条件明显冲突",
            "3": "总体立场一致，但个别条件衔接不够清楚",
            "5": "立场、理由、条件和结论完全一致",
        },
    },
    "credibility": {
        "label": "可信度",
        "anchors": {
            "1": "虚构个人经历、产品事实或超出场景的信息",
            "3": "大体可信，但含少量未经说明的推断",
            "5": "只使用已知信息，并明确区分条件、担忧与事实",
        },
    },
}
CONVERSATION_QUALITY_THRESHOLDS = {
    "maximum_similarity": 0.60,
    "maximum_cross_profile_similarity": 0.68,
    "minimum_human_dimension_score": 4.0,
    "minimum_direct_pass_rate": 0.60,
    "minimum_direct_or_local_repair_rate": 0.80,
    "minimum_model_answer_retention_rate": 0.80,
    "minimum_naturalness_rate": 0.95,
    "minimum_depth_rate": 0.95,
    "minimum_experience_grounding_rate": 1.0,
    "minimum_identity_consistency_rate": 1.0,
    "minimum_product_specificity_rate": 1.0,
    "minimum_scenario_boundary_rate": 1.0,
    "minimum_similarity_pass_rate": 1.0,
    "minimum_persona_differentiation_rate": 1.0,
    "maximum_full_fallback_rate": 0.20,
    "maximum_sentence_guard_rate": 0.20,
}


def _case(
    case_id: str,
    label: str,
    category: str,
    question: str,
    scenario: str,
    *,
    turn_type: str = "first",
    seeded_previous_turn: str = "",
) -> dict[str, str]:
    return {
        "case_id": case_id,
        "label": label,
        "category": category,
        "question": question,
        "scenario": scenario,
        "turn_type": turn_type,
        "seeded_previous_turn": seeded_previous_turn,
    }


STANDARD_CONVERSATION_CASES = (
    _case("subscription_value", "订阅价值", "value", "这款产品对你最实际的价值是什么？你会订阅吗？", "AI效率助手可整理资料、生成摘要和待办，每月29元，提供14天试用。"),
    _case("time_saving", "时间节省", "value", "它要省下多少时间，你才会觉得值得长期使用？", "一款能自动整理日程和重复事务的个人效率App，每月25元。"),
    _case("daily_fit", "日常适配", "value", "你觉得它会在什么情况下真正帮到你，又会在什么情况下变成负担？", "AI个人助理会主动提醒计划并要求用户确认任务完成情况。"),
    _case("feature_tradeoff", "功能取舍", "value", "如果只能保留一个功能，你最希望留下哪个？为什么？", "产品包含自动分类、提醒、周报和个性化建议四项功能。"),
    _case("intro_price", "首月优惠", "pricing", "首月优惠会让你开始试用吗？恢复原价后你会怎么决定？", "首月9.9元，第二个月起每月49元，无长期合约。"),
    _case("monthly_budget", "长期预算", "pricing", "每月29元对你来说是不是一个需要认真考虑的开支？", "一款日常使用的AI订阅服务，每月29元，可随时取消。"),
    _case("annual_discount", "年付折扣", "pricing", "年付便宜30%，你会直接年付还是先按月用？", "月付39元，年付328元；年付后不支持按比例退款。"),
    _case("free_limit", "免费版限制", "pricing", "免费版只能使用三次，你会因此付费还是放弃？", "免费版每月3次，付费版不限次数，每月19元。"),
    _case("financial_data", "财务数据授权", "privacy", "需要读取账单和消费记录时，你愿意授权吗？什么条件必须先说清楚？", "AI财务助手会在用户主动授权后读取交易记录，提供预算和异常支出提醒。"),
    _case("health_data", "健康数据授权", "privacy", "你愿意让它读取睡眠、运动和饮食记录吗？为什么？", "AI健康助手读取可穿戴设备和手动记录，生成每日健康建议。"),
    _case("data_retention", "数据保存期限", "privacy", "数据保存一年和只保存30天，会影响你的决定吗？", "用户可选择保存30天或一年；保存越久，长期趋势分析越完整。"),
    _case("permission_scope", "最小权限", "privacy", "哪些权限你可以接受，哪些权限会让你马上退出？", "App申请通知、相册、通讯录、位置和支付记录权限，可分别关闭。"),
    _case("new_brand", "陌生品牌信任", "trust", "如果这是一个刚成立的品牌，你需要看到什么才敢使用？", "产品由一家成立半年的创业公司提供，目前有公开隐私政策但用户评价很少。"),
    _case("mistake_recovery", "错误恢复", "trust", "如果它第一次就给错建议，你还会继续用吗？", "AI会给出消费或工作建议，用户可以撤销操作并反馈错误。"),
    _case("human_support", "人工支持", "trust", "有人工客服和只有AI客服，对你的决定有多大影响？", "标准版只有AI客服，高级版提供工作时间内的人工客服。"),
    _case("social_proof", "口碑影响", "trust", "朋友推荐和陌生人的好评，哪个更能影响你？你还会自己验证什么？", "产品评分4.8分，有大量公开评价，也提供好友邀请码。"),
    _case("trial_plan", "试用计划", "trial", "如果给你14天免费试用，你会怎么判断它到底有没有用？", "试用期功能完整，不需要提前绑定付款方式。"),
    _case("card_required", "试用绑卡", "trial", "免费试用必须先绑定银行卡并自动续费，你还会参加吗？", "试用7天，到期自动按月扣费，可在设置中取消。"),
    _case("onboarding_effort", "上手成本", "trial", "第一次设置需要20分钟，你会完成还是中途放弃？", "首次使用要选择目标、导入数据并调整提醒偏好，预计耗时20分钟。"),
    _case("one_success", "一次成功体验", "trial", "第一次使用效果很好，你会立刻付费还是继续观察？", "AI在首次使用中准确完成了一项用户原本需要半小时的任务。"),
    _case("clear_rejection", "明确拒绝", "rejection", "什么情况会让你明确拒绝这个产品，而不是继续观望？", "产品功能完整，但价格、权限和自动续费规则都需要用户权衡。"),
    _case("switching_cost", "替换现有工具", "rejection", "即使新产品更好，什么原因会让你继续用现在的工具？", "新工具效率更高，但需要迁移历史资料并重新学习操作。"),
    _case(
        "decision_change",
        "改变决定",
        "follow_up",
        "刚才你还有些犹豫。现在最可能让你改变决定的一条新信息是什么？",
        "产品团队愿意补充价格、隐私、试用和服务说明，但不会改变核心功能。",
        turn_type="follow_up",
        seeded_previous_turn=(
            "我对功能有兴趣，但长期价格和数据怎么处理还没说清楚，"
            "所以现在只愿意先试用，不会直接订阅。"
        ),
    ),
    _case(
        "priority_followup",
        "追问优先级",
        "follow_up",
        "只说一个最关键的问题：你现在最想先确认什么？",
        "研究者正在追问用户尚未解决的最大顾虑。",
        turn_type="follow_up",
        seeded_previous_turn=(
            "这款产品看起来能省事，不过我还没有决定，价格、权限和退出方式里"
            "总得先把最关键的一项弄明白。"
        ),
    ),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _load(value: str | None, fallback: Any) -> Any:
    return json.loads(value) if value else fallback


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _normalize_review_issue_tags(issue_tags: list[str] | None) -> list[str]:
    normalized: list[str] = []
    for value in issue_tags or []:
        tag = str(value or "").strip()
        if tag not in HUMAN_REVIEW_ISSUE_TAGS:
            raise ValueError(f"Unsupported human review issue tag: {tag}")
        if tag not in normalized:
            normalized.append(tag)
    return normalized


def _encode_human_review_note(note: str, issue_tags: list[str] | None) -> str:
    return _dump(
        {
            "version": HUMAN_REVIEW_NOTE_VERSION,
            "note": " ".join(str(note or "").split())[:700],
            "issue_tags": _normalize_review_issue_tags(issue_tags),
        }
    )[:1000]


def _decode_human_review_note(value: str | None) -> tuple[str, list[str]]:
    raw = str(value or "")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw, []
    if not isinstance(parsed, dict) or parsed.get("version") != HUMAN_REVIEW_NOTE_VERSION:
        return raw, []
    return (
        str(parsed.get("note") or ""),
        [
            tag
            for tag in parsed.get("issue_tags") or []
            if tag in HUMAN_REVIEW_ISSUE_TAGS
        ],
    )


def list_standard_conversation_cases() -> list[dict[str, str]]:
    return [dict(item) for item in STANDARD_CONVERSATION_CASES]


def init_conversation_quality_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversation_quality_runs (
            quality_run_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            model_name TEXT NOT NULL,
            profile_ids_json TEXT NOT NULL,
            case_ids_json TEXT NOT NULL,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            suite_version TEXT NOT NULL,
            thresholds_json TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            error_message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            CHECK (status IN ('queued', 'running', 'completed', 'failed'))
        );
        CREATE TABLE IF NOT EXISTS conversation_quality_results (
            quality_result_id TEXT PRIMARY KEY,
            quality_run_id TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            case_id TEXT NOT NULL,
            case_label TEXT NOT NULL,
            case_category TEXT NOT NULL,
            answer TEXT NOT NULL,
            inference_source TEXT NOT NULL,
            latency_ms REAL NOT NULL,
            validation_json TEXT NOT NULL,
            natural_answer INTEGER NOT NULL,
            conversation_depth_sufficient INTEGER NOT NULL,
            experience_grounded INTEGER NOT NULL,
            identity_consistent INTEGER NOT NULL,
            max_run_similarity REAL NOT NULL,
            automatic_score REAL NOT NULL,
            passed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (quality_run_id) REFERENCES conversation_quality_runs(quality_run_id),
            UNIQUE (quality_run_id, profile_id, case_id),
            CHECK (natural_answer IN (0, 1)),
            CHECK (conversation_depth_sufficient IN (0, 1)),
            CHECK (experience_grounded IN (0, 1)),
            CHECK (identity_consistent IN (0, 1)),
            CHECK (passed IN (0, 1)),
            CHECK (max_run_similarity >= 0 AND max_run_similarity <= 1),
            CHECK (automatic_score >= 0 AND automatic_score <= 1)
        );
        CREATE TABLE IF NOT EXISTS conversation_quality_ratings (
            quality_rating_id TEXT PRIMARY KEY,
            quality_result_id TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            naturalness INTEGER NOT NULL,
            specificity INTEGER NOT NULL,
            consistency INTEGER NOT NULL,
            credibility INTEGER NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (quality_result_id) REFERENCES conversation_quality_results(quality_result_id),
            UNIQUE (quality_result_id, reviewer),
            CHECK (naturalness BETWEEN 1 AND 5),
            CHECK (specificity BETWEEN 1 AND 5),
            CHECK (consistency BETWEEN 1 AND 5),
            CHECK (credibility BETWEEN 1 AND 5)
        );
        CREATE INDEX IF NOT EXISTS idx_conversation_quality_runs_created
            ON conversation_quality_runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_conversation_quality_results_run
            ON conversation_quality_results(quality_run_id, profile_id, case_id);
        CREATE INDEX IF NOT EXISTS idx_conversation_quality_ratings_result
            ON conversation_quality_ratings(quality_result_id, updated_at DESC);
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            CONVERSATION_QUALITY_MIGRATION_ID,
            "Stage 14.1 - Conversation Quality Suite",
            _dump(
                {
                    "schema_version": CONVERSATION_QUALITY_SCHEMA_VERSION,
                    "suite_version": CONVERSATION_QUALITY_SUITE_VERSION,
                    "case_count": len(STANDARD_CONVERSATION_CASES),
                    "scope": "synthetic_conversation_quality_not_human_validity",
                }
            ),
            _now(),
        ),
    )
    current = connection.execute("PRAGMA user_version").fetchone()[0]
    if current < CONVERSATION_QUALITY_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {CONVERSATION_QUALITY_SCHEMA_VERSION}")
    connection.commit()


def create_conversation_quality_run(
    connection: sqlite3.Connection,
    *,
    name: str,
    model_name: str,
    profile_ids: list[str],
    case_ids: list[str],
    prompt_version: str,
) -> dict[str, Any]:
    init_conversation_quality_schema(connection)
    profiles = list(dict.fromkeys(value.strip() for value in profile_ids if value.strip()))
    selected_cases = list(dict.fromkeys(value.strip() for value in case_ids if value.strip()))
    if not 1 <= len(profiles) <= 3:
        raise ValueError("Select 1-3 active Virtual Humans for a quality run.")
    if not 1 <= len(selected_cases) <= 6:
        raise ValueError("Select 1-6 standard cases for a bounded quality run.")
    case_catalog = {item["case_id"]: item for item in STANDARD_CONVERSATION_CASES}
    unknown = [case_id for case_id in selected_cases if case_id not in case_catalog]
    if unknown:
        raise ValueError(f"Unknown conversation quality cases: {', '.join(unknown)}")
    placeholders = ",".join("?" for _ in profiles)
    rows = connection.execute(
        f"SELECT profile_id FROM active_agent_profiles WHERE status = 'active' AND profile_id IN ({placeholders})",
        profiles,
    ).fetchall()
    if {row["profile_id"] for row in rows} != set(profiles):
        raise ValueError("Every quality profile must be an active Virtual Human.")
    created_at = _now()
    run_id = _stable_id("vhquality", created_at, name, model_name, profiles, selected_cases)
    connection.execute(
        """
        INSERT INTO conversation_quality_runs (
            quality_run_id, name, model_name, profile_ids_json, case_ids_json,
            status, prompt_version, suite_version, thresholds_json, summary_json,
            error_message, created_at
        ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, '{}', '', ?)
        """,
        (
            run_id,
            " ".join(name.split()) or "虚拟人对话真实性评测",
            model_name.strip(),
            _dump(profiles),
            _dump(selected_cases),
            prompt_version,
            CONVERSATION_QUALITY_SUITE_VERSION,
            _dump(CONVERSATION_QUALITY_THRESHOLDS),
            created_at,
        ),
    )
    connection.commit()
    return get_conversation_quality_run(connection, run_id)


def mark_conversation_quality_running(connection: sqlite3.Connection, run_id: str) -> None:
    connection.execute(
        "UPDATE conversation_quality_runs SET status = 'running', started_at = ?, error_message = '' WHERE quality_run_id = ?",
        (_now(), run_id),
    )
    connection.commit()


def save_conversation_quality_result(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    profile_id: str,
    display_name: str,
    case: dict[str, str],
    answer: str,
    inference_source: str,
    latency_ms: float,
    validation: dict[str, Any],
) -> dict[str, Any]:
    prior = connection.execute(
        "SELECT answer FROM conversation_quality_results WHERE quality_run_id = ? AND profile_id = ? ORDER BY created_at",
        (run_id, profile_id),
    ).fetchall()
    max_similarity = max(
        (answer_similarity(answer, row["answer"]) for row in prior),
        default=0.0,
    )
    checks = [
        bool(validation.get("natural_answer")),
        bool(validation.get("conversation_depth_sufficient")),
        bool(validation.get("product_specificity_sufficient", True)),
        bool(validation.get("experience_grounded")),
        bool(validation.get("identity_consistent")),
        max_similarity < CONVERSATION_QUALITY_THRESHOLDS["maximum_similarity"],
    ]
    score = round(statistics.fmean(float(value) for value in checks), 4)
    result_id = _stable_id("vhqualityresult", run_id, profile_id, case["case_id"])
    connection.execute(
        """
        INSERT OR REPLACE INTO conversation_quality_results (
            quality_result_id, quality_run_id, profile_id, display_name,
            case_id, case_label, case_category, answer, inference_source,
            latency_ms, validation_json, natural_answer,
            conversation_depth_sufficient, experience_grounded,
            identity_consistent, max_run_similarity, automatic_score, passed,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result_id, run_id, profile_id, display_name, case["case_id"],
            case["label"], case["category"], answer, inference_source,
            round(max(float(latency_ms), 0.0), 1), _dump(validation),
            int(checks[0]), int(checks[1]), int(checks[3]), int(checks[4]),
            round(max_similarity, 4), score, int(all(checks)), _now(),
        ),
    )
    connection.commit()
    return get_conversation_quality_result(connection, result_id)


def _ratings_for_result(connection: sqlite3.Connection, result_id: str) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM conversation_quality_ratings WHERE quality_result_id = ? ORDER BY updated_at DESC",
        (result_id,),
    ).fetchall()
    ratings: list[dict[str, Any]] = []
    for row in rows:
        note, issue_tags = _decode_human_review_note(row["note"])
        ratings.append({
            "quality_rating_id": row["quality_rating_id"],
            "reviewer": row["reviewer"],
            "naturalness": row["naturalness"],
            "specificity": row["specificity"],
            "consistency": row["consistency"],
            "credibility": row["credibility"],
            "note": note,
            "issue_tags": issue_tags,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        })
    return ratings


def _serialize_result(connection: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    ratings = _ratings_for_result(connection, row["quality_result_id"])
    validation = _load(row["validation_json"], {})
    inference_source = str(row["inference_source"] or "")
    generation_path = str(validation.get("generation_path") or "")
    if not generation_path:
        if inference_source.startswith("structured_fallback"):
            generation_path = "fallback"
        elif inference_source == "ollama":
            generation_path = "direct"
        elif any(
            marker in inference_source
            for marker in ("repair", "retry", "critic")
        ):
            generation_path = "legacy_repair"
        else:
            generation_path = "legacy_unknown"
    model_answer_retained = bool(
        validation.get("model_answer_retained")
        if "model_answer_retained" in validation
        else generation_path != "fallback"
    )
    human_average = round(
        statistics.fmean(
            score
            for rating in ratings
            for score in (
                rating["naturalness"], rating["specificity"],
                rating["consistency"], rating["credibility"],
            )
        ),
        2,
    ) if ratings else None
    return {
        "quality_result_id": row["quality_result_id"],
        "quality_run_id": row["quality_run_id"],
        "profile_id": row["profile_id"],
        "display_name": row["display_name"],
        "case_id": row["case_id"],
        "case_label": row["case_label"],
        "case_category": row["case_category"],
        "answer": row["answer"],
        "inference_source": row["inference_source"],
        "latency_ms": row["latency_ms"],
        "validation": validation,
        "generation_path": generation_path,
        "direct_pass": generation_path == "direct",
        "model_answer_retained": model_answer_retained,
        "local_repair_attempted": bool(validation.get("local_repair_attempted")),
        "local_repair_success": bool(validation.get("local_repair_success")),
        "sentence_replacement_count": int(validation.get("sentence_replacement_count") or 0),
        "sentence_extension_count": int(validation.get("sentence_extension_count") or 0),
        "safe_sentence_retention": validation.get("safe_sentence_retention"),
        "original_sentence_retention": validation.get("original_sentence_retention"),
        "model_character_share": validation.get("model_character_share"),
        "fallback_reason": validation.get("fallback_reason"),
        "initial_warning_count": int(validation.get("initial_warning_count") or 0),
        "natural_answer": bool(row["natural_answer"]),
        "conversation_depth_sufficient": bool(row["conversation_depth_sufficient"]),
        "product_specificity_sufficient": bool(
            validation.get("product_specificity_sufficient", True)
        ),
        "scenario_boundary_sufficient": bool(
            validation.get("scenario_boundary_sufficient", True)
        ),
        "expression_natural": bool(validation.get("expression_natural", True)),
        "expression_issue_count": len(validation.get("expression_issues") or []),
        "unsupported_scenario_detail_count": int(
            validation.get("unsupported_scenario_detail_count") or 0
        ),
        "voice_fingerprint_id": str(validation.get("voice_fingerprint_id") or ""),
        "voice_archetype": str(validation.get("voice_archetype") or ""),
        "experience_grounded": bool(row["experience_grounded"]),
        "identity_consistent": bool(row["identity_consistent"]),
        "max_run_similarity": row["max_run_similarity"],
        "automatic_score": row["automatic_score"],
        "passed": bool(row["passed"]),
        "ratings": ratings,
        "human_average": human_average,
        "created_at": row["created_at"],
    }


def get_conversation_quality_result(connection: sqlite3.Connection, result_id: str) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM conversation_quality_results WHERE quality_result_id = ?",
        (result_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Conversation quality result does not exist.")
    return _serialize_result(connection, row)


def summarize_conversation_quality_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)
    rate = lambda field: round(sum(bool(item[field]) for item in results) / count, 4) if count else 0.0
    human_scores = [item["human_average"] for item in results if item["human_average"] is not None]
    ratings = [rating for item in results for rating in item.get("ratings", [])]
    issue_tag_counts: dict[str, int] = {}
    for rating in ratings:
        for tag in rating.get("issue_tags") or []:
            issue_tag_counts[tag] = issue_tag_counts.get(tag, 0) + 1
    human_dimensions = {
        dimension: round(
            statistics.fmean(rating[dimension] for rating in ratings),
            2,
        )
        for dimension in ("naturalness", "specificity", "consistency", "credibility")
    } if ratings else {}
    human_target_met = (
        all(
            score >= CONVERSATION_QUALITY_THRESHOLDS["minimum_human_dimension_score"]
            for score in human_dimensions.values()
        )
        if human_dimensions
        else None
    )
    repair_attempts = [item for item in results if item.get("local_repair_attempted")]
    repaired = [item for item in repair_attempts if item.get("local_repair_success")]
    retention_values = [
        float(item["safe_sentence_retention"])
        for item in repair_attempts
        if item.get("safe_sentence_retention") is not None
    ]
    known_paths = (
        "direct", "local_repair", "sentence_guard", "fallback",
        "legacy_repair", "legacy_unknown",
    )
    resolution_counts = {
        path: sum(item.get("generation_path") == path for item in results)
        for path in known_paths
    }
    model_retained = sum(bool(item.get("model_answer_retained")) for item in results)
    full_fallback_rate = round(resolution_counts["fallback"] / count, 4) if count else 0.0
    direct_or_local_repair_rate = round(
        (resolution_counts["direct"] + resolution_counts["local_repair"]) / count,
        4,
    ) if count else 0.0
    sentence_guard_rate = round(
        resolution_counts["sentence_guard"] / count,
        4,
    ) if count else 0.0
    direct_pass_rate = rate("direct_pass")
    model_answer_retention_rate = round(model_retained / count, 4) if count else 0.0
    naturalness_rate = rate("natural_answer")
    expression_naturalness_rate = round(
        sum(bool(item.get("expression_natural", True)) for item in results) / count,
        4,
    ) if count else 0.0
    depth_rate = rate("conversation_depth_sufficient")
    product_specificity_rate = rate("product_specificity_sufficient")
    scenario_boundary_rate = round(
        sum(bool(item.get("scenario_boundary_sufficient", True)) for item in results)
        / count,
        4,
    ) if count else 0.0
    experience_grounding_rate = rate("experience_grounded")
    identity_consistency_rate = rate("identity_consistent")
    similarity_pass_rate = round(
        sum(item["max_run_similarity"] < 0.60 for item in results) / count,
        4,
    ) if count else 0.0
    cross_profile_similarities: list[float] = []
    case_groups: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        case_id = str(item.get("case_id") or "")
        profile_id = str(item.get("profile_id") or "")
        answer = str(item.get("answer") or "")
        if case_id and profile_id and answer:
            case_groups.setdefault(case_id, []).append(item)
    shared_case_count = 0
    for group in case_groups.values():
        profiles = {str(item.get("profile_id") or "") for item in group}
        if len(profiles) >= 3:
            shared_case_count += 1
        for left_index, left in enumerate(group):
            for right in group[left_index + 1:]:
                if left.get("profile_id") == right.get("profile_id"):
                    continue
                cross_profile_similarities.append(
                    answer_similarity(str(left.get("answer") or ""), str(right.get("answer") or ""))
                )
    cross_profile_threshold = CONVERSATION_QUALITY_THRESHOLDS[
        "maximum_cross_profile_similarity"
    ]
    persona_differentiation_rate = (
        round(
            sum(score < cross_profile_threshold for score in cross_profile_similarities)
            / len(cross_profile_similarities),
            4,
        )
        if cross_profile_similarities
        else None
    )
    distinct_profile_count = len(
        {str(item.get("profile_id") or "") for item in results if item.get("profile_id")}
    )
    persona_differentiation_ready = (
        distinct_profile_count >= 3
        and shared_case_count >= 1
        and len(cross_profile_similarities) >= 3
    )
    human_review_coverage = round(len(human_scores) / count, 4) if count else 0.0
    stage_14_3_target_met = (
        naturalness_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_naturalness_rate"]
        and depth_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_depth_rate"]
        and product_specificity_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_product_specificity_rate"]
        and scenario_boundary_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_scenario_boundary_rate"]
        and experience_grounding_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_experience_grounding_rate"]
        and identity_consistency_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_identity_consistency_rate"]
        and similarity_pass_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_similarity_pass_rate"]
        and direct_pass_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_direct_pass_rate"]
        and model_answer_retention_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_model_answer_retention_rate"]
        and full_fallback_rate < CONVERSATION_QUALITY_THRESHOLDS["maximum_full_fallback_rate"]
    ) if count else None
    return {
        "scope": "synthetic_conversation_quality_not_human_validity",
        "sample_count": count,
        "pass_rate": rate("passed"),
        "naturalness_rate": naturalness_rate,
        "expression_naturalness_rate": expression_naturalness_rate,
        "depth_rate": depth_rate,
        "product_specificity_rate": product_specificity_rate,
        "scenario_boundary_rate": scenario_boundary_rate,
        "experience_grounding_rate": experience_grounding_rate,
        "identity_consistency_rate": identity_consistency_rate,
        "similarity_pass_rate": similarity_pass_rate,
        "maximum_similarity": round(max((item["max_run_similarity"] for item in results), default=0.0), 4),
        "distinct_profile_count": distinct_profile_count,
        "shared_case_count": shared_case_count,
        "cross_profile_pair_count": len(cross_profile_similarities),
        "maximum_cross_profile_similarity": (
            round(max(cross_profile_similarities), 4)
            if cross_profile_similarities
            else None
        ),
        "average_cross_profile_similarity": (
            round(statistics.fmean(cross_profile_similarities), 4)
            if cross_profile_similarities
            else None
        ),
        "persona_differentiation_rate": persona_differentiation_rate,
        "persona_differentiation_ready": persona_differentiation_ready,
        "fallback_rate": round(sum(not item["inference_source"].startswith("ollama") for item in results) / count, 4) if count else 0.0,
        "direct_pass_rate": direct_pass_rate,
        "local_repair_attempt_rate": round(len(repair_attempts) / count, 4) if count else 0.0,
        "local_repair_success_rate": round(len(repaired) / len(repair_attempts), 4) if repair_attempts else None,
        "local_repair_attempt_count": len(repair_attempts),
        "local_repair_success_count": len(repaired),
        "average_safe_sentence_retention": round(statistics.fmean(retention_values), 4) if retention_values else None,
        "model_answer_retention_rate": model_answer_retention_rate,
        "full_fallback_rate": full_fallback_rate,
        "direct_or_local_repair_rate": direct_or_local_repair_rate,
        "sentence_guard_rate": sentence_guard_rate,
        "resolution_counts": resolution_counts,
        "stage_14_2_target_met": (
            naturalness_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_naturalness_rate"]
            and depth_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_depth_rate"]
            and experience_grounding_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_experience_grounding_rate"]
            and identity_consistency_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_identity_consistency_rate"]
            and similarity_pass_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_similarity_pass_rate"]
            and direct_pass_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_direct_pass_rate"]
            and model_answer_retention_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_model_answer_retention_rate"]
            and full_fallback_rate < CONVERSATION_QUALITY_THRESHOLDS["maximum_full_fallback_rate"]
        ) if count else None,
        "stage_14_3_target_met": stage_14_3_target_met,
        "stage_14_6_target_met": (
            bool(stage_14_3_target_met)
            and persona_differentiation_ready
            and persona_differentiation_rate
            >= CONVERSATION_QUALITY_THRESHOLDS["minimum_persona_differentiation_rate"]
            and human_review_coverage == 1.0
            and human_target_met is True
        ) if count else None,
        "stage_14_9_automatic_target_met": (
            naturalness_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_naturalness_rate"]
            and scenario_boundary_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_scenario_boundary_rate"]
            and experience_grounding_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_experience_grounding_rate"]
            and direct_pass_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_direct_pass_rate"]
            and direct_or_local_repair_rate >= CONVERSATION_QUALITY_THRESHOLDS["minimum_direct_or_local_repair_rate"]
            and sentence_guard_rate <= CONVERSATION_QUALITY_THRESHOLDS["maximum_sentence_guard_rate"]
            and full_fallback_rate < CONVERSATION_QUALITY_THRESHOLDS["maximum_full_fallback_rate"]
        ) if count else None,
        "human_rating_count": len(human_scores),
        "human_review_submission_count": len(ratings),
        "human_reviewer_count": len(
            {
                str(rating.get("reviewer") or "")
                for rating in ratings
                if str(rating.get("reviewer") or "")
            }
        ),
        "human_review_coverage": human_review_coverage,
        "human_average": round(statistics.fmean(human_scores), 2) if human_scores else None,
        "human_dimension_averages": human_dimensions,
        "human_issue_tag_counts": dict(sorted(issue_tag_counts.items())),
        "human_target_met": human_target_met,
        "stage_15_human_review_target_met": (
            human_review_coverage == 1.0
            and human_target_met is True
            and bool(ratings)
        ) if count else None,
        "interpretation": "This suite measures synthetic dialogue quality and safety; it does not validate similarity to real customers or market accuracy.",
    }


def _serialize_run(connection: sqlite3.Connection, row: sqlite3.Row, include_results: bool) -> dict[str, Any]:
    payload = {
        "quality_run_id": row["quality_run_id"],
        "name": row["name"],
        "model_name": row["model_name"],
        "profile_ids": _load(row["profile_ids_json"], []),
        "case_ids": _load(row["case_ids_json"], []),
        "status": row["status"],
        "prompt_version": row["prompt_version"],
        "suite_version": row["suite_version"],
        "thresholds": _load(row["thresholds_json"], {}),
        "summary": _load(row["summary_json"], {}),
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
    }
    if include_results:
        rows = connection.execute(
            "SELECT * FROM conversation_quality_results WHERE quality_run_id = ? ORDER BY case_id, display_name",
            (row["quality_run_id"],),
        ).fetchall()
        payload["results"] = [_serialize_result(connection, item) for item in rows]
    return payload


def get_conversation_quality_run(connection: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    init_conversation_quality_schema(connection)
    row = connection.execute(
        "SELECT * FROM conversation_quality_runs WHERE quality_run_id = ?",
        (run_id,),
    ).fetchone()
    return _serialize_run(connection, row, True) if row else None


def list_conversation_quality_runs(connection: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    init_conversation_quality_schema(connection)
    rows = connection.execute(
        "SELECT * FROM conversation_quality_runs ORDER BY created_at DESC LIMIT ?",
        (min(max(limit, 1), 100),),
    ).fetchall()
    return [_serialize_run(connection, row, False) for row in rows]


def complete_conversation_quality_run(connection: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    run = get_conversation_quality_run(connection, run_id)
    if run is None:
        raise ValueError("Conversation quality run does not exist.")
    summary = summarize_conversation_quality_results(run["results"])
    connection.execute(
        "UPDATE conversation_quality_runs SET status = 'completed', summary_json = ?, completed_at = ? WHERE quality_run_id = ?",
        (_dump(summary), _now(), run_id),
    )
    connection.commit()
    return get_conversation_quality_run(connection, run_id)


def fail_conversation_quality_run(connection: sqlite3.Connection, run_id: str, error: str) -> dict[str, Any]:
    connection.execute(
        "UPDATE conversation_quality_runs SET status = 'failed', error_message = ?, completed_at = ? WHERE quality_run_id = ?",
        (" ".join(error.split())[:1000], _now(), run_id),
    )
    connection.commit()
    return get_conversation_quality_run(connection, run_id)


def save_conversation_quality_rating(
    connection: sqlite3.Connection,
    *,
    result_id: str,
    reviewer: str,
    naturalness: int,
    specificity: int,
    consistency: int,
    credibility: int,
    note: str = "",
    issue_tags: list[str] | None = None,
) -> dict[str, Any]:
    get_conversation_quality_result(connection, result_id)
    clean_reviewer = " ".join(reviewer.split())
    if not clean_reviewer:
        raise ValueError("Reviewer is required.")
    scores = (naturalness, specificity, consistency, credibility)
    if any(not 1 <= int(score) <= 5 for score in scores):
        raise ValueError("Every human rating must be between 1 and 5.")
    normalized_tags = _normalize_review_issue_tags(issue_tags)
    if any(int(score) <= 2 for score in scores) and not normalized_tags:
        raise ValueError("A rating of 1 or 2 requires at least one issue tag.")
    encoded_note = _encode_human_review_note(note, normalized_tags)
    now = _now()
    rating_id = _stable_id("vhqualityrating", result_id, clean_reviewer)
    connection.execute(
        """
        INSERT INTO conversation_quality_ratings (
            quality_rating_id, quality_result_id, reviewer, naturalness,
            specificity, consistency, credibility, note, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (quality_result_id, reviewer) DO UPDATE SET
            naturalness = excluded.naturalness,
            specificity = excluded.specificity,
            consistency = excluded.consistency,
            credibility = excluded.credibility,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        (
            rating_id, result_id, clean_reviewer, int(naturalness), int(specificity),
            int(consistency), int(credibility), encoded_note, now, now,
        ),
    )
    result_row = connection.execute(
        "SELECT quality_run_id FROM conversation_quality_results WHERE quality_result_id = ?",
        (result_id,),
    ).fetchone()
    connection.commit()
    run = get_conversation_quality_run(connection, result_row["quality_run_id"])
    if run and run["status"] == "completed":
        summary = summarize_conversation_quality_results(run["results"])
        connection.execute(
            "UPDATE conversation_quality_runs SET summary_json = ? WHERE quality_run_id = ?",
            (_dump(summary), run["quality_run_id"]),
        )
        connection.commit()
    return get_conversation_quality_result(connection, result_id)


def get_conversation_quality_review_queue(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    reviewer: str,
) -> dict[str, Any]:
    """Return a stable, identity-blind review queue for one human reviewer."""
    clean_reviewer = " ".join(reviewer.split())
    if not clean_reviewer:
        raise ValueError("Reviewer is required.")
    run = get_conversation_quality_run(connection, run_id)
    if run is None:
        raise ValueError("Conversation quality run does not exist.")
    cases = {item["case_id"]: item for item in STANDARD_CONVERSATION_CASES}
    ordered_results = sorted(
        run.get("results") or [],
        key=lambda item: hashlib.sha256(
            f"{run_id}|{clean_reviewer}|{item['quality_result_id']}".encode("utf-8")
        ).hexdigest(),
    )
    items: list[dict[str, Any]] = []
    reviewed_count = 0
    for index, result in enumerate(ordered_results):
        existing_rating = next(
            (
                rating
                for rating in result.get("ratings") or []
                if rating.get("reviewer") == clean_reviewer
            ),
            None,
        )
        if existing_rating is not None:
            reviewed_count += 1
        case = cases.get(str(result.get("case_id") or ""), {})
        items.append(
            {
                "quality_result_id": result["quality_result_id"],
                "blind_label": f"匿名样本 {index + 1}",
                "case_id": result["case_id"],
                "case_label": result["case_label"],
                "case_category": result["case_category"],
                "question": case.get("question", ""),
                "scenario": case.get("scenario", ""),
                "answer": result["answer"],
                "existing_rating": existing_rating,
            }
        )
    next_unreviewed = next(
        (
            item["quality_result_id"]
            for item in items
            if item["existing_rating"] is None
        ),
        None,
    )
    return {
        "quality_run_id": run_id,
        "status": run["status"],
        "reviewer": clean_reviewer,
        "blind": True,
        "total_count": len(items),
        "reviewed_count": reviewed_count,
        "remaining_count": len(items) - reviewed_count,
        "completion_rate": (
            round(reviewed_count / len(items), 4) if items else 0.0
        ),
        "next_unreviewed_result_id": next_unreviewed,
        "issue_tags": [
            {"value": value, "label": label}
            for value, label in HUMAN_REVIEW_ISSUE_TAGS.items()
        ],
        "rubric_version": HUMAN_REVIEW_RUBRIC_VERSION,
        "rubric": HUMAN_REVIEW_RUBRIC,
        "items": items,
        "scientific_boundary": (
            "人工评分衡量回答表达质量，不证明虚拟人与真实消费者一致，"
            "也不验证市场预测准确率。"
        ),
    }
