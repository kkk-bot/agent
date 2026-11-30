import hashlib
import json
import re
import sqlite3
from difflib import SequenceMatcher
from datetime import datetime, timezone
from typing import Any


VIRTUAL_HUMAN_SCHEMA_VERSION = 8
VIRTUAL_HUMAN_MIGRATION_ID = "stage_9_virtual_human_runtime_v1"
VIRTUAL_HUMAN_PROFILE_VERSION = "virtual_human_profile_v1"
VIRTUAL_HUMAN_PROMPT_VERSION = "virtual_human_interview_v13"
VIRTUAL_HUMAN_FACT_PLAN_VERSION = "virtual_human_fact_plan_v1"
VIRTUAL_HUMAN_VOICE_VERSION = "persona_voice_fingerprint_v1"
EXPERIENCE_MEMORY_MATCH_THRESHOLD = 0.62
DEFAULT_PROJECT_ID = "default"
ALLOWED_MEMORY_TYPES = {
    "preference",
    "concern",
    "product_experience",
    "historical_decision",
    "life_event",
    "interview_finding",
}
ALLOWED_STATE_FIELDS = {
    "interest",
    "trust",
    "price_pressure",
    "privacy_pressure",
}


class InterviewSessionNotFoundError(ValueError):
    pass


class InterviewSessionEndedError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _load(value: str | None, fallback: Any = None) -> Any:
    if not value:
        return {} if fallback is None else fallback
    return json.loads(value)


def _clamp(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return round(min(max(number, 0.0), 1.0), 4)


PERSONA_VOICE_ARCHETYPES = (
    {
        "archetype": "decision_first",
        "opening_rule": "第一句直接给暂时结论，不用‘说实话’或‘我其实’铺垫。",
        "cadence_rule": "多用短句，先结论后原因；每段只保留一个重点。",
        "reasoning_rule": "用是否省事、是否可控来解释选择，不写长篇心理独白。",
        "optional_cues": ["我的判断很直接", "先看结果", "能解决问题就用"],
    },
    {
        "archetype": "evidence_checker",
        "opening_rule": "先点明必须核实的具体信息，再给临时态度。",
        "cadence_rule": "用因果句推进，语气克制，避免连续感叹或情绪化转折。",
        "reasoning_rule": "把承诺拆成可核验条件，说明哪条证据会改变决定。",
        "optional_cues": ["我得先看清", "这要能核实", "规则写明白再说"],
    },
    {
        "archetype": "scenario_tester",
        "opening_rule": "从一个假设使用时刻切入，再说自己会不会采用。",
        "cadence_rule": "长短句交替，可以用一个具体假设，但不能虚构既往经历。",
        "reasoning_rule": "通过‘真要用起来会怎样’判断价值与操作负担。",
        "optional_cues": ["真要用起来", "要是碰到这种情况", "我会先跑一遍"],
    },
    {
        "archetype": "guarded_negotiator",
        "opening_rule": "先划出一条不能接受的边界，再谈什么条件下愿意尝试。",
        "cadence_rule": "语气坚定但不生硬，使用清楚的条件句收束。",
        "reasoning_rule": "把隐私、价格或控制权写成可协商条件与不可退让项。",
        "optional_cues": ["有一条我不会让步", "除非先说明", "这条线不能越"],
    },
    {
        "archetype": "comparative_planner",
        "opening_rule": "先把产品与当前做法或替代方案比较，不急着表态。",
        "cadence_rule": "按比较—取舍—决定的顺序表达，少用情绪词。",
        "reasoning_rule": "说明新增价值是否足以覆盖迁移、学习或长期成本。",
        "optional_cues": ["我会拿它和现在的办法比", "得看多出来什么", "先算这笔账"],
    },
    {
        "archetype": "reflective_responder",
        "opening_rule": "从第一反应开始，再自然修正或补充自己的判断。",
        "cadence_rule": "允许停顿和转折，但不要重复背景或使用统一模板句。",
        "reasoning_rule": "呈现态度形成过程，同时把最终行动条件说清楚。",
        "optional_cues": ["我的第一反应是", "仔细想一下", "我会有点矛盾"],
    },
)


def persona_voice_fingerprint(profile: dict[str, Any]) -> dict[str, Any]:
    """Derive a stable, auditable speaking style without changing profile facts."""
    profile_key = str(
        profile.get("profile_id")
        or profile.get("persona_id")
        or (profile.get("immutable_facts") or {}).get("persona_id")
        or "unknown"
    )
    digest = hashlib.sha256(profile_key.encode("utf-8")).hexdigest()
    archetype = dict(
        PERSONA_VOICE_ARCHETYPES[
            int(digest[:8], 16) % len(PERSONA_VOICE_ARCHETYPES)
        ]
    )
    traits = profile.get("traits") or {}
    trait_labels = {
        "innovation_adoption": "新鲜感与实际收益",
        "price_sensitivity": "长期费用与替代价值",
        "privacy_concern": "数据范围与控制权",
        "risk_aversion": "试错成本与可逆性",
        "trust_need": "承诺证据与服务可信度",
        "social_influence": "熟人经验与可验证口碑",
    }
    ranked_traits = sorted(
        trait_labels,
        key=lambda name: abs(float(traits.get(name, 0.5)) - 0.5),
        reverse=True,
    )
    archetype.update(
        {
            "version": VIRTUAL_HUMAN_VOICE_VERSION,
            "fingerprint_id": f"voice_{archetype['archetype']}_{digest[:6]}",
            "lexical_variant": int(digest[8:16], 16) % 4,
            "primary_lens": trait_labels[ranked_traits[0]],
            "secondary_lens": trait_labels[ranked_traits[1]],
            "reuse_rule": "可选语气词每次最多使用一个；连续两轮不要复用同一句开头。",
            "avoid_phrases": [
                "我其实挺想试试",
                "说实话我心里有点打鼓",
                "我现在最想先确认的是数据边界",
                "先试一下再决定",
            ],
        }
    )
    return archetype


def init_virtual_human_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS active_agent_profiles (
            profile_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            persona_id TEXT NOT NULL,
            source_agent_id TEXT NOT NULL,
            cohort_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            status TEXT NOT NULL,
            current_version INTEGER NOT NULL,
            represented_weight REAL NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived_at TEXT,
            FOREIGN KEY (persona_id) REFERENCES persona_identities(persona_id),
            FOREIGN KEY (source_agent_id) REFERENCES synthetic_agents(agent_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
            UNIQUE (project_id, persona_id),
            CHECK (status IN ('active', 'archived')),
            CHECK (represented_weight >= 0),
            CHECK (current_version >= 1)
        );

        CREATE TABLE IF NOT EXISTS agent_profile_versions (
            profile_version_id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            immutable_facts_json TEXT NOT NULL,
            background_json TEXT NOT NULL,
            traits_json TEXT NOT NULL,
            provenance_json TEXT NOT NULL,
            generation_model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES active_agent_profiles(profile_id),
            UNIQUE (profile_id, version_number)
        );

        CREATE TABLE IF NOT EXISTS agent_interview_sessions (
            session_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            scenario_id TEXT,
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            ended_at TEXT,
            FOREIGN KEY (profile_id) REFERENCES active_agent_profiles(profile_id),
            CHECK (status IN ('active', 'ended'))
        );

        CREATE TABLE IF NOT EXISTS agent_messages (
            message_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            sequence_number INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            structured_json TEXT NOT NULL,
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES agent_interview_sessions(session_id),
            UNIQUE (session_id, sequence_number),
            CHECK (role IN ('system', 'user', 'agent', 'critic'))
        );

        CREATE TABLE IF NOT EXISTS agent_memories (
            memory_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            session_id TEXT,
            scenario_id TEXT,
            memory_type TEXT NOT NULL,
            content TEXT NOT NULL,
            confidence REAL NOT NULL,
            evidence_status TEXT NOT NULL,
            status TEXT NOT NULL,
            source_message_id TEXT NOT NULL,
            superseded_by_memory_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES active_agent_profiles(profile_id),
            FOREIGN KEY (session_id) REFERENCES agent_interview_sessions(session_id),
            FOREIGN KEY (source_message_id) REFERENCES agent_messages(message_id),
            FOREIGN KEY (superseded_by_memory_id) REFERENCES agent_memories(memory_id),
            CHECK (confidence >= 0 AND confidence <= 1),
            CHECK (evidence_status IN ('simulated_interview', 'user_provided', 'observed_verified')),
            CHECK (status IN ('active', 'contradicted', 'merged'))
        );

        CREATE TABLE IF NOT EXISTS agent_memory_links (
            memory_link_id TEXT PRIMARY KEY,
            source_memory_id TEXT NOT NULL,
            target_memory_id TEXT NOT NULL,
            relation TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_memory_id) REFERENCES agent_memories(memory_id),
            FOREIGN KEY (target_memory_id) REFERENCES agent_memories(memory_id),
            UNIQUE (source_memory_id, target_memory_id, relation),
            CHECK (relation IN ('duplicate', 'supports', 'contradicts', 'supersedes'))
        );

        CREATE TABLE IF NOT EXISTS agent_runtime_state_snapshots (
            runtime_snapshot_id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL,
            session_id TEXT,
            scenario_id TEXT,
            source_message_id TEXT,
            decision_label TEXT NOT NULL,
            behavior_probability REAL NOT NULL,
            state_json TEXT NOT NULL,
            origin TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES active_agent_profiles(profile_id),
            FOREIGN KEY (session_id) REFERENCES agent_interview_sessions(session_id),
            FOREIGN KEY (source_message_id) REFERENCES agent_messages(message_id),
            CHECK (decision_label IN ('adopt', 'uncertain', 'reject')),
            CHECK (behavior_probability >= 0 AND behavior_probability <= 1),
            CHECK (origin IN ('simulated_interview', 'continuous_simulation', 'observed_verified'))
        );

        CREATE TABLE IF NOT EXISTS group_research_runs (
            research_run_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            cohort_id TEXT,
            name TEXT NOT NULL,
            question TEXT NOT NULL,
            scenario TEXT,
            model_name TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            CHECK (status IN ('running', 'completed', 'partial', 'failed'))
        );

        CREATE TABLE IF NOT EXISTS group_research_members (
            research_run_id TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            session_id TEXT,
            represented_weight REAL NOT NULL,
            status TEXT NOT NULL,
            response_message_id TEXT,
            result_json TEXT NOT NULL,
            PRIMARY KEY (research_run_id, profile_id),
            FOREIGN KEY (research_run_id) REFERENCES group_research_runs(research_run_id),
            FOREIGN KEY (profile_id) REFERENCES active_agent_profiles(profile_id),
            FOREIGN KEY (session_id) REFERENCES agent_interview_sessions(session_id),
            FOREIGN KEY (response_message_id) REFERENCES agent_messages(message_id),
            CHECK (status IN ('pending', 'completed', 'failed')),
            CHECK (represented_weight >= 0)
        );

        CREATE INDEX IF NOT EXISTS idx_active_profiles_project_status
            ON active_agent_profiles(project_id, status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_profile_versions_profile
            ON agent_profile_versions(profile_id, version_number);
        CREATE INDEX IF NOT EXISTS idx_interview_sessions_profile
            ON agent_interview_sessions(profile_id, status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_agent_messages_session
            ON agent_messages(session_id, sequence_number);
        CREATE INDEX IF NOT EXISTS idx_agent_memories_scope
            ON agent_memories(project_id, profile_id, scenario_id, status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_runtime_states_profile
            ON agent_runtime_state_snapshots(profile_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_group_research_project
            ON group_research_runs(project_id, created_at);
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            VIRTUAL_HUMAN_MIGRATION_ID,
            "Stage 9 - Virtual Human Runtime",
            _dump(
                {
                    "schema_version": VIRTUAL_HUMAN_SCHEMA_VERSION,
                    "profile_version": VIRTUAL_HUMAN_PROFILE_VERSION,
                    "prompt_version": VIRTUAL_HUMAN_PROMPT_VERSION,
                    "evidence_boundary": (
                        "Interview memory is simulated and cannot update immutable "
                        "population facts or observed calibration data."
                    ),
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < VIRTUAL_HUMAN_SCHEMA_VERSION:
        connection.execute(
            f"PRAGMA user_version = {VIRTUAL_HUMAN_SCHEMA_VERSION}"
        )
    connection.commit()


def decision_from_probability(probability: Any) -> str:
    value = _clamp(probability)
    if value >= 0.55:
        return "adopt"
    if value >= 0.45:
        return "uncertain"
    return "reject"


def is_natural_interview_answer(answer: str) -> bool:
    text = " ".join(str(answer or "").split())
    if not text:
        return False
    if re.search(
        r"(?:innovation_adoption|price_sensitivity|privacy_concern|risk_aversion|trust_need|social_influence)",
        text,
        flags=re.IGNORECASE,
    ):
        return False
    if re.search(
        r"(?:创新接受度|价格敏感(?:度)?|隐私(?:担忧|关注度)|风险规避|信任需求|社会影响)"
        r".{0,8}(?:0\.\d+|\d+(?:\.\d+)?%)",
        text,
    ):
        return False
    if re.search(r"(?:采用|行为|购买|尝试)?概率.{0,8}\d+(?:\.\d+)?%", text):
        return False
    if re.search(
        r"(?:^|[。！？])(?:对于[“\"].{4,80}[”\"]|在这个前提下|综合来看|从.{1,12}角度来说)"
        r"|处于.{1,16}(?:阶段|人群)"
        r"|我之前提到过[“\"]"
        r"|这(?:也)?会影响(?:我)?现在的判断"
        r"|更具体的价值和使用边界"
        r"|符合我(?:的)?实际需求",
        text,
    ):
        return False
    return True


PRODUCT_SPECIFIC_ANCHOR_TERMS = (
    "招聘信息", "目标岗位", "岗位", "简历", "模拟面试", "面试记录", "面试",
    "语音", "视频", "账单", "消费记录", "交易记录", "异常支出", "预算提醒",
    "睡眠", "运动", "饮食", "可穿戴设备", "通讯录", "相册", "位置",
    "银行卡", "自动续费", "人工客服", "AI客服", "历史资料", "任务清单",
    "待办", "摘要", "日程", "周报", "提醒", "广告推送", "第三方共享",
)


FINANCIAL_DATA_SCOPE_TERMS = {
    "financial_records": ("账单", "消费记录", "交易记录"),
    "bank_card": ("银行卡",),
}


def _financial_data_scopes(text: str) -> dict[str, list[str]]:
    """Return narrowly scoped financial-data capabilities named in text."""
    source = str(text or "")
    return {
        scope: [term for term in terms if term in source]
        for scope, terms in FINANCIAL_DATA_SCOPE_TERMS.items()
        if any(term in source for term in terms)
    }


def interview_product_anchors(context: dict[str, Any]) -> list[str]:
    """Return concrete product nouns explicitly present in the current prompt."""
    source = " ".join(
        str(value or "")
        for value in (context.get("scenario"), context.get("question"))
    )
    anchors: list[str] = []
    for term in PRODUCT_SPECIFIC_ANCHOR_TERMS:
        if term in source and not any(term in existing for existing in anchors):
            anchors.append(term)
    return anchors


def interview_product_specificity(
    answer: str,
    context: dict[str, Any],
) -> tuple[bool, list[str], list[str]]:
    """Require a response to name a concrete object from a specific product brief."""
    anchors = interview_product_anchors(context)
    if not anchors:
        return True, [], []
    matched = [anchor for anchor in anchors if anchor in str(answer or "")]
    return bool(matched), anchors, matched


_CURRENCY_AMOUNT_PATTERN = re.compile(
    r"(?:人民币|[¥￥])\s*(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s*(?:元|块钱|块)(?:\s*(?:/|每)\s*(?:月|年))?"
)


def _currency_amounts(text: str) -> set[float]:
    amounts: set[float] = set()
    for match in _CURRENCY_AMOUNT_PATTERN.finditer(str(text or "")):
        raw = match.group(1) or match.group(2)
        if raw:
            amounts.add(round(float(raw), 2))
    return amounts


def interview_scenario_contract(context: dict[str, Any]) -> dict[str, Any]:
    """Extract explicit commercial and data-use constraints from the current prompt."""
    source = " ".join(
        str(value or "")
        for value in (context.get("scenario"), context.get("question"))
    )
    data_use_terms = [
        term
        for term in (
            "第三方", "共享", "营销", "广告", "出售", "训练模型", "家人"
        )
        if term in source
    ]
    return {
        "currency_amounts": sorted(_currency_amounts(source)),
        "pricing_mentioned": bool(
            re.search(r"价格|月费|年费|收费|付费|订阅|原价|费用|元|块", source)
        ),
        "trial_offered": bool(re.search(r"试用|体验期|免费体验", source)),
        "data_use_terms": data_use_terms,
        "financial_data_scopes": sorted(_financial_data_scopes(source)),
    }


def unsupported_scenario_detail_sentences(
    answer: str,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return product claims that are more specific than the supplied scenario."""
    contract = interview_scenario_contract(context)
    supported_amounts = set(contract["currency_amounts"])
    supported_financial_data_scopes = set(contract["financial_data_scopes"])
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", str(answer or ""))
        if sentence.strip()
    ] or ([str(answer or "").strip()] if str(answer or "").strip() else [])
    issues: list[dict[str, Any]] = []
    for sentence_index, sentence in enumerate(sentences):
        sentence_financial_data_scopes = _financial_data_scopes(sentence)
        unsupported_financial_data_scopes = sorted(
            set(sentence_financial_data_scopes) - supported_financial_data_scopes
        )
        if unsupported_financial_data_scopes:
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "scenario_product_capability",
                    "reason": "unsupported_product_capability",
                    "actual": sorted(
                        {
                            term
                            for scope in unsupported_financial_data_scopes
                            for term in sentence_financial_data_scopes[scope]
                        }
                    ),
                    "matched_memory_ids": [],
                    "matched_fact_ids": ["scenario.current"],
                    "match_score": 0.0,
                    "required_support": (
                        "回答提到的账单、消费或交易记录、银行卡权限必须由"
                        "当前问题或场景明确提供。"
                    ),
                }
            )
        unsupported_amounts = sorted(_currency_amounts(sentence) - supported_amounts)
        if unsupported_amounts:
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "scenario_commercial_term",
                    "reason": "unsupported_scenario_amount",
                    "actual": unsupported_amounts,
                    "matched_memory_ids": [],
                    "matched_fact_ids": ["scenario.current"],
                    "match_score": 0.0,
                    "required_support": "回答中的价格金额必须由当前问题或场景明确提供。",
                }
            )
        if (
            not contract["pricing_mentioned"]
            and re.search(
                r"一旦收费|恢复原价|(?:价格|月费|年费|费用).{0,10}(?:不高|便宜|贵|上涨|调整)"
                r"|(?:开始|以后|后续).{0,8}(?:收费|付费)",
                sentence,
            )
        ):
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "scenario_commercial_term",
                    "reason": "unsupported_pricing_claim",
                    "matched_memory_ids": [],
                    "matched_fact_ids": ["scenario.current"],
                    "match_score": 0.0,
                    "required_support": "产品是否收费必须由当前问题或场景明确提供。",
                }
            )
        trial_assertion = re.search(
            r"(?:产品|它|这款\S{0,8})?(?:明确)?(?:提供|包含|有).{0,6}(?:免费)?试用"
            r"|(?:完成|参加|进入).{0,8}(?:免费)?试用"
            r"|试用(?:期)?(?:结束|到期)(?:前|后)",
            sentence,
        )
        hypothetical_trial = re.search(
            r"(?:如果|假如|要是|是否|能否|有没有|希望|除非).{0,24}(?:免费)?试用"
            r"|(?:免费)?试用.{0,12}(?:是否|能否|有没有|可以吗)",
            sentence,
        )
        if trial_assertion and not contract["trial_offered"] and not hypothetical_trial:
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "scenario_trial_offer",
                    "reason": "unsupported_trial_offer",
                    "matched_memory_ids": [],
                    "matched_fact_ids": ["scenario.current"],
                    "match_score": 0.0,
                    "required_support": "产品提供试用必须由当前问题或场景明确说明。",
                }
            )
        unsupported_data_terms = [
            term
            for term in ("第三方", "共享", "营销", "广告", "出售", "训练模型", "家人")
            if term in sentence and term not in contract["data_use_terms"]
        ]
        data_use_assertion = re.search(
            r"(?:数据|记录|账单|消费).{0,20}(?:会|将|被).{0,12}"
            r"(?:第三方|共享|营销|广告|出售|训练模型|家人)",
            sentence,
        )
        conditional_or_question = re.search(
            r"会不会|是否|能否|如果|假如|要是|除非|担心|"
            r"(?:必须|需要|要先|先).{0,16}(?:确认|说明|说清楚|写清楚)",
            sentence,
        )
        if unsupported_data_terms and data_use_assertion and not conditional_or_question:
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "scenario_data_use",
                    "reason": "unsupported_data_use_claim",
                    "actual": unsupported_data_terms,
                    "matched_memory_ids": [],
                    "matched_fact_ids": ["scenario.current"],
                    "match_score": 0.0,
                    "required_support": "具体数据用途或共享对象必须由当前问题或场景明确提供。",
                }
            )
    deduplicated: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for issue in issues:
        key = (int(issue["sentence_index"]), str(issue["reason"]))
        if key not in seen:
            seen.add(key)
            deduplicated.append(issue)
    return deduplicated


def interview_answer_similarity(answer: str, previous_answer: str) -> float:
    """Return a conservative similarity score for two Chinese interview answers."""
    left = re.sub(r"[\s，。！？；：、,.!?;:\"'（）()]+", "", str(answer or "")).lower()
    right = re.sub(r"[\s，。！？；：、,.!?;:\"'（）()]+", "", str(previous_answer or "")).lower()
    if min(len(left), len(right)) < 12:
        return 0.0
    sequence_score = SequenceMatcher(None, left, right, autojunk=False).ratio()
    left_bigrams = {left[index : index + 2] for index in range(len(left) - 1)}
    right_bigrams = {right[index : index + 2] for index in range(len(right) - 1)}
    union = left_bigrams | right_bigrams
    jaccard_score = len(left_bigrams & right_bigrams) / len(union) if union else 0.0
    return round(max(sequence_score, jaccard_score), 4)


def internal_repeated_sentence_indexes(answer: str) -> list[int]:
    """Return later sentence indexes that duplicate an earlier sentence."""
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", str(answer or ""))
        if sentence.strip()
    ]
    repeated: list[int] = []
    normalized: list[str] = []
    for index, sentence in enumerate(sentences):
        current = re.sub(r"[\s，。！？；：、,.!?;:\"'（）()]+", "", sentence).lower()
        if len(current) < 10:
            normalized.append(current)
            continue
        if any(
            previous == current
            or SequenceMatcher(None, previous, current, autojunk=False).ratio() >= 0.9
            for previous in normalized
            if len(previous) >= 10
        ):
            repeated.append(index)
        normalized.append(current)
    return repeated


def unnatural_expression_issues(
    answer: str,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Detect auditable wording failures that are grounded but not human-like."""
    scenario_text = " ".join(
        str(value or "")
        for value in (context.get("scenario"), context.get("question"))
    )
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", str(answer or ""))
        if sentence.strip()
    ] or ([str(answer or "").strip()] if str(answer or "").strip() else [])
    issues: list[dict[str, Any]] = []
    for sentence_index, sentence in enumerate(sentences):
        reason = ""
        if "家人" not in scenario_text and re.search(
            r"(?:卖|出售|转卖).{0,8}(?:给)?(?:我)?家人"
            r"|(?:账单|记录|数据).{0,16}(?:共享|发送|交给).{0,8}(?:我)?家人",
            sentence,
        ):
            reason = "implausible_data_recipient"
        elif re.search(
            r"(?:我作为|作为)(?:一名)?(?:\d{1,2}(?:到|-)\d{1,2}岁)?"
            r".{0,18}(?:年轻人|男性|女性|男生|女生).{0,20}"
            r"(?:在|来自).{0,16}(?:生活|工作)",
            sentence,
        ):
            reason = "demographic_profile_recitation"
        elif re.search(
            r"(?:减少无效时间投入|控制长期支出)"
            r"|(?:符合|对应|契合)我(?:的)?(?:需要|目标)",
            sentence,
        ):
            reason = "profile_goal_recitation"
        if reason:
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": "expression_naturalness",
                    "reason": reason,
                }
            )
    return issues


def build_interview_fact_plan(
    context: dict[str, Any],
    scenario: str | None = None,
) -> dict[str, Any]:
    """Build an explicit allow-list for grounded interview generation."""
    profile = context.get("profile") or {}
    facts = profile.get("immutable_facts") or {}
    background = profile.get("background") or {}
    entries: list[dict[str, Any]] = []
    for field in (
        "age_group", "province", "city", "county", "gender",
        "education_level", "income_band", "urban_rural",
    ):
        value = facts.get(field)
        if value not in (None, ""):
            entries.append(
                {
                    "fact_id": f"identity.{field}",
                    "kind": "locked_identity",
                    "field": field,
                    "value": value,
                    "allowed_use": "可作为当前身份事实；不能扩写成具体个人经历。",
                }
            )
    for field in (
        "occupation", "family_context", "budget_context", "goals",
        "constraints", "consumption_habits", "expression_style",
        "answer_cadence", "language_tone",
    ):
        value = background.get(field)
        if value not in (None, "", []):
            uncertain_background = bool(
                re.search(r"或|可能|通常|信息有限", str(value))
            )
            entries.append(
                {
                    "fact_id": f"background.{field}",
                    "kind": "synthetic_profile_background",
                    "field": field,
                    "value": (
                        "不确定背景分支已隐藏；不得选择或陈述其中任一具体身份。"
                        if uncertain_background
                        else value
                    ),
                    "allowed_use": (
                        "只能宽泛表达，不得推断单位、任务、频率、历史事件或量化效果。"
                        if field == "occupation"
                        else "可影响态度和取舍；不得改写成已经发生的具体事件。"
                    ),
                    "grounding_role": (
                        "influence_only"
                        if uncertain_background
                        else "direct_profile_fact"
                    ),
                }
            )
    for field, value in (profile.get("traits") or {}).items():
        entries.append(
            {
                "fact_id": f"trait.{field}",
                "kind": "locked_trait",
                "field": str(field),
                "value": _clamp(value),
                "allowed_use": (
                    "只能影响态度、取舍和行为概率；不能改写成个人经历或正文中的系统数值。"
                ),
            }
        )
    for memory in context.get("relevant_memories") or []:
        memory_id = str(memory.get("memory_id") or "")
        if not memory_id:
            continue
        status = str(memory.get("status") or "active")
        memory_type = str(memory.get("memory_type") or "")
        entries.append(
            {
                "fact_id": f"memory.{memory_id}",
                "kind": "agent_memory",
                "memory_type": memory_type,
                "value": str(memory.get("content") or ""),
                "status": status,
                "evidence_status": str(memory.get("evidence_status") or "simulated_interview"),
                "allowed_use": (
                    "不得作为当前事实使用。"
                    if status != "active"
                    else "可作为偏好或顾虑，不得声称为真实市场证据。"
                    if memory_type not in {"product_experience", "historical_decision", "life_event"}
                    else "仅可支持与记忆内容语义一致的个人经历，不支持其他经历。"
                ),
            }
        )
    for index, message in enumerate(context.get("recent_messages") or []):
        if str(message.get("role") or "") != "agent":
            continue
        content = " ".join(str(message.get("content") or "").split())
        if not content:
            continue
        entries.append(
            {
                "fact_id": f"conversation_turn.agent_{index}",
                "kind": "recent_agent_turn",
                "value": content,
                "allowed_use": (
                    "仅在问题明确追问上一轮时支持复述已经表达过的立场；"
                    "不能扩写成新的产品经历或生活事件。"
                ),
            }
        )
    if scenario:
        entries.append(
            {
                "fact_id": "scenario.current",
                "kind": "scenario_input",
                "value": str(scenario),
                "allowed_use": "只能描述产品条件，不能改写成虚拟人已经使用或经历过。",
            }
        )
    return {
        "version": VIRTUAL_HUMAN_FACT_PLAN_VERSION,
        "entries": entries,
        "allowed_fact_ids": [
            entry["fact_id"]
            for entry in entries
            if entry.get("kind") != "agent_memory"
            or entry.get("status") == "active"
        ],
        "prohibited_inferences": [
            "具体雇主、单位、职位或未经档案支持的工作任务",
            "通勤、加班、客户、报告、临时任务、账单或消费事件",
            "未经场景或记忆支持的次数、时长、金额和实际效果",
            "把地区与职业拼接成最近在某地从事某工作的时间性经历",
            "把偏好或顾虑记忆改写成曾经使用、购买或经历过",
            "把年龄段或不确定生活阶段推断成在校、大学生、已就业或具体职业起步状态",
        ],
    }


def _claim_memory_overlap(sentence: str, memory_content: str) -> float:
    left = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", sentence.lower())
    right = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", memory_content.lower())
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 2:
        return 0.0
    left_bigrams = {left[index : index + 2] for index in range(len(left) - 1)}
    right_bigrams = {right[index : index + 2] for index in range(len(right) - 1)}
    overlap = len(left_bigrams & right_bigrams)
    precision = overlap / len(left_bigrams) if left_bigrams else 0.0
    recall = overlap / len(right_bigrams) if right_bigrams else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    sequence_score = SequenceMatcher(None, left, right, autojunk=False).ratio()
    return round(max(f1_score, sequence_score), 4)


def unsupported_personal_experience_sentences(
    answer: str,
    context: dict[str, Any],
    cited_memory_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return sentence-level personal claims lacking semantically matching memory."""
    text = " ".join(str(answer or "").split())
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", text)
        if sentence.strip()
    ] or ([text] if text else [])
    issues: list[dict[str, Any]] = []
    supported_types = {"product_experience", "historical_decision", "life_event"}
    memories = [
        memory
        for memory in context.get("relevant_memories") or []
        if str(memory.get("status") or "active") == "active"
    ]
    recent_turn_evidence = [
        {
            "memory_id": f"conversation_turn.agent_{index}",
            "memory_type": "recent_agent_turn",
            "content": str(message.get("content") or ""),
            "status": "active",
        }
        for index, message in enumerate(context.get("recent_messages") or [])
        if str(message.get("role") or "") == "agent"
        and str(message.get("content") or "").strip()
    ]
    citation_set = None if cited_memory_ids is None else set(cited_memory_ids)
    background_text = json.dumps(
        (context.get("profile") or {}).get("background") or {},
        ensure_ascii=False,
    )
    for sentence_index, sentence in enumerate(sentences):
        explicit_experience = re.search(
            r"我(?:(?:之前|以前|曾经|过去).{0,8})?"
            r"(?:用过|试过|买过|订阅过|参加过|遇到过|经历过|"
            r"买了|订阅了|使用了|用了|一直(?:在)?用|(?:在)?用着)"
            r"|我(?:用|使用).{0,16}已经.{0,8}(?:年|个月|周|天)",
            sentence,
        )
        past_claim = re.search(
            r"我(?:之前|以前|曾经|过去)"
            r"|我.{0,8}(?:记得|想起|印象里).{0,8}(?:之前|以前|曾经|过去)",
            sentence,
        )
        invented_employer_or_role = re.search(
            r"(?:我)?(?:现在|目前|最近)?在.{0,24}(?:中心|公司|单位|学校|医院|机构)"
            r".{0,12}(?:工作|上班|做|当)"
            r"|(?:我)?(?:现在|目前|最近)?(?:在.{0,16})?做志愿者",
            sentence,
        )
        routine_event_claim = re.search(
            r"(?:我)?(?:最近|平时|每天|经常|有时(?:候)?|每到月底).{0,45}"
            r"(?:跑商户|跑账|漏[了过]?(?:水电费|还款|账单)|忘[了过]?(?:记账|还款)|"
            r"发现(?:自己)?超支|处理客户账单|替客户记账|"
            r"临时任务.{0,12}(?:花钱|支出|消费)|"
            r"(?:赶写|撰写|提交).{0,8}(?:报告|材料|总结))"
            r"|(?:最近|这段时间)在.{0,16}(?:做|从事).{1,16}",
            sentence,
        )
        general_routine_claim = re.search(
            r"(?:我|帮我).{0,16}(?:每天|经常|平时|通常).{0,36}"
            r"(?:整理|查找|找东西|处理|记录|核对|记账|操作|花时间|"
            r"时间(?:紧|紧张|不够|很赶|有限))"
            r"|(?:我(?:的)?|本人)?(?:生活|工作)节奏(?:很|比较)?快"
            r"|(?:我|自己).{0,20}(?:每天|平时|通常|常常|经常).{0,30}"
            r"(?:临时任务|时间碎片化)",
            sentence,
        )
        regional_work_assertion = re.search(
            r"(?:我|自己|本人).{0,24}(?:是个|是一个)?在.{0,16}"
            r"(?:做|从事).{1,24}(?:的人|年轻人|工作人员|工作者)",
            sentence,
        ) or re.search(
            r"对(?:我|一个).{0,28}在.{0,16}(?:做|从事).{1,24}"
            r"(?:的人|年轻人|工作人员|工作者).{0,6}来说",
            sentence,
        ) or re.search(
            r"(?:我|自己|本人)(?:现在|目前)?在.{0,16}"
            r"(?:做|从事).{1,24}(?:，|。|；|$)",
            sentence,
        )
        repeated_people_facing_routine = re.search(
            r"(?:我|自己|本人).{0,60}(?:每天|平时|通常|常常|经常).{0,32}"
            r"(?:打交道|接触|服务|沟通|跑|处理)",
            sentence,
        )
        recurring_money_routine = re.search(
            r"我.{0,12}(?:平时|通常|常常|经常).{0,36}"
            r"(?:月底|算账|记账|钱花得|账单).{0,20}"
            r"(?:头疼|担心|焦虑|不明不白|超支)",
            sentence,
        )
        profile_routine_inference = re.search(
            r"(?:我作为|作为).{0,55}(?:平时|通常|经常).{0,18}"
            r"(?:时间紧|时间不够|收入不(?:太|够|怎么)?稳定|收入波动|收入不固定)",
            sentence,
        )
        unsupported_income_claim = (
            re.search(
                r"(?:我|我的|作为).{0,40}"
                r"(?:收入不(?:太|够|怎么)?稳定|收入波动(?:很|比较)?大|收入不固定)",
                sentence,
            )
            if not re.search(
                r"收入不(?:太|够|怎么)?稳定|收入波动|收入不固定",
                background_text,
            )
            else None
        )
        unsupported_busy_claim = (
            None
            if re.search(r"如果|假如|要是", sentence)
            else re.search(
                r"(?:我|我做|作为).{0,35}(?:每天忙|时间值钱|总是很忙)",
                sentence,
            )
        )
        conditional_threshold = re.search(
            r"(?:如果|只要|至少).{0,40}(?:省下|节省|省).{0,12}(?:才|才会|就会)",
            sentence,
        )
        quantified_effect_claim = None if conditional_threshold else re.search(
            r"(?:上个月|上周|昨天|最近|已经|实际|确实)?.{0,20}"
            r"(?:省了|省下|节省).{0,6}(?:\d+(?:\.\d+)?|一|两|几|半).{0,3}(?:小时|分钟)",
            sentence,
        )
        specific_routine_claim = (
            routine_event_claim
            or general_routine_claim
            or regional_work_assertion
            or repeated_people_facing_routine
            or recurring_money_routine
            or profile_routine_inference
            or unsupported_income_claim
            or unsupported_busy_claim
            or quantified_effect_claim
        )
        uncertain_family_context = str(
            ((context.get("profile") or {}).get("background") or {}).get(
                "family_context"
            )
            or ""
        )
        uncertain_background_assertion = (
            re.search(r"或|可能|通常|信息有限", uncertain_family_context)
            and re.search(
                r"(?:(?:我|自己)(?:目前|现在|还)?.{0,12}|对一个.{0,8})"
                r"(?:在大学|在学校|上大学|是大学生|求学阶段|在读|"
                r"刚参加工作|刚毕业|职业起步)",
                sentence,
            )
        )
        if not any(
            (
                explicit_experience,
                past_claim,
                invented_employer_or_role,
                specific_routine_claim,
                uncertain_background_assertion,
            )
        ):
            continue
        negative_experience = re.search(
            r"我(?:(?:之前|以前|曾经|过去).{0,8})?"
            r"(?:还没|没有|没|从没|从未)(?:真正)?"
            r"(?:用过|试过|买过|订阅过|参加过|遇到过|经历过)",
            sentence,
        )
        later_positive_claim = re.search(
            r"(?:但|不过|后来|然后).{0,24}(?:用过|试过|买过|订阅过|参加过|遇到过|经历过)",
            sentence,
        )
        if (
            negative_experience
            and not later_positive_claim
            and not invented_employer_or_role
            and not specific_routine_claim
            and not uncertain_background_assertion
        ):
            continue
        referenced_prior_statement = re.search(
            r"我(?:之前|以前|曾经|过去).{0,6}(?:提到过|说过|表示过)",
            sentence,
        )
        if referenced_prior_statement:
            eligible_memories = memories + recent_turn_evidence
        elif (
            invented_employer_or_role
            or routine_event_claim
            or general_routine_claim
            or uncertain_background_assertion
        ):
            eligible_memories = [
                memory
                for memory in memories
                if str(memory.get("memory_type") or "") == "life_event"
            ]
        elif explicit_experience or quantified_effect_claim:
            eligible_memories = [
                memory
                for memory in memories
                if str(memory.get("memory_type") or "") == "product_experience"
            ]
        else:
            eligible_memories = [
                memory
                for memory in memories
                if str(memory.get("memory_type") or "") in supported_types
            ]
        matching = []
        for memory in eligible_memories:
            match_score = _claim_memory_overlap(
                sentence,
                str(memory.get("content") or ""),
            )
            threshold = (
                0.45
                if str(memory.get("memory_type") or "") == "recent_agent_turn"
                else EXPERIENCE_MEMORY_MATCH_THRESHOLD
            )
            if match_score >= threshold:
                matching.append({"memory": memory, "score": match_score})
        cited_matching = (
            matching
            if citation_set is None
            else [
                match
                for match in matching
                if str(match["memory"].get("memory_type") or "") == "recent_agent_turn"
                or str(match["memory"].get("memory_id") or "") in citation_set
            ]
        )
        if not matching or not cited_matching:
            claim_type = (
                "uncertain_background_branch"
                if uncertain_background_assertion
                else
                "work_or_routine"
                if invented_employer_or_role or specific_routine_claim
                else "prior_statement"
                if referenced_prior_statement
                else "personal_history"
            )
            reason = "supporting_memory_not_cited" if matching else (
                "uncertain_background_assertion"
                if uncertain_background_assertion
                else "specific_work_or_routine_claim"
                if invented_employer_or_role or specific_routine_claim
                else "unsupported_personal_history"
            )
            issues.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    "claim_type": claim_type,
                    "reason": reason,
                    "matched_memory_ids": [
                        str(match["memory"].get("memory_id") or "")
                        for match in matching
                    ],
                    "matched_fact_ids": [
                        str(match["memory"].get("memory_id"))
                        if str(match["memory"].get("memory_type") or "")
                        == "recent_agent_turn"
                        else f"memory.{match['memory'].get('memory_id')}"
                        for match in matching
                    ],
                    "match_score": max(
                        (float(match["score"]) for match in matching),
                        default=0.0,
                    ),
                    "required_support": (
                        "内容语义一致、状态为 active 且由本轮 cited_memory_ids 引用的经历记忆；"
                        "偏好或顾虑记忆不足以支持。"
                    ),
                }
            )
    return issues


def unsupported_personal_experience(answer: str, context: dict[str, Any]) -> bool:
    """Detect first-person experience claims without sentence-level support."""
    return bool(unsupported_personal_experience_sentences(answer, context))


def experience_memory_support_matches(
    answer: str,
    context: dict[str, Any],
    cited_memory_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    citation_set = set(cited_memory_ids or [])
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", str(answer or ""))
        if sentence.strip()
    ]
    for sentence_index, sentence in enumerate(sentences):
        for memory in context.get("relevant_memories") or []:
            if str(memory.get("status") or "active") != "active":
                continue
            if str(memory.get("memory_type") or "") not in {
                "product_experience", "historical_decision", "life_event",
            }:
                continue
            overlap = _claim_memory_overlap(sentence, str(memory.get("content") or ""))
            if overlap >= EXPERIENCE_MEMORY_MATCH_THRESHOLD:
                memory_id = str(memory.get("memory_id") or "")
                matches.append(
                    {
                        "sentence_index": sentence_index,
                        "sentence": sentence,
                        "memory_id": memory_id,
                        "memory_type": str(memory.get("memory_type") or ""),
                        "overlap": overlap,
                        "cited": memory_id in citation_set,
                    }
                )
    return matches


def _choice(seed: str, values: list[str]) -> str:
    index = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
    return values[index % len(values)]


def _display_name(agent: dict[str, Any]) -> str:
    gender = str(agent.get("gender") or "")
    family_names = ["林", "陈", "周", "吴", "许", "黄", "郑", "叶", "蔡", "苏"]
    female_names = ["静怡", "雨晴", "思敏", "佳宁", "晓雯", "子涵", "雅婷", "欣然"]
    male_names = ["宇辰", "子轩", "浩然", "俊杰", "明远", "嘉豪", "文博", "启航"]
    neutral_names = ["安然", "嘉言", "清和", "知远", "景行", "可为"]
    source_id = str(agent.get("source_agent_id") or agent.get("agent_id"))
    family = _choice(f"{source_id}:family", family_names)
    given_pool = female_names if gender == "female" else male_names if gender == "male" else neutral_names
    return family + _choice(f"{source_id}:given", given_pool)


def _career(agent: dict[str, Any]) -> str:
    education = agent.get("education_level")
    income = agent.get("income_band")
    age = agent.get("age_group")
    if age in {"0-14", "15-17"}:
        return "学生"
    if age in {"60-64", "65+"}:
        return "退休或临近退休"
    if education == "high" and income == "high":
        options = ["专业服务从业者", "企业管理人员", "技术团队负责人", "小型企业经营者"]
    elif education == "high":
        options = ["办公室职员", "教育行业从业者", "技术支持人员", "公共服务从业者"]
    elif income == "low":
        options = ["基层服务业从业者", "灵活就业者", "制造业一线员工", "零售服务人员"]
    else:
        options = ["普通企业职员", "个体经营者", "社区服务人员", "生产运营人员"]
    return _choice(f"{agent.get('agent_id')}:career", options)


def build_profile_payload(agent: dict[str, Any], cohort_id: str) -> dict[str, Any]:
    traits = {key: _clamp(value) for key, value in (agent.get("traits") or {}).items()}
    age_group = str(agent.get("age_group") or "unknown")
    income = str(agent.get("income_band") or "unknown")
    innovation = traits.get("innovation_adoption", 0.5)
    price = traits.get("price_sensitivity", 0.5)
    privacy = traits.get("privacy_concern", 0.5)
    risk = traits.get("risk_aversion", 0.5)
    trust = traits.get("trust_need", 0.5)
    immutable_facts = {
        "source_agent_id": agent.get("source_agent_id") or agent.get("agent_id"),
        "persona_id": agent.get("agent_id"),
        "country": agent.get("country"),
        "province": agent.get("province"),
        "city": agent.get("city"),
        "county": agent.get("county"),
        "region_level": agent.get("region_level"),
        "year": agent.get("year"),
        "age_group": age_group,
        "gender": agent.get("gender"),
        "urban_rural": agent.get("urban_rural"),
        "education_level": agent.get("education_level"),
        "income_band": income,
        "behavioral_variant": agent.get("behavioral_variant"),
        "behavioral_variant_label": agent.get("behavioral_variant_label"),
        "represented_weight": round(float(agent.get("weight") or 0.0), 3),
    }
    budget_map = {
        "low": "可自由支配预算有限，新增订阅需要明显替代价值",
        "middle": "会比较长期成本，能为明确改善生活或工作的产品付费",
        "high": "预算约束较低，但仍要求时间价值和服务可信度",
        "unknown": "预算信息有限，决策时会优先控制试错成本",
    }
    family_map = {
        "0-14": "与监护人共同生活，消费决策主要由家庭完成",
        "15-17": "仍在求学，重要消费通常需要家庭同意",
        "18-24": "处于求学或职业起步阶段，生活安排变化较快",
        "25-34": "处于职业与家庭责任快速变化阶段",
        "35-44": "通常同时关注家庭支出、职业效率和长期稳定",
        "45-59": "更重视家庭责任、资产安全和产品可靠性",
        "60-64": "接近退休，更关注操作简洁和风险边界",
        "65+": "生活节奏相对稳定，信任和易用性是重要门槛",
    }
    expression = "愿意尝试并直接表达判断" if innovation >= 0.62 else "先比较证据，再给出谨慎判断"
    if trust >= 0.65:
        expression += "，会反复确认品牌和承诺是否可信"
    background = {
        "occupation": _career(agent),
        "family_context": family_map.get(age_group, "家庭与生活阶段信息有限"),
        "budget_context": budget_map.get(income, budget_map["unknown"]),
        "goals": [
            "减少无效时间投入" if innovation >= 0.55 else "维持生活和工作安排的稳定",
            "控制长期支出" if price >= 0.55 else "用合理成本获得明确价值",
        ],
        "constraints": [
            "需要清楚的数据使用说明" if privacy >= 0.55 else "不希望配置过程过于复杂",
            "倾向先降低试错风险" if risk >= 0.55 else "愿意在可控范围内尝试",
        ],
        "consumption_habits": (
            "对促销和免费体验敏感，会在优惠结束前重新评估"
            if price >= 0.58
            else "价格不是唯一因素，更看重持续使用价值"
        ),
        "expression_style": expression,
        "answer_cadence": _choice(
            f"{agent.get('agent_id')}:answer-cadence",
            [
                "先给结论，再补一个最关键的原因",
                "先说具体顾虑，再说明会不会行动",
                "用一个简短条件句表达选择边界",
                "直接回应问题，必要时补充一个生活细节",
            ],
        ),
        "language_tone": _choice(
            f"{agent.get('agent_id')}:language-tone",
            ["简短直接", "温和谨慎", "务实具体", "带一点犹豫但结论清楚"],
        ),
    }
    provenance = {
        "cohort_id": cohort_id,
        "source_agent_id": immutable_facts["source_agent_id"],
        "persona_id": immutable_facts["persona_id"],
        "profile_method": "deterministic_bounded_enrichment",
        "population_facts_locked": True,
        "traits_locked_to_source_version": True,
        "scientific_status": "synthetic_research_participant",
    }
    return {
        "display_name": _display_name(agent),
        "immutable_facts": immutable_facts,
        "background": background,
        "traits": traits,
        "provenance": provenance,
    }


def activate_profiles(
    connection: sqlite3.Connection,
    *,
    cohort_id: str,
    agents: list[dict[str, Any]],
    project_id: str = DEFAULT_PROJECT_ID,
) -> list[dict[str, Any]]:
    init_virtual_human_schema(connection)
    created_at = _now()
    activated: list[dict[str, Any]] = []
    for agent in agents:
        payload = build_profile_payload(agent, cohort_id)
        facts = payload["immutable_facts"]
        persona_id = str(facts["persona_id"])
        source_agent_id = str(facts["source_agent_id"])
        connection.execute(
            """
            INSERT INTO persona_identities (
                persona_id, source_agent_id, behavioral_variant,
                behavioral_variant_label, variant_version,
                persona_weight_share, status, metadata_json,
                created_at, last_seen_at
            ) VALUES (?, ?, ?, ?, 'behavioral_personas_v1', ?, 'active', ?, ?, ?)
            ON CONFLICT(persona_id) DO UPDATE SET
                status = 'active',
                last_seen_at = excluded.last_seen_at
            """,
            (
                persona_id,
                source_agent_id,
                str(facts.get("behavioral_variant") or "base"),
                str(facts.get("behavioral_variant_label") or "基础类型"),
                float(agent.get("persona_weight_share") or 1.0),
                _dump({"stage9_profile": True}),
                created_at,
                created_at,
            ),
        )
        profile_id = _stable_id("vhprofile", project_id, persona_id)
        existing = connection.execute(
            "SELECT * FROM active_agent_profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if existing is None:
            connection.execute(
                """
                INSERT INTO active_agent_profiles (
                    profile_id, project_id, persona_id, source_agent_id,
                    cohort_id, display_name, status, current_version,
                    represented_weight, created_at, updated_at, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?, NULL)
                """,
                (
                    profile_id,
                    project_id,
                    persona_id,
                    source_agent_id,
                    cohort_id,
                    payload["display_name"],
                    float(facts["represented_weight"]),
                    created_at,
                    created_at,
                ),
            )
            connection.execute(
                """
                INSERT INTO agent_profile_versions (
                    profile_version_id, profile_id, version_number,
                    immutable_facts_json, background_json, traits_json,
                    provenance_json, generation_model, prompt_version, created_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, 'deterministic', ?, ?)
                """,
                (
                    _stable_id("vhprofileversion", profile_id, 1),
                    profile_id,
                    _dump(payload["immutable_facts"]),
                    _dump(payload["background"]),
                    _dump(payload["traits"]),
                    _dump(payload["provenance"]),
                    VIRTUAL_HUMAN_PROFILE_VERSION,
                    created_at,
                ),
            )
        else:
            connection.execute(
                """
                UPDATE active_agent_profiles
                SET status = 'active', cohort_id = ?, updated_at = ?, archived_at = NULL
                WHERE profile_id = ?
                """,
                (cohort_id, created_at, profile_id),
            )
        activated.append(get_profile(connection, profile_id))
    connection.commit()
    return [profile for profile in activated if profile is not None]


def _serialize_profile_row(
    row: sqlite3.Row,
    version: sqlite3.Row,
) -> dict[str, Any]:
    profile = {
        "profile_id": row["profile_id"],
        "project_id": row["project_id"],
        "persona_id": row["persona_id"],
        "source_agent_id": row["source_agent_id"],
        "cohort_id": row["cohort_id"],
        "display_name": row["display_name"],
        "status": row["status"],
        "current_version": row["current_version"],
        "represented_weight": row["represented_weight"],
        "immutable_facts": _load(version["immutable_facts_json"]),
        "background": _load(version["background_json"]),
        "traits": _load(version["traits_json"]),
        "provenance": _load(version["provenance_json"]),
        "generation_model": version["generation_model"],
        "prompt_version": version["prompt_version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    profile["voice_fingerprint"] = persona_voice_fingerprint(profile)
    return profile


def get_profile(connection: sqlite3.Connection, profile_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM active_agent_profiles WHERE profile_id = ?",
        (profile_id,),
    ).fetchone()
    if row is None:
        return None
    version = connection.execute(
        """
        SELECT * FROM agent_profile_versions
        WHERE profile_id = ? AND version_number = ?
        """,
        (profile_id, row["current_version"]),
    ).fetchone()
    return _serialize_profile_row(row, version)


def list_profiles(
    connection: sqlite3.Connection,
    *,
    project_id: str = DEFAULT_PROJECT_ID,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    init_virtual_human_schema(connection)
    rows = connection.execute(
        """
        SELECT profile_id FROM active_agent_profiles
        WHERE project_id = ? AND (? OR status = 'active')
        ORDER BY updated_at DESC, profile_id
        """,
        (project_id, int(include_archived)),
    ).fetchall()
    return [profile for row in rows if (profile := get_profile(connection, row["profile_id"]))]


def archive_profile(connection: sqlite3.Connection, profile_id: str) -> bool:
    archived_at = _now()
    cursor = connection.execute(
        """
        UPDATE active_agent_profiles
        SET status = 'archived', archived_at = ?, updated_at = ?
        WHERE profile_id = ? AND status = 'active'
        """,
        (archived_at, archived_at, profile_id),
    )
    connection.commit()
    return cursor.rowcount > 0


def regenerate_profile(
    connection: sqlite3.Connection,
    profile_id: str,
    *,
    background: dict[str, Any] | None = None,
    generation_model: str = "deterministic",
    prompt_version: str = VIRTUAL_HUMAN_PROFILE_VERSION,
) -> dict[str, Any]:
    profile = get_profile(connection, profile_id)
    if profile is None:
        raise ValueError("virtual human profile not found")
    allowed_background_fields = {
        "occupation",
        "family_context",
        "budget_context",
        "goals",
        "constraints",
        "consumption_habits",
        "expression_style",
        "answer_cadence",
        "language_tone",
    }
    next_background = dict(profile["background"])
    for key, value in (background or {}).items():
        if key in allowed_background_fields and value not in (None, "", []):
            next_background[key] = value
    next_version = int(profile["current_version"]) + 1
    created_at = _now()
    provenance = dict(profile["provenance"])
    provenance.update(
        {
            "previous_profile_version": profile["current_version"],
            "regenerated_at": created_at,
            "population_facts_locked": True,
            "traits_locked_to_source_version": True,
        }
    )
    connection.execute(
        """
        INSERT INTO agent_profile_versions (
            profile_version_id, profile_id, version_number,
            immutable_facts_json, background_json, traits_json,
            provenance_json, generation_model, prompt_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            _stable_id("vhprofileversion", profile_id, next_version),
            profile_id,
            next_version,
            _dump(profile["immutable_facts"]),
            _dump(next_background),
            _dump(profile["traits"]),
            _dump(provenance),
            generation_model,
            prompt_version,
            created_at,
        ),
    )
    connection.execute(
        """
        UPDATE active_agent_profiles
        SET current_version = ?, updated_at = ? WHERE profile_id = ?
        """,
        (next_version, created_at, profile_id),
    )
    connection.commit()
    return get_profile(connection, profile_id)


def create_interview_session(
    connection: sqlite3.Connection,
    *,
    profile_id: str,
    title: str,
    scenario_id: str | None = None,
    project_id: str = DEFAULT_PROJECT_ID,
    model_name: str = "qwen2.5:3b",
    commit: bool = True,
) -> dict[str, Any]:
    profile = get_profile(connection, profile_id)
    if profile is None or profile["status"] != "active":
        raise ValueError("active virtual human profile not found")
    created_at = _now()
    session_id = _stable_id("vhsession", profile_id, title.strip(), created_at)
    connection.execute(
        """
        INSERT INTO agent_interview_sessions (
            session_id, project_id, profile_id, scenario_id, title, status,
            model_name, prompt_version, created_at, updated_at, ended_at
        ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, NULL)
        """,
        (
            session_id,
            project_id,
            profile_id,
            scenario_id,
            title.strip() or f"与{profile['display_name']}的访谈",
            model_name,
            VIRTUAL_HUMAN_PROMPT_VERSION,
            created_at,
            created_at,
        ),
    )
    if commit:
        connection.commit()
    return get_interview_session(connection, session_id)


def append_message(
    connection: sqlite3.Connection,
    *,
    session_id: str,
    role: str,
    content: str,
    structured: dict[str, Any] | None = None,
    model_name: str = "none",
    prompt_version: str = VIRTUAL_HUMAN_PROMPT_VERSION,
    commit: bool = True,
) -> dict[str, Any]:
    if role not in {"system", "user", "agent", "critic"}:
        raise ValueError("unsupported message role")
    session = connection.execute(
        "SELECT * FROM agent_interview_sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if session is None:
        raise InterviewSessionNotFoundError("interview session not found")
    if session["status"] != "active":
        raise InterviewSessionEndedError("访谈已结束，请新建或选择进行中的访谈。")
    next_sequence = connection.execute(
        "SELECT COALESCE(MAX(sequence_number), 0) + 1 FROM agent_messages WHERE session_id = ?",
        (session_id,),
    ).fetchone()[0]
    created_at = _now()
    message_id = _stable_id("vhmessage", session_id, next_sequence, created_at)
    connection.execute(
        """
        INSERT INTO agent_messages (
            message_id, session_id, sequence_number, role, content,
            structured_json, model_name, prompt_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            message_id,
            session_id,
            next_sequence,
            role,
            content.strip(),
            _dump(structured or {}),
            model_name,
            prompt_version,
            created_at,
        ),
    )
    connection.execute(
        "UPDATE agent_interview_sessions SET updated_at = ? WHERE session_id = ?",
        (created_at, session_id),
    )
    if commit:
        connection.commit()
    return {
        "message_id": message_id,
        "session_id": session_id,
        "sequence_number": next_sequence,
        "role": role,
        "content": content.strip(),
        "structured": structured or {},
        "model_name": model_name,
        "prompt_version": prompt_version,
        "created_at": created_at,
    }


def list_messages(
    connection: sqlite3.Connection,
    session_id: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT * FROM agent_messages WHERE session_id = ?
        ORDER BY sequence_number DESC LIMIT ?
        """,
        (session_id, min(max(int(limit), 1), 500)),
    ).fetchall()
    return [
        {
            "message_id": row["message_id"],
            "session_id": row["session_id"],
            "sequence_number": row["sequence_number"],
            "role": row["role"],
            "content": row["content"],
            "structured": _load(row["structured_json"]),
            "model_name": row["model_name"],
            "prompt_version": row["prompt_version"],
            "created_at": row["created_at"],
        }
        for row in reversed(rows)
    ]


def get_interview_session(
    connection: sqlite3.Connection,
    session_id: str,
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM agent_interview_sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "session_id": row["session_id"],
        "project_id": row["project_id"],
        "profile_id": row["profile_id"],
        "scenario_id": row["scenario_id"],
        "title": row["title"],
        "status": row["status"],
        "model_name": row["model_name"],
        "prompt_version": row["prompt_version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "ended_at": row["ended_at"],
        "profile": get_profile(connection, row["profile_id"]),
        "messages": list_messages(connection, session_id),
    }


def list_interview_sessions(
    connection: sqlite3.Connection,
    *,
    profile_id: str | None = None,
    project_id: str = DEFAULT_PROJECT_ID,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT session_id FROM agent_interview_sessions
        WHERE project_id = ? AND (? IS NULL OR profile_id = ?)
        ORDER BY updated_at DESC
        """,
        (project_id, profile_id, profile_id),
    ).fetchall()
    return [session for row in rows if (session := get_interview_session(connection, row["session_id"]))]


def end_interview_session(connection: sqlite3.Connection, session_id: str) -> bool:
    ended_at = _now()
    cursor = connection.execute(
        """
        UPDATE agent_interview_sessions
        SET status = 'ended', ended_at = ?, updated_at = ?
        WHERE session_id = ? AND status = 'active'
        """,
        (ended_at, ended_at, session_id),
    )
    connection.commit()
    return cursor.rowcount > 0


def _delete_interview_session_records(
    connection: sqlite3.Connection,
    session_id: str,
) -> dict[str, int] | None:
    session = connection.execute(
        "SELECT session_id FROM agent_interview_sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if session is None:
        return None
    counts = {
        "messages": connection.execute(
            "SELECT COUNT(*) FROM agent_messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0],
        "memories": connection.execute(
            "SELECT COUNT(*) FROM agent_memories WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0],
        "state_snapshots": connection.execute(
            "SELECT COUNT(*) FROM agent_runtime_state_snapshots WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0],
    }
    connection.execute(
        """
        DELETE FROM agent_memory_links
        WHERE source_memory_id IN (
            SELECT memory_id FROM agent_memories WHERE session_id = ?
        ) OR target_memory_id IN (
            SELECT memory_id FROM agent_memories WHERE session_id = ?
        )
        """,
        (session_id, session_id),
    )
    connection.execute(
        """
        UPDATE agent_memories
        SET superseded_by_memory_id = NULL
        WHERE superseded_by_memory_id IN (
            SELECT memory_id FROM agent_memories WHERE session_id = ?
        )
        """,
        (session_id,),
    )
    connection.execute(
        "DELETE FROM agent_runtime_state_snapshots WHERE session_id = ?",
        (session_id,),
    )
    connection.execute(
        "DELETE FROM agent_memories WHERE session_id = ?",
        (session_id,),
    )
    connection.execute(
        "DELETE FROM agent_messages WHERE session_id = ?",
        (session_id,),
    )
    connection.execute(
        "DELETE FROM agent_interview_sessions WHERE session_id = ?",
        (session_id,),
    )
    return counts


def delete_interview_session_history(
    connection: sqlite3.Connection,
    session_id: str,
) -> dict[str, Any] | None:
    research_reference = connection.execute(
        """
        SELECT research_run_id FROM group_research_members
        WHERE session_id = ? LIMIT 1
        """,
        (session_id,),
    ).fetchone()
    if research_reference is not None:
        raise ValueError(
            "该访谈属于多人调研，请删除对应的多人调研历史。"
        )
    with connection:
        counts = _delete_interview_session_records(connection, session_id)
    if counts is None:
        return None
    return {
        "session_id": session_id,
        "deleted": True,
        "deleted_messages": counts["messages"],
        "deleted_memories": counts["memories"],
        "deleted_state_snapshots": counts["state_snapshots"],
        "profiles_preserved": True,
        "base_agents_preserved": True,
    }


def save_memory(
    connection: sqlite3.Connection,
    *,
    profile_id: str,
    session_id: str,
    source_message_id: str,
    memory_type: str,
    content: str,
    scenario_id: str | None = None,
    confidence: float = 0.6,
    project_id: str = DEFAULT_PROJECT_ID,
    evidence_status: str = "simulated_interview",
    commit: bool = True,
) -> dict[str, Any]:
    if memory_type not in ALLOWED_MEMORY_TYPES:
        raise ValueError("unsupported memory type")
    clean_content = " ".join(content.split())
    if not clean_content:
        raise ValueError("memory content is required")
    duplicate = connection.execute(
        """
        SELECT * FROM agent_memories
        WHERE project_id = ? AND profile_id = ? AND memory_type = ?
          AND lower(content) = lower(?) AND status = 'active'
        ORDER BY created_at DESC LIMIT 1
        """,
        (project_id, profile_id, memory_type, clean_content),
    ).fetchone()
    if duplicate is not None:
        connection.execute(
            "UPDATE agent_memories SET confidence = ?, updated_at = ? WHERE memory_id = ?",
            (max(float(duplicate["confidence"]), _clamp(confidence)), _now(), duplicate["memory_id"]),
        )
        if commit:
            connection.commit()
        return serialize_memory(connection.execute(
            "SELECT * FROM agent_memories WHERE memory_id = ?",
            (duplicate["memory_id"],),
        ).fetchone())
    created_at = _now()
    memory_id = _stable_id("vhmemory", profile_id, memory_type, clean_content, created_at)
    connection.execute(
        """
        INSERT INTO agent_memories (
            memory_id, project_id, profile_id, session_id, scenario_id,
            memory_type, content, confidence, evidence_status, status,
            source_message_id, superseded_by_memory_id, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL, ?, ?)
        """,
        (
            memory_id,
            project_id,
            profile_id,
            session_id,
            scenario_id,
            memory_type,
            clean_content,
            _clamp(confidence),
            evidence_status,
            source_message_id,
            created_at,
            created_at,
        ),
    )
    if commit:
        connection.commit()
    return serialize_memory(connection.execute(
        "SELECT * FROM agent_memories WHERE memory_id = ?", (memory_id,)
    ).fetchone())


def serialize_memory(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "memory_id": row["memory_id"],
        "project_id": row["project_id"],
        "profile_id": row["profile_id"],
        "session_id": row["session_id"],
        "scenario_id": row["scenario_id"],
        "memory_type": row["memory_type"],
        "content": row["content"],
        "confidence": row["confidence"],
        "evidence_status": row["evidence_status"],
        "status": row["status"],
        "source_message_id": row["source_message_id"],
        "superseded_by_memory_id": row["superseded_by_memory_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def link_memories(
    connection: sqlite3.Connection,
    *,
    source_memory_id: str,
    target_memory_ids: list[str],
    relation: str,
    commit: bool = True,
) -> list[dict[str, Any]]:
    if relation not in {"duplicate", "supports", "contradicts", "supersedes"}:
        raise ValueError("unsupported memory relation")
    source = connection.execute(
        "SELECT profile_id FROM agent_memories WHERE memory_id = ?",
        (source_memory_id,),
    ).fetchone()
    if source is None:
        raise ValueError("source memory not found")
    created_at = _now()
    links = []
    for target_memory_id in dict.fromkeys(target_memory_ids):
        target = connection.execute(
            "SELECT profile_id FROM agent_memories WHERE memory_id = ?",
            (target_memory_id,),
        ).fetchone()
        if target is None or target["profile_id"] != source["profile_id"]:
            continue
        link_id = _stable_id(
            "vhmemorylink",
            source_memory_id,
            target_memory_id,
            relation,
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO agent_memory_links (
                memory_link_id, source_memory_id, target_memory_id,
                relation, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (link_id, source_memory_id, target_memory_id, relation, created_at),
        )
        if relation == "contradicts":
            connection.execute(
                "UPDATE agent_memories SET status = 'contradicted', updated_at = ? WHERE memory_id = ?",
                (created_at, target_memory_id),
            )
        links.append(
            {
                "memory_link_id": link_id,
                "source_memory_id": source_memory_id,
                "target_memory_id": target_memory_id,
                "relation": relation,
                "created_at": created_at,
            }
        )
    if commit:
        connection.commit()
    return links


def relevant_memories(
    connection: sqlite3.Connection,
    *,
    profile_id: str,
    project_id: str = DEFAULT_PROJECT_ID,
    scenario_id: str | None = None,
    query: str = "",
    limit: int = 8,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT * FROM agent_memories
        WHERE project_id = ? AND profile_id = ? AND status IN ('active', 'contradicted')
          AND (scenario_id IS NULL OR ? IS NULL OR scenario_id = ?)
        ORDER BY updated_at DESC
        LIMIT 100
        """,
        (project_id, profile_id, scenario_id, scenario_id),
    ).fetchall()
    query_tokens = {token for token in query.lower().split() if len(token) >= 2}
    ranked = []
    for row in rows:
        content = str(row["content"]).lower()
        overlap = sum(1 for token in query_tokens if token in content)
        ranked.append((overlap, row["updated_at"], serialize_memory(row)))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked[: min(max(int(limit), 1), 20)]]


def latest_runtime_state(connection: sqlite3.Connection, profile_id: str) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT * FROM agent_runtime_state_snapshots
        WHERE profile_id = ? ORDER BY created_at DESC LIMIT 1
        """,
        (profile_id,),
    ).fetchone()
    if row is None:
        return {
            "decision_label": "uncertain",
            "behavior_probability": 0.5,
            "state": {},
            "origin": "initial",
        }
    return {
        "runtime_snapshot_id": row["runtime_snapshot_id"],
        "profile_id": row["profile_id"],
        "session_id": row["session_id"],
        "scenario_id": row["scenario_id"],
        "source_message_id": row["source_message_id"],
        "decision_label": row["decision_label"],
        "behavior_probability": row["behavior_probability"],
        "state": _load(row["state_json"]),
        "origin": row["origin"],
        "created_at": row["created_at"],
    }


def latest_continuous_state(
    connection: sqlite3.Connection,
    persona_id: str,
) -> dict[str, Any] | None:
    table_exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'persona_state_snapshots'"
    ).fetchone()
    if table_exists is None:
        return None
    row = connection.execute(
        """
        SELECT state.*, period.simulation_as_of, period.period_number,
               simulation.name AS continuous_simulation_name
        FROM persona_state_snapshots AS state
        JOIN continuous_periods AS period ON period.period_id = state.period_id
        JOIN continuous_simulations AS simulation
          ON simulation.continuous_simulation_id = state.continuous_simulation_id
        WHERE state.persona_id = ?
        ORDER BY state.created_at DESC LIMIT 1
        """,
        (persona_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "continuous_simulation_id": row["continuous_simulation_id"],
        "continuous_simulation_name": row["continuous_simulation_name"],
        "period_id": row["period_id"],
        "period_number": row["period_number"],
        "simulation_as_of": row["simulation_as_of"],
        "stage_probabilities": _load(row["stage_probabilities_json"]),
        "exclusive_state": _load(row["exclusive_state_json"]),
        "memory_context": _load(row["memory_context_json"]),
        "evidence_status": "synthetic_simulation",
        "created_at": row["created_at"],
    }


def save_runtime_state(
    connection: sqlite3.Connection,
    *,
    profile_id: str,
    session_id: str | None,
    scenario_id: str | None,
    source_message_id: str | None,
    behavior_probability: float,
    state_updates: dict[str, Any] | None,
    origin: str = "simulated_interview",
    commit: bool = True,
) -> dict[str, Any]:
    previous = latest_runtime_state(connection, profile_id)
    state = dict(previous.get("state") or {})
    for key, value in (state_updates or {}).items():
        if key in ALLOWED_STATE_FIELDS:
            state[key] = _clamp(value)
    probability = _clamp(behavior_probability)
    decision = decision_from_probability(probability)
    created_at = _now()
    snapshot_id = _stable_id("vhruntime", profile_id, session_id, created_at)
    connection.execute(
        """
        INSERT INTO agent_runtime_state_snapshots (
            runtime_snapshot_id, profile_id, session_id, scenario_id,
            source_message_id, decision_label, behavior_probability,
            state_json, origin, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            snapshot_id,
            profile_id,
            session_id,
            scenario_id,
            source_message_id,
            decision,
            probability,
            _dump(state),
            origin,
            created_at,
        ),
    )
    if commit:
        connection.commit()
    return latest_runtime_state(connection, profile_id)


def interview_context(
    connection: sqlite3.Connection,
    session_id: str,
    question: str,
) -> dict[str, Any]:
    session = get_interview_session(connection, session_id)
    if session is None:
        raise InterviewSessionNotFoundError("interview session not found")
    if session["status"] != "active":
        raise InterviewSessionEndedError("访谈已结束，请新建或选择进行中的访谈。")
    profile = session["profile"]
    messages = session["messages"][-10:]
    memories = relevant_memories(
        connection,
        profile_id=profile["profile_id"],
        project_id=session["project_id"],
        scenario_id=session["scenario_id"],
        query=question,
    )
    return {
        "session": {key: value for key, value in session.items() if key not in {"profile", "messages"}},
        "profile": profile,
        "current_state": latest_runtime_state(connection, profile["profile_id"]),
        "continuous_state": latest_continuous_state(
            connection,
            profile["persona_id"],
        ),
        "recent_messages": messages,
        "relevant_memories": memories,
        "question": question,
    }


def validate_interview_output(
    output: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    warnings: list[str] = []
    probability = _clamp(output.get("behavior_probability"))
    decision = decision_from_probability(probability)
    raw_decision = str(output.get("decision_label") or "").lower()
    if raw_decision and raw_decision != decision:
        warnings.append("LLM 标签与概率不一致，已按概率重新归类。")
    answer = str(output.get("answer") or "").strip()
    normalized_answer_length = len(re.sub(r"\s+", "", answer))
    has_previous_agent_answer = any(
        str(message.get("role") or "") == "agent"
        for message in context.get("recent_messages") or []
    )
    minimum_answer_length = 60 if has_previous_agent_answer else 160
    maximum_answer_length = 240 if has_previous_agent_answer else 520
    narrative_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", answer)
        if sentence.strip()
    ]
    narrative_components = (
        bool(re.search(r"愿意|想试|会考虑|不会|拒绝|犹豫|有兴趣", answer)),
        bool(re.search(r"帮我|省|提醒|整理|发现|解决|实际价值|有用", answer)),
        bool(re.search(r"不过|但是|但|担心|怕|顾虑|犹豫|打鼓", answer)),
        bool(re.search(r"如果|只要|只有|除非|先.{0,12}试|再决定|才会", answer)),
    )
    human_narrative_sufficient = (
        True
        if has_previous_agent_answer
        else len(narrative_sentences) >= 5 and sum(narrative_components) >= 3
    )
    turn_length_appropriate = (
        minimum_answer_length <= normalized_answer_length <= maximum_answer_length
        if has_previous_agent_answer
        else normalized_answer_length <= maximum_answer_length
        and (
            normalized_answer_length >= minimum_answer_length
            or len(re.sub(r"\s+", "", str(context.get("question") or ""))) < 10
        )
    )
    conversation_depth_sufficient = turn_length_appropriate
    product_specificity_sufficient, product_anchors, matched_product_anchors = (
        interview_product_specificity(answer, context)
    )
    if not answer:
        warnings.append("LLM 未返回回答，已使用结构化回退。")
    elif not is_natural_interview_answer(answer):
        warnings.append("回答包含系统字段、数值化 trait 或概率，不像自然访谈表达。")
    if answer and normalized_answer_length < minimum_answer_length and not conversation_depth_sufficient:
        warnings.append(
            "首次深入回答过短，需补充具体生活情境、实际价值、主要顾虑和行动条件。"
            if not has_previous_agent_answer
            else "追问回答过短，需补充一个新的具体信息。"
        )
    elif answer and normalized_answer_length > maximum_answer_length:
        warnings.append(
            "追问回答过长，请只补充本轮新增信息。"
            if has_previous_agent_answer
            else "首次回答过长，请保留核心价值、顾虑和行动条件。"
        )
    if answer and not product_specificity_sufficient:
        warnings.append(
            "回答缺少当前产品的具体对象；请自然提到场景中已有的一个数据、功能或操作，"
            "不要只说数据边界、价值或规则。"
        )
    recent_agent_answers = [
        str(message.get("content") or "")
        for message in context.get("recent_messages") or []
        if str(message.get("role") or "") == "agent"
    ][-3:]
    max_recent_similarity = max(
        (interview_answer_similarity(answer, previous) for previous in recent_agent_answers),
        default=0.0,
    )
    if max_recent_similarity >= 0.72:
        warnings.append(
            f"回答与最近回答过于相似（{max_recent_similarity:.0%}），请只回答本轮新增信息。"
        )
    repeated_sentence_indexes = internal_repeated_sentence_indexes(answer)
    internal_repetition_free = not repeated_sentence_indexes
    if repeated_sentence_indexes:
        warnings.append("回答内部出现重复句，请只保留一次并补充新的判断信息。")
    allowed_memory_ids = {
        str(memory["memory_id"])
        for memory in context.get("relevant_memories", [])
        if str(memory.get("status") or "active") == "active"
    }
    raw_cited_memory_ids = [
        str(value) for value in (output.get("cited_memory_ids") or [])
    ]
    cited_memory_ids = [
        memory_id
        for memory_id in raw_cited_memory_ids
        if memory_id in allowed_memory_ids
    ]
    grounding_issues = unsupported_personal_experience_sentences(
        answer,
        context,
        cited_memory_ids,
    )
    scenario_detail_issues = unsupported_scenario_detail_sentences(answer, context)
    grounding_issues.extend(scenario_detail_issues)
    expression_issues = unnatural_expression_issues(answer, context)
    body_identity_issues: list[dict[str, Any]] = []
    age_group = str(
        (context.get("profile") or {})
        .get("immutable_facts", {})
        .get("age_group")
        or ""
    )
    age_bounds = re.fullmatch(r"(\d{1,3})-(\d{1,3})", age_group)
    answer_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", answer)
        if sentence.strip()
    ] or ([answer] if answer else [])
    scenario_text = " ".join(
        str(value or "")
        for value in (context.get("scenario"), context.get("question"))
    )
    duration_token = r"(?:\d+|一|两|三|七|十四|一个|两个|半)(?:天|周|个月|月)"
    trial_duration_pattern = re.compile(
        rf"(?:试用|免费体验).{{0,8}}{duration_token}"
        rf"|{duration_token}.{{0,8}}(?:试用|免费体验)"
    )
    duration_value_pattern = re.compile(duration_token)

    def normalized_trial_durations(text: str) -> set[float]:
        chinese_values = {
            "一": 1, "一个": 1, "两": 2, "两个": 2, "三": 3,
            "七": 7, "十四": 14, "半": 0.5,
        }
        values: set[float] = set()
        for match in trial_duration_pattern.finditer(text):
            duration = duration_value_pattern.search(match.group(0))
            if duration is None:
                continue
            token = duration.group(0)
            amount_text = re.sub(r"(?:天|周|个月|月)$", "", token)
            amount = float(amount_text) if amount_text.isdigit() else float(
                chinese_values.get(amount_text, 0)
            )
            if token.endswith("周"):
                amount *= 7
            elif token.endswith("个月") or token.endswith("月"):
                amount *= 30
            values.add(amount)
        return values

    scenario_trial_durations = normalized_trial_durations(scenario_text)
    for sentence_index, sentence in enumerate(answer_sentences):
        answer_trial_durations = normalized_trial_durations(sentence)
        if answer_trial_durations and not answer_trial_durations.issubset(
            scenario_trial_durations
        ):
                grounding_issues.append(
                    {
                        "sentence_index": sentence_index,
                        "sentence": sentence,
                        "claim_type": "scenario_capability",
                        "reason": "unsupported_scenario_detail",
                        "matched_memory_ids": [],
                        "matched_fact_ids": ["scenario.current"],
                        "match_score": 0.0,
                        "required_support": "试用时长必须由当前场景明确提供。",
                    }
                )
    immutable_facts = (context.get("profile") or {}).get("immutable_facts") or {}

    def add_body_identity_issue(
        sentence_index: int,
        sentence: str,
        field: str,
        expected: Any,
        actual: Any,
    ) -> None:
        body_identity_issues.append(
            {
                "sentence_index": sentence_index,
                "sentence": sentence,
                "claim_type": "locked_identity",
                "reason": "body_identity_conflict",
                "field": field,
                "expected": expected,
                "actual": actual,
                "matched_memory_ids": [],
                "matched_fact_ids": [f"identity.{field}"],
                "match_score": 0.0,
            }
        )

    if age_bounds:
        for sentence_index, sentence in enumerate(answer_sentences):
            for value in re.findall(
                r"(?:我(?:今年|是|已经)?|作为(?:一名)?)(\d{1,3})岁",
                sentence,
            ):
                stated_age = int(value)
                if not int(age_bounds.group(1)) <= stated_age <= int(age_bounds.group(2)):
                    add_body_identity_issue(
                        sentence_index,
                        sentence,
                        "age_group",
                        age_group,
                        stated_age,
                    )
    province_aliases = {
        "北京": "北京市", "天津": "天津市", "上海": "上海市", "重庆": "重庆市",
        "河北": "河北省", "山西": "山西省", "辽宁": "辽宁省", "吉林": "吉林省",
        "黑龙江": "黑龙江省", "江苏": "江苏省", "浙江": "浙江省", "安徽": "安徽省",
        "福建": "福建省", "江西": "江西省", "山东": "山东省", "河南": "河南省",
        "湖北": "湖北省", "湖南": "湖南省", "广东": "广东省", "海南": "海南省",
        "四川": "四川省", "贵州": "贵州省", "云南": "云南省", "陕西": "陕西省",
        "甘肃": "甘肃省", "青海": "青海省", "内蒙古": "内蒙古自治区",
        "广西": "广西壮族自治区", "西藏": "西藏自治区", "宁夏": "宁夏回族自治区",
        "新疆": "新疆维吾尔自治区", "香港": "香港特别行政区",
        "澳门": "澳门特别行政区", "台湾": "台湾省",
    }
    expected_province = str(immutable_facts.get("province") or "")
    province_pattern = "|".join(
        sorted((re.escape(value) for value in province_aliases), key=len, reverse=True)
    )
    expected_gender = str(immutable_facts.get("gender") or "").lower()
    for sentence_index, sentence in enumerate(answer_sentences):
        for match in re.finditer(
            rf"(?:我是(?:\d{{1,3}}岁的)?|我来自)"
            rf"({province_pattern})(?:省|市|自治区)?(?:人)?",
            sentence,
        ):
            stated_province = province_aliases.get(match.group(1), match.group(1))
            if expected_province and stated_province != expected_province:
                add_body_identity_issue(
                    sentence_index,
                    sentence,
                    "province",
                    expected_province,
                    stated_province,
                )
        gender_match = re.search(r"我是(?:一名)?(男生|男性|男人|女生|女性|女人)", sentence)
        if gender_match:
            stated_gender = (
                "male" if gender_match.group(1) in {"男生", "男性", "男人"} else "female"
            )
            if expected_gender in {"male", "female"} and stated_gender != expected_gender:
                add_body_identity_issue(
                    sentence_index,
                    sentence,
                    "gender",
                    expected_gender,
                    stated_gender,
                )
    grounding_issues.extend(body_identity_issues)
    if body_identity_issues:
        warnings.append("回答正文与锁定人口事实不一致。")
    if any(
        str(issue.get("claim_type") or "").startswith("scenario_")
        for issue in grounding_issues
    ):
        warnings.append(
            "回答补充了当前产品场景没有提供的价格、试用、产品能力或数据用途。"
        )
    if any(
        issue.get("reason") != "body_identity_conflict"
        and not str(issue.get("claim_type") or "").startswith("scenario_")
        for issue in grounding_issues
    ):
        warnings.append("回答声称了档案或记忆中不存在的个人经历。")
    if expression_issues:
        warnings.append("回答包含生硬的人口档案复述或不自然的数据用途举例。")
    fact_plan = build_interview_fact_plan(context, context.get("scenario"))
    allowed_fact_ids = set(fact_plan["allowed_fact_ids"])
    raw_used_fact_ids = [
        str(value) for value in (output.get("used_fact_ids") or [])
    ]
    used_fact_ids = [
        fact_id for fact_id in raw_used_fact_ids if fact_id in allowed_fact_ids
    ]
    invalid_fact_ids = [
        fact_id for fact_id in raw_used_fact_ids if fact_id not in allowed_fact_ids
    ]
    if invalid_fact_ids:
        warnings.append(
            "LLM 引用了事实计划之外的依据，已移除："
            + "、".join(invalid_fact_ids[:5])
            + "。"
        )
    traits = context["profile"].get("traits") or {}
    cited_traits = [
        str(value) for value in (output.get("cited_traits") or [])
        if str(value) in traits
    ]
    if len(cited_traits) < 2:
        warnings.append("回答未引用至少两个本 Agent traits。")
    background = context["profile"].get("background") or {}
    cited_background_fields = [
        str(value)
        for value in (output.get("cited_background_fields") or [])
        if str(value) in background
    ]
    raw_identity_claims = output.get("identity_claims") or {}
    identity_claims: dict[str, Any] = {}
    identity_mismatches: list[str] = []
    if isinstance(raw_identity_claims, dict):
        for key, value in raw_identity_claims.items():
            key = str(key)
            if key not in immutable_facts:
                continue
            expected = immutable_facts.get(key)
            if str(value).strip() != str(expected).strip():
                identity_mismatches.append(key)
                continue
            identity_claims[key] = expected
    if identity_mismatches:
        warnings.append(
            "LLM 身份声明与锁定人口事实不一致，已移除："
            + "、".join(identity_mismatches)
            + "。"
        )
    if output.get("cited_memory_ids") and not cited_memory_ids:
        warnings.append("LLM 引用了不属于当前 Agent 的记忆，已移除。")
    state_updates = {
        key: _clamp(value)
        for key, value in (output.get("state_updates") or {}).items()
        if key in ALLOWED_STATE_FIELDS
    }
    new_memories = []
    blocked_experience_memory = False
    for item in output.get("new_memories") or []:
        if not isinstance(item, dict):
            continue
        memory_type = str(item.get("memory_type") or "")
        content = " ".join(str(item.get("content") or "").split())
        if memory_type in {
            "product_experience",
            "life_event",
            "historical_decision",
        }:
            blocked_experience_memory = True
            continue
        if memory_type in ALLOWED_MEMORY_TYPES and content:
            contradicted_memory_ids = [
                str(memory_id)
                for memory_id in item.get("contradicts_memory_ids") or []
                if str(memory_id) in allowed_memory_ids
            ]
            new_memories.append(
                {
                    "memory_type": memory_type,
                    "content": content[:500],
                    "confidence": _clamp(item.get("confidence"), 0.6),
                    "contradicts_memory_ids": contradicted_memory_ids,
                }
            )
    if blocked_experience_memory:
        warnings.append(
            "模型生成的产品经历、生活事件或历史决定不会写入长期记忆；"
            "此类事实必须由用户或已有证据提供。"
        )
    support_matches = experience_memory_support_matches(
        answer,
        context,
        cited_memory_ids,
    )
    voice_fingerprint = persona_voice_fingerprint(context.get("profile") or {})
    scenario_issue_count = sum(
        str(issue.get("claim_type") or "").startswith("scenario_")
        for issue in grounding_issues
    )
    return {
        "answer": answer,
        "decision_label": decision,
        "raw_decision_label": raw_decision or None,
        "behavior_probability": probability,
        "cited_traits": cited_traits,
        "cited_background_fields": cited_background_fields,
        "cited_memory_ids": cited_memory_ids,
        "used_fact_ids": used_fact_ids,
        "fact_plan_version": fact_plan["version"],
        "used_fact_ids_evidence_status": "model_self_report_not_grounding_proof",
        "grounding_issues": grounding_issues,
        "expression_issues": expression_issues,
        "expression_natural": not expression_issues,
        "experience_support_matches": support_matches,
        "unsupported_sentence_count": len(grounding_issues),
        "identity_claims": identity_claims,
        "identity_consistent": not identity_mismatches and not body_identity_issues,
        "natural_answer": is_natural_interview_answer(answer) and not expression_issues,
        "conversation_depth_sufficient": conversation_depth_sufficient,
        "human_narrative_sufficient": human_narrative_sufficient,
        "narrative_sentence_count": len(narrative_sentences),
        "narrative_component_count": sum(narrative_components),
        "product_specificity_sufficient": product_specificity_sufficient,
        "product_anchors": product_anchors,
        "matched_product_anchors": matched_product_anchors,
        "turn_length_appropriate": turn_length_appropriate,
        "max_recent_answer_similarity": max_recent_similarity,
        "internal_repetition_free": internal_repetition_free,
        "repeated_sentence_indexes": repeated_sentence_indexes,
        "voice_fingerprint_id": voice_fingerprint["fingerprint_id"],
        "voice_archetype": voice_fingerprint["archetype"],
        "voice_fingerprint_version": voice_fingerprint["version"],
        "scenario_boundary_sufficient": scenario_issue_count == 0,
        "unsupported_scenario_detail_count": scenario_issue_count,
        "experience_grounded": not grounding_issues,
        "new_memories": new_memories[:4],
        "state_updates": state_updates,
        "warnings": warnings,
        "critic_status": "passed" if not warnings else "repaired",
    }


def persist_interview_turn(
    connection: sqlite3.Connection,
    *,
    session_id: str,
    question: str,
    validated_output: dict[str, Any],
    model_name: str,
    commit: bool = True,
) -> dict[str, Any]:
    if not commit:
        return _persist_interview_turn(
            connection, session_id=session_id, question=question,
            validated_output=validated_output, model_name=model_name,
        )
    # Lock only during persistence, never while waiting for the model. All writes
    # in one turn (including memory updates and Critic messages) commit together.
    with connection:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        return _persist_interview_turn(
            connection,
            session_id=session_id,
            question=question,
            validated_output=validated_output,
            model_name=model_name,
        )


def _persist_interview_turn(
    connection: sqlite3.Connection,
    *,
    session_id: str,
    question: str,
    validated_output: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    context = interview_context(connection, session_id, question)
    user_message = append_message(
        connection,
        session_id=session_id,
        role="user",
        content=question,
        model_name="user",
        commit=False,
    )
    agent_message = append_message(
        connection,
        session_id=session_id,
        role="agent",
        content=validated_output["answer"],
        structured=validated_output,
        model_name=model_name,
        commit=False,
    )
    profile_id = context["profile"]["profile_id"]
    memories = []
    memory_links = []
    for memory_payload in validated_output.get("new_memories", []):
        memory_values = dict(memory_payload)
        contradicted_memory_ids = memory_values.pop("contradicts_memory_ids", [])
        memory = save_memory(
            connection,
            profile_id=profile_id,
            session_id=session_id,
            source_message_id=agent_message["message_id"],
            scenario_id=context["session"].get("scenario_id"),
            commit=False,
            **memory_values,
        )
        memories.append(memory)
        if contradicted_memory_ids:
            memory_links.extend(
                link_memories(
                    connection,
                    source_memory_id=memory["memory_id"],
                    target_memory_ids=contradicted_memory_ids,
                    relation="contradicts",
                    commit=False,
                )
            )
    state = save_runtime_state(
        connection,
        profile_id=profile_id,
        session_id=session_id,
        scenario_id=context["session"].get("scenario_id"),
        source_message_id=agent_message["message_id"],
        behavior_probability=validated_output["behavior_probability"],
        state_updates=validated_output.get("state_updates"),
        commit=False,
    )
    if validated_output.get("warnings"):
        append_message(
            connection,
            session_id=session_id,
            role="critic",
            content="；".join(validated_output["warnings"]),
            structured={"warnings": validated_output["warnings"]},
            model_name="runtime-critic",
            commit=False,
        )
    return {
        "user_message": user_message,
        "agent_message": agent_message,
        "memories": memories,
        "memory_links": memory_links,
        "state": state,
        "session": get_interview_session(connection, session_id),
    }


def create_group_research_run(
    connection: sqlite3.Connection,
    *,
    profile_ids: list[str],
    question: str,
    name: str,
    scenario: str | None,
    model_name: str,
    project_id: str = DEFAULT_PROJECT_ID,
) -> dict[str, Any]:
    unique_ids = list(dict.fromkeys(profile_ids))
    if not 2 <= len(unique_ids) <= 12:
        raise ValueError("group research requires between 2 and 12 profiles")
    profiles = [get_profile(connection, profile_id) for profile_id in unique_ids]
    if any(profile is None or profile["status"] != "active" for profile in profiles):
        raise ValueError("all group research profiles must be active")
    created_at = _now()
    run_id = _stable_id("vhresearch", project_id, question.strip(), created_at)
    cohort_ids = {profile["cohort_id"] for profile in profiles if profile}
    connection.execute(
        """
        INSERT INTO group_research_runs (
            research_run_id, project_id, cohort_id, name, question,
            scenario, model_name, status, result_json, created_at, completed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', '{}', ?, NULL)
        """,
        (
            run_id,
            project_id,
            next(iter(cohort_ids)) if len(cohort_ids) == 1 else None,
            name.strip() or "虚拟人群体调研",
            question.strip(),
            scenario,
            model_name,
            created_at,
        ),
    )
    connection.executemany(
        """
        INSERT INTO group_research_members (
            research_run_id, profile_id, session_id, represented_weight,
            status, response_message_id, result_json
        ) VALUES (?, ?, NULL, ?, 'pending', NULL, '{}')
        """,
        [(run_id, profile["profile_id"], profile["represented_weight"]) for profile in profiles if profile],
    )
    connection.commit()
    return get_group_research_run(connection, run_id)


def save_group_member_result(
    connection: sqlite3.Connection,
    *,
    research_run_id: str,
    profile_id: str,
    session_id: str | None,
    response_message_id: str | None,
    result: dict[str, Any],
    status: str = "completed",
) -> None:
    connection.execute(
        """
        UPDATE group_research_members
        SET session_id = ?, response_message_id = ?, result_json = ?, status = ?
        WHERE research_run_id = ? AND profile_id = ?
        """,
        (session_id, response_message_id, _dump(result), status, research_run_id, profile_id),
    )
    connection.commit()


def aggregate_group_research(
    connection: sqlite3.Connection,
    research_run_id: str,
    moderator_summary: str | None = None,
    moderator_source: str | None = None,
) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT member.*, profile.display_name
        FROM group_research_members AS member
        JOIN active_agent_profiles AS profile ON profile.profile_id = member.profile_id
        WHERE member.research_run_id = ? ORDER BY member.profile_id
        """,
        (research_run_id,),
    ).fetchall()
    completed = [row for row in rows if row["status"] == "completed"]
    total_weight = sum(float(row["represented_weight"]) for row in completed)
    weighted_probability = (
        sum(
            float(row["represented_weight"])
            * _clamp(_load(row["result_json"]).get("behavior_probability"))
            for row in completed
        )
        / total_weight
        if total_weight
        else 0.0
    )
    decision_weights = {"adopt": 0.0, "uncertain": 0.0, "reject": 0.0}
    cited_traits: dict[str, float] = {}
    members = []
    for row in rows:
        result = _load(row["result_json"])
        if row["status"] == "completed":
            decision = decision_from_probability(result.get("behavior_probability"))
            decision_weights[decision] += float(row["represented_weight"])
            for trait in result.get("cited_traits") or []:
                cited_traits[str(trait)] = cited_traits.get(str(trait), 0.0) + float(row["represented_weight"])
        members.append(
            {
                "profile_id": row["profile_id"],
                "display_name": row["display_name"],
                "represented_weight": row["represented_weight"],
                "status": row["status"],
                "session_id": row["session_id"],
                "response_message_id": row["response_message_id"],
                "result": result,
            }
        )
    distribution = {
        key: round(value / total_weight, 4) if total_weight else 0.0
        for key, value in decision_weights.items()
    }
    themes = [
        {"trait": trait, "weighted_share": round(weight / total_weight, 4)}
        for trait, weight in sorted(cited_traits.items(), key=lambda item: item[1], reverse=True)
    ]
    result = {
        "completed_profiles": len(completed),
        "failed_profiles": len(rows) - len(completed),
        "represented_weight": round(total_weight, 3),
        "weighted_probability": round(weighted_probability, 4),
        "weighted_decision": decision_from_probability(weighted_probability),
        "weighted_decision_distribution": distribution,
        "themes": themes[:8],
        "members": members,
        "moderator_summary": moderator_summary or "",
        "moderator_source": moderator_source or "not_generated",
        "method_note": "按每个虚拟人代表的人口权重汇总，不按虚拟人简单票数计算。",
        "scientific_status": "exploratory_synthetic_research",
    }
    completed_at = _now()
    status = "completed" if len(completed) == len(rows) else "partial" if completed else "failed"
    connection.execute(
        """
        UPDATE group_research_runs
        SET status = ?, result_json = ?, completed_at = ?
        WHERE research_run_id = ?
        """,
        (status, _dump(result), completed_at, research_run_id),
    )
    connection.commit()
    return get_group_research_run(connection, research_run_id)


def get_group_research_run(connection: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM group_research_runs WHERE research_run_id = ?",
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    members = connection.execute(
        """
        SELECT member.*, profile.display_name
        FROM group_research_members AS member
        JOIN active_agent_profiles AS profile ON profile.profile_id = member.profile_id
        WHERE member.research_run_id = ? ORDER BY member.profile_id
        """,
        (run_id,),
    ).fetchall()
    return {
        "research_run_id": row["research_run_id"],
        "project_id": row["project_id"],
        "cohort_id": row["cohort_id"],
        "name": row["name"],
        "question": row["question"],
        "scenario": row["scenario"],
        "model_name": row["model_name"],
        "status": row["status"],
        "result": _load(row["result_json"]),
        "members": [
            {
                "profile_id": member["profile_id"],
                "display_name": member["display_name"],
                "represented_weight": member["represented_weight"],
                "status": member["status"],
                "session_id": member["session_id"],
                "response_message_id": member["response_message_id"],
                "result": _load(member["result_json"]),
            }
            for member in members
        ],
        "created_at": row["created_at"],
        "completed_at": row["completed_at"],
    }


def list_group_research_runs(
    connection: sqlite3.Connection,
    project_id: str = DEFAULT_PROJECT_ID,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT research_run_id FROM group_research_runs
        WHERE project_id = ? ORDER BY created_at DESC
        """,
        (project_id,),
    ).fetchall()
    return [run for row in rows if (run := get_group_research_run(connection, row["research_run_id"]))]


def delete_group_research_history(
    connection: sqlite3.Connection,
    research_run_id: str,
) -> dict[str, Any] | None:
    run = connection.execute(
        "SELECT research_run_id FROM group_research_runs WHERE research_run_id = ?",
        (research_run_id,),
    ).fetchone()
    if run is None:
        return None
    session_ids = [
        row["session_id"]
        for row in connection.execute(
            """
            SELECT DISTINCT session_id FROM group_research_members
            WHERE research_run_id = ? AND session_id IS NOT NULL
            """,
            (research_run_id,),
        ).fetchall()
    ]
    totals = {"messages": 0, "memories": 0, "state_snapshots": 0}
    with connection:
        connection.execute(
            "DELETE FROM group_research_members WHERE research_run_id = ?",
            (research_run_id,),
        )
        for session_id in session_ids:
            counts = _delete_interview_session_records(connection, session_id)
            if counts is None:
                continue
            for key in totals:
                totals[key] += counts[key]
        connection.execute(
            "DELETE FROM group_research_runs WHERE research_run_id = ?",
            (research_run_id,),
        )
    return {
        "research_run_id": research_run_id,
        "deleted": True,
        "deleted_sessions": len(session_ids),
        "deleted_messages": totals["messages"],
        "deleted_memories": totals["memories"],
        "deleted_state_snapshots": totals["state_snapshots"],
        "profiles_preserved": True,
        "base_agents_preserved": True,
    }


def build_virtual_human_report_section(
    connection: sqlite3.Connection,
    cohort_id: str,
    project_id: str = DEFAULT_PROJECT_ID,
) -> str:
    profiles = [
        profile
        for profile in list_profiles(connection, project_id=project_id)
        if profile["cohort_id"] == cohort_id
    ]
    latest_run_row = connection.execute(
        """
        SELECT research_run_id FROM group_research_runs
        WHERE project_id = ? AND cohort_id = ? AND status IN ('completed', 'partial')
        ORDER BY completed_at DESC LIMIT 1
        """,
        (project_id, cohort_id),
    ).fetchone()
    latest_run = (
        get_group_research_run(connection, latest_run_row["research_run_id"])
        if latest_run_row is not None
        else None
    )
    if not profiles and latest_run is None:
        return ""
    lines = [
        "",
        "## 虚拟人观点与访谈证据",
        "",
        "> 本节来自合成虚拟人档案、模拟访谈与人口权重汇总，属于探索性模拟证据，不是真实受访者反馈。",
        "",
    ]
    if profiles:
        represented = sum(float(profile["represented_weight"]) for profile in profiles)
        lines.extend(
            [
                f"- 已激活虚拟人：{len(profiles)} 个",
                f"- 直接代表人口权重：{represented:,.1f} 人",
                "- 身份约束：人口事实和 traits 已锁定；生活背景为受约束补全",
                "",
                "### 已激活参与者",
                "",
            ]
        )
        for profile in profiles[:12]:
            facts = profile.get("immutable_facts") or {}
            background = profile.get("background") or {}
            location = " / ".join(
                str(value)
                for value in (facts.get("province"), facts.get("city"), facts.get("county"))
                if value
            )
            lines.append(
                f"- **{profile['display_name']}**：{location}，"
                f"{facts.get('age_group', '年龄未知')}，{background.get('occupation', '职业未补充')}，"
                f"代表 {float(profile['represented_weight']):,.1f} 人"
            )
        lines.append("")
    if latest_run is not None:
        result = latest_run.get("result") or {}
        lines.extend(
            [
                "### 最新多人调研",
                "",
                f"- 调研名称：{latest_run['name']}",
                f"- 调研问题：{latest_run['question']}",
                f"- 加权行为概率：{float(result.get('weighted_probability') or 0) * 100:.1f}%",
                f"- 加权决策：{result.get('weighted_decision', 'unknown')}",
                f"- 主持人总结：{result.get('moderator_summary') or '暂无总结'}",
                "",
                "### 逐人观点",
                "",
            ]
        )
        for member in (result.get("members") or [])[:12]:
            member_result = member.get("result") or {}
            answer = str(member_result.get("answer") or "未完成回答").replace("\n", " ")
            lines.append(
                f"- **{member.get('display_name', '未知虚拟人')}** "
                f"({member_result.get('decision_label', member.get('status', 'unknown'))}, "
                f"{float(member_result.get('behavior_probability') or 0) * 100:.1f}%, "
                f"代表 {float(member.get('represented_weight') or 0):,.1f} 人)：{answer}"
            )
        lines.extend(
            [
                "",
                f"汇总方法：{result.get('method_note') or '按人口权重汇总。'}",
            ]
        )
    return "\n".join(lines)


def runtime_context_for_personas(
    connection: sqlite3.Connection,
    persona_ids: list[str],
    project_id: str = DEFAULT_PROJECT_ID,
) -> dict[str, dict[str, Any]]:
    if not persona_ids:
        return {}
    placeholders = ",".join("?" for _ in persona_ids)
    rows = connection.execute(
        f"""
        SELECT profile_id, persona_id FROM active_agent_profiles
        WHERE project_id = ? AND status = 'active'
          AND persona_id IN ({placeholders})
        """,
        (project_id, *persona_ids),
    ).fetchall()
    result = {}
    for row in rows:
        result[row["persona_id"]] = {
            "profile_id": row["profile_id"],
            "state": latest_runtime_state(connection, row["profile_id"]),
            "memories": relevant_memories(
                connection,
                profile_id=row["profile_id"],
                project_id=project_id,
                limit=5,
            ),
            "evidence_status": "simulated_interview",
        }
    return result
