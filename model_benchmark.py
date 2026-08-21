import hashlib
import json
import re
import sqlite3
import statistics
from datetime import datetime, timezone
from typing import Any


MODEL_BENCHMARK_SCHEMA_VERSION = 11
MODEL_BENCHMARK_MIGRATION_ID = "stage_11_validation_suite_v2"
MODEL_BENCHMARK_PROMPT_VERSION = "virtual_human_interview_v2"
MODEL_BENCHMARK_STATUSES = {"queued", "running", "completed", "failed"}
QUICK_VALIDATION_CASES = (
    {
        "case_id": "concept_value",
        "label": "产品概念与价值",
        "category": "concept",
        "question": "这款产品对你有没有实际价值？你会考虑开始使用吗？请结合自己的生活和工作说明。",
        "scenario": "一款面向中国用户的AI效率工具，可以整理资料、生成工作摘要并协助日常写作，月费29元，可随时取消。",
    },
    {
        "case_id": "pricing_promotion",
        "label": "价格、优惠与续费",
        "category": "pricing",
        "question": "首月优惠会让你购买吗？恢复原价后你是否可能续费？请分别说明首次购买和长期使用的考虑。",
        "scenario": "同一款AI效率工具原价每月49元，首月9.9元，优惠仅限第一个月，第二个月起恢复49元，没有长期合约。",
    },
    {
        "case_id": "privacy_trust",
        "label": "隐私、信任与数据边界",
        "category": "privacy_trust",
        "question": "在这个数据使用条件下，你愿意尝试吗？什么说明或保障会改变你的决定？",
        "scenario": "产品需要上传部分工作资料用于生成内容，承诺传输加密、不会用于训练公共模型，并允许用户随时删除资料和账户。",
    },
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _load(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    return json.loads(value)


def _table_columns(connection: sqlite3.Connection, table_name: str) -> set[str]:
    return {
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def _clean_cases(cases: list[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(cases, start=1):
        question = " ".join(str(item.get("question") or "").split())
        scenario = " ".join(str(item.get("scenario") or "").split())
        if not question or not scenario:
            raise ValueError("Every benchmark case requires a question and scenario.")
        case_id = re.sub(
            r"[^0-9a-z_-]+",
            "_",
            str(item.get("case_id") or f"case_{index}").strip().lower(),
        ).strip("_") or f"case_{index}"
        if case_id in seen:
            raise ValueError("Benchmark case_id values must be unique.")
        seen.add(case_id)
        cleaned.append(
            {
                "case_id": case_id[:80],
                "label": " ".join(str(item.get("label") or f"案例 {index}").split())[:120],
                "category": " ".join(str(item.get("category") or "custom").split())[:80],
                "question": question[:10_000],
                "scenario": scenario[:20_000],
            }
        )
    if not 1 <= len(cleaned) <= 6:
        raise ValueError("Select between 1 and 6 benchmark cases.")
    return cleaned


def _migrate_result_table(connection: sqlite3.Connection) -> None:
    columns = _table_columns(connection, "model_benchmark_results")
    if not columns or "case_id" in columns:
        return
    connection.executescript(
        """
        ALTER TABLE model_benchmark_results RENAME TO model_benchmark_results_v1;
        CREATE TABLE model_benchmark_results (
            benchmark_result_id TEXT PRIMARY KEY,
            benchmark_run_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            case_id TEXT NOT NULL,
            case_label TEXT NOT NULL,
            case_category TEXT NOT NULL,
            repeat_index INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            inference_source TEXT NOT NULL,
            behavior_probability REAL NOT NULL,
            decision_label TEXT NOT NULL,
            raw_decision_label TEXT,
            answer TEXT NOT NULL,
            cited_traits_json TEXT NOT NULL,
            cited_background_fields_json TEXT NOT NULL,
            cited_memory_ids_json TEXT NOT NULL,
            identity_claims_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL,
            output_json TEXT NOT NULL,
            json_success INTEGER NOT NULL,
            decision_consistent INTEGER NOT NULL,
            trait_grounded INTEGER NOT NULL,
            background_grounded INTEGER NOT NULL,
            identity_consistent INTEGER NOT NULL,
            identity_grounded INTEGER NOT NULL,
            memory_safe INTEGER NOT NULL,
            natural_answer INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (benchmark_run_id)
                REFERENCES model_benchmark_runs(benchmark_run_id),
            UNIQUE (benchmark_run_id, model_name, profile_id, case_id, repeat_index),
            CHECK (repeat_index >= 1),
            CHECK (behavior_probability >= 0 AND behavior_probability <= 1),
            CHECK (json_success IN (0, 1)),
            CHECK (decision_consistent IN (0, 1)),
            CHECK (trait_grounded IN (0, 1)),
            CHECK (background_grounded IN (0, 1)),
            CHECK (identity_consistent IN (0, 1)),
            CHECK (identity_grounded IN (0, 1)),
            CHECK (memory_safe IN (0, 1)),
            CHECK (natural_answer IN (0, 1))
        );
        INSERT INTO model_benchmark_results (
            benchmark_result_id, benchmark_run_id, model_name, profile_id,
            display_name, case_id, case_label, case_category, repeat_index,
            latency_ms, inference_source, behavior_probability, decision_label,
            raw_decision_label, answer, cited_traits_json,
            cited_background_fields_json, cited_memory_ids_json,
            identity_claims_json, warnings_json, output_json, json_success,
            decision_consistent, trait_grounded, background_grounded,
            identity_consistent, identity_grounded, memory_safe,
            natural_answer, created_at
        )
        SELECT benchmark_result_id, benchmark_run_id, model_name, profile_id,
            display_name, 'legacy', '历史单案例', 'legacy', repeat_index,
            latency_ms, inference_source, behavior_probability, decision_label,
            raw_decision_label, answer, cited_traits_json, '[]',
            cited_memory_ids_json, '{}', warnings_json, output_json,
            json_success, decision_consistent, trait_grounded, 0, 1, 0,
            memory_safe, 0, created_at
        FROM model_benchmark_results_v1;
        DROP TABLE model_benchmark_results_v1;
        """
    )


def init_model_benchmark_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS model_benchmark_runs (
            benchmark_run_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            question TEXT NOT NULL,
            scenario TEXT NOT NULL,
            model_names_json TEXT NOT NULL,
            profile_ids_json TEXT NOT NULL,
            repeats INTEGER NOT NULL,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            error_message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            suite_type TEXT NOT NULL DEFAULT 'custom',
            cases_json TEXT NOT NULL DEFAULT '[]',
            CHECK (repeats >= 1 AND repeats <= 3),
            CHECK (status IN ('queued', 'running', 'completed', 'failed'))
        );

        CREATE TABLE IF NOT EXISTS model_benchmark_results (
            benchmark_result_id TEXT PRIMARY KEY,
            benchmark_run_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            case_id TEXT NOT NULL,
            case_label TEXT NOT NULL,
            case_category TEXT NOT NULL,
            repeat_index INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            inference_source TEXT NOT NULL,
            behavior_probability REAL NOT NULL,
            decision_label TEXT NOT NULL,
            raw_decision_label TEXT,
            answer TEXT NOT NULL,
            cited_traits_json TEXT NOT NULL,
            cited_background_fields_json TEXT NOT NULL,
            cited_memory_ids_json TEXT NOT NULL,
            identity_claims_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL,
            output_json TEXT NOT NULL,
            json_success INTEGER NOT NULL,
            decision_consistent INTEGER NOT NULL,
            trait_grounded INTEGER NOT NULL,
            background_grounded INTEGER NOT NULL,
            identity_consistent INTEGER NOT NULL,
            identity_grounded INTEGER NOT NULL,
            memory_safe INTEGER NOT NULL,
            natural_answer INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (benchmark_run_id)
                REFERENCES model_benchmark_runs(benchmark_run_id),
            UNIQUE (benchmark_run_id, model_name, profile_id, case_id, repeat_index),
            CHECK (repeat_index >= 1),
            CHECK (behavior_probability >= 0 AND behavior_probability <= 1),
            CHECK (json_success IN (0, 1)),
            CHECK (decision_consistent IN (0, 1)),
            CHECK (trait_grounded IN (0, 1)),
            CHECK (background_grounded IN (0, 1)),
            CHECK (identity_consistent IN (0, 1)),
            CHECK (identity_grounded IN (0, 1)),
            CHECK (memory_safe IN (0, 1)),
            CHECK (natural_answer IN (0, 1))
        );

        CREATE INDEX IF NOT EXISTS idx_model_benchmark_runs_created
            ON model_benchmark_runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_model_benchmark_results_run_model
            ON model_benchmark_results(benchmark_run_id, model_name, profile_id);
        """
    )
    run_columns = _table_columns(connection, "model_benchmark_runs")
    if "suite_type" not in run_columns:
        connection.execute(
            "ALTER TABLE model_benchmark_runs ADD COLUMN suite_type TEXT NOT NULL DEFAULT 'custom'"
        )
    if "cases_json" not in run_columns:
        connection.execute(
            "ALTER TABLE model_benchmark_runs ADD COLUMN cases_json TEXT NOT NULL DEFAULT '[]'"
        )
    _migrate_result_table(connection)
    connection.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_model_benchmark_runs_created
            ON model_benchmark_runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_model_benchmark_results_run_model
            ON model_benchmark_results(benchmark_run_id, model_name, profile_id);
        CREATE INDEX IF NOT EXISTS idx_model_benchmark_results_case
            ON model_benchmark_results(benchmark_run_id, case_id, repeat_index);
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            MODEL_BENCHMARK_MIGRATION_ID,
            "Stage 11.2 - Validation Suite And Natural Response",
            _dump(
                {
                    "schema_version": MODEL_BENCHMARK_SCHEMA_VERSION,
                    "scope": "structural_quality_not_predictive_accuracy",
                    "metrics": [
                        "json_success",
                        "decision_consistency",
                        "trait_grounding",
                        "background_grounding",
                        "identity_consistency",
                        "memory_safety",
                        "natural_answer",
                        "repeat_stability",
                        "persona_differentiation",
                        "cross_model_consistency",
                        "latency",
                    ],
                }
            ),
            _now(),
        ),
    )
    current = connection.execute("PRAGMA user_version").fetchone()[0]
    if current < MODEL_BENCHMARK_SCHEMA_VERSION:
        connection.execute(
            f"PRAGMA user_version = {MODEL_BENCHMARK_SCHEMA_VERSION}"
        )
    connection.commit()


def create_model_benchmark_run(
    connection: sqlite3.Connection,
    *,
    name: str,
    question: str,
    scenario: str,
    model_names: list[str],
    profile_ids: list[str],
    repeats: int,
    cases: list[dict[str, Any]] | None = None,
    suite_type: str = "custom",
) -> dict[str, Any]:
    init_model_benchmark_schema(connection)
    clean_models = list(dict.fromkeys(value.strip() for value in model_names if value.strip()))
    clean_profiles = list(dict.fromkeys(value.strip() for value in profile_ids if value.strip()))
    if not 2 <= len(clean_models) <= 3:
        raise ValueError("Select 2-3 unique installed models for a benchmark.")
    if not 1 <= len(clean_profiles) <= 12:
        raise ValueError("Select 1-12 unique active Virtual Humans for a benchmark.")
    if repeats not in {1, 2, 3}:
        raise ValueError("Benchmark repeats must be between 1 and 3.")
    clean_suite_type = suite_type if suite_type in {"custom", "quick"} else "custom"
    if clean_suite_type == "quick":
        if not 6 <= len(clean_profiles) <= 12:
            raise ValueError("Quick validation requires 6-12 active Virtual Humans.")
        if repeats != 3:
            raise ValueError("Quick validation requires exactly 3 repeats.")
        clean_cases = _clean_cases([dict(item) for item in QUICK_VALIDATION_CASES])
    else:
        clean_cases = _clean_cases(
            cases
            or [
                {
                    "case_id": "custom",
                    "label": "自定义案例",
                    "category": "custom",
                    "question": question,
                    "scenario": scenario,
                }
            ]
        )
    clean_question = clean_cases[0]["question"]
    clean_scenario = clean_cases[0]["scenario"]
    placeholders = ",".join("?" for _ in clean_profiles)
    rows = connection.execute(
        f"""
        SELECT profile_id FROM active_agent_profiles
        WHERE status = 'active' AND profile_id IN ({placeholders})
        """,
        clean_profiles,
    ).fetchall()
    if {row["profile_id"] for row in rows} != set(clean_profiles):
        raise ValueError("Every benchmark profile must be an active Virtual Human.")
    created_at = _now()
    run_id = _stable_id(
        "modelbench",
        created_at,
        name,
        clean_question,
        clean_scenario,
        clean_models,
        clean_profiles,
        clean_cases,
        repeats,
    )
    connection.execute(
        """
        INSERT INTO model_benchmark_runs (
            benchmark_run_id, name, question, scenario, model_names_json,
            profile_ids_json, repeats, status, prompt_version, summary_json,
            error_message, created_at, suite_type, cases_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, '{}', '', ?, ?, ?)
        """,
        (
            run_id,
            " ".join(name.split()) or "Model comparison",
            clean_question,
            clean_scenario,
            _dump(clean_models),
            _dump(clean_profiles),
            repeats,
            MODEL_BENCHMARK_PROMPT_VERSION,
            created_at,
            clean_suite_type,
            _dump(clean_cases),
        ),
    )
    connection.commit()
    return get_model_benchmark_run(connection, run_id)


def mark_model_benchmark_running(
    connection: sqlite3.Connection,
    benchmark_run_id: str,
) -> None:
    connection.execute(
        """
        UPDATE model_benchmark_runs
        SET status = 'running', started_at = ?, error_message = ''
        WHERE benchmark_run_id = ?
        """,
        (_now(), benchmark_run_id),
    )
    connection.commit()


def save_model_benchmark_result(
    connection: sqlite3.Connection,
    *,
    benchmark_run_id: str,
    model_name: str,
    profile_id: str,
    display_name: str,
    repeat_index: int,
    latency_ms: float,
    inference_source: str,
    raw_output: dict[str, Any],
    validated_output: dict[str, Any],
    allowed_memory_ids: set[str],
    case_id: str = "custom",
    case_label: str = "自定义案例",
    case_category: str = "custom",
) -> dict[str, Any]:
    raw_decision = str(raw_output.get("decision_label") or "").lower() or None
    probability = float(validated_output.get("behavior_probability") or 0.0)
    decision = str(validated_output.get("decision_label") or "reject")
    raw_memory_ids = {
        str(value) for value in (raw_output.get("cited_memory_ids") or [])
    }
    memory_safe = raw_memory_ids.issubset(allowed_memory_ids)
    json_success = inference_source == "ollama"
    decision_consistent = not raw_decision or raw_decision == decision
    trait_grounded = len(validated_output.get("cited_traits") or []) >= 2
    background_grounded = (
        len(validated_output.get("cited_background_fields") or []) >= 2
    )
    identity_consistent = bool(validated_output.get("identity_consistent", True))
    identity_grounded = bool(validated_output.get("identity_claims"))
    natural_answer = bool(validated_output.get("natural_answer", False))
    result_id = _stable_id(
        "modelbenchresult",
        benchmark_run_id,
        model_name,
        profile_id,
        case_id,
        repeat_index,
    )
    connection.execute(
        """
        INSERT OR REPLACE INTO model_benchmark_results (
            benchmark_result_id, benchmark_run_id, model_name, profile_id,
            display_name, case_id, case_label, case_category, repeat_index,
            latency_ms, inference_source,
            behavior_probability, decision_label, raw_decision_label, answer,
            cited_traits_json, cited_background_fields_json,
            cited_memory_ids_json, identity_claims_json, warnings_json,
            output_json, json_success, decision_consistent, trait_grounded,
            background_grounded, identity_consistent, identity_grounded,
            memory_safe, natural_answer, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result_id,
            benchmark_run_id,
            model_name,
            profile_id,
            display_name,
            case_id,
            case_label,
            case_category,
            repeat_index,
            round(max(float(latency_ms), 0.0), 1),
            inference_source,
            probability,
            decision,
            raw_decision,
            str(validated_output.get("answer") or ""),
            _dump(validated_output.get("cited_traits") or []),
            _dump(validated_output.get("cited_background_fields") or []),
            _dump(validated_output.get("cited_memory_ids") or []),
            _dump(validated_output.get("identity_claims") or {}),
            _dump(validated_output.get("warnings") or []),
            _dump({"raw": raw_output, "validated": validated_output}),
            int(json_success),
            int(decision_consistent),
            int(trait_grounded),
            int(background_grounded),
            int(identity_consistent),
            int(identity_grounded),
            int(memory_safe),
            int(natural_answer),
            _now(),
        ),
    )
    connection.commit()
    return get_model_benchmark_result(connection, result_id)


def _serialize_result(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "benchmark_result_id": row["benchmark_result_id"],
        "benchmark_run_id": row["benchmark_run_id"],
        "model_name": row["model_name"],
        "profile_id": row["profile_id"],
        "display_name": row["display_name"],
        "case_id": row["case_id"],
        "case_label": row["case_label"],
        "case_category": row["case_category"],
        "repeat_index": row["repeat_index"],
        "latency_ms": row["latency_ms"],
        "inference_source": row["inference_source"],
        "behavior_probability": row["behavior_probability"],
        "decision_label": row["decision_label"],
        "raw_decision_label": row["raw_decision_label"],
        "answer": row["answer"],
        "cited_traits": _load(row["cited_traits_json"], []),
        "cited_background_fields": _load(
            row["cited_background_fields_json"], []
        ),
        "cited_memory_ids": _load(row["cited_memory_ids_json"], []),
        "identity_claims": _load(row["identity_claims_json"], {}),
        "warnings": _load(row["warnings_json"], []),
        "json_success": bool(row["json_success"]),
        "decision_consistent": bool(row["decision_consistent"]),
        "trait_grounded": bool(row["trait_grounded"]),
        "background_grounded": bool(row["background_grounded"]),
        "identity_consistent": bool(row["identity_consistent"]),
        "identity_grounded": bool(row["identity_grounded"]),
        "memory_safe": bool(row["memory_safe"]),
        "natural_answer": bool(row["natural_answer"]),
        "created_at": row["created_at"],
    }


def get_model_benchmark_result(
    connection: sqlite3.Connection,
    benchmark_result_id: str,
) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM model_benchmark_results WHERE benchmark_result_id = ?",
        (benchmark_result_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Model benchmark result does not exist.")
    return _serialize_result(row)


def _normalized_ngrams(text: str) -> set[str]:
    normalized = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text.lower())
    if len(normalized) < 2:
        return set(normalized)
    return {normalized[index : index + 2] for index in range(len(normalized) - 1)}


def answer_similarity(left: str, right: str) -> float:
    left_tokens = _normalized_ngrams(left)
    right_tokens = _normalized_ngrams(right)
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    return round(len(left_tokens & right_tokens) / len(union), 4) if union else 0.0


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _rate(results: list[dict[str, Any]], field: str) -> float:
    return round(_mean([float(bool(result[field])) for result in results]), 4)


def summarize_model_benchmark_results(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    model_names = list(dict.fromkeys(result["model_name"] for result in results))
    summaries = []
    for model_name in model_names:
        model_results = [
            result for result in results if result["model_name"] == model_name
        ]
        probabilities = [result["behavior_probability"] for result in model_results]
        latencies = [result["latency_ms"] for result in model_results]
        by_profile_case: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for result in model_results:
            by_profile_case.setdefault(
                (result["profile_id"], result["case_id"]), []
            ).append(result)
        probability_stability = []
        answer_stability = []
        decision_stability = []
        for profile_results in by_profile_case.values():
            profile_probabilities = [
                result["behavior_probability"] for result in profile_results
            ]
            probability_stability.append(
                statistics.pstdev(profile_probabilities)
                if len(profile_probabilities) > 1
                else 0.0
            )
            labels = [result["decision_label"] for result in profile_results]
            decision_stability.append(
                max(labels.count(label) for label in set(labels)) / len(labels)
                if labels
                else 0.0
            )
            for index, left in enumerate(profile_results):
                for right in profile_results[index + 1 :]:
                    answer_stability.append(
                        answer_similarity(left["answer"], right["answer"])
                    )
        persona_similarities = []
        for index, left in enumerate(model_results):
            for right in model_results[index + 1 :]:
                if (
                    left["repeat_index"] == right["repeat_index"]
                    and left["case_id"] == right["case_id"]
                    and left["profile_id"] != right["profile_id"]
                ):
                    persona_similarities.append(
                        answer_similarity(left["answer"], right["answer"])
                    )
        json_rate = _rate(model_results, "json_success")
        decision_rate = _rate(model_results, "decision_consistent")
        trait_rate = _rate(model_results, "trait_grounded")
        background_rate = _rate(model_results, "background_grounded")
        identity_rate = _rate(model_results, "identity_consistent")
        identity_grounding_rate = _rate(model_results, "identity_grounded")
        memory_rate = _rate(model_results, "memory_safe")
        natural_rate = _rate(model_results, "natural_answer")
        readiness = "usable"
        if min(
            json_rate,
            decision_rate,
            trait_rate,
            background_rate,
            identity_rate,
            memory_rate,
            natural_rate,
        ) < 0.8:
            readiness = "needs_review"
        summaries.append(
            {
                "model_name": model_name,
                "samples": len(model_results),
                "json_success_rate": json_rate,
                "fallback_rate": round(1.0 - json_rate, 4),
                "decision_consistency_rate": decision_rate,
                "trait_grounding_rate": trait_rate,
                "background_grounding_rate": background_rate,
                "identity_consistency_rate": identity_rate,
                "identity_grounding_rate": identity_grounding_rate,
                "memory_safety_rate": memory_rate,
                "natural_answer_rate": natural_rate,
                "average_latency_ms": round(_mean(latencies), 1),
                "median_latency_ms": round(statistics.median(latencies), 1),
                "mean_probability": round(_mean(probabilities), 4),
                "probability_repeat_stddev": round(
                    _mean(probability_stability), 4
                ),
                "decision_repeat_stability": round(
                    _mean(decision_stability), 4
                ),
                "answer_repeat_similarity": round(_mean(answer_stability), 4),
                "persona_answer_similarity": round(_mean(persona_similarities), 4),
                "persona_differentiation": round(
                    1.0 - _mean(persona_similarities), 4
                ) if persona_similarities else 0.0,
                "structural_readiness": readiness,
            }
        )
    paired = []
    if len(model_names) >= 2:
        by_key = {
            (
                result["model_name"],
                result["profile_id"],
                result["case_id"],
                result["repeat_index"],
            ): result
            for result in results
        }
        first, second = model_names[:2]
        for key, result in by_key.items():
            model_name, profile_id, case_id, repeat_index = key
            if model_name != first:
                continue
            counterpart = by_key.get((second, profile_id, case_id, repeat_index))
            if counterpart:
                paired.append((result, counterpart))
    cross_model = {
        "models": model_names[:2],
        "paired_samples": len(paired),
        "decision_agreement_rate": round(
            _mean(
                [
                    float(left["decision_label"] == right["decision_label"])
                    for left, right in paired
                ]
            ),
            4,
        ),
        "mean_probability_gap": round(
            _mean(
                [
                    abs(left["behavior_probability"] - right["behavior_probability"])
                    for left, right in paired
                ]
            ),
            4,
        ),
    }
    return {
        "scope": "structural_quality_not_predictive_accuracy",
        "sample_count": len(results),
        "model_summaries": summaries,
        "cross_model_consistency": cross_model,
        "interpretation": (
            "This benchmark compares local model structure, stability, persona "
            "differentiation and latency. It does not measure market prediction accuracy."
        ),
    }


def complete_model_benchmark_run(
    connection: sqlite3.Connection,
    benchmark_run_id: str,
) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT * FROM model_benchmark_results
        WHERE benchmark_run_id = ?
        ORDER BY model_name, case_id, profile_id, repeat_index
        """,
        (benchmark_run_id,),
    ).fetchall()
    results = [_serialize_result(row) for row in rows]
    summary = summarize_model_benchmark_results(results)
    connection.execute(
        """
        UPDATE model_benchmark_runs
        SET status = 'completed', summary_json = ?, completed_at = ?
        WHERE benchmark_run_id = ?
        """,
        (_dump(summary), _now(), benchmark_run_id),
    )
    connection.commit()
    return get_model_benchmark_run(connection, benchmark_run_id)


def fail_model_benchmark_run(
    connection: sqlite3.Connection,
    benchmark_run_id: str,
    error_message: str,
) -> dict[str, Any]:
    connection.execute(
        """
        UPDATE model_benchmark_runs
        SET status = 'failed', error_message = ?, completed_at = ?
        WHERE benchmark_run_id = ?
        """,
        (" ".join(error_message.split())[:1000], _now(), benchmark_run_id),
    )
    connection.commit()
    return get_model_benchmark_run(connection, benchmark_run_id)


def _serialize_run(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    *,
    include_results: bool,
) -> dict[str, Any]:
    payload = {
        "benchmark_run_id": row["benchmark_run_id"],
        "name": row["name"],
        "question": row["question"],
        "scenario": row["scenario"],
        "suite_type": row["suite_type"],
        "cases": _load(row["cases_json"], []) or [
            {
                "case_id": "legacy",
                "label": "历史单案例",
                "category": "legacy",
                "question": row["question"],
                "scenario": row["scenario"],
            }
        ],
        "model_names": _load(row["model_names_json"], []),
        "profile_ids": _load(row["profile_ids_json"], []),
        "repeats": row["repeats"],
        "status": row["status"],
        "prompt_version": row["prompt_version"],
        "summary": _load(row["summary_json"], {}),
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
    }
    if include_results:
        result_rows = connection.execute(
            """
            SELECT * FROM model_benchmark_results
            WHERE benchmark_run_id = ?
            ORDER BY model_name, case_id, repeat_index, display_name, profile_id
            """,
            (row["benchmark_run_id"],),
        ).fetchall()
        payload["results"] = [_serialize_result(result) for result in result_rows]
    return payload


def get_model_benchmark_run(
    connection: sqlite3.Connection,
    benchmark_run_id: str,
) -> dict[str, Any] | None:
    init_model_benchmark_schema(connection)
    row = connection.execute(
        "SELECT * FROM model_benchmark_runs WHERE benchmark_run_id = ?",
        (benchmark_run_id,),
    ).fetchone()
    if row is None:
        return None
    return _serialize_run(connection, row, include_results=True)


def list_model_benchmark_runs(
    connection: sqlite3.Connection,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    init_model_benchmark_schema(connection)
    rows = connection.execute(
        """
        SELECT * FROM model_benchmark_runs
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (min(max(limit, 1), 100),),
    ).fetchall()
    return [
        _serialize_run(connection, row, include_results=False) for row in rows
    ]
