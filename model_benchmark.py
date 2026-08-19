import hashlib
import json
import re
import sqlite3
import statistics
from datetime import datetime, timezone
from typing import Any


MODEL_BENCHMARK_SCHEMA_VERSION = 10
MODEL_BENCHMARK_MIGRATION_ID = "stage_11_model_benchmark_v1"
MODEL_BENCHMARK_PROMPT_VERSION = "virtual_human_interview_v1"
MODEL_BENCHMARK_STATUSES = {"queued", "running", "completed", "failed"}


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
            CHECK (repeats >= 1 AND repeats <= 3),
            CHECK (status IN ('queued', 'running', 'completed', 'failed'))
        );

        CREATE TABLE IF NOT EXISTS model_benchmark_results (
            benchmark_result_id TEXT PRIMARY KEY,
            benchmark_run_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            repeat_index INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            inference_source TEXT NOT NULL,
            behavior_probability REAL NOT NULL,
            decision_label TEXT NOT NULL,
            raw_decision_label TEXT,
            answer TEXT NOT NULL,
            cited_traits_json TEXT NOT NULL,
            cited_memory_ids_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL,
            output_json TEXT NOT NULL,
            json_success INTEGER NOT NULL,
            decision_consistent INTEGER NOT NULL,
            trait_grounded INTEGER NOT NULL,
            memory_safe INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (benchmark_run_id)
                REFERENCES model_benchmark_runs(benchmark_run_id),
            UNIQUE (benchmark_run_id, model_name, profile_id, repeat_index),
            CHECK (repeat_index >= 1),
            CHECK (behavior_probability >= 0 AND behavior_probability <= 1),
            CHECK (json_success IN (0, 1)),
            CHECK (decision_consistent IN (0, 1)),
            CHECK (trait_grounded IN (0, 1)),
            CHECK (memory_safe IN (0, 1))
        );

        CREATE INDEX IF NOT EXISTS idx_model_benchmark_runs_created
            ON model_benchmark_runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_model_benchmark_results_run_model
            ON model_benchmark_results(benchmark_run_id, model_name, profile_id);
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
            "Stage 11 - Local Model Structural Benchmark",
            _dump(
                {
                    "schema_version": MODEL_BENCHMARK_SCHEMA_VERSION,
                    "scope": "structural_quality_not_predictive_accuracy",
                    "metrics": [
                        "json_success",
                        "decision_consistency",
                        "trait_grounding",
                        "memory_safety",
                        "repeat_stability",
                        "persona_differentiation",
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
) -> dict[str, Any]:
    init_model_benchmark_schema(connection)
    clean_models = list(dict.fromkeys(value.strip() for value in model_names if value.strip()))
    clean_profiles = list(dict.fromkeys(value.strip() for value in profile_ids if value.strip()))
    if not 2 <= len(clean_models) <= 3:
        raise ValueError("Select 2-3 unique installed models for a benchmark.")
    if not 1 <= len(clean_profiles) <= 3:
        raise ValueError("Select 1-3 unique active Virtual Humans for a benchmark.")
    if repeats not in {1, 2, 3}:
        raise ValueError("Benchmark repeats must be between 1 and 3.")
    clean_question = " ".join(question.split())
    clean_scenario = " ".join(scenario.split())
    if not clean_question:
        raise ValueError("Benchmark question is required.")
    if not clean_scenario:
        raise ValueError("Benchmark scenario is required.")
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
        repeats,
    )
    connection.execute(
        """
        INSERT INTO model_benchmark_runs (
            benchmark_run_id, name, question, scenario, model_names_json,
            profile_ids_json, repeats, status, prompt_version, summary_json,
            error_message, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, '{}', '', ?)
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
    result_id = _stable_id(
        "modelbenchresult",
        benchmark_run_id,
        model_name,
        profile_id,
        repeat_index,
    )
    connection.execute(
        """
        INSERT OR REPLACE INTO model_benchmark_results (
            benchmark_result_id, benchmark_run_id, model_name, profile_id,
            display_name, repeat_index, latency_ms, inference_source,
            behavior_probability, decision_label, raw_decision_label, answer,
            cited_traits_json, cited_memory_ids_json, warnings_json, output_json,
            json_success, decision_consistent, trait_grounded, memory_safe,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result_id,
            benchmark_run_id,
            model_name,
            profile_id,
            display_name,
            repeat_index,
            round(max(float(latency_ms), 0.0), 1),
            inference_source,
            probability,
            decision,
            raw_decision,
            str(validated_output.get("answer") or ""),
            _dump(validated_output.get("cited_traits") or []),
            _dump(validated_output.get("cited_memory_ids") or []),
            _dump(validated_output.get("warnings") or []),
            _dump({"raw": raw_output, "validated": validated_output}),
            int(json_success),
            int(decision_consistent),
            int(trait_grounded),
            int(memory_safe),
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
        "repeat_index": row["repeat_index"],
        "latency_ms": row["latency_ms"],
        "inference_source": row["inference_source"],
        "behavior_probability": row["behavior_probability"],
        "decision_label": row["decision_label"],
        "raw_decision_label": row["raw_decision_label"],
        "answer": row["answer"],
        "cited_traits": _load(row["cited_traits_json"], []),
        "cited_memory_ids": _load(row["cited_memory_ids_json"], []),
        "warnings": _load(row["warnings_json"], []),
        "json_success": bool(row["json_success"]),
        "decision_consistent": bool(row["decision_consistent"]),
        "trait_grounded": bool(row["trait_grounded"]),
        "memory_safe": bool(row["memory_safe"]),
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
        by_profile: dict[str, list[dict[str, Any]]] = {}
        for result in model_results:
            by_profile.setdefault(result["profile_id"], []).append(result)
        probability_stability = []
        answer_stability = []
        for profile_results in by_profile.values():
            profile_probabilities = [
                result["behavior_probability"] for result in profile_results
            ]
            probability_stability.append(
                statistics.pstdev(profile_probabilities)
                if len(profile_probabilities) > 1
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
                    and left["profile_id"] != right["profile_id"]
                ):
                    persona_similarities.append(
                        answer_similarity(left["answer"], right["answer"])
                    )
        json_rate = _rate(model_results, "json_success")
        decision_rate = _rate(model_results, "decision_consistent")
        trait_rate = _rate(model_results, "trait_grounded")
        memory_rate = _rate(model_results, "memory_safe")
        readiness = "usable"
        if min(json_rate, decision_rate, trait_rate, memory_rate) < 0.8:
            readiness = "needs_review"
        summaries.append(
            {
                "model_name": model_name,
                "samples": len(model_results),
                "json_success_rate": json_rate,
                "fallback_rate": round(1.0 - json_rate, 4),
                "decision_consistency_rate": decision_rate,
                "trait_grounding_rate": trait_rate,
                "memory_safety_rate": memory_rate,
                "average_latency_ms": round(_mean(latencies), 1),
                "median_latency_ms": round(statistics.median(latencies), 1),
                "mean_probability": round(_mean(probabilities), 4),
                "probability_repeat_stddev": round(
                    _mean(probability_stability), 4
                ),
                "answer_repeat_similarity": round(_mean(answer_stability), 4),
                "persona_answer_similarity": round(_mean(persona_similarities), 4),
                "persona_differentiation": round(
                    1.0 - _mean(persona_similarities), 4
                ) if persona_similarities else 0.0,
                "structural_readiness": readiness,
            }
        )
    return {
        "scope": "structural_quality_not_predictive_accuracy",
        "sample_count": len(results),
        "model_summaries": summaries,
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
        ORDER BY model_name, profile_id, repeat_index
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
            ORDER BY model_name, repeat_index, display_name, profile_id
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
