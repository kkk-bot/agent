import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any


BASELINE_SCHEMA_VERSION = 6
BASELINE_MIGRATION_ID = "stage_7_validated_baseline_v1"
BASELINE_MODEL_VERSION = "hierarchical_beta_baseline_v1"

GLOBAL_ADOPTION_PRIOR = {
    "value": 0.36,
    "confidence": 0.30,
    "source_name": "MVP global adoption prior",
}
PRODUCT_CATEGORY_PRIORS = {
    "ai_learning": (0.40, 0.42, "AI 学习产品"),
    "ai_productivity": (0.42, 0.40, "AI 效率工具"),
    "consumer_subscription": (0.36, 0.34, "消费订阅产品"),
    "ecommerce": (0.45, 0.36, "电商消费产品"),
    "social_community": (0.43, 0.34, "社交社区产品"),
    "financial_service": (0.30, 0.38, "金融服务"),
    "health_service": (0.28, 0.38, "医疗健康服务"),
    "generic": (0.36, 0.25, "通用产品"),
}
STAGE_PRIORS = {
    "awareness": 0.72,
    "consideration": 0.68,
    "trial": 0.60,
    "purchase": 0.48,
    "renewal": 0.62,
    "retention": 0.68,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _validation_status(trials: float, source_count: int) -> str:
    if trials >= 200 and source_count >= 2:
        return "validated"
    if trials >= 30:
        return "provisional"
    return "unvalidated"


def _confidence(prior_confidence: float, trials: float) -> float:
    evidence_gain = (trials / (trials + 400.0)) * 0.55 if trials > 0 else 0.0
    return round(min(prior_confidence + evidence_gain, 0.95), 3)


def init_baseline_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS baseline_models (
            baseline_model_id TEXT PRIMARY KEY,
            model_version TEXT NOT NULL,
            status TEXT NOT NULL,
            scope_type TEXT NOT NULL,
            product_category TEXT,
            behavior_stage TEXT NOT NULL,
            prior_alpha REAL NOT NULL,
            prior_beta REAL NOT NULL,
            prior_value REAL NOT NULL,
            observed_successes REAL NOT NULL,
            observed_trials REAL NOT NULL,
            posterior_value REAL NOT NULL,
            effective_sample_size REAL NOT NULL,
            confidence REAL NOT NULL,
            source_type TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_uri TEXT,
            license_text TEXT,
            validation_status TEXT NOT NULL,
            evidence_count INTEGER NOT NULL,
            parent_model_id TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK (prior_alpha > 0),
            CHECK (prior_beta > 0),
            CHECK (prior_value >= 0 AND prior_value <= 1),
            CHECK (posterior_value >= 0 AND posterior_value <= 1),
            CHECK (observed_successes >= 0),
            CHECK (observed_trials >= observed_successes),
            CHECK (confidence >= 0 AND confidence <= 1)
        );

        CREATE TABLE IF NOT EXISTS baseline_observations (
            observation_id TEXT PRIMARY KEY,
            stage_feedback_id TEXT UNIQUE,
            simulation_id TEXT,
            cohort_id TEXT,
            product_category TEXT NOT NULL,
            behavior_stage TEXT NOT NULL,
            successes REAL NOT NULL,
            trials REAL NOT NULL,
            source_type TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_uri TEXT,
            license_text TEXT,
            observed_at TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK (successes >= 0),
            CHECK (trials > 0),
            CHECK (successes <= trials)
        );

        CREATE INDEX IF NOT EXISTS idx_baseline_models_active_scope
            ON baseline_models(status, product_category, behavior_stage, created_at);
        CREATE INDEX IF NOT EXISTS idx_baseline_observations_scope
            ON baseline_observations(product_category, behavior_stage, observed_at);
        """
    )
    _seed_baseline_models(connection)
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            BASELINE_MIGRATION_ID,
            "Stage 7 - Validated Baseline and Calibration",
            _json_dump(
                {
                    "schema_version": BASELINE_SCHEMA_VERSION,
                    "model_version": BASELINE_MODEL_VERSION,
                    "tables": ["baseline_models", "baseline_observations"],
                    "evidence_policy": (
                        "Only observations with explicit successes and trials "
                        "update the posterior."
                    ),
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < BASELINE_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {BASELINE_SCHEMA_VERSION}")
    connection.commit()


def _seed_baseline_models(connection: sqlite3.Connection) -> None:
    created_at = _now()
    rows = [
        _seed_row(
            scope_type="global",
            product_category=None,
            behavior_stage="adoption",
            value=GLOBAL_ADOPTION_PRIOR["value"],
            confidence=GLOBAL_ADOPTION_PRIOR["confidence"],
            source_name=GLOBAL_ADOPTION_PRIOR["source_name"],
            strength=10.0,
            created_at=created_at,
        )
    ]
    for category, (value, confidence, label) in PRODUCT_CATEGORY_PRIORS.items():
        rows.append(
            _seed_row(
                scope_type="product_category",
                product_category=category,
                behavior_stage="adoption",
                value=value,
                confidence=confidence,
                source_name=f"MVP product-category prior: {label}",
                strength=12.0,
                created_at=created_at,
            )
        )
    for stage, value in STAGE_PRIORS.items():
        rows.append(
            _seed_row(
                scope_type="stage",
                product_category=None,
                behavior_stage=stage,
                value=value,
                confidence=0.25,
                source_name=f"MVP journey-stage prior: {stage}",
                strength=8.0,
                created_at=created_at,
            )
        )
    connection.executemany(
        """
        INSERT OR IGNORE INTO baseline_models (
            baseline_model_id, model_version, status, scope_type,
            product_category, behavior_stage, prior_alpha, prior_beta,
            prior_value, observed_successes, observed_trials, posterior_value,
            effective_sample_size, confidence, source_type, source_name,
            source_uri, license_text, validation_status, evidence_count,
            parent_model_id, metadata_json, created_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        rows,
    )


def _seed_row(
    *,
    scope_type: str,
    product_category: str | None,
    behavior_stage: str,
    value: float,
    confidence: float,
    source_name: str,
    strength: float,
    created_at: str,
) -> tuple[Any, ...]:
    model_id = _stable_id(
        "baseline",
        BASELINE_MODEL_VERSION,
        scope_type,
        product_category or "all",
        behavior_stage,
        "seed",
    )
    return (
        model_id,
        BASELINE_MODEL_VERSION,
        "active",
        scope_type,
        product_category,
        behavior_stage,
        value * strength,
        (1.0 - value) * strength,
        value,
        0.0,
        0.0,
        value,
        strength,
        confidence,
        "mvp_prior",
        source_name,
        None,
        None,
        "unvalidated",
        0,
        None,
        _json_dump(
            {
                "assumption": True,
                "externally_observed": False,
                "prior_strength": strength,
            }
        ),
        created_at,
    )


def _serialize_model(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "baseline_model_id": row["baseline_model_id"],
        "model_version": row["model_version"],
        "status": row["status"],
        "scope_type": row["scope_type"],
        "product_category": row["product_category"],
        "behavior_stage": row["behavior_stage"],
        "prior_alpha": row["prior_alpha"],
        "prior_beta": row["prior_beta"],
        "prior_value": row["prior_value"],
        "observed_successes": row["observed_successes"],
        "observed_trials": row["observed_trials"],
        "posterior_value": row["posterior_value"],
        "effective_sample_size": row["effective_sample_size"],
        "confidence": row["confidence"],
        "source_type": row["source_type"],
        "source_name": row["source_name"],
        "source_uri": row["source_uri"],
        "license": row["license_text"],
        "validation_status": row["validation_status"],
        "evidence_count": row["evidence_count"],
        "parent_model_id": row["parent_model_id"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def resolve_baseline_model(
    connection: sqlite3.Connection,
    product_category: str = "generic",
    behavior_stage: str = "adoption",
) -> dict[str, Any]:
    candidates = (
        [(product_category, behavior_stage), (None, behavior_stage)]
        if behavior_stage != "adoption"
        else [(product_category, "adoption"), (None, "adoption")]
    )
    for category, stage in candidates:
        if category is None:
            row = connection.execute(
                """
                SELECT * FROM baseline_models
                WHERE status = 'active' AND product_category IS NULL
                  AND behavior_stage = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (stage,),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT * FROM baseline_models
                WHERE status = 'active' AND product_category = ?
                  AND behavior_stage = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (category, stage),
            ).fetchone()
        if row is not None:
            result = _serialize_model(row)
            result["requested_product_category"] = product_category
            result["requested_behavior_stage"] = behavior_stage
            result["fallback_used"] = (
                result["product_category"] != product_category
                or result["behavior_stage"] != behavior_stage
            )
            return result
    raise RuntimeError("baseline seed model is unavailable")


def list_baseline_models(
    connection: sqlite3.Connection,
    *,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    where = "WHERE status = 'active'" if active_only else ""
    rows = connection.execute(
        f"""
        SELECT * FROM baseline_models
        {where}
        ORDER BY behavior_stage, product_category, created_at DESC
        """
    ).fetchall()
    return [_serialize_model(row) for row in rows]


def list_baseline_observations(
    connection: sqlite3.Connection,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT * FROM baseline_observations
        ORDER BY observed_at DESC, created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            **dict(row),
            "metadata": json.loads(row["metadata_json"]),
        }
        for row in rows
    ]


def record_baseline_observation(
    connection: sqlite3.Connection,
    *,
    product_category: str,
    behavior_stage: str,
    successes: float,
    trials: float,
    source_name: str,
    stage_feedback_id: str | None = None,
    simulation_id: str | None = None,
    cohort_id: str | None = None,
    source_type: str = "observed_feedback",
    source_uri: str | None = None,
    license_text: str | None = None,
    observed_at: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    successes = float(successes)
    trials = float(trials)
    if trials <= 0:
        raise ValueError("trials must be greater than zero")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials")
    if not source_name.strip():
        raise ValueError("source_name is required")

    normalized_stage = behavior_stage
    normalized_successes = successes
    normalized_metadata = dict(metadata or {})
    if behavior_stage == "churn":
        normalized_stage = "retention"
        normalized_successes = trials - successes
        normalized_metadata["converted_from_churn"] = True

    timestamp = observed_at or _now()
    observation_id = _stable_id(
        "baselineobs",
        stage_feedback_id or "",
        product_category,
        normalized_stage,
        normalized_successes,
        trials,
        source_name,
        timestamp,
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO baseline_observations (
            observation_id, stage_feedback_id, simulation_id, cohort_id,
            product_category, behavior_stage, successes, trials, source_type,
            source_name, source_uri, license_text, observed_at, metadata_json,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            observation_id,
            stage_feedback_id,
            simulation_id,
            cohort_id,
            product_category,
            normalized_stage,
            normalized_successes,
            trials,
            source_type,
            source_name,
            source_uri,
            license_text,
            timestamp,
            _json_dump(normalized_metadata),
            _now(),
        ),
    )
    return rebuild_baseline_model(
        connection,
        product_category=product_category,
        behavior_stage=normalized_stage,
    )


def rebuild_baseline_model(
    connection: sqlite3.Connection,
    *,
    product_category: str,
    behavior_stage: str,
) -> dict[str, Any]:
    current = connection.execute(
        """
        SELECT * FROM baseline_models
        WHERE status = 'active' AND product_category = ?
          AND behavior_stage = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (product_category, behavior_stage),
    ).fetchone()
    parent = (
        _serialize_model(current)
        if current is not None
        else resolve_baseline_model(connection, product_category, behavior_stage)
    )
    observations = connection.execute(
        """
        SELECT observation_id, successes, trials, source_name
        FROM baseline_observations
        WHERE product_category = ? AND behavior_stage = ?
        ORDER BY observed_at, created_at
        """,
        (product_category, behavior_stage),
    ).fetchall()
    successes = sum(float(row["successes"]) for row in observations)
    trials = sum(float(row["trials"]) for row in observations)
    evidence_count = len(observations)
    source_names = sorted({str(row["source_name"]) for row in observations})
    prior_alpha = float(parent["prior_alpha"])
    prior_beta = float(parent["prior_beta"])
    posterior = (prior_alpha + successes) / (prior_alpha + prior_beta + trials)
    prior_confidence = (
        float(parent["confidence"])
        if not float(parent["observed_trials"])
        else 0.25
    )
    validation_status = _validation_status(trials, len(source_names))
    created_at = _now()
    model_id = _stable_id(
        "baseline",
        BASELINE_MODEL_VERSION,
        product_category,
        behavior_stage,
        [row["observation_id"] for row in observations],
        created_at,
    )
    if current is not None:
        connection.execute(
            "UPDATE baseline_models SET status = 'superseded' WHERE baseline_model_id = ?",
            (current["baseline_model_id"],),
        )
    connection.execute(
        """
        INSERT INTO baseline_models (
            baseline_model_id, model_version, status, scope_type,
            product_category, behavior_stage, prior_alpha, prior_beta,
            prior_value, observed_successes, observed_trials, posterior_value,
            effective_sample_size, confidence, source_type, source_name,
            source_uri, license_text, validation_status, evidence_count,
            parent_model_id, metadata_json, created_at
        ) VALUES (?, ?, 'active', 'product_stage', ?, ?, ?, ?, ?, ?, ?, ?, ?,
                  ?, 'observed_feedback', ?, NULL, NULL, ?, ?, ?, ?, ?)
        """,
        (
            model_id,
            BASELINE_MODEL_VERSION,
            product_category,
            behavior_stage,
            prior_alpha,
            prior_beta,
            parent["posterior_value"],
            successes,
            trials,
            posterior,
            prior_alpha + prior_beta + trials,
            _confidence(prior_confidence, trials),
            ", ".join(source_names),
            validation_status,
            evidence_count,
            parent["baseline_model_id"],
            _json_dump(
                {
                    "observation_ids": [row["observation_id"] for row in observations],
                    "source_names": source_names,
                    "source_count": len(source_names),
                    "minimum_provisional_trials": 30,
                    "minimum_validated_trials": 200,
                    "minimum_validated_sources": 2,
                }
            ),
            created_at,
        ),
    )
    row = connection.execute(
        "SELECT * FROM baseline_models WHERE baseline_model_id = ?",
        (model_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError("failed to rebuild baseline model")
    return _serialize_model(row)
