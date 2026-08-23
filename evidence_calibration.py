import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from baseline_model import record_baseline_observation


EVIDENCE_SCHEMA_VERSION = 9
EVIDENCE_MIGRATION_ID = "stage_10_evidence_calibration_v1"
EVIDENCE_CLASSES = {
    "observed",
    "public_aggregate",
    "derived",
    "imputed",
    "rule",
    "llm",
    "simulated",
}
REVIEW_STATUSES = {"draft", "pending_review", "accepted", "rejected"}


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


def init_evidence_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS evidence_sources (
            evidence_source_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            provider TEXT NOT NULL,
            evidence_class TEXT NOT NULL,
            source_uri TEXT,
            license_text TEXT,
            source_version TEXT,
            geography TEXT,
            methodology TEXT NOT NULL,
            confidence REAL NOT NULL,
            commercial_use_status TEXT NOT NULL,
            status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            CHECK (evidence_class IN (
                'observed', 'public_aggregate', 'derived', 'imputed',
                'rule', 'llm', 'simulated'
            )),
            CHECK (confidence >= 0 AND confidence <= 1),
            CHECK (status IN ('active', 'inactive', 'needs_review'))
        );

        CREATE TABLE IF NOT EXISTS evidence_claims (
            evidence_claim_id TEXT PRIMARY KEY,
            evidence_source_id TEXT,
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            field_name TEXT NOT NULL,
            evidence_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            lineage_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (evidence_source_id)
                REFERENCES evidence_sources(evidence_source_id),
            UNIQUE (entity_type, entity_id, field_name, evidence_class),
            CHECK (evidence_class IN (
                'observed', 'public_aggregate', 'derived', 'imputed',
                'rule', 'llm', 'simulated'
            )),
            CHECK (confidence >= 0 AND confidence <= 1)
        );

        CREATE TABLE IF NOT EXISTS calibration_candidates (
            calibration_candidate_id TEXT PRIMARY KEY,
            evidence_source_id TEXT NOT NULL,
            stage_feedback_id TEXT UNIQUE,
            simulation_id TEXT,
            cohort_id TEXT,
            product_category TEXT NOT NULL,
            behavior_stage TEXT NOT NULL,
            successes REAL NOT NULL,
            trials REAL NOT NULL,
            observed_start TEXT,
            observed_end TEXT,
            submitted_by TEXT NOT NULL,
            review_status TEXT NOT NULL,
            review_note TEXT NOT NULL,
            reviewed_by TEXT,
            reviewed_at TEXT,
            baseline_observation_id TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (evidence_source_id)
                REFERENCES evidence_sources(evidence_source_id),
            FOREIGN KEY (baseline_observation_id)
                REFERENCES baseline_observations(observation_id),
            CHECK (successes >= 0),
            CHECK (trials > 0),
            CHECK (successes <= trials),
            CHECK (review_status IN (
                'draft', 'pending_review', 'accepted', 'rejected'
            ))
        );

        CREATE INDEX IF NOT EXISTS idx_evidence_claims_entity
            ON evidence_claims(entity_type, entity_id, field_name);
        CREATE INDEX IF NOT EXISTS idx_calibration_candidates_review
            ON calibration_candidates(review_status, created_at);
        CREATE INDEX IF NOT EXISTS idx_calibration_candidates_scope
            ON calibration_candidates(product_category, behavior_stage, created_at);
        """
    )
    _seed_system_sources(connection)
    _seed_system_claims(connection)
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            EVIDENCE_MIGRATION_ID,
            "Stage 10 - Evidence and Calibration Foundation",
            _dump(
                {
                    "schema_version": EVIDENCE_SCHEMA_VERSION,
                    "evidence_classes": sorted(EVIDENCE_CLASSES),
                    "review_policy": (
                        "Only explicitly accepted observed candidates may update "
                        "baseline_observations. LLM and simulated evidence never calibrate."
                    ),
                }
            ),
            _now(),
        ),
    )
    current = connection.execute("PRAGMA user_version").fetchone()[0]
    if current < EVIDENCE_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {EVIDENCE_SCHEMA_VERSION}")
    connection.commit()


def _seed_system_sources(connection: sqlite3.Connection) -> None:
    now = _now()
    rows = [
        (
            "evidence_census_2020",
            "China census population base",
            "Public census dataset",
            "public_aggregate",
            None,
            "Public source; verify upstream redistribution terms",
            "2020",
            "China province/city/county",
            "Published population aggregates imported into canonical population cells.",
            0.88,
            "review_required",
            "active",
            {"fields": ["population", "geography", "age_bands", "sex_ratio"]},
        ),
        (
            "evidence_wvs_china_2018",
            "WVS China 2018 aggregate anchors",
            "World Values Survey",
            "public_aggregate",
            "https://datacatalog.ihsn.org/catalog/11561",
            "Public metadata frequencies; raw-data redistribution restricted",
            "2018",
            "China national",
            "National aggregate category frequencies mapped conservatively to trait proxies.",
            0.47,
            "review_required",
            "active",
            {"fields": ["privacy_concern", "innovation_adoption", "trust_need"]},
        ),
        (
            "evidence_demographic_imputation_v1",
            "Demographic and trait imputation rules",
            "Synthetic Population Agent",
            "imputed",
            None,
            "Internal model",
            "v1",
            "China",
            "Rules split broad census bands and infer education, income and missing profiles.",
            0.45,
            "internal",
            "active",
            {"fields": ["fine_age", "education", "income", "missing_profile"]},
        ),
        (
            "evidence_rule_model_v1",
            "Transparent rule and factor coefficients",
            "Synthetic Population Agent",
            "rule",
            None,
            "Internal model",
            "v1",
            "Model-wide",
            "Auditable scenario, region, city-tier and factor contribution assumptions.",
            0.30,
            "internal",
            "active",
            {"fields": ["baseline_prior", "factor_contribution", "region_adjustment"]},
        ),
        (
            "evidence_local_llm",
            "Local Ollama model output",
            "Ollama",
            "llm",
            "http://localhost:11434",
            "Local inference output",
            "qwen2.5:3b",
            "Simulation output",
            "Structured scenario interpretation, residual reasoning and interview text.",
            0.35,
            "internal",
            "active",
            {"calibration_allowed": False},
        ),
        (
            "evidence_simulation_runtime",
            "Synthetic simulation and interview memory",
            "Synthetic Population Agent",
            "simulated",
            None,
            "Internal simulated output",
            "v1",
            "Simulation output",
            "Continuous predictions and virtual-human interview memories.",
            0.20,
            "internal",
            "active",
            {"calibration_allowed": False},
        ),
    ]
    connection.executemany(
        """
        INSERT INTO evidence_sources (
            evidence_source_id, name, provider, evidence_class, source_uri,
            license_text, source_version, geography, methodology, confidence,
            commercial_use_status, status, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(evidence_source_id) DO UPDATE SET
            name = excluded.name,
            provider = excluded.provider,
            evidence_class = excluded.evidence_class,
            source_uri = excluded.source_uri,
            license_text = excluded.license_text,
            source_version = excluded.source_version,
            geography = excluded.geography,
            methodology = excluded.methodology,
            confidence = excluded.confidence,
            commercial_use_status = excluded.commercial_use_status,
            status = excluded.status,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        [(*row[:-1], _dump(row[-1]), now, now) for row in rows],
    )


def _seed_system_claims(connection: sqlite3.Connection) -> None:
    now = _now()
    claims: list[tuple[str, str, str, str, float, dict[str, Any]]] = []
    for field in ("population", "province", "city", "county", "broad_age", "sex_ratio"):
        claims.append(
            (
                "evidence_census_2020",
                "population",
                field,
                "public_aggregate",
                0.88,
                {"source_version": "2020"},
            )
        )
    for field in ("fine_age", "education", "income", "urban_rural_at_county"):
        claims.append(
            (
                "evidence_demographic_imputation_v1",
                "demographic_proxies",
                field,
                "imputed",
                0.45,
                {"model_version": "v1"},
            )
        )
    trait_rows = connection.execute(
        "SELECT trait_name, source_type, confidence, note FROM trait_sources"
    ).fetchall()
    for row in trait_rows:
        calibrated = row["source_type"] == "survey_calibrated_proxy"
        claims.append(
            (
                "evidence_wvs_china_2018" if calibrated else "evidence_rule_model_v1",
                "latent_trait",
                row["trait_name"],
                "derived" if calibrated else "rule",
                float(row["confidence"]),
                {"source_type": row["source_type"], "note": row["note"]},
            )
        )
    for field in ("rule_probability", "factor_contribution"):
        claims.append(
            ("evidence_rule_model_v1", "model_output", field, "rule", 0.30, {})
        )
    for field in ("llm_reason", "llm_residual", "virtual_human_response"):
        claims.append(
            ("evidence_local_llm", "model_output", field, "llm", 0.35, {})
        )
    for field in ("continuous_state", "interview_memory", "synthetic_decision"):
        claims.append(
            (
                "evidence_simulation_runtime",
                "runtime_state",
                field,
                "simulated",
                0.20,
                {"calibration_allowed": False},
            )
        )
    connection.executemany(
        """
        INSERT INTO evidence_claims (
            evidence_claim_id, evidence_source_id, entity_type, entity_id,
            field_name, evidence_class, confidence, lineage_json, created_at
        ) VALUES (?, ?, 'field_definition', ?, ?, ?, ?, ?, ?)
        ON CONFLICT(entity_type, entity_id, field_name, evidence_class) DO UPDATE SET
            evidence_source_id = excluded.evidence_source_id,
            confidence = excluded.confidence,
            lineage_json = excluded.lineage_json
        """,
        [
            (
                _stable_id("claim", group, field, evidence_class),
                source_id,
                group,
                field,
                evidence_class,
                confidence,
                _dump(lineage),
                now,
            )
            for source_id, group, field, evidence_class, confidence, lineage in claims
        ],
    )


def create_observed_source(
    connection: sqlite3.Connection,
    *,
    name: str,
    provider: str,
    source_uri: str | None,
    license_text: str | None,
    source_version: str | None,
    geography: str | None,
    methodology: str,
    confidence: float,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not name.strip() or not provider.strip() or not methodology.strip():
        raise ValueError("source name, provider and methodology are required")
    confidence = float(confidence)
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between zero and one")
    source_id = _stable_id(
        "evidence", name.strip(), provider.strip(), source_uri or "", source_version or ""
    )
    now = _now()
    connection.execute(
        """
        INSERT OR IGNORE INTO evidence_sources (
            evidence_source_id, name, provider, evidence_class, source_uri,
            license_text, source_version, geography, methodology, confidence,
            commercial_use_status, status, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, 'observed', ?, ?, ?, ?, ?, ?, 'authorized_by_submitter',
                  'needs_review', ?, ?, ?)
        """,
        (
            source_id,
            name.strip(),
            provider.strip(),
            source_uri,
            license_text,
            source_version,
            geography,
            methodology.strip(),
            confidence,
            _dump(metadata or {}),
            now,
            now,
        ),
    )
    connection.commit()
    return get_evidence_source(connection, source_id)


def get_evidence_source(
    connection: sqlite3.Connection, source_id: str
) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM evidence_sources WHERE evidence_source_id = ?", (source_id,)
    ).fetchone()
    if row is None:
        raise KeyError(source_id)
    result = dict(row)
    result["metadata"] = _load(result.pop("metadata_json"))
    return result


def list_evidence_sources(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM evidence_sources ORDER BY evidence_class, name"
    ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["metadata"] = _load(item.pop("metadata_json"))
        results.append(item)
    return results


def submit_calibration_candidate(
    connection: sqlite3.Connection,
    *,
    evidence_source_id: str,
    product_category: str,
    behavior_stage: str,
    successes: float,
    trials: float,
    submitted_by: str,
    stage_feedback_id: str | None = None,
    simulation_id: str | None = None,
    cohort_id: str | None = None,
    observed_start: str | None = None,
    observed_end: str | None = None,
    metadata: dict[str, Any] | None = None,
    as_draft: bool = False,
) -> dict[str, Any]:
    source = get_evidence_source(connection, evidence_source_id)
    if source["evidence_class"] != "observed":
        raise ValueError("only an observed evidence source can submit calibration data")
    successes = float(successes)
    trials = float(trials)
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and positive trials")
    if observed_start and observed_end and observed_end < observed_start:
        raise ValueError("observed_end cannot be earlier than observed_start")
    if not submitted_by.strip():
        raise ValueError("submitted_by is required")
    now = _now()
    candidate_id = _stable_id(
        "calibration",
        evidence_source_id,
        stage_feedback_id or "",
        product_category,
        behavior_stage,
        successes,
        trials,
        observed_start or "",
        observed_end or "",
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO calibration_candidates (
            calibration_candidate_id, evidence_source_id, stage_feedback_id,
            simulation_id, cohort_id, product_category, behavior_stage,
            successes, trials, observed_start, observed_end, submitted_by,
            review_status, review_note, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?)
        """,
        (
            candidate_id,
            evidence_source_id,
            stage_feedback_id,
            simulation_id,
            cohort_id,
            product_category,
            behavior_stage,
            successes,
            trials,
            observed_start,
            observed_end,
            submitted_by.strip(),
            "draft" if as_draft else "pending_review",
            _dump(metadata or {}),
            now,
            now,
        ),
    )
    connection.commit()
    return get_calibration_candidate(connection, candidate_id)


def get_calibration_candidate(
    connection: sqlite3.Connection, candidate_id: str
) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT candidate.*, source.name AS source_name,
               source.evidence_class, source.confidence AS source_confidence,
               source.source_uri, source.license_text
        FROM calibration_candidates candidate
        JOIN evidence_sources source
          ON source.evidence_source_id = candidate.evidence_source_id
        WHERE candidate.calibration_candidate_id = ?
        """,
        (candidate_id,),
    ).fetchone()
    if row is None:
        raise KeyError(candidate_id)
    result = dict(row)
    result["metadata"] = _load(result.pop("metadata_json"))
    return result


def list_calibration_candidates(
    connection: sqlite3.Connection,
    *,
    review_status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if review_status and review_status not in REVIEW_STATUSES:
        raise ValueError("unsupported review status")
    where = "WHERE candidate.review_status = ?" if review_status else ""
    params: tuple[Any, ...] = (review_status, limit) if review_status else (limit,)
    rows = connection.execute(
        f"""
        SELECT candidate.calibration_candidate_id
        FROM calibration_candidates candidate
        {where}
        ORDER BY candidate.created_at DESC
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [get_calibration_candidate(connection, row[0]) for row in rows]


def review_calibration_candidate(
    connection: sqlite3.Connection,
    candidate_id: str,
    *,
    action: str,
    reviewed_by: str,
    review_note: str,
) -> dict[str, Any]:
    if action not in {"accept", "reject"}:
        raise ValueError("action must be accept or reject")
    if not reviewed_by.strip() or not review_note.strip():
        raise ValueError("reviewed_by and review_note are required")
    candidate = get_calibration_candidate(connection, candidate_id)
    if candidate["review_status"] not in {"draft", "pending_review"}:
        raise ValueError("candidate has already been reviewed")
    now = _now()
    if action == "reject":
        connection.execute(
            """
            UPDATE calibration_candidates
            SET review_status = 'rejected', review_note = ?, reviewed_by = ?,
                reviewed_at = ?, updated_at = ?
            WHERE calibration_candidate_id = ?
            """,
            (review_note.strip(), reviewed_by.strip(), now, now, candidate_id),
        )
        connection.commit()
        return get_calibration_candidate(connection, candidate_id)

    model = record_baseline_observation(
        connection,
        product_category=candidate["product_category"],
        behavior_stage=candidate["behavior_stage"],
        successes=candidate["successes"],
        trials=candidate["trials"],
        source_name=candidate["source_name"],
        stage_feedback_id=candidate["stage_feedback_id"],
        simulation_id=candidate["simulation_id"],
        cohort_id=candidate["cohort_id"],
        source_type="accepted_observed_evidence",
        source_uri=candidate["source_uri"],
        license_text=candidate["license_text"],
        observed_at=candidate["observed_end"] or candidate["observed_start"] or now,
        metadata={
            **candidate["metadata"],
            "calibration_candidate_id": candidate_id,
            "reviewed_by": reviewed_by.strip(),
            "review_note": review_note.strip(),
        },
    )
    observation = connection.execute(
        """
        SELECT observation_id FROM baseline_observations
        WHERE json_extract(metadata_json, '$.calibration_candidate_id') = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (candidate_id,),
    ).fetchone()
    observation_id = observation[0] if observation else None
    connection.execute(
        """
        UPDATE calibration_candidates
        SET review_status = 'accepted', review_note = ?, reviewed_by = ?,
            reviewed_at = ?, baseline_observation_id = ?, updated_at = ?
        WHERE calibration_candidate_id = ?
        """,
        (
            review_note.strip(),
            reviewed_by.strip(),
            now,
            observation_id,
            now,
            candidate_id,
        ),
    )
    connection.commit()
    result = get_calibration_candidate(connection, candidate_id)
    result["baseline_model"] = model
    return result


def evidence_summary(connection: sqlite3.Connection) -> dict[str, Any]:
    source_rows = connection.execute(
        """
        SELECT evidence_class, COUNT(*) AS count, AVG(confidence) AS confidence
        FROM evidence_sources
        WHERE status != 'inactive'
        GROUP BY evidence_class
        ORDER BY evidence_class
        """
    ).fetchall()
    candidate_rows = connection.execute(
        """
        SELECT review_status, COUNT(*) AS count
        FROM calibration_candidates
        GROUP BY review_status
        """
    ).fetchall()
    baseline_count = connection.execute(
        "SELECT COUNT(*) FROM baseline_observations"
    ).fetchone()[0]
    evaluation_count = connection.execute(
        "SELECT COUNT(*) FROM evaluation_cases"
    ).fetchone()[0]
    validated_run_count = 0
    for row in connection.execute("SELECT readiness_json FROM evaluation_runs"):
        readiness = _load(row["readiness_json"])
        if readiness.get("prediction_validity") == "validated":
            validated_run_count += 1
    claim_rows = connection.execute(
        """
        SELECT claim.entity_id AS evidence_group, claim.field_name,
               claim.evidence_class, claim.confidence, claim.lineage_json,
               source.name AS source_name
        FROM evidence_claims claim
        LEFT JOIN evidence_sources source
          ON source.evidence_source_id = claim.evidence_source_id
        WHERE claim.entity_type = 'field_definition'
        ORDER BY claim.entity_id, claim.evidence_class, claim.field_name
        """
    ).fetchall()
    grouped_claims: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for row in claim_rows:
        key = (
            row["evidence_group"],
            row["evidence_class"],
            row["source_name"] or "unknown",
            float(row["confidence"]),
        )
        item = grouped_claims.setdefault(
            key,
            {
                "group": row["evidence_group"],
                "fields": [],
                "evidence_class": row["evidence_class"],
                "confidence": float(row["confidence"]),
                "source": row["source_name"] or "unknown",
                "lineage": [],
            },
        )
        item["fields"].append(row["field_name"])
        item["lineage"].append(_load(row["lineage_json"]))
    field_evidence = list(grouped_claims.values())
    accepted = next(
        (row["count"] for row in candidate_rows if row["review_status"] == "accepted"),
        0,
    )
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "evidence_classes": sorted(EVIDENCE_CLASSES),
        "source_summary": [
            {
                "evidence_class": row["evidence_class"],
                "source_count": row["count"],
                "average_confidence": round(float(row["confidence"] or 0), 3),
            }
            for row in source_rows
        ],
        "candidate_summary": {
            row["review_status"]: row["count"] for row in candidate_rows
        },
        "accepted_baseline_observations": baseline_count,
        "evaluation_cases": evaluation_count,
        "field_evidence": field_evidence,
        "calibration_ready": bool(accepted and baseline_count),
        "prediction_validated": bool(validated_run_count),
        "validated_evaluation_runs": validated_run_count,
        "scientific_status": (
            "evaluation_run_validated"
            if validated_run_count
            else "evaluation_data_available_prediction_unvalidated"
            if evaluation_count
            else "evidence_registered_but_prediction_unvalidated"
        ),
        "policy": {
            "observed_requires_review": True,
            "llm_can_calibrate": False,
            "simulated_can_calibrate": False,
            "accepted_observations_only": True,
        },
    }
