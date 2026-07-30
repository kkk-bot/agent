import hashlib
import json
import sqlite3
from datetime import date, datetime, timezone
from typing import Any


CONTINUOUS_SCHEMA_VERSION = 7
CONTINUOUS_MIGRATION_ID = "stage_8_continuous_agent_simulation_v1"
CONTINUOUS_MODEL_VERSION = "continuous_agent_state_v1"
PERSONA_VARIANT_VERSION = "behavioral_personas_v1"
EVENT_ORIGIN = "simulated_prediction"
EVENT_EVIDENCE_STATUS = "exploratory_not_observed"

PROGRESSIVE_STAGES = (
    "awareness",
    "consideration",
    "trial",
    "purchase",
    "renewal",
    "retention",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_load(value: str | None) -> dict[str, Any]:
    return json.loads(value or "{}")


def _clamp(value: Any, minimum: float = 0.0, maximum: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = minimum
    return min(max(number, minimum), maximum)


def init_continuous_simulation_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS persona_identities (
            persona_id TEXT PRIMARY KEY,
            source_agent_id TEXT NOT NULL,
            behavioral_variant TEXT NOT NULL,
            behavioral_variant_label TEXT NOT NULL,
            variant_version TEXT NOT NULL,
            persona_weight_share REAL NOT NULL,
            status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            FOREIGN KEY (source_agent_id) REFERENCES synthetic_agents(agent_id),
            CHECK (persona_weight_share > 0 AND persona_weight_share <= 1),
            CHECK (status IN ('active', 'archived'))
        );

        CREATE TABLE IF NOT EXISTS continuous_simulations (
            continuous_simulation_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            cohort_id TEXT NOT NULL,
            status TEXT NOT NULL,
            sample_size INTEGER NOT NULL,
            roster_seed TEXT NOT NULL,
            product_key TEXT NOT NULL,
            initial_scenario_id TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived_at TEXT,
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
            CHECK (sample_size >= 1 AND sample_size <= 12),
            CHECK (status IN ('active', 'archived'))
        );

        CREATE TABLE IF NOT EXISTS continuous_periods (
            period_id TEXT PRIMARY KEY,
            continuous_simulation_id TEXT NOT NULL,
            period_number INTEGER NOT NULL,
            simulation_id TEXT NOT NULL UNIQUE,
            journey_id TEXT NOT NULL,
            scenario_id TEXT,
            scenario_version_id TEXT,
            market_context_id TEXT,
            simulation_as_of TEXT NOT NULL,
            step_months INTEGER NOT NULL,
            scenario_fingerprint TEXT NOT NULL,
            model_context_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (continuous_simulation_id)
                REFERENCES continuous_simulations(continuous_simulation_id),
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (journey_id) REFERENCES behavior_journey_runs(journey_id),
            UNIQUE (continuous_simulation_id, period_number),
            UNIQUE (continuous_simulation_id, scenario_fingerprint),
            CHECK (period_number >= 1),
            CHECK (step_months >= 0 AND step_months <= 120)
        );

        CREATE TABLE IF NOT EXISTS persona_state_snapshots (
            snapshot_id TEXT PRIMARY KEY,
            continuous_simulation_id TEXT NOT NULL,
            period_id TEXT NOT NULL,
            persona_id TEXT NOT NULL,
            represented_weight REAL NOT NULL,
            stage_probabilities_json TEXT NOT NULL,
            exclusive_state_json TEXT NOT NULL,
            memory_context_json TEXT NOT NULL,
            model_context_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (continuous_simulation_id)
                REFERENCES continuous_simulations(continuous_simulation_id),
            FOREIGN KEY (period_id) REFERENCES continuous_periods(period_id),
            FOREIGN KEY (persona_id) REFERENCES persona_identities(persona_id),
            UNIQUE (period_id, persona_id),
            CHECK (represented_weight >= 0)
        );

        CREATE TABLE IF NOT EXISTS persona_longitudinal_events (
            event_id TEXT PRIMARY KEY,
            continuous_simulation_id TEXT NOT NULL,
            period_id TEXT NOT NULL,
            persona_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            previous_probability REAL NOT NULL,
            current_probability REAL NOT NULL,
            probability_delta REAL NOT NULL,
            origin TEXT NOT NULL,
            evidence_status TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (continuous_simulation_id)
                REFERENCES continuous_simulations(continuous_simulation_id),
            FOREIGN KEY (period_id) REFERENCES continuous_periods(period_id),
            FOREIGN KEY (persona_id) REFERENCES persona_identities(persona_id),
            UNIQUE (period_id, persona_id, stage),
            CHECK (previous_probability >= 0 AND previous_probability <= 1),
            CHECK (current_probability >= 0 AND current_probability <= 1),
            CHECK (origin IN (
                'simulated_prediction', 'simulated_realization', 'observed'
            )),
            CHECK (evidence_status IN (
                'exploratory_not_observed', 'pending_review', 'accepted_observation'
            ))
        );

        CREATE INDEX IF NOT EXISTS idx_persona_source_agent
            ON persona_identities(source_agent_id, behavioral_variant);
        CREATE INDEX IF NOT EXISTS idx_continuous_status_updated
            ON continuous_simulations(status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_continuous_periods_timeline
            ON continuous_periods(continuous_simulation_id, period_number);
        CREATE INDEX IF NOT EXISTS idx_persona_snapshots_timeline
            ON persona_state_snapshots(
                continuous_simulation_id, persona_id, created_at
            );
        CREATE INDEX IF NOT EXISTS idx_persona_events_timeline
            ON persona_longitudinal_events(
                continuous_simulation_id, persona_id, occurred_at
            );
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            CONTINUOUS_MIGRATION_ID,
            "Stage 8 - Continuous Agent Simulation",
            _json_dump(
                {
                    "schema_version": CONTINUOUS_SCHEMA_VERSION,
                    "model_version": CONTINUOUS_MODEL_VERSION,
                    "tables": [
                        "persona_identities",
                        "continuous_simulations",
                        "continuous_periods",
                        "persona_state_snapshots",
                        "persona_longitudinal_events",
                    ],
                    "evidence_boundary": (
                        "Simulated events are exploratory and never update "
                        "baseline_observations."
                    ),
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < CONTINUOUS_SCHEMA_VERSION:
        connection.execute(
            f"PRAGMA user_version = {CONTINUOUS_SCHEMA_VERSION}"
        )
    connection.commit()


def new_continuous_simulation_id(
    cohort_id: str,
    name: str,
    created_at: str | None = None,
) -> str:
    return _stable_id(
        "continuous",
        cohort_id,
        name.strip(),
        created_at or _now(),
    )


def continuous_roster_seed(continuous_simulation_id: str) -> str:
    return f"{continuous_simulation_id}:persona-roster:{PERSONA_VARIANT_VERSION}"


def scenario_fingerprint(
    simulation: dict[str, Any],
    simulation_as_of: str,
) -> str:
    return _stable_id(
        "periodfingerprint",
        simulation.get("cohort_id"),
        simulation.get("scenario_id"),
        simulation.get("scenario_version_id"),
        simulation.get("scenario", ""),
        simulation.get("market_context_id"),
        simulation_as_of,
    )


def validate_simulation_as_of(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError("simulation_as_of must be an ISO date") from exc


def create_continuous_simulation(
    connection: sqlite3.Connection,
    *,
    continuous_simulation_id: str,
    name: str,
    cohort_id: str,
    sample_size: int,
    product_key: str,
    scenario_id: str | None,
) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("continuous simulation name is required")
    if not 1 <= int(sample_size) <= 12:
        raise ValueError("sample_size must be between 1 and 12")
    created_at = _now()
    roster_seed = continuous_roster_seed(continuous_simulation_id)
    connection.execute(
        """
        INSERT INTO continuous_simulations (
            continuous_simulation_id, name, cohort_id, status, sample_size,
            roster_seed, product_key, initial_scenario_id, metadata_json,
            created_at, updated_at, archived_at
        ) VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            continuous_simulation_id,
            clean_name,
            cohort_id,
            int(sample_size),
            roster_seed,
            product_key or "generic",
            scenario_id,
            _json_dump(
                {
                    "state_model_version": CONTINUOUS_MODEL_VERSION,
                    "persona_variant_version": PERSONA_VARIANT_VERSION,
                    "scientific_status": "exploratory_simulation",
                }
            ),
            created_at,
            created_at,
        ),
    )
    return get_continuous_simulation(
        connection,
        continuous_simulation_id,
        include_archived=True,
    )


def _serialize_continuous(row: sqlite3.Row) -> dict[str, Any]:
    return {
        **dict(row),
        "metadata": _json_load(row["metadata_json"]),
    }


def get_continuous_simulation(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
    *,
    include_archived: bool = False,
) -> dict[str, Any] | None:
    status_sql = "" if include_archived else "AND status = 'active'"
    row = connection.execute(
        f"""
        SELECT *
        FROM continuous_simulations
        WHERE continuous_simulation_id = ? {status_sql}
        """,
        (continuous_simulation_id,),
    ).fetchone()
    if row is None:
        return None
    result = _serialize_continuous(row)
    result["periods"] = list_continuous_periods(
        connection, continuous_simulation_id
    )
    result["period_count"] = len(result["periods"])
    result["latest_period"] = result["periods"][-1] if result["periods"] else None
    return result


def list_continuous_simulations(
    connection: sqlite3.Connection,
    *,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    where = "" if include_archived else "WHERE status = 'active'"
    rows = connection.execute(
        f"""
        SELECT *
        FROM continuous_simulations
        {where}
        ORDER BY updated_at DESC
        """
    ).fetchall()
    results = []
    for row in rows:
        item = _serialize_continuous(row)
        summary = connection.execute(
            """
            SELECT COUNT(*) AS period_count, MAX(period_number) AS latest_period
            FROM continuous_periods
            WHERE continuous_simulation_id = ?
            """,
            (row["continuous_simulation_id"],),
        ).fetchone()
        item["period_count"] = int(summary["period_count"] or 0)
        item["latest_period_number"] = summary["latest_period"]
        results.append(item)
    return results


def list_continuous_periods(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT *
        FROM continuous_periods
        WHERE continuous_simulation_id = ?
        ORDER BY period_number
        """,
        (continuous_simulation_id,),
    ).fetchall()
    return [
        {
            **dict(row),
            "model_context": _json_load(row["model_context_json"]),
            "result": _json_load(row["result_json"]),
        }
        for row in rows
    ]


def _latest_state_rows(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
) -> list[sqlite3.Row]:
    return connection.execute(
        """
        SELECT s.*
        FROM persona_state_snapshots AS s
        JOIN continuous_periods AS p ON p.period_id = s.period_id
        WHERE s.continuous_simulation_id = ?
          AND p.period_number = (
              SELECT MAX(period_number)
              FROM continuous_periods
              WHERE continuous_simulation_id = ?
          )
        ORDER BY s.persona_id
        """,
        (continuous_simulation_id, continuous_simulation_id),
    ).fetchall()


def latest_persona_states(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
) -> dict[str, dict[str, Any]]:
    return {
        row["persona_id"]: {
            "snapshot_id": row["snapshot_id"],
            "represented_weight": row["represented_weight"],
            "stage_probabilities": _json_load(
                row["stage_probabilities_json"]
            ),
            "exclusive_state": _json_load(row["exclusive_state_json"]),
            "memory_context": _json_load(row["memory_context_json"]),
            "model_context": _json_load(row["model_context_json"]),
            "created_at": row["created_at"],
        }
        for row in _latest_state_rows(connection, continuous_simulation_id)
    }


def apply_memory_to_rule_journey(
    rule_journey: dict[str, Any],
    prior_state: dict[str, Any] | None,
) -> dict[str, Any]:
    if not prior_state:
        return rule_journey
    prior = prior_state.get("stage_probabilities", prior_state)
    memory_strength = {
        "awareness": 0.10,
        "consideration": 0.08,
        "trial": 0.08,
        "purchase": 0.07,
        "renewal": 0.10,
        "retention": 0.10,
    }
    total = float(rule_journey.get("total_population", 0.0))
    stages: list[dict[str, Any]] = []
    unconditional = 1.0
    entrants = total
    for stage in rule_journey.get("stage_results", []):
        name = stage.get("stage")
        if name == "churn":
            continue
        prior_probability = _clamp(prior.get(name, 0.0))
        base_conditional = _clamp(
            stage["rule_conditional_probability"]
        )
        base_unconditional = unconditional * base_conditional
        blended_unconditional = _clamp(
            base_unconditional
            + memory_strength.get(name, 0.0)
            * (prior_probability - base_unconditional)
        )
        conditional = _clamp(
            blended_unconditional / unconditional
            if unconditional > 0
            else 0.0
        )
        adjustment = conditional - base_conditional
        unconditional = round(unconditional * conditional, 4)
        reached = round(total * unconditional, 1)
        stages.append(
            {
                **stage,
                "rule_conditional_probability": round(conditional, 4),
                "rule_unconditional_probability": unconditional,
                "entrants_population": round(entrants, 1),
                "reached_population": reached,
                "drop_off_population": round(max(entrants - reached, 0.0), 1),
                "memory_adjustment": round(adjustment, 4),
                "memory_source_snapshot_id": prior_state.get("snapshot_id"),
                "factors": [
                    *stage.get("factors", []),
                    {
                        "factor": f"prior_{name}_state",
                        "contribution": round(adjustment, 4),
                        "explanation": "上一周期状态形成有界连续模拟修正。",
                        "source": "continuous_state",
                    },
                ],
            }
        )
        entrants = reached
    retention = next(item for item in stages if item["stage"] == "retention")
    renewal = next(item for item in stages if item["stage"] == "renewal")
    churn_conditional = round(
        1.0 - float(retention["rule_conditional_probability"]), 4
    )
    churn_unconditional = round(
        float(renewal["rule_unconditional_probability"]) * churn_conditional,
        4,
    )
    old_churn = next(
        item
        for item in rule_journey.get("stage_results", [])
        if item["stage"] == "churn"
    )
    stages.append(
        {
            **old_churn,
            "rule_conditional_probability": churn_conditional,
            "rule_unconditional_probability": churn_unconditional,
            "entrants_population": renewal["reached_population"],
            "reached_population": round(total * churn_unconditional, 1),
            "drop_off_population": retention["reached_population"],
            "memory_adjustment": round(
                -float(retention.get("memory_adjustment", 0.0)), 4
            ),
            "memory_source_snapshot_id": prior_state.get("snapshot_id"),
        }
    )
    target = rule_journey.get("target_stage", "purchase")
    target_result = next(item for item in stages if item["stage"] == target)
    return {
        **rule_journey,
        "version": f"{rule_journey.get('version', 'journey')}+memory_v1",
        "stage_results": stages,
        "target_rule_probability": target_result[
            "rule_unconditional_probability"
        ],
        "target_rule_population": target_result["reached_population"],
        "memory_applied": True,
        "memory_source_snapshot_id": prior_state.get("snapshot_id"),
    }


def apply_memory_to_agent_inputs(
    agent_inputs: list[dict[str, Any]],
    prior_states: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            **agent,
            "rule_journey": apply_memory_to_rule_journey(
                agent["rule_journey"],
                prior_states.get(agent["agent_id"]),
            ),
            "continuous_memory": prior_states.get(agent["agent_id"], {}),
        }
        for agent in agent_inputs
    ]


def _stage_probabilities(agent_journey: dict[str, Any]) -> dict[str, float]:
    probabilities = {}
    for item in agent_journey.get("stage_results", []):
        stage = str(item.get("stage") or "")
        if not stage:
            continue
        probabilities[stage] = round(
            _clamp(
                item.get(
                    "hybrid_unconditional_probability",
                    item.get("rule_unconditional_probability", 0.0),
                )
            ),
            6,
        )
    return probabilities


def _exclusive_state(probabilities: dict[str, float]) -> dict[str, float]:
    awareness = _clamp(probabilities.get("awareness", 0.0))
    consideration = _clamp(probabilities.get("consideration", 0.0))
    trial = _clamp(probabilities.get("trial", consideration))
    purchase = _clamp(probabilities.get("purchase", 0.0))
    renewal = _clamp(probabilities.get("renewal", 0.0))
    retention = _clamp(probabilities.get("retention", 0.0))
    churn = _clamp(probabilities.get("churn", 0.0))
    return {
        "unaware": round(max(1.0 - awareness, 0.0), 6),
        "aware_only": round(max(awareness - consideration, 0.0), 6),
        "considering_only": round(
            max(consideration - (trial if "trial" in probabilities else purchase), 0.0),
            6,
        ),
        "trial_only": round(max(trial - purchase, 0.0), 6)
        if "trial" in probabilities
        else 0.0,
        "purchased_not_renewed": round(max(purchase - renewal, 0.0), 6),
        "renewed_not_resolved": round(
            max(renewal - retention - churn, 0.0), 6
        ),
        "retained": round(retention, 6),
        "churned": round(churn, 6),
    }


def _register_persona(
    connection: sqlite3.Connection,
    agent: dict[str, Any],
    timestamp: str,
) -> None:
    source_agent_id = str(agent.get("source_agent_id") or "")
    source_exists = connection.execute(
        "SELECT 1 FROM synthetic_agents WHERE agent_id = ?",
        (source_agent_id,),
    ).fetchone()
    if source_exists is None:
        raise ValueError(
            f"source Agent does not exist for Persona {agent.get('agent_id')}"
        )
    connection.execute(
        """
        INSERT INTO persona_identities (
            persona_id, source_agent_id, behavioral_variant,
            behavioral_variant_label, variant_version, persona_weight_share,
            status, metadata_json, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
        ON CONFLICT(persona_id) DO UPDATE SET
            last_seen_at = excluded.last_seen_at,
            status = 'active'
        """,
        (
            agent["agent_id"],
            source_agent_id,
            str(agent.get("behavioral_variant") or "unknown"),
            str(agent.get("behavioral_variant_label") or "Unknown"),
            PERSONA_VARIANT_VERSION,
            float(agent.get("persona_weight_share", 1.0)),
            _json_dump(
                {
                    "demographics": agent.get("demographics", {}),
                    "traits": agent.get("traits", {}),
                    "identity_source": "deterministic_base_agent_plus_variant",
                }
            ),
            timestamp,
            timestamp,
        ),
    )


def save_continuous_period(
    connection: sqlite3.Connection,
    *,
    continuous_simulation_id: str,
    simulation: dict[str, Any],
    journey_result: dict[str, Any],
    simulation_as_of: str,
    step_months: int,
) -> dict[str, Any]:
    continuous = get_continuous_simulation(
        connection,
        continuous_simulation_id,
        include_archived=True,
    )
    if continuous is None:
        raise ValueError("continuous simulation does not exist")
    if continuous["status"] != "active":
        raise ValueError("continuous simulation is archived")
    if simulation["cohort_id"] != continuous["cohort_id"]:
        raise ValueError("continuous simulation cohort cannot change")
    as_of = validate_simulation_as_of(simulation_as_of)
    step = int(step_months)
    if step < 0 or step > 120:
        raise ValueError("step_months must be between 0 and 120")
    fingerprint = scenario_fingerprint(simulation, as_of)
    duplicate = connection.execute(
        """
        SELECT period_id
        FROM continuous_periods
        WHERE continuous_simulation_id = ? AND scenario_fingerprint = ?
        """,
        (continuous_simulation_id, fingerprint),
    ).fetchone()
    if duplicate is not None:
        raise ValueError(
            "time and scenario are unchanged; duplicate period is not allowed"
        )
    latest = continuous.get("latest_period")
    if latest and as_of < latest["simulation_as_of"]:
        raise ValueError("simulation_as_of cannot move backwards")
    period_number = int(continuous.get("period_count", 0)) + 1
    agents = list(journey_result.get("agent_journeys", []))
    if not agents:
        raise ValueError("continuous period requires Agent journey results")
    persona_ids = {str(agent.get("agent_id")) for agent in agents}
    existing_roster = {
        row["persona_id"]
        for row in _latest_state_rows(connection, continuous_simulation_id)
    }
    if existing_roster and persona_ids != existing_roster:
        raise ValueError("continuous simulation Persona roster changed")
    prior_states = latest_persona_states(
        connection, continuous_simulation_id
    )
    timestamp = _now()
    period_id = _stable_id(
        "continuousperiod",
        continuous_simulation_id,
        period_number,
        simulation["simulation_id"],
    )
    model_context = {
        "state_model_version": CONTINUOUS_MODEL_VERSION,
        "simulation_model_version": simulation.get("model_version"),
        "llm_model": journey_result.get("model_name"),
        "baseline_model_id": simulation.get("baseline_profile", {}).get(
            "baseline_model_id"
        ),
        "baseline_validation_status": simulation.get(
            "baseline_profile", {}
        ).get("validation_status"),
        "scenario_version_id": simulation.get("scenario_version_id"),
        "market_context_id": simulation.get("market_context_id"),
        "event_origin": EVENT_ORIGIN,
        "evidence_status": EVENT_EVIDENCE_STATUS,
    }
    connection.execute(
        """
        INSERT INTO continuous_periods (
            period_id, continuous_simulation_id, period_number, simulation_id,
            journey_id, scenario_id, scenario_version_id, market_context_id,
            simulation_as_of, step_months, scenario_fingerprint,
            model_context_json, result_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            period_id,
            continuous_simulation_id,
            period_number,
            simulation["simulation_id"],
            journey_result["journey_id"],
            simulation.get("scenario_id"),
            simulation.get("scenario_version_id"),
            simulation.get("market_context_id"),
            as_of,
            step,
            fingerprint,
            _json_dump(model_context),
            _json_dump(
                {
                    "target_stage": journey_result.get(
                        "behavior_journey", {}
                    ).get("target_stage"),
                    "completed_agents": journey_result.get("completed_agents"),
                    "llm_stability": journey_result.get("llm_stability", {}),
                    "scientific_status": "exploratory_continuous_simulation",
                }
            ),
            timestamp,
        ),
    )
    for agent in agents:
        _register_persona(connection, agent, timestamp)
        persona_id = str(agent["agent_id"])
        probabilities = _stage_probabilities(agent["behavior_journey"])
        exclusive = _exclusive_state(probabilities)
        prior = prior_states.get(persona_id, {})
        prior_probabilities = prior.get("stage_probabilities", {})
        snapshot_id = _stable_id(
            "personastate", period_id, persona_id
        )
        memory_context = {
            "previous_snapshot_id": prior.get("snapshot_id"),
            "previous_period_available": bool(prior),
            "memory_applied": bool(
                agent.get("rule_journey", {}).get("memory_applied")
            ),
        }
        connection.execute(
            """
            INSERT INTO persona_state_snapshots (
                snapshot_id, continuous_simulation_id, period_id, persona_id,
                represented_weight, stage_probabilities_json,
                exclusive_state_json, memory_context_json, model_context_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                continuous_simulation_id,
                period_id,
                persona_id,
                float(agent.get("represented_weight", 0.0)),
                _json_dump(probabilities),
                _json_dump(exclusive),
                _json_dump(memory_context),
                _json_dump(model_context),
                timestamp,
            ),
        )
        for stage, probability in probabilities.items():
            previous = _clamp(prior_probabilities.get(stage, 0.0))
            event_id = _stable_id(
                "personaevent", period_id, persona_id, stage
            )
            connection.execute(
                """
                INSERT INTO persona_longitudinal_events (
                    event_id, continuous_simulation_id, period_id, persona_id,
                    stage, previous_probability, current_probability,
                    probability_delta, origin, evidence_status, occurred_at,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    continuous_simulation_id,
                    period_id,
                    persona_id,
                    stage,
                    previous,
                    probability,
                    round(probability - previous, 6),
                    EVENT_ORIGIN,
                    EVENT_EVIDENCE_STATUS,
                    as_of,
                    _json_dump(
                        {
                            "simulation_id": simulation["simulation_id"],
                            "journey_id": journey_result["journey_id"],
                            "represented_weight": agent.get(
                                "represented_weight", 0.0
                            ),
                            "not_baseline_evidence": True,
                        }
                    ),
                    timestamp,
                ),
            )
    connection.execute(
        """
        UPDATE continuous_simulations
        SET updated_at = ?
        WHERE continuous_simulation_id = ?
        """,
        (timestamp, continuous_simulation_id),
    )
    connection.commit()
    return get_continuous_simulation(
        connection,
        continuous_simulation_id,
        include_archived=True,
    )


def continuous_timeline(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
) -> dict[str, Any] | None:
    continuous = get_continuous_simulation(
        connection,
        continuous_simulation_id,
        include_archived=True,
    )
    if continuous is None:
        return None
    snapshots = connection.execute(
        """
        SELECT
            s.*, p.period_number, p.simulation_as_of,
            i.source_agent_id, i.behavioral_variant,
            i.behavioral_variant_label
        FROM persona_state_snapshots AS s
        JOIN continuous_periods AS p ON p.period_id = s.period_id
        JOIN persona_identities AS i ON i.persona_id = s.persona_id
        WHERE s.continuous_simulation_id = ?
        ORDER BY p.period_number, s.persona_id
        """,
        (continuous_simulation_id,),
    ).fetchall()
    continuous["persona_states"] = [
        {
            **dict(row),
            "stage_probabilities": _json_load(
                row["stage_probabilities_json"]
            ),
            "exclusive_state": _json_load(row["exclusive_state_json"]),
            "memory_context": _json_load(row["memory_context_json"]),
            "model_context": _json_load(row["model_context_json"]),
        }
        for row in snapshots
    ]
    continuous["event_count"] = connection.execute(
        """
        SELECT COUNT(*)
        FROM persona_longitudinal_events
        WHERE continuous_simulation_id = ?
        """,
        (continuous_simulation_id,),
    ).fetchone()[0]
    continuous["scientific_status"] = (
        "exploratory_simulation_not_observed_evidence"
    )
    return continuous


def archive_continuous_simulation(
    connection: sqlite3.Connection,
    continuous_simulation_id: str,
) -> dict[str, Any] | None:
    timestamp = _now()
    cursor = connection.execute(
        """
        UPDATE continuous_simulations
        SET status = 'archived', archived_at = ?, updated_at = ?
        WHERE continuous_simulation_id = ? AND status = 'active'
        """,
        (timestamp, timestamp, continuous_simulation_id),
    )
    if cursor.rowcount == 0:
        return None
    connection.commit()
    return get_continuous_simulation(
        connection,
        continuous_simulation_id,
        include_archived=True,
    )
