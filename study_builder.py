import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from consumer_product import behavior_applicability
from study_comparison import build_comparison, probability as valid_probability


STUDY_SCHEMA_VERSION = 12
STUDY_MIGRATION_ID = "stage_12_study_builder_v1"
STUDY_PROTOCOL_VERSION = "study_protocol_v1"
STUDY_TYPES = {"synthetic_exploratory", "observed_validation_protocol"}
STUDY_STATUSES = {"draft", "confirmed", "archived"}
STUDY_RUN_STATUSES = {
    "queued",
    "running",
    "completed",
    "partial_failed",
    "failed",
}
OUTCOME_STAGES = {
    "adoption",
    "awareness",
    "consideration",
    "trial",
    "purchase",
    "renewal",
    "retention",
    "churn",
}
MODEL_TYPES = {"rule", "llm", "hybrid"}
MAX_STUDY_CELLS = 24


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _load(value: str | None, fallback: Any) -> Any:
    return fallback if not value else json.loads(value)


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha256(_dump(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def init_study_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS research_studies (
            study_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL,
            current_version_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived_at TEXT,
            CHECK (status IN ('draft', 'confirmed', 'archived'))
        );

        CREATE TABLE IF NOT EXISTS study_versions (
            study_version_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            protocol_version TEXT NOT NULL,
            study_type TEXT NOT NULL,
            research_question TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            outcome_stage TEXT NOT NULL,
            protocol_json TEXT NOT NULL,
            evidence_status TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            confirmed_at TEXT,
            FOREIGN KEY (study_id) REFERENCES research_studies(study_id),
            UNIQUE (study_id, version_number),
            CHECK (version_number >= 1),
            CHECK (study_type IN ('synthetic_exploratory', 'observed_validation_protocol')),
            CHECK (status IN ('draft', 'confirmed'))
        );

        CREATE TABLE IF NOT EXISTS study_cells (
            study_cell_id TEXT PRIMARY KEY,
            study_version_id TEXT NOT NULL,
            cell_index INTEGER NOT NULL,
            cohort_id TEXT NOT NULL,
            cohort_name TEXT NOT NULL,
            cohort_snapshot_json TEXT NOT NULL,
            scenario_id TEXT NOT NULL,
            scenario_version_id TEXT NOT NULL,
            scenario_name TEXT NOT NULL,
            scenario_snapshot_json TEXT NOT NULL,
            execution_mode TEXT NOT NULL,
            model_name TEXT,
            sample_size INTEGER NOT NULL,
            repeats INTEGER NOT NULL,
            random_seed TEXT NOT NULL,
            evidence_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (study_version_id) REFERENCES study_versions(study_version_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id),
            FOREIGN KEY (scenario_id) REFERENCES scenarios(scenario_id),
            FOREIGN KEY (scenario_version_id) REFERENCES scenario_versions(scenario_version_id),
            UNIQUE (
                study_version_id, cohort_id, scenario_version_id,
                execution_mode, model_name
            ),
            CHECK (cell_index >= 1),
            CHECK (execution_mode IN ('rule', 'llm', 'hybrid', 'observation_plan')),
            CHECK (sample_size >= 1 AND sample_size <= 12),
            CHECK (repeats >= 1 AND repeats <= 3)
        );

        CREATE TABLE IF NOT EXISTS study_runs (
            study_run_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            study_version_id TEXT NOT NULL,
            status TEXT NOT NULL,
            total_tasks INTEGER NOT NULL,
            completed_tasks INTEGER NOT NULL DEFAULT 0,
            failed_tasks INTEGER NOT NULL DEFAULT 0,
            summary_json TEXT NOT NULL,
            error_message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            FOREIGN KEY (study_id) REFERENCES research_studies(study_id),
            FOREIGN KEY (study_version_id) REFERENCES study_versions(study_version_id),
            CHECK (status IN ('queued', 'running', 'completed', 'partial_failed', 'failed'))
        );

        CREATE TABLE IF NOT EXISTS study_cohort_inputs (
            study_version_id TEXT NOT NULL REFERENCES study_versions(study_version_id),
            cohort_id TEXT NOT NULL,
            cohort_json TEXT NOT NULL,
            samples_json TEXT NOT NULL,
            PRIMARY KEY (study_version_id, cohort_id)
        );

        CREATE TABLE IF NOT EXISTS study_run_cells (
            study_run_cell_id TEXT PRIMARY KEY,
            study_run_id TEXT NOT NULL,
            study_cell_id TEXT NOT NULL,
            repeat_index INTEGER NOT NULL,
            status TEXT NOT NULL,
            simulation_id TEXT,
            llm_run_id TEXT,
            result_json TEXT NOT NULL,
            error_message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            FOREIGN KEY (study_run_id) REFERENCES study_runs(study_run_id),
            FOREIGN KEY (study_cell_id) REFERENCES study_cells(study_cell_id),
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            UNIQUE (study_run_id, study_cell_id, repeat_index),
            CHECK (repeat_index >= 1),
            CHECK (status IN ('queued', 'running', 'completed', 'failed'))
        );

        CREATE TABLE IF NOT EXISTS study_evaluation_links (
            study_evaluation_link_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            study_version_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            evaluation_run_id TEXT,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (study_id) REFERENCES research_studies(study_id),
            FOREIGN KEY (study_version_id) REFERENCES study_versions(study_version_id),
            FOREIGN KEY (dataset_id) REFERENCES evaluation_datasets(dataset_id),
            FOREIGN KEY (evaluation_run_id) REFERENCES evaluation_runs(evaluation_run_id),
            UNIQUE (study_version_id, dataset_id, evaluation_run_id)
        );

        CREATE INDEX IF NOT EXISTS idx_studies_updated
            ON research_studies(updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_study_versions_study
            ON study_versions(study_id, version_number DESC);
        CREATE INDEX IF NOT EXISTS idx_study_cells_version
            ON study_cells(study_version_id, cell_index);
        CREATE INDEX IF NOT EXISTS idx_study_runs_study
            ON study_runs(study_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_study_run_cells_run
            ON study_run_cells(study_run_id, status, study_cell_id, repeat_index);
        CREATE INDEX IF NOT EXISTS idx_study_evaluation_links_study
            ON study_evaluation_links(study_id, created_at DESC);
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            STUDY_MIGRATION_ID,
            "Stage 12 - Versioned Study Builder",
            _dump(
                {
                    "schema_version": STUDY_SCHEMA_VERSION,
                    "protocol_version": STUDY_PROTOCOL_VERSION,
                    "max_study_cells": MAX_STUDY_CELLS,
                    "tables": [
                        "research_studies",
                        "study_versions",
                        "study_cells",
                        "study_runs",
                        "study_run_cells",
                        "study_evaluation_links",
                    ],
                    "evidence_boundary": (
                        "synthetic study output never becomes observed evidence automatically"
                    ),
                }
            ),
            _now(),
        ),
    )
    current = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if current < STUDY_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {STUDY_SCHEMA_VERSION}")
    connection.commit()


def _clean_text(value: Any, *, limit: int = 10_000) -> str:
    return " ".join(str(value or "").split())[:limit]


def _unique_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(_clean_text(value, limit=240) for value in values if _clean_text(value, limit=240)))


def _cohort_record(connection: sqlite3.Connection, cohort_id: str) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM cohorts WHERE cohort_id = ?", (cohort_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Cohort does not exist: {cohort_id}")
    result = _load(row["result_json"], {})
    if int(row["matched_agents"]) <= 0 or float(row["total_weight"]) <= 0:
        raise ValueError(f"Study Cohort cannot be empty: {cohort_id}")
    return {
        "cohort_id": row["cohort_id"],
        "name": row["name"],
        "description": row["description"] or "",
        "filters": _load(row["filters_json"], {}),
        "matched_agents": int(row["matched_agents"]),
        "total_weight": float(row["total_weight"]),
        "population_basis": result.get("population_basis", {}),
        "trait_calibration": result.get("trait_calibration", {}),
        "joint_trait_model": result.get("joint_trait_model", {}),
        "input_hash": hashlib.sha256(_dump(result).encode("utf-8")).hexdigest(),
        "created_at": row["created_at"],
    }


def _scenario_record(
    connection: sqlite3.Connection,
    scenario_id: str,
    scenario_version_id: str,
) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT s.scenario_id, s.name, s.status, v.scenario_version_id,
               v.version_number, v.raw_text, v.definition_json,
               v.parser_source, v.parser_model, v.created_at
        FROM scenarios AS s
        JOIN scenario_versions AS v ON v.scenario_id = s.scenario_id
        WHERE s.scenario_id = ? AND v.scenario_version_id = ?
        """,
        (scenario_id, scenario_version_id),
    ).fetchone()
    if row is None:
        raise ValueError(
            f"Scenario version does not exist: {scenario_id}/{scenario_version_id}"
        )
    if row["status"] != "confirmed":
        raise ValueError(f"Study Scenario must be confirmed: {scenario_id}")
    return {
        "scenario_id": row["scenario_id"],
        "scenario_version_id": row["scenario_version_id"],
        "name": row["name"],
        "version_number": int(row["version_number"]),
        "raw_text": row["raw_text"],
        "definition": _load(row["definition_json"], {}),
        "parser_source": row["parser_source"],
        "parser_model": row["parser_model"],
        "created_at": row["created_at"],
    }


def _filters_may_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    fields = (
        "country",
        "year",
        "province",
        "city",
        "county",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
    )
    for field in fields:
        left_value = left.get(field)
        right_value = right.get(field)
        if left_value not in (None, "", "all", "Any") and right_value not in (
            None,
            "",
            "all",
            "Any",
        ) and str(left_value) != str(right_value):
            return False
    return True


def _version_value(cohort: dict[str, Any], group: str, field: str) -> str:
    return str((cohort.get(group) or {}).get(field) or "")


def preview_study_protocol(
    connection: sqlite3.Connection,
    protocol: dict[str, Any],
    *,
    initialize: bool = True,
) -> dict[str, Any]:
    if initialize:
        init_study_schema(connection)
    study_type = str(protocol.get("study_type") or "synthetic_exploratory")
    if study_type not in STUDY_TYPES:
        raise ValueError("study_type is unsupported")
    research_question = _clean_text(protocol.get("research_question"), limit=4000)
    if not research_question:
        raise ValueError("research_question is required")
    hypothesis = _clean_text(protocol.get("hypothesis"), limit=4000)
    outcome_stage = str(protocol.get("outcome_stage") or "adoption")
    if outcome_stage not in OUTCOME_STAGES:
        raise ValueError("outcome_stage is unsupported")
    simulation_kind = str(protocol.get("simulation_kind") or "single")
    if simulation_kind not in {"single", "journey", "continuous"}:
        raise ValueError("simulation_kind is unsupported")
    cohort_ids = _unique_strings(protocol.get("cohort_ids"))
    if not 1 <= len(cohort_ids) <= 6:
        raise ValueError("Select between 1 and 6 unique Cohorts.")
    raw_scenarios = protocol.get("scenario_refs") or []
    if not isinstance(raw_scenarios, list) or not 1 <= len(raw_scenarios) <= 6:
        raise ValueError("Select between 1 and 6 Scenario versions.")
    scenario_keys: set[tuple[str, str]] = set()
    scenario_refs: list[dict[str, str]] = []
    for item in raw_scenarios:
        if not isinstance(item, dict):
            raise ValueError("scenario_refs must contain objects")
        key = (
            _clean_text(item.get("scenario_id"), limit=120),
            _clean_text(item.get("scenario_version_id"), limit=120),
        )
        if not all(key) or key in scenario_keys:
            raise ValueError("Scenario version selections must be unique and complete.")
        scenario_keys.add(key)
        scenario_refs.append(
            {"scenario_id": key[0], "scenario_version_id": key[1]}
        )
    model_types = _unique_strings(protocol.get("model_types"))
    invalid_models = set(model_types) - MODEL_TYPES
    if invalid_models:
        raise ValueError(f"Unsupported model types: {', '.join(sorted(invalid_models))}")
    model_names = _unique_strings(protocol.get("model_names"))
    if len(model_names) > 2:
        raise ValueError("A Study supports at most 2 installed LLM models.")
    if study_type == "synthetic_exploratory":
        if not model_types:
            raise ValueError("Synthetic studies require at least one model type.")
        if ({"llm", "hybrid"} & set(model_types)) and not model_names:
            raise ValueError("LLM or Hybrid studies require an installed model name.")
        if not ({"llm", "hybrid"} & set(model_types)):
            model_names = []
    else:
        model_types = []
        model_names = []
    sample_size = int(protocol.get("sample_size") or 6)
    repeats = int(protocol.get("repeats") or 1)
    if not 1 <= sample_size <= 12:
        raise ValueError("sample_size must be between 1 and 12")
    if not 1 <= repeats <= 3:
        raise ValueError("repeats must be between 1 and 3")
    continuous = protocol.get("continuous")
    if simulation_kind == "continuous":
        from continuous_simulation import get_continuous_simulation, validate_simulation_as_of

        if (study_type != "synthetic_exploratory" or len(cohort_ids) != 1 or len(scenario_refs) != 1
                or model_types != ["hybrid"] or len(model_names) != 1 or repeats != 1 or not isinstance(continuous, dict)):
            raise ValueError("连续模拟需要一个人群和方案、一个混合模型，以及一个日期。")
        as_of = validate_simulation_as_of(continuous.get("as_of"))
        step = int(continuous.get("step_months", 1))
        if not 0 <= step <= 120:
            raise ValueError("连续模拟步长必须在 0–120 个月之间。")
        timeline_id = continuous.get("timeline_id")
        previous_period_id = None
        if timeline_id:
            timeline = get_continuous_simulation(connection, timeline_id)
            if not timeline or timeline["cohort_id"] != cohort_ids[0] or timeline["sample_size"] != sample_size:
                raise ValueError("继续运行时必须沿用原连续模拟的人群和样本量。")
            latest = timeline.get("latest_period")
            if latest and as_of <= latest["simulation_as_of"]:
                raise ValueError("下一周期日期必须晚于上一周期。")
            previous_period_id = (latest or {}).get("period_id")
        if "previous_period_id" in continuous and continuous["previous_period_id"] != previous_period_id:
            raise ValueError("连续模拟已有新周期，请重新预览再运行。")
        continuous = {"as_of": as_of, "timeline_id": timeline_id, "step_months": step,
                      "previous_period_id": previous_period_id}
    random_seed = _clean_text(protocol.get("random_seed") or "study-seed-v1", limit=160)
    market_as_of = _clean_text(protocol.get("market_as_of"), limit=40) or None
    observed_start = _clean_text(protocol.get("observed_start"), limit=40) or None
    observed_end = _clean_text(protocol.get("observed_end"), limit=40) or None
    if observed_start and observed_end and observed_end < observed_start:
        raise ValueError("observed_end cannot be earlier than observed_start")

    cohorts = [_cohort_record(connection, cohort_id) for cohort_id in cohort_ids]
    scenarios = [
        _scenario_record(connection, item["scenario_id"], item["scenario_version_id"])
        for item in scenario_refs
    ]
    version_specs = (
        ("population_basis", "population_base_version_id", "population base"),
        ("trait_calibration", "trait_calibration_version_id", "trait calibration"),
        ("joint_trait_model", "trait_joint_model_version_id", "joint trait model"),
    )
    warnings: list[str] = []
    for scenario in scenarios:
        applicability = behavior_applicability(scenario["definition"], outcome_stage)
        if applicability == "not_applicable":
            raise ValueError(f"Selected outcome {outcome_stage} is not applicable to Scenario {scenario['name']}.")
        if applicability == "unknown":
            warnings.append(f"Scenario {scenario['name']}: applicability of {outcome_stage} is unknown.")
    compatibility: dict[str, list[str]] = {}
    for group, field, label in version_specs:
        values = sorted(
            {
                value
                for cohort in cohorts
                if (value := _version_value(cohort, group, field))
            }
        )
        compatibility[field] = values
        if len(values) > 1:
            raise ValueError(f"Selected Cohorts do not share one {label} version.")
        if any(not _version_value(cohort, group, field) for cohort in cohorts):
            warnings.append(f"Selected Cohorts do not expose a frozen {label} version.")
    overlap_pairs = []
    for index, left in enumerate(cohorts):
        for right in cohorts[index + 1 :]:
            if _filters_may_overlap(left["filters"], right["filters"]):
                overlap_pairs.append(
                    {
                        "left_cohort_id": left["cohort_id"],
                        "left_name": left["name"],
                        "right_cohort_id": right["cohort_id"],
                        "right_name": right["name"],
                    }
                )
    if overlap_pairs:
        warnings.append(
            "Some Cohorts may overlap. Compare rates, but never sum represented population."
        )

    execution_specs: list[tuple[str, str | None]]
    if study_type == "observed_validation_protocol":
        execution_specs = [("observation_plan", None)]
    else:
        execution_specs = []
        if "rule" in model_types:
            execution_specs.append(("rule", None))
        for model_type in ("llm", "hybrid"):
            if model_type in model_types:
                execution_specs.extend((model_type, name) for name in model_names)
    task_count = len(cohorts) * len(scenarios) * len(execution_specs) * repeats
    if task_count > MAX_STUDY_CELLS:
        raise ValueError(
            f"Study execution is limited to {MAX_STUDY_CELLS} tasks; preview has {task_count}."
        )
    cells = []
    cell_index = 0
    for cohort in cohorts:
        for scenario in scenarios:
            for execution_mode, model_name in execution_specs:
                cell_index += 1
                cells.append(
                    {
                        "cell_index": cell_index,
                        "cohort": cohort,
                        "scenario": scenario,
                        "execution_mode": execution_mode,
                        "model_name": model_name,
                        "sample_size": sample_size,
                        "repeats": repeats,
                        "random_seed": random_seed,
                        "evidence_status": (
                            "planned_observed_outcome"
                            if execution_mode == "observation_plan"
                            else "synthetic_simulation"
                        ),
                    }
                )
    cleaned_protocol = {
        "protocol_version": STUDY_PROTOCOL_VERSION,
        "study_type": study_type,
        "research_question": research_question,
        "hypothesis": hypothesis,
        "outcome_stage": outcome_stage,
        "simulation_kind": simulation_kind,
        "continuous": continuous,
        "use_market_data": bool(protocol.get("use_market_data", True)),
        "market_as_of": market_as_of,
        "primary_metric": _clean_text(
            protocol.get("primary_metric") or "weighted_adoption_probability",
            limit=160,
        ),
        "cohort_ids": cohort_ids,
        "scenario_refs": scenario_refs,
        "model_types": model_types,
        "model_names": model_names,
        "sample_size": sample_size,
        "repeats": repeats,
        "random_seed": random_seed,
        "observed_start": observed_start,
        "observed_end": observed_end,
        "notes": _clean_text(protocol.get("notes"), limit=4000),
        "scientific_boundary": (
            "Synthetic Study results are exploratory predictions and cannot become "
            "observed evidence or calibrate a baseline automatically."
        ),
    }
    return {
        "protocol": cleaned_protocol,
        "cohorts": cohorts,
        "scenarios": scenarios,
        "cells": cells,
        "cell_count": len(cells),
        "task_count": task_count,
        "compatibility": compatibility,
        "overlap": {"may_overlap": bool(overlap_pairs), "pairs": overlap_pairs},
        "warnings": warnings,
    }


def create_study(
    connection: sqlite3.Connection,
    *,
    name: str,
    description: str,
    project_id: str,
    protocol: dict[str, Any],
    commit: bool = True,
) -> dict[str, Any]:
    preview = preview_study_protocol(connection, protocol, initialize=commit)
    now = _now()
    clean_name = _clean_text(name, limit=160)
    if not clean_name:
        raise ValueError("Study name is required.")
    study_id = _stable_id("study", project_id, clean_name, now)
    version_id = _stable_id("studyversion", study_id, 1, preview["protocol"])
    connection.execute(
        """
        INSERT INTO research_studies (
            study_id, project_id, name, description, status,
            current_version_id, created_at, updated_at
        ) VALUES (?, ?, ?, ?, 'draft', ?, ?, ?)
        """,
        (
            study_id,
            _clean_text(project_id or "default", limit=120),
            clean_name,
            _clean_text(description, limit=4000),
            version_id,
            now,
            now,
        ),
    )
    connection.execute(
        """
        INSERT INTO study_versions (
            study_version_id, study_id, version_number, protocol_version,
            study_type, research_question, hypothesis, outcome_stage,
            protocol_json, evidence_status, status, created_at
        ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
        """,
        (
            version_id,
            study_id,
            STUDY_PROTOCOL_VERSION,
            preview["protocol"]["study_type"],
            preview["protocol"]["research_question"],
            preview["protocol"]["hypothesis"],
            preview["protocol"]["outcome_stage"],
            _dump(preview["protocol"]),
            "planned_observed_outcome"
            if preview["protocol"]["study_type"] == "observed_validation_protocol"
            else "synthetic_simulation",
            now,
        ),
    )
    if commit:
        connection.commit()
    return get_study(connection, study_id, initialize=False)


def update_study_draft(
    connection: sqlite3.Connection,
    study_id: str,
    *,
    name: str,
    description: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    study = get_study(connection, study_id)
    if study is None:
        raise ValueError("Study does not exist.")
    version = study["current_version"]
    if study["status"] != "draft" or version["status"] != "draft":
        raise ValueError("Only a draft Study version can be edited.")
    clean_name = _clean_text(name, limit=160)
    if not clean_name:
        raise ValueError("Study name is required.")
    preview = preview_study_protocol(connection, protocol)
    now = _now()
    connection.execute(
        """
        UPDATE research_studies SET name = ?, description = ?, updated_at = ?
        WHERE study_id = ?
        """,
        (
            clean_name,
            _clean_text(description, limit=4000),
            now,
            study_id,
        ),
    )
    connection.execute(
        """
        UPDATE study_versions
        SET study_type = ?, research_question = ?, hypothesis = ?,
            outcome_stage = ?, protocol_json = ?, evidence_status = ?
        WHERE study_version_id = ?
        """,
        (
            preview["protocol"]["study_type"],
            preview["protocol"]["research_question"],
            preview["protocol"]["hypothesis"],
            preview["protocol"]["outcome_stage"],
            _dump(preview["protocol"]),
            "planned_observed_outcome"
            if preview["protocol"]["study_type"] == "observed_validation_protocol"
            else "synthetic_simulation",
            version["study_version_id"],
        ),
    )
    connection.commit()
    return get_study(connection, study_id)


def _insert_confirmed_cells(
    connection: sqlite3.Connection,
    study_version_id: str,
    preview: dict[str, Any],
) -> None:
    created_at = _now()
    if preview["protocol"]["study_type"] == "synthetic_exploratory":
        from population_db import get_cohort, select_representative_agents

        protocol = preview["protocol"]
        for item in preview["cohorts"]:
            cohort_id = item["cohort_id"]
            cohort = get_cohort(connection, cohort_id, refresh=False)
            if cohort is None:
                raise ValueError(f"Cohort does not exist: {cohort_id}")
            for key in ("matched_agents", "total_weight"):
                cohort["result"].setdefault(key, cohort[key])
            samples = {}
            if set(protocol["model_types"]) & {"llm", "hybrid"}:
                prior_sample = None
                if protocol.get("continuous") and protocol["continuous"]["timeline_id"]:
                    from continuous_simulation import get_continuous_simulation

                    timeline = get_continuous_simulation(connection, protocol["continuous"]["timeline_id"])
                    prior_sample = timeline["metadata"].get("study_sample")
                    if prior_sample is None:
                        seed = timeline["roster_seed"]
                        prior_sample = {"seed": seed, "agents": select_representative_agents(
                            cohort, protocol["sample_size"], seed=seed,
                        )}
                for repeat in range(1, protocol["repeats"] + 1):
                    seed = f"{protocol['random_seed']}:{cohort_id}:{repeat}"
                    samples[str(repeat)] = prior_sample or {
                        "seed": seed,
                        "agents": select_representative_agents(cohort, protocol["sample_size"], seed=seed),
                    }
            connection.execute(
                "INSERT INTO study_cohort_inputs VALUES (?, ?, ?, ?)",
                (study_version_id, cohort_id, _dump(cohort), _dump(samples)),
            )
    for cell in preview["cells"]:
        cohort = cell["cohort"]
        scenario = cell["scenario"]
        cell_id = _stable_id(
            "studycell",
            study_version_id,
            cohort["cohort_id"],
            scenario["scenario_version_id"],
            cell["execution_mode"],
            cell["model_name"],
        )
        connection.execute(
            """
            INSERT INTO study_cells (
                study_cell_id, study_version_id, cell_index, cohort_id,
                cohort_name, cohort_snapshot_json, scenario_id,
                scenario_version_id, scenario_name, scenario_snapshot_json,
                execution_mode, model_name, sample_size, repeats, random_seed,
                evidence_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cell_id,
                study_version_id,
                cell["cell_index"],
                cohort["cohort_id"],
                cohort["name"],
                _dump(cohort),
                scenario["scenario_id"],
                scenario["scenario_version_id"],
                scenario["name"],
                _dump(scenario),
                cell["execution_mode"],
                cell["model_name"],
                cell["sample_size"],
                cell["repeats"],
                cell["random_seed"],
                cell["evidence_status"],
                created_at,
            ),
        )


def confirm_study(
    connection: sqlite3.Connection, study_id: str, *, commit: bool = True
) -> dict[str, Any]:
    study = get_study(connection, study_id, initialize=commit)
    if study is None:
        raise ValueError("Study does not exist.")
    version = study["current_version"]
    if study["status"] != "draft" or version["status"] != "draft":
        raise ValueError("Only a draft Study can be confirmed.")
    preview = preview_study_protocol(connection, version["protocol"], initialize=False)
    _insert_confirmed_cells(connection, version["study_version_id"], preview)
    now = _now()
    connection.execute(
        """
        UPDATE study_versions SET status = 'confirmed', confirmed_at = ?
        WHERE study_version_id = ?
        """,
        (now, version["study_version_id"]),
    )
    connection.execute(
        """
        UPDATE research_studies SET status = 'confirmed', updated_at = ?
        WHERE study_id = ?
        """,
        (now, study_id),
    )
    if commit:
        connection.commit()
    return get_study(connection, study_id, initialize=False)


def revise_study(connection: sqlite3.Connection, study_id: str) -> dict[str, Any]:
    study = get_study(connection, study_id)
    if study is None:
        raise ValueError("Study does not exist.")
    if study["status"] != "confirmed":
        raise ValueError("Only a confirmed Study can create a revision.")
    latest = study["current_version"]
    version_number = int(latest["version_number"]) + 1
    version_id = _stable_id(
        "studyversion", study_id, version_number, latest["protocol"], _now()
    )
    now = _now()
    connection.execute(
        """
        INSERT INTO study_versions (
            study_version_id, study_id, version_number, protocol_version,
            study_type, research_question, hypothesis, outcome_stage,
            protocol_json, evidence_status, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
        """,
        (
            version_id,
            study_id,
            version_number,
            STUDY_PROTOCOL_VERSION,
            latest["study_type"],
            latest["research_question"],
            latest["hypothesis"],
            latest["outcome_stage"],
            _dump(latest["protocol"]),
            latest["evidence_status"],
            now,
        ),
    )
    connection.execute(
        """
        UPDATE research_studies
        SET status = 'draft', current_version_id = ?, updated_at = ?
        WHERE study_id = ?
        """,
        (version_id, now, study_id),
    )
    connection.commit()
    return get_study(connection, study_id)


def _serialize_cell(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "study_cell_id": row["study_cell_id"],
        "study_version_id": row["study_version_id"],
        "cell_index": int(row["cell_index"]),
        "cohort_id": row["cohort_id"],
        "cohort_name": row["cohort_name"],
        "cohort_snapshot": _load(row["cohort_snapshot_json"], {}),
        "scenario_id": row["scenario_id"],
        "scenario_version_id": row["scenario_version_id"],
        "scenario_name": row["scenario_name"],
        "scenario_snapshot": _load(row["scenario_snapshot_json"], {}),
        "execution_mode": row["execution_mode"],
        "model_name": row["model_name"],
        "sample_size": int(row["sample_size"]),
        "repeats": int(row["repeats"]),
        "random_seed": row["random_seed"],
        "evidence_status": row["evidence_status"],
        "created_at": row["created_at"],
    }


def _serialize_version(
    connection: sqlite3.Connection, row: sqlite3.Row, *, include_cells: bool
) -> dict[str, Any]:
    payload = {
        "study_version_id": row["study_version_id"],
        "study_id": row["study_id"],
        "version_number": int(row["version_number"]),
        "protocol_version": row["protocol_version"],
        "study_type": row["study_type"],
        "research_question": row["research_question"],
        "hypothesis": row["hypothesis"],
        "outcome_stage": row["outcome_stage"],
        "protocol": _load(row["protocol_json"], {}),
        "evidence_status": row["evidence_status"],
        "status": row["status"],
        "created_at": row["created_at"],
        "confirmed_at": row["confirmed_at"],
    }
    if include_cells:
        rows = connection.execute(
            """
            SELECT * FROM study_cells WHERE study_version_id = ?
            ORDER BY cell_index
            """,
            (row["study_version_id"],),
        ).fetchall()
        payload["cells"] = [_serialize_cell(item) for item in rows]
    return payload


def get_study(
    connection: sqlite3.Connection, study_id: str, *, initialize: bool = True
) -> dict[str, Any] | None:
    if initialize:
        init_study_schema(connection)
    row = connection.execute(
        "SELECT * FROM research_studies WHERE study_id = ?", (study_id,)
    ).fetchone()
    if row is None:
        return None
    version_rows = connection.execute(
        """
        SELECT * FROM study_versions WHERE study_id = ?
        ORDER BY version_number DESC
        """,
        (study_id,),
    ).fetchall()
    versions = [
        _serialize_version(
            connection,
            item,
            include_cells=item["study_version_id"] == row["current_version_id"],
        )
        for item in version_rows
    ]
    run_rows = connection.execute(
        """
        SELECT study_run_id, status, total_tasks, completed_tasks, failed_tasks,
               created_at, completed_at
        FROM study_runs WHERE study_id = ? ORDER BY created_at DESC
        """,
        (study_id,),
    ).fetchall()
    links = connection.execute(
        """
        SELECT * FROM study_evaluation_links
        WHERE study_id = ? ORDER BY created_at DESC
        """,
        (study_id,),
    ).fetchall()
    return {
        "study_id": row["study_id"],
        "project_id": row["project_id"],
        "name": row["name"],
        "description": row["description"],
        "status": row["status"],
        "current_version_id": row["current_version_id"],
        "current_version": next(
            item for item in versions if item["study_version_id"] == row["current_version_id"]
        ),
        "versions": versions,
        "runs": [dict(item) for item in run_rows],
        "evaluation_links": [dict(item) for item in links],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "archived_at": row["archived_at"],
    }


def list_studies(connection: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    init_study_schema(connection)
    rows = connection.execute(
        """
        SELECT s.*, v.version_number, v.study_type, v.research_question,
               v.outcome_stage, v.evidence_status,
               (SELECT COUNT(*) FROM study_cells c
                WHERE c.study_version_id = s.current_version_id) AS cell_count,
               (SELECT COUNT(*) FROM study_runs r
                WHERE r.study_id = s.study_id) AS run_count
        FROM research_studies s
        JOIN study_versions v ON v.study_version_id = s.current_version_id
        WHERE s.status != 'archived'
        ORDER BY s.updated_at DESC LIMIT ?
        """,
        (min(max(int(limit), 1), 100),),
    ).fetchall()
    return [dict(row) for row in rows]


def study_options(connection: sqlite3.Connection) -> dict[str, Any]:
    init_study_schema(connection)
    cohorts = [
        {
            "cohort_id": row["cohort_id"],
            "name": row["name"],
            "matched_agents": int(row["matched_agents"]),
            "total_weight": float(row["total_weight"]),
        }
        for row in connection.execute(
            """
            SELECT cohort_id, name, matched_agents, total_weight
            FROM cohorts WHERE matched_agents > 0
            ORDER BY created_at DESC LIMIT 100
            """
        ).fetchall()
    ]
    scenarios = [
        {
            "scenario_id": row["scenario_id"],
            "scenario_version_id": row["scenario_version_id"],
            "name": row["name"],
            "version_number": int(row["version_number"]),
            "raw_text": row["raw_text"],
        }
        for row in connection.execute(
            """
            SELECT s.scenario_id, s.name, v.scenario_version_id,
                   v.version_number, v.raw_text
            FROM scenarios s
            JOIN scenario_versions v ON v.scenario_id = s.scenario_id
            WHERE s.status = 'confirmed'
            ORDER BY s.updated_at DESC, v.version_number DESC
            """
        ).fetchall()
    ]
    return {
        "cohorts": cohorts,
        "scenarios": scenarios,
        "limits": {
            "cohorts": 6,
            "scenarios": 6,
            "models": 2,
            "sample_size": 12,
            "repeats": 3,
            "tasks": MAX_STUDY_CELLS,
        },
        "evaluation_counts": {
            "datasets": int(
                connection.execute("SELECT COUNT(*) FROM evaluation_datasets").fetchone()[0]
            ),
            "cases": int(
                connection.execute("SELECT COUNT(*) FROM evaluation_cases").fetchone()[0]
            ),
            "runs": int(
                connection.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0]
            ),
        },
    }


def create_study_run(
    connection: sqlite3.Connection, study_id: str, *, commit: bool = True
) -> dict[str, Any]:
    study = get_study(connection, study_id, initialize=commit)
    if study is None:
        raise ValueError("Study does not exist.")
    version = study["current_version"]
    if study["status"] != "confirmed" or version["status"] != "confirmed":
        raise ValueError("Only a confirmed Study can run.")
    if version["study_type"] != "synthetic_exploratory":
        raise ValueError("Observed validation protocols cannot execute synthetic predictions.")
    cells = version.get("cells") or []
    if not cells:
        raise ValueError("Confirmed Study has no executable cells.")
    created_at = _now()
    run_id = _stable_id("studyrun", study_id, version["study_version_id"], created_at)
    total_tasks = sum(int(cell["repeats"]) for cell in cells)
    connection.execute(
        """
        INSERT INTO study_runs (
            study_run_id, study_id, study_version_id, status, total_tasks,
            summary_json, error_message, created_at
        ) VALUES (?, ?, ?, 'queued', ?, '{}', '', ?)
        """,
        (run_id, study_id, version["study_version_id"], total_tasks, created_at),
    )
    for cell in cells:
        for repeat_index in range(1, int(cell["repeats"]) + 1):
            run_cell_id = _stable_id(
                "studyruncell", run_id, cell["study_cell_id"], repeat_index
            )
            connection.execute(
                """
                INSERT INTO study_run_cells (
                    study_run_cell_id, study_run_id, study_cell_id,
                    repeat_index, status, result_json, error_message, created_at
                ) VALUES (?, ?, ?, ?, 'queued', '{}', '', ?)
                """,
                (run_cell_id, run_id, cell["study_cell_id"], repeat_index, created_at),
            )
    if commit:
        connection.commit()
    return get_study_run(connection, run_id, initialize=False)


def mark_study_run_running(connection: sqlite3.Connection, study_run_id: str) -> None:
    connection.execute(
        """
        UPDATE study_runs SET status = 'running', started_at = COALESCE(started_at, ?),
            completed_at = NULL, error_message = ''
        WHERE study_run_id = ?
        """,
        (_now(), study_run_id),
    )
    connection.commit()


def pending_study_run_cells(
    connection: sqlite3.Connection, study_run_id: str
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT rc.*, c.*, v.outcome_stage, v.study_type, v.protocol_json,
               inputs.cohort_json, inputs.samples_json
        FROM study_run_cells rc
        JOIN study_cells c ON c.study_cell_id = rc.study_cell_id
        JOIN study_versions v ON v.study_version_id = c.study_version_id
        LEFT JOIN study_cohort_inputs inputs ON inputs.study_version_id = c.study_version_id
            AND inputs.cohort_id = c.cohort_id
        WHERE rc.study_run_id = ? AND rc.status != 'completed'
        ORDER BY c.cell_index, rc.repeat_index
        """,
        (study_run_id,),
    ).fetchall()
    return [
        {
            **_serialize_cell(row),
            "study_run_cell_id": row["study_run_cell_id"],
            "study_run_id": row["study_run_id"],
            "repeat_index": int(row["repeat_index"]),
            "run_cell_status": row["status"],
            "outcome_stage": row["outcome_stage"],
            "study_type": row["study_type"],
            "simulation_kind": _load(row["protocol_json"], {}).get("simulation_kind", "single"),
            "continuous": _load(row["protocol_json"], {}).get("continuous"),
            "market_as_of": _load(row["protocol_json"], {}).get("market_as_of"),
            "use_market_data": _load(row["protocol_json"], {}).get("use_market_data", True),
            "frozen_cohort": _load(row["cohort_json"], None),
            "frozen_sample": _load(row["samples_json"], {}).get(str(row["repeat_index"])),
        }
        for row in rows
    ]


def mark_study_run_cell_running(
    connection: sqlite3.Connection, study_run_cell_id: str
) -> None:
    connection.execute(
        """
        UPDATE study_run_cells
        SET status = 'running', started_at = ?, completed_at = NULL,
            error_message = ''
        WHERE study_run_cell_id = ?
        """,
        (_now(), study_run_cell_id),
    )
    connection.commit()


def save_study_run_cell_result(
    connection: sqlite3.Connection,
    study_run_cell_id: str,
    *,
    simulation_id: str | None,
    llm_run_id: str | None,
    result: dict[str, Any],
) -> None:
    connection.execute(
        """
        UPDATE study_run_cells
        SET status = 'completed', simulation_id = ?, llm_run_id = ?,
            result_json = ?, error_message = '', completed_at = ?
        WHERE study_run_cell_id = ?
        """,
        (simulation_id, llm_run_id, _dump(result), _now(), study_run_cell_id),
    )
    connection.commit()


def fail_study_run_cell(
    connection: sqlite3.Connection, study_run_cell_id: str, error_message: str
) -> None:
    connection.execute(
        """
        UPDATE study_run_cells
        SET status = 'failed', error_message = ?, completed_at = ?
        WHERE study_run_cell_id = ?
        """,
        (_clean_text(error_message, limit=1000), _now(), study_run_cell_id),
    )
    connection.commit()


def complete_study_run(connection: sqlite3.Connection, study_run_id: str) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT rc.status, rc.result_json, c.execution_mode, c.model_name,
               c.evidence_status
        FROM study_run_cells rc
        JOIN study_cells c ON c.study_cell_id = rc.study_cell_id
        WHERE rc.study_run_id = ?
        """,
        (study_run_id,),
    ).fetchall()
    completed = [row for row in rows if row["status"] == "completed"]
    failed = [row for row in rows if row["status"] == "failed"]
    probabilities: dict[str, list[float]] = {}
    for row in completed:
        result = _load(row["result_json"], {})
        probability = valid_probability(result.get("primary_probability"))
        if probability is not None:
            label = row["execution_mode"]
            if row["model_name"]:
                label += f":{row['model_name']}"
            probabilities.setdefault(label, []).append(float(probability))
    summary = {
        "scope": "synthetic_exploratory_not_observed_validation",
        "task_count": len(rows),
        "completed_tasks": len(completed),
        "failed_tasks": len(failed),
        "model_summaries": [
            {
                "execution": label,
                "samples": len(values),
                "mean_primary_probability": round(sum(values) / len(values), 4),
                "minimum_primary_probability": round(min(values), 4),
                "maximum_primary_probability": round(max(values), 4),
            }
            for label, values in sorted(probabilities.items())
            if values
        ],
        "scientific_boundary": (
            "Study outputs are simulated predictions. Observed outcomes must enter "
            "the Evaluation Harness through an explicit source-backed import."
        ),
    }
    status = "completed" if not failed else "partial_failed" if completed else "failed"
    connection.execute(
        """
        UPDATE study_runs
        SET status = ?, completed_tasks = ?, failed_tasks = ?, summary_json = ?,
            completed_at = ?, error_message = ?
        WHERE study_run_id = ?
        """,
        (
            status,
            len(completed),
            len(failed),
            _dump(summary),
            _now(),
            "" if not failed else f"{len(failed)} Study tasks failed.",
            study_run_id,
        ),
    )
    connection.commit()
    return get_study_run(connection, study_run_id)


def get_study_run(
    connection: sqlite3.Connection, study_run_id: str, *, initialize: bool = True
) -> dict[str, Any] | None:
    if initialize:
        init_study_schema(connection)
    row = connection.execute(
        "SELECT * FROM study_runs WHERE study_run_id = ?", (study_run_id,)
    ).fetchone()
    if row is None:
        return None
    cells = connection.execute(
        """
        SELECT rc.*, c.cell_index, c.cohort_id, c.cohort_name,
               c.scenario_id, c.scenario_version_id, c.scenario_name,
               c.execution_mode, c.model_name, c.sample_size, c.evidence_status
        FROM study_run_cells rc
        JOIN study_cells c ON c.study_cell_id = rc.study_cell_id
        WHERE rc.study_run_id = ?
        ORDER BY c.cell_index, rc.repeat_index
        """,
        (study_run_id,),
    ).fetchall()
    task_results = [{**dict(item), "result": _load(item["result_json"], {})} for item in cells]
    frozen_cells = [_serialize_cell(item) for item in connection.execute(
        "SELECT * FROM study_cells WHERE study_version_id = ? ORDER BY cell_index",
        (row["study_version_id"],),
    ).fetchall()]
    version = connection.execute("SELECT outcome_stage FROM study_versions WHERE study_version_id = ?",
                                 (row["study_version_id"],)).fetchone()
    return {
        "comparison": build_comparison(frozen_cells, task_results, version["outcome_stage"]),
        "study_run_id": row["study_run_id"],
        "study_id": row["study_id"],
        "study_version_id": row["study_version_id"],
        "status": row["status"],
        "total_tasks": int(row["total_tasks"]),
        "completed_tasks": int(row["completed_tasks"]),
        "failed_tasks": int(row["failed_tasks"]),
        "summary": _load(row["summary_json"], {}),
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
        "cells": [
            {
                **dict(item),
                "result": _load(item["result_json"], {}),
            }
            for item in cells
        ],
    }


def link_study_evaluation(
    connection: sqlite3.Connection,
    study_id: str,
    *,
    dataset_id: str,
    evaluation_run_id: str | None,
    note: str,
) -> dict[str, Any]:
    study = get_study(connection, study_id)
    if study is None:
        raise ValueError("Study does not exist.")
    dataset = connection.execute(
        "SELECT dataset_id FROM evaluation_datasets WHERE dataset_id = ?", (dataset_id,)
    ).fetchone()
    if dataset is None:
        raise ValueError("Evaluation dataset does not exist.")
    if evaluation_run_id:
        run = connection.execute(
            """
            SELECT evaluation_run_id FROM evaluation_runs
            WHERE evaluation_run_id = ? AND dataset_id = ?
            """,
            (evaluation_run_id, dataset_id),
        ).fetchone()
        if run is None:
            raise ValueError("Evaluation run does not belong to this dataset.")
    version_id = study["current_version_id"]
    link_id = _stable_id(
        "studyeval", study_id, version_id, dataset_id, evaluation_run_id or "dataset"
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO study_evaluation_links (
            study_evaluation_link_id, study_id, study_version_id, dataset_id,
            evaluation_run_id, note, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            link_id,
            study_id,
            version_id,
            dataset_id,
            evaluation_run_id,
            _clean_text(note, limit=4000),
            _now(),
        ),
    )
    connection.commit()
    row = connection.execute(
        "SELECT * FROM study_evaluation_links WHERE study_evaluation_link_id = ?",
        (link_id,),
    ).fetchone()
    return dict(row)


def export_study_package(
    connection: sqlite3.Connection, study_id: str, *, study_run_id: str | None = None
) -> dict[str, Any]:
    study = get_study(connection, study_id)
    if study is None:
        raise ValueError("Study does not exist.")
    if study_run_id is None:
        runs = [
            get_study_run(connection, row["study_run_id"], initialize=False)
            for row in connection.execute(
                "SELECT study_run_id FROM study_runs WHERE study_id = ? ORDER BY created_at",
                (study_id,),
            ).fetchall()
        ]
    else:
        run = get_study_run(connection, study_run_id, initialize=False)
        if run is None or run["study_id"] != study_id:
            raise ValueError("Study run does not belong to this Study.")
        version = connection.execute(
            "SELECT * FROM study_versions WHERE study_version_id = ?",
            (run["study_version_id"],),
        ).fetchone()
        study = {**study, "current_version_id": run["study_version_id"],
                 "current_version": _serialize_version(connection, version, include_cells=True)}
        runs = [run]
    return {
        "export_version": "study_export_v1",
        "exported_at": _now(),
        "study": study,
        "run_details": runs,
        "scientific_boundary": (
            "Synthetic results are exploratory and are not observed outcomes. "
            "Evaluation links are explicit and never created by Study execution."
        ),
    }
