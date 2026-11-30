"""Research operations shared by the manual API and the research Agent."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from typing import Any, Awaitable, Callable

from population_db import (
    compact_filters,
    ensure_cohort_sampling_pool,
    get_cohort,
    init_database,
    query_cohort,
    save_cohort,
    select_representative_agents,
)
from scenario_builder import create_scenario
from study_builder import (
    confirm_study,
    create_study,
    create_study_run,
    export_study_package,
    get_study_run,
    preview_study_protocol,
)
from study_report import render_study_report
from virtual_human_runtime import (
    activate_profiles,
    create_interview_session,
    get_interview_session,
    get_profile,
    interview_context,
    list_profiles,
    persist_interview_turn,
)


def open_research_database(connect: Callable[[], sqlite3.Connection]):
    connection = connect()
    try:
        init_database(connection)
    except Exception:
        connection.close()
        raise
    return closing(connection)


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _init_operations(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS research_tool_operations (
            kind TEXT NOT NULL,
            operation_id TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            result_json TEXT NOT NULL,
            PRIMARY KEY (kind, operation_id)
        )
        """
    )


def _previous_operation(connection, kind, operation_id, fingerprint):
    row = connection.execute(
        "SELECT fingerprint, result_json FROM research_tool_operations WHERE kind = ? AND operation_id = ?",
        (kind, operation_id),
    ).fetchone()
    if row is None:
        return None
    if row["fingerprint"] != fingerprint:
        raise ValueError("Operation ID has already been used with different inputs.")
    return json.loads(row["result_json"])


def _operation(connection, kind, operation_id, payload, write):
    if not operation_id.strip() or len(operation_id) > 200:
        raise ValueError("Operation ID must contain between 1 and 200 characters.")
    fingerprint = _fingerprint(payload)
    _init_operations(connection)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        previous = _previous_operation(connection, kind, operation_id, fingerprint)
        if previous is not None:
            return previous
        result = write()
        connection.execute(
            "INSERT INTO research_tool_operations VALUES (?, ?, ?, ?)",
            (kind, operation_id, fingerprint, json.dumps(result, ensure_ascii=False)),
        )
        return result


def read_research_cohort(connection: sqlite3.Connection, cohort_id: str) -> dict[str, Any]:
    cohort = get_cohort(connection, cohort_id, refresh=False)
    if cohort is None:
        raise ValueError(f"Cohort does not exist: {cohort_id}")
    if cohort["matched_agents"] <= 0 or cohort["total_weight"] <= 0:
        raise ValueError(f"Cohort is empty: {cohort_id}")
    return cohort


def describe_research_cohort(connection: sqlite3.Connection, cohort_id: str) -> dict[str, Any]:
    cohort = read_research_cohort(connection, cohort_id)
    return {**{key: cohort[key] for key in ("cohort_id", "name", "matched_agents", "total_weight", "filters")},
            "input_hash": _fingerprint(cohort["result"])}


class ResearchInputsChanged(ValueError):
    """The current inputs no longer match the approved preview."""


def _audience_result_hash(result: dict) -> str:
    normalized = {**result}
    # Schema initialization can restamp these catalog entries without changing their values.
    for key in ("city_tier_adjustments", "trait_sources", "region_adjustments"):
        if key in normalized:
            normalized[key] = [{k: v for k, v in row.items() if k != "updated_at"}
                               for row in normalized[key]]
    return _fingerprint(normalized)


def preview_research_audience(connection: sqlite3.Connection, filters: dict) -> dict:
    result = query_cohort(connection, filters)
    return {"filters": filters, "matched_agents": result["matched_agents"],
            "total_weight": result["total_weight"], "input_hash": _audience_result_hash(result)}


def save_research_audience(connection: sqlite3.Connection, *, preview: dict, operation_id: str) -> dict:
    filters = preview["filters"]

    def confirm():
        result = query_cohort(connection, filters)
        if not result["matched_agents"] or _audience_result_hash(result) != preview["input_hash"]:
            raise ResearchInputsChanged("人口查询结果已变化，请重新核对目标人群。")
        for row in connection.execute(
            "SELECT cohort_id, filters_json, result_json FROM cohorts WHERE matched_agents=? AND total_weight=?",
            (result["matched_agents"], result["total_weight"]),
        ):
            if (json.loads(row["filters_json"]) == compact_filters(filters)
                    and _audience_result_hash(json.loads(row["result_json"])) == preview["input_hash"]):
                return {"cohort_id": row["cohort_id"]}
        places = [filters[key] for key in ("province", "city", "county") if filters.get(key)]
        name = " / ".join([*dict.fromkeys(places), filters.get("age_group", "")]).strip(" /") or "全国人群"
        record = save_cohort(connection, name, "由产品研究确认", filters, result, commit=False)
        return {"cohort_id": record["cohort_id"]}

    record = _operation(connection, "audience", operation_id, preview, confirm)
    return describe_research_cohort(connection, record["cohort_id"])


def research_participants(
    connection: sqlite3.Connection, *, cohort_id: str, research_id: str, count: int = 2,
) -> list[dict[str, Any]]:
    if not 1 <= count <= 12:
        raise ValueError("Select between 1 and 12 research participants.")
    cohort = read_research_cohort(connection, cohort_id)
    project_id = "research-" + _fingerprint({"research_id": research_id, "cohort_id": cohort_id})[:32]
    profiles = list_profiles(connection, project_id=project_id)
    if not profiles:
        cohort = ensure_cohort_sampling_pool(connection, cohort)
        sample = select_representative_agents(cohort, count, seed=project_id)
        if not sample:
            raise ValueError(f"No eligible participants in Cohort: {cohort_id}")
        profiles = activate_profiles(connection, cohort_id=cohort_id, agents=sample, project_id=project_id)
    return profiles[:count]


def start_research_interview(
    connection: sqlite3.Connection, *, cohort_id: str, profile_id: str, operation_id: str,
    title: str, model_name: str, scenario_id: str | None = None,
) -> dict[str, Any]:
    read_research_cohort(connection, cohort_id)
    profile = get_profile(connection, profile_id)
    if not profile or profile["status"] != "active" or profile["cohort_id"] != cohort_id:
        raise ValueError("The interview participant must be active and belong to the selected Cohort.")
    fields = {"profile_id": profile_id, "title": title, "model_name": model_name,
              "project_id": profile["project_id"], "scenario_id": scenario_id}

    def create():
        session = create_interview_session(connection, **fields, commit=False)
        return {"session_id": session["session_id"]}

    record = _operation(connection, "interview-session", operation_id,
                        {"cohort_id": cohort_id, **fields}, create)
    session = get_interview_session(connection, record["session_id"])
    if session is None:
        raise ValueError("The recorded interview session has been deleted.")
    return session


async def run_interview_turn(
    connect: Callable[[], sqlite3.Connection],
    generate_answer: Callable[..., Awaitable],
    *,
    session_id: str,
    question: str,
    scenario: str | None,
    model_name: str,
    operation_id: str | None = None,
) -> dict[str, Any]:
    fields = {"session_id": session_id, "question": question, "scenario": scenario,
              "model_name": model_name}
    with open_research_database(connect) as connection:
        if operation_id is not None:
            _init_operations(connection)
            previous = _previous_operation(connection, "interview-turn", operation_id, _fingerprint(fields))
            if previous is not None:
                return previous
        context = interview_context(connection, session_id, question)
    validated, source, _ = await generate_answer(model_name, context, question, scenario)
    with open_research_database(connect) as connection:
        def write(*, commit):
            persisted = persist_interview_turn(
                connection, session_id=session_id, question=question, validated_output=validated,
                model_name=model_name if source.startswith("ollama") else source,
                commit=commit,
            )
            return {**persisted, "validated_output": validated}

        if operation_id is None:
            return write(commit=True)

        def record_turn():
            result = write(commit=False)
            agent = result["agent_message"]
            return {
                "session_id": session_id, "message_id": agent["message_id"],
                "question": question, "answer": agent["content"], "model_name": agent["model_name"],
            }

        return _operation(connection, "interview-turn", operation_id, fields, record_turn)


def save_research_scenario(
    connection: sqlite3.Connection, *, operation_id: str, name: str, raw_text: str,
    definition: dict[str, Any], parser_source: str, parser_model: str | None = None,
) -> dict[str, str]:
    fields = {"name": name, "raw_text": raw_text, "definition": definition,
              "parser_source": parser_source, "parser_model": parser_model}

    def create():
        scenario = create_scenario(connection, **fields, status="confirmed", commit=False)
        return {"scenario_id": scenario["scenario_id"],
                "scenario_version_id": scenario["current_version_id"]}

    stable_definition = {**definition}
    if isinstance(definition.get("provenance"), dict):
        stable_definition["provenance"] = {
            key: value for key, value in definition["provenance"].items() if key != "parsed_at"
        }
    return _operation(connection, "scenario", operation_id,
                      {**fields, "definition": stable_definition}, create)


def preview_research_study(connection: sqlite3.Connection, protocol: dict[str, Any]) -> dict[str, Any]:
    return preview_study_protocol(connection, protocol, initialize=False)


def research_input_fingerprint(preview: dict[str, Any]) -> str:
    return _fingerprint({"cohorts": preview["cohorts"], "scenarios": preview["scenarios"]})


def submit_research_study(
    connection: sqlite3.Connection, *, operation_id: str, name: str,
    protocol: dict[str, Any], input_fingerprint: str | None = None,
    scenario_drafts: list[dict[str, Any]] | None = None,
    expected_cohorts: list[dict[str, Any]] | None = None,
    research_evidence: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Save an approved protocol, its frozen cells and its run atomically."""
    if research_evidence:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS research_study_evidence (
                study_run_id TEXT PRIMARY KEY REFERENCES study_runs(study_run_id),
                evidence_json TEXT NOT NULL
            )
        """)

    def submit():
        final_protocol = protocol
        if scenario_drafts:
            refs = []
            for fields in scenario_drafts:
                scenario = create_scenario(connection, **fields, status="confirmed", commit=False)
                refs.append({"scenario_id": scenario["scenario_id"],
                             "scenario_version_id": scenario["current_version_id"]})
            final_protocol = {**protocol, "scenario_refs": refs}
        if input_fingerprint is not None:
            preview = preview_research_study(connection, final_protocol)
            if research_input_fingerprint(preview) != input_fingerprint:
                raise ResearchInputsChanged("人群或场景已变更，请重新确认研究预览。")
        if expected_cohorts is not None:
            for expected in expected_cohorts:
                current = describe_research_cohort(connection, expected["cohort_id"])
                if any(current.get(key) != value for key, value in expected.items()):
                    raise ResearchInputsChanged("人群已变更，请重新确认研究预览。")
        study = create_study(
            connection, name=name, description="研究 Agent 提议的合成研究",
            project_id="default", protocol=final_protocol, commit=False,
        )
        study_id = study["study_id"]
        confirm_study(connection, study_id, commit=False)
        run = create_study_run(connection, study_id, commit=False)
        if research_evidence:
            connection.execute("INSERT INTO research_study_evidence VALUES (?, ?)",
                               (run["study_run_id"], json.dumps(research_evidence, ensure_ascii=False)))
        return {"study_id": study_id, "study_run_id": run["study_run_id"],
                "study_version_id": run["study_version_id"]}

    inputs = {
        "name": name, "protocol": protocol, "input_fingerprint": input_fingerprint,
        "scenario_drafts": scenario_drafts, "expected_cohorts": expected_cohorts,
    }
    if research_evidence:
        inputs["research_evidence"] = research_evidence
    return _operation(connection, "study", operation_id, inputs, submit)


def read_research_run(connection: sqlite3.Connection, study_run_id: str) -> dict[str, Any] | None:
    run = get_study_run(connection, study_run_id)
    has_evidence = connection.execute("SELECT 1 FROM sqlite_master WHERE name='research_study_evidence'").fetchone()
    if run and has_evidence:
        row = connection.execute("SELECT evidence_json FROM research_study_evidence WHERE study_run_id=?",
                                 (study_run_id,)).fetchone()
        if row:
            run["research_evidence"] = json.loads(row["evidence_json"])
    return run


def research_report(
    connection: sqlite3.Connection, study_id: str, *, study_run_id: str | None = None,
    research_context: dict[str, Any] | None = None,
) -> str:
    package = export_study_package(connection, study_id, study_run_id=study_run_id)
    return render_study_report(package, research_context=research_context)
