import asyncio
import hashlib
import json
import re
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from baseline_model import (
    list_baseline_models,
    list_baseline_observations,
)
from behavior_journey import (
    CORE_STAGES,
    STAGE_LABELS,
    apply_journey_residuals,
    get_behavior_journey,
    list_stage_feedback,
    save_behavior_journey,
    save_journey_llm_run,
    save_stage_feedback,
)
from continuous_simulation import (
    apply_memory_to_agent_inputs,
    archive_continuous_simulation,
    continuous_timeline,
    continuous_roster_seed,
    create_continuous_simulation,
    get_continuous_simulation,
    latest_persona_states,
    list_continuous_simulations,
    new_continuous_simulation_id,
    save_continuous_comparison_analysis,
    save_continuous_period,
)
from conversation_quality import (
    CONVERSATION_QUALITY_SUITE_VERSION,
    CONVERSATION_QUALITY_THRESHOLDS,
    HUMAN_REVIEW_ISSUE_TAGS,
    HUMAN_REVIEW_NOTE_VERSION,
    HUMAN_REVIEW_RUBRIC,
    HUMAN_REVIEW_RUBRIC_VERSION,
    complete_conversation_quality_run,
    create_conversation_quality_run,
    fail_conversation_quality_run,
    get_conversation_quality_review_queue,
    get_conversation_quality_run,
    list_conversation_quality_runs,
    list_standard_conversation_cases,
    mark_conversation_quality_running,
    save_conversation_quality_rating,
    save_conversation_quality_result,
)
from evaluation_harness import (
    DEFAULT_SEGMENT_FIELDS,
    EvaluationImportError,
    evaluation_csv_template,
    get_evaluation_dataset,
    get_evaluation_run,
    import_evaluation_dataset,
    list_evaluation_datasets,
    list_evaluation_runs,
    run_evaluation,
)
from evidence_calibration import (
    create_observed_source,
    evidence_summary,
    get_calibration_candidate,
    list_calibration_candidates,
    list_evidence_sources,
    review_calibration_candidate,
    submit_calibration_candidate,
)
from market_data import (
    WORLD_BANK_DATA360_API_BASE,
    WORLD_BANK_INDICATORS,
    WORLD_BANK_SOURCE_ID,
    MarketDataValidationError,
    create_market_indicator,
    create_market_source,
    get_market_context,
    import_market_snapshots,
    list_market_indicators,
    list_market_snapshots,
    list_market_sources,
    resolve_market_context,
    world_bank_records_from_payloads,
)
from model_benchmark import (
    complete_model_benchmark_run,
    create_model_benchmark_run,
    fail_model_benchmark_run,
    get_model_benchmark_run,
    list_model_benchmark_runs,
    mark_model_benchmark_running,
    save_model_benchmark_result,
)
from observed_validation import (
    import_cofinfad_90_day_activity,
    import_findex_china_reference,
    list_observed_dataset_provenance,
    list_observed_reference_sources,
)
from study_builder import (
    complete_study_run,
    confirm_study,
    create_study,
    create_study_run,
    export_study_package,
    fail_study_run_cell,
    get_study,
    get_study_run,
    link_study_evaluation,
    list_studies,
    mark_study_run_cell_running,
    mark_study_run_running,
    pending_study_run_cells,
    revise_study,
    save_study_run_cell_result,
    study_options,
    update_study_draft,
)
from population_db import (
    DATABASE_FILE,
    LLM_RESIDUAL_BLEND_VERSION,
    add_cohort_to_comparison,
    analyze_scenario_text,
    build_reason_quality_requirements,
    build_trait_interpretations,
    build_population_context,
    build_agent_journey_inputs,
    build_agent_simulation_inputs,
    build_agent_detail,
    build_sampling_diagnostics,
    classify_adoption_probability,
    detect_reason_trait_direction_warnings,
    generate_report,
    generate_comparison_report,
    get_factor_graph,
    get_city_tier_adjustments,
    get_connection,
    get_cohort,
    get_cohort_comparison,
    get_cohort_options,
    get_database_summary,
    ensure_cohort_sampling_pool,
    get_latest_calibration_version,
    get_llm_agent_simulation,
    get_location_options,
    get_region_adjustments,
    get_trait_calibration_overview,
    get_trait_sources,
    init_database,
    get_report,
    get_simulation,
    list_cohort_comparisons,
    list_cohorts,
    list_calibration_feedback,
    list_comparison_cohorts,
    list_reports,
    list_simulations,
    llm_stance_from_adjustment,
    normalize_llm_decision_record,
    normalize_llm_adjustment_level,
    query_cohort,
    remove_cohort_from_comparison,
    refresh_cohort_comparison,
    run_cohort_comparison,
    run_cohort_simulation,
    select_representative_agents,
    save_llm_agent_simulation,
    save_calibration_feedback,
    save_cohort,
)
from research_agent import ResearchAgent, research_agent_router
from research_tools import preview_research_study, read_research_run, research_report, run_interview_turn
from scenario_builder import (
    ScenarioValidationError,
    archive_scenario,
    build_scenario_definition,
    clone_scenario,
    create_scenario,
    get_scenario,
    list_scenarios,
    normalize_scenario_definition,
    resolve_scenario_reference,
    scenario_definition_to_profile,
    update_scenario,
)
from virtual_human_runtime import (
    DEFAULT_PROJECT_ID,
    InterviewSessionEndedError,
    InterviewSessionNotFoundError,
    VIRTUAL_HUMAN_PROMPT_VERSION,
    VIRTUAL_HUMAN_PROFILE_VERSION,
    activate_profiles,
    aggregate_group_research,
    archive_profile,
    build_interview_fact_plan,
    build_virtual_human_report_section,
    create_group_research_run,
    create_interview_session,
    delete_group_research_history,
    delete_interview_session_history,
    end_interview_session,
    get_group_research_run,
    get_interview_session,
    get_profile,
    init_virtual_human_schema,
    internal_repeated_sentence_indexes,
    interview_context,
    interview_product_anchors,
    interview_scenario_contract,
    list_group_research_runs,
    list_interview_sessions,
    list_profiles,
    latest_continuous_state,
    latest_runtime_state,
    persona_voice_fingerprint,
    persist_interview_turn,
    relevant_memories,
    regenerate_profile,
    runtime_context_for_personas,
    save_group_member_result,
    validate_interview_output,
)


OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MODEL_NAME = "qwen2.5:3b"
OLLAMA_AGENT_BATCH_SIZE = 6
OLLAMA_JOURNEY_BATCH_SIZE = 3
DOCS_DIR = Path("docs")
INDEX_FILE = Path("indexes/doc_chunks.json")
LOGS_DIR = Path("logs")
CONVERSATION_LOG_FILE = LOGS_DIR / "conversations.jsonl"
TRAIN_DATA_DIR = Path("train_data")
CORRECTIONS_FILE = TRAIN_DATA_DIR / "corrections.jsonl"
COFINFAD_OBSERVED_ARTIFACT = Path("data/observed/cofinfad-90-day-activity-v1.json")
FINDEX_CHINA_REFERENCE_ARTIFACT = Path("data/observed/findex-2025-china-reference.json")
SYSTEM_PROMPT = (
    "你是我的 synthetic population agent 项目助手。"
    "请优先根据提供的项目资料和人口数据库查询结果回答。"
    "如果资料或数据库中没有明确说明，请说‘资料中没有明确说明’，不要编造。"
)


app = FastAPI(title="Local AI Agent API")


HOME_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>My Local AI Agent</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f5f7;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #66717f;
      --border: #dce1e7;
      --border-strong: #c9d0d8;
      --accent: #215ee8;
      --accent-dark: #1748bd;
      --accent-soft: #edf3ff;
      --teal: #0f766e;
      --warning: #a86420;
      --danger: #b42318;
      --sidebar: #18212b;
      --sidebar-muted: #aeb8c4;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      overflow-x: hidden;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
        "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      font-size: 14px;
      letter-spacing: 0;
    }

    main {
      width: 100%;
      max-width: 1480px;
      margin: 0 auto;
      padding: 24px 28px 56px;
    }

    h1 {
      margin: 0;
      font-size: 26px;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }

    h2,
    h3,
    h4 {
      letter-spacing: 0;
    }

    .app-shell {
      min-height: 100vh;
    }

    .app-sidebar {
      position: fixed;
      inset: 0 auto 0 0;
      z-index: 20;
      display: flex;
      width: 232px;
      flex-direction: column;
      background: var(--sidebar);
      color: white;
    }

    .app-brand {
      min-height: 76px;
      padding: 18px 20px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }

    .app-brand-mark {
      display: block;
      font-size: 16px;
      font-weight: 750;
      line-height: 1.35;
    }

    .app-brand-meta {
      display: block;
      margin-top: 4px;
      color: var(--sidebar-muted);
      font-size: 11px;
      line-height: 1.3;
    }

    .workspace-nav {
      display: grid;
      gap: 4px;
      padding: 14px 12px;
    }

    .workspace-nav-button {
      width: 100%;
      min-height: 42px;
      padding: 9px 12px;
      border: 0;
      border-radius: 6px;
      background: transparent;
      color: var(--sidebar-muted);
      font-weight: 650;
      text-align: left;
    }

    .workspace-nav-button:hover {
      background: rgba(255, 255, 255, 0.08);
      color: white;
    }

    .workspace-nav-button.active {
      background: rgba(255, 255, 255, 0.13);
      color: white;
      box-shadow: inset 3px 0 0 #69a3ff;
    }

    .workspace-nav-button .nav-en {
      display: block;
      margin-top: 2px;
      color: inherit;
      font-size: 10px;
      font-weight: 500;
      opacity: 0.72;
    }

    .app-sidebar-footer {
      margin-top: auto;
      padding: 16px 20px;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      color: var(--sidebar-muted);
      font-size: 11px;
      line-height: 1.55;
    }

    .app-frame {
      min-width: 0;
      margin-left: 232px;
    }

    .app-topbar {
      position: sticky;
      top: 0;
      z-index: 15;
      display: flex;
      min-height: 58px;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      padding: 8px 28px;
      border-bottom: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.96);
    }

    .topbar-context {
      display: flex;
      min-width: 0;
      align-items: center;
      gap: 8px;
      overflow-x: auto;
      scrollbar-width: none;
    }

    .topbar-context::-webkit-scrollbar {
      display: none;
    }

    .context-item {
      display: inline-flex;
      max-width: 260px;
      min-height: 30px;
      flex: 0 0 auto;
      align-items: center;
      gap: 6px;
      padding: 5px 9px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #f9fafb;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }

    .context-item[hidden] {
      display: none;
    }

    #savedCohortActions[hidden] {
      display: none;
    }

    #researchAgentPanel [hidden] {
      display: none;
    }

    #researchAgentPanel .research-text {
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }

    #researchAgentPanel .research-output {
      margin-top: 18px;
    }

    #researchAgentPanel .research-card {
      margin: 14px 0;
      padding: 14px;
      border: 1px solid var(--border, #d5dbe2);
      border-radius: 10px;
    }

    .context-item strong {
      max-width: 160px;
      overflow: hidden;
      color: var(--text);
      text-overflow: ellipsis;
    }

    .context-model-select {
      width: auto;
      max-width: 190px;
      min-width: 0;
      min-height: 0;
      height: 18px;
      padding: 0 18px 0 0;
      border: 0;
      outline: 0;
      background-color: transparent;
      color: var(--text);
      font: inherit;
      font-weight: 750;
      line-height: 18px;
      cursor: pointer;
    }

    .context-model-select:focus-visible {
      border-radius: 3px;
      box-shadow: 0 0 0 2px rgba(33, 94, 232, 0.22);
    }

    .system-state {
      display: inline-flex;
      flex: 0 0 auto;
      align-items: center;
      gap: 7px;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }

    .system-state-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--teal);
    }

    .workspace-heading {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }

    .workspace-heading-copy {
      min-width: 0;
    }

    .workspace-kicker {
      margin: 0 0 5px;
      color: var(--accent);
      font-size: 11px;
      font-weight: 750;
      text-transform: uppercase;
    }

    .workspace-description {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }

    .workspace {
      display: grid;
      gap: 16px;
      min-width: 0;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 22px;
      min-width: 0;
    }

    .panel h2 {
      margin: 0 0 18px;
      font-size: 18px;
      line-height: 1.25;
    }

    [data-workspace-panel][hidden] {
      display: none;
    }

    .panel-heading {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }

    .panel-heading h2 {
      margin: 0;
    }

    .panel-heading p {
      margin: 5px 0 0;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }

    .ui-label-zh,
    .ui-label-en {
      display: block;
    }

    .ui-label-en {
      margin-top: 2px;
      color: var(--muted);
      font-size: 10px;
      font-weight: 500;
      line-height: 1.3;
    }

    button .ui-label-en {
      display: none;
    }

    .filter-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    label {
      display: block;
      margin-bottom: 8px;
      font-weight: 650;
      font-size: 13px;
      max-width: 100%;
      overflow-wrap: anywhere;
    }

    textarea,
    input,
    select {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 6px;
      min-height: 40px;
      padding: 9px 10px;
      font: inherit;
      line-height: 1.5;
      background: white;
    }

    textarea {
      min-height: 120px;
      resize: vertical;
    }

    .trait-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }

    .trait-filter {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      min-width: 0;
    }

    .trait-filter label {
      margin-bottom: 6px;
    }

    .trait-standard {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
      min-height: 34px;
      margin-bottom: 10px;
    }

    .trait-range {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-top: 8px;
    }

    .trait-range label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 400;
    }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 16px;
    }

    .metric {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      background: #fafbfc;
      min-width: 0;
    }

    .metric-value {
      font-size: 20px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }

    .metric-label {
      color: var(--muted);
      font-size: 13px;
      margin-top: 4px;
    }

    .cohort-results {
      display: grid;
      gap: 14px;
      margin-top: 16px;
      min-width: 0;
    }

    .cohort-results > div {
      min-width: 0;
    }

    .simulation-grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 2fr);
      gap: 12px;
      margin-top: 14px;
    }

    .scenario-builder {
      margin-top: 16px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
    }

    .scenario-builder-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }

    .scenario-builder-grid .wide {
      grid-column: span 2;
    }

    .scenario-trace {
      margin-top: 12px;
    }

    .result-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }

    .result-table th,
    .result-table td {
      border-top: 1px solid var(--border);
      padding: 10px 8px;
      text-align: left;
      vertical-align: top;
    }

    .study-comparison-table { min-width: 1200px; }
    .study-comparison-table th, .study-comparison-table td { min-width: 90px; }
    .study-comparison-table td:nth-child(1) { min-width: 140px; }
    .study-comparison-table td:nth-child(2) { min-width: 240px; }
    .table-scroll {
      width: 100%;
      max-width: 100%;
      min-width: 0;
      overflow-x: auto;
    }

    .trait-trace-table {
      min-width: 980px;
    }

    .agent-link {
      display: inline;
      max-width: 100%;
      border: 0;
      border-radius: 0;
      padding: 0;
      background: transparent;
      color: var(--accent);
      font-weight: 700;
      text-align: left;
      overflow-wrap: anywhere;
    }

    .agent-link:hover {
      background: transparent;
      color: var(--accent-dark);
      text-decoration: underline;
    }

    .inspector-controls {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 12px;
      align-items: end;
    }

    .inspector-controls .actions {
      margin-top: 0;
    }

    .detail-id {
      color: var(--muted);
      font-size: 13px;
      overflow-wrap: anywhere;
    }

    .factor-bar-track {
      width: 140px;
      height: 8px;
      background: #e8ebef;
      border-radius: 4px;
      overflow: hidden;
      margin-top: 6px;
    }

    .factor-bar {
      height: 100%;
      background: #18864b;
    }

    .factor-bar.negative {
      background: #c84040;
    }

    .factor-positive { color: #126d3d; font-weight: 700; }
    .factor-negative { color: #a62f2f; font-weight: 700; }

    .tag-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .tag {
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 9px;
      background: #fbfcfe;
      font-size: 13px;
    }

    .agent-factor-list {
      display: grid;
      gap: 8px;
    }

    .agent-factor {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
      background: #fbfcfe;
      min-width: 0;
    }

    .agent-factor-heading {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }

    .agent-factor-label {
      font-weight: 700;
      overflow-wrap: anywhere;
    }

    .agent-factor-share,
    .agent-factor-sources {
      color: var(--muted);
      font-size: 13px;
    }

    .agent-factor-share {
      flex: 0 0 auto;
      white-space: nowrap;
    }

    .agent-factor-sources {
      display: flex;
      flex-wrap: wrap;
      gap: 5px 8px;
      margin-top: 7px;
    }

    .agent-factor-source {
      display: inline-flex;
      align-items: baseline;
      gap: 4px;
      min-width: 0;
    }

    .agent-decision-table {
      min-width: 1420px;
      table-layout: fixed;
    }

    .agent-decision-table .agent-column {
      width: 210px;
    }

    .agent-decision-table .rule-column {
      width: 130px;
    }

    .agent-decision-table .llm-column {
      width: 230px;
    }

    .agent-decision-table .hybrid-column {
      width: 190px;
    }

    .agent-decision-table .consistency-column {
      width: 260px;
    }

    .agent-decision-table .reason-column {
      width: 400px;
    }

    .agent-decision-table th,
    .agent-decision-table td {
      line-height: 1.5;
      overflow-wrap: break-word;
      word-break: normal;
    }

    .agent-decision-table th {
      vertical-align: middle;
    }

    .table-heading-en,
    .table-heading-zh {
      display: block;
      white-space: nowrap;
    }

    .table-heading-en {
      font-size: 13px;
      font-weight: 700;
    }

    .table-heading-zh {
      margin-top: 2px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }

    .decision-chip {
      display: inline-block;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 2px 7px;
      margin-top: 5px;
      font-size: 12px;
      font-weight: 700;
    }

    .decision-chip.adopt {
      color: #126d3d;
      background: #eef8f2;
      border-color: #a9d5ba;
    }

    .decision-chip.uncertain {
      color: #7a5200;
      background: #fff8e8;
      border-color: #e5c875;
    }

    .decision-chip.reject,
    .decision-consistency-warning {
      color: #a62f2f;
      background: #fff1f1;
      border-color: #e2aaaa;
    }

    .decision-reason {
      min-width: 300px;
      line-height: 1.55;
    }

    .decision-final-reason {
      font-weight: 700;
    }

    .decision-consistency-detail {
      min-width: 190px;
      margin-top: 7px;
      color: #a62f2f;
      font-size: 12px;
      line-height: 1.45;
    }

    .decision-warning-list {
      margin: 7px 0 0;
      padding-left: 18px;
      color: #a62f2f;
      font-size: 12px;
      line-height: 1.5;
      overflow-wrap: break-word;
      word-break: normal;
    }

    .decision-warning-list li + li {
      margin-top: 4px;
    }

    .llm-explanation {
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
    }

    .llm-explanation summary {
      cursor: pointer;
      font-weight: 700;
    }

    .report-box {
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fbfcfe;
      padding: 14px;
      white-space: pre-wrap;
      line-height: 1.6;
      max-height: 520px;
      overflow: auto;
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 12px;
    }

    .mode-toggle {
      display: inline-grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 2px;
      width: min(100%, 680px);
      padding: 3px;
      margin-top: 16px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #eef1f5;
    }

    .mode-toggle label {
      margin: 0;
      min-width: 0;
      cursor: pointer;
    }

    .mode-toggle input {
      position: absolute;
      width: 1px;
      height: 1px;
      opacity: 0;
      pointer-events: none;
    }

    .mode-toggle span {
      display: block;
      min-height: 38px;
      padding: 9px 10px;
      border-radius: 5px;
      color: var(--muted);
      text-align: center;
      line-height: 20px;
      overflow-wrap: anywhere;
    }

    .mode-toggle input:checked + span {
      background: white;
      color: var(--text);
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
    }

    .continuous-controls {
      margin-top: 14px;
      padding: 16px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .continuous-control-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      align-items: end;
    }

    .continuous-control-grid .wide {
      grid-column: span 2;
    }

    .continuous-note {
      margin: 10px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }

    .continuous-timeline-table {
      min-width: 1480px;
    }

    .continuous-state-table {
      min-width: 1180px;
    }

    .continuous-comparison {
      margin-top: 22px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }

    .continuous-analysis {
      margin-top: 16px;
      padding: 14px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .continuous-analysis h4,
    .continuous-analysis p {
      margin: 0 0 10px;
    }

    .continuous-analysis ul {
      margin: 8px 0 12px;
      padding-left: 22px;
      line-height: 1.6;
    }

    .warning-box {
      margin: 10px 0 14px;
      padding: 10px 12px;
      border-left: 3px solid #a86420;
      background: #fff7ed;
      color: #6f3d12;
      line-height: 1.5;
    }

    .continuous-analysis-list {
      margin: 8px 0 14px;
      padding-left: 22px;
      line-height: 1.6;
    }

    .continuous-change-table {
      min-width: 1080px;
    }

    .journey-stage-name {
      min-width: 116px;
    }

    .journey-stage-name strong,
    .journey-stage-name span {
      display: block;
    }

    .journey-result-table {
      min-width: 1460px;
    }

    .journey-result-table th:last-child,
    .journey-result-table td:last-child {
      width: 380px;
      min-width: 380px;
    }

    .journey-agent-table {
      min-width: 1040px;
    }

    .journey-agent-table th:last-child,
    .journey-agent-table td:last-child {
      width: 380px;
      min-width: 380px;
      overflow-wrap: break-word;
      word-break: normal;
    }

    .journey-stage-bar {
      width: 150px;
      height: 8px;
      margin-top: 6px;
      border-radius: 4px;
      background: #e8ebef;
      overflow: hidden;
    }

    .journey-stage-bar > span {
      display: block;
      height: 100%;
      background: #2563eb;
    }

    .journey-feedback {
      margin-top: 18px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
    }

    .journey-feedback h3 {
      margin: 0;
    }

    .journey-feedback-title-zh {
      margin-left: 6px;
    }

    .journey-feedback-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px 16px;
      margin-top: 14px;
    }

    .journey-feedback-field {
      min-width: 0;
    }

    .journey-feedback-field label {
      min-height: 40px;
      margin-bottom: 6px;
    }

    .journey-feedback-label-en,
    .journey-feedback-label-zh {
      display: block;
      line-height: 20px;
      white-space: nowrap;
    }

    .journey-feedback-label-zh {
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }

    .journey-feedback-notes {
      margin-top: 14px;
    }

    button {
      min-height: 38px;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      background: white;
      color: var(--text);
      cursor: pointer;
      font: inherit;
      font-weight: 650;
      padding: 8px 14px;
    }

    button:hover {
      border-color: #aeb7c2;
      background: #f7f8fa;
    }

    #runCohortButton,
    #runSimulationButton,
    #runAgentSimulationButton,
    #runComparisonButton,
    #runComparisonAgentsButton,
    #importEvaluationButton,
    #runEvaluationButton,
    #sendButton,
    #runAgentButton,
    #startContinuousButton,
    #continueContinuousButton,
    #confirmScenarioButton,
    #vhReviewStartButton,
    #vhReviewSaveButton {
      border-color: var(--accent);
      background: var(--accent);
      color: white;
    }

    #runCohortButton:hover,
    #runSimulationButton:hover,
    #runAgentSimulationButton:hover,
    #runComparisonButton:hover,
    #runComparisonAgentsButton:hover,
    #importEvaluationButton:hover,
    #runEvaluationButton:hover,
    #sendButton:hover,
    #runAgentButton:hover,
    #startContinuousButton:hover,
    #continueContinuousButton:hover,
    #confirmScenarioButton:hover,
    #vhReviewStartButton:hover,
    #vhReviewSaveButton:hover {
      border-color: var(--accent-dark);
      background: var(--accent-dark);
    }

    #deleteScenarioButton,
    #deleteContinuousButton {
      color: var(--danger);
    }

    button:disabled {
      cursor: not-allowed;
      opacity: 0.65;
    }

    .status {
      color: var(--muted);
      font-size: 14px;
    }

    .overview-strip {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .overview-link {
      min-height: 112px;
      padding: 18px;
      border: 0;
      border-right: 1px solid var(--border);
      border-radius: 0;
      background: transparent;
      text-align: left;
    }

    .overview-link:last-child {
      border-right: 0;
    }

    .overview-link:hover {
      background: #f8fafc;
    }

    .overview-link strong,
    .overview-link span {
      display: block;
    }

    .overview-link strong {
      font-size: 15px;
    }

    .overview-link span {
      margin-top: 7px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 500;
      line-height: 1.5;
    }

    .vh-tabs {
      display: flex;
      gap: 2px;
      margin: 6px 0 20px;
      padding: 3px;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #eef1f5;
    }

    .vh-tab-button {
      min-width: 132px;
      flex: 1 0 auto;
      border: 0;
      background: transparent;
      color: var(--muted);
      font-size: 13px;
    }

    .vh-tab-button.active {
      background: white;
      color: var(--text);
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
    }

    .vh-view[hidden] {
      display: none;
    }

    .vh-connection-banner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin: 0 0 18px;
      padding: 12px 14px;
      border: 1px solid #f3c9a8;
      border-radius: 7px;
      background: #fff7ed;
      color: #9a3412;
    }

    .vh-connection-banner[hidden] {
      display: none;
    }

    .vh-connection-banner strong,
    .vh-connection-banner span {
      display: block;
    }

    .vh-connection-banner span {
      margin-top: 3px;
      font-size: 13px;
      line-height: 1.45;
    }

    .vh-toolbar {
      display: grid;
      grid-template-columns: minmax(260px, 2fr) minmax(120px, 0.6fr) auto;
      gap: 12px;
      align-items: end;
      padding: 16px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .vh-toolbar .actions {
      margin: 0;
    }

    .vh-scientific-note {
      margin: 12px 0 0;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.55;
    }

    .vh-roster {
      margin-top: 16px;
      border-top: 1px solid var(--border);
    }

    .vh-profile-row {
      display: grid;
      grid-template-columns: 28px minmax(170px, 1.15fr) minmax(220px, 1.4fr) minmax(160px, 1fr) auto;
      gap: 14px;
      align-items: center;
      min-height: 92px;
      padding: 14px 4px;
      border-bottom: 1px solid var(--border);
    }

    .vh-profile-row input[type="checkbox"] {
      width: 16px;
      height: 16px;
      margin: 0;
    }

    .vh-profile-name strong,
    .vh-profile-name span,
    .vh-profile-meta strong,
    .vh-profile-meta span {
      display: block;
      min-width: 0;
      overflow-wrap: anywhere;
    }

    .vh-profile-name strong {
      font-size: 15px;
    }

    .vh-profile-name span,
    .vh-profile-meta span {
      margin-top: 4px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }

    .vh-trait-line {
      display: flex;
      flex-wrap: wrap;
      gap: 5px 9px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.5;
    }

    .vh-row-actions {
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-end;
      gap: 6px;
    }

    .vh-row-actions button {
      min-height: 32px;
      padding: 5px 9px;
      font-size: 12px;
    }

    .vh-detail {
      margin-top: 18px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }

    .vh-detail-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 18px;
    }

    .vh-detail-section {
      min-width: 0;
    }

    .vh-detail-section h3 {
      margin: 0 0 10px;
      font-size: 14px;
    }

    .vh-detail-section dl {
      margin: 0;
    }

    .vh-detail-section dt {
      margin-top: 8px;
      color: var(--muted);
      font-size: 11px;
    }

    .vh-detail-section dd {
      margin: 2px 0 0;
      line-height: 1.55;
      overflow-wrap: anywhere;
    }

    .vh-interview-layout {
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
      min-height: 560px;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .vh-session-sidebar {
      padding: 16px 16px 16px 0;
      border-right: 1px solid var(--border);
    }

    .vh-session-list {
      display: grid;
      gap: 4px;
      margin-top: 14px;
      max-height: 420px;
      overflow-y: auto;
    }

    .vh-session-button {
      width: 100%;
      min-height: 52px;
      padding: 8px 10px;
      border-color: transparent;
      background: transparent;
      text-align: left;
    }

    .vh-session-button.active {
      border-color: var(--border);
      background: var(--accent-soft);
    }

    .vh-session-button span {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-size: 11px;
    }

    .vh-chat {
      display: grid;
      grid-template-rows: auto minmax(300px, 1fr) auto;
      min-width: 0;
      padding: 16px 0 16px 20px;
    }

    .vh-chat-header {
      min-height: 48px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }

    .vh-chat-messages {
      display: grid;
      align-content: start;
      gap: 12px;
      padding: 16px 4px;
      overflow-y: auto;
    }

    .vh-message {
      max-width: min(760px, 88%);
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #f8fafc;
      line-height: 1.65;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }

    .vh-message.user {
      justify-self: end;
      border-color: #bfd0fa;
      background: var(--accent-soft);
    }

    .vh-message.critic {
      max-width: 100%;
      padding: 8px 10px;
      border-left: 3px solid var(--warning);
      background: #fff7ed;
      color: #6f3d12;
      font-size: 12px;
    }

    .vh-message-meta {
      display: block;
      margin-top: 6px;
      color: var(--muted);
      font-size: 11px;
    }

    .vh-message-analysis {
      margin-top: 8px;
      padding-top: 7px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
    }

    .vh-message-analysis summary { cursor: pointer; font-weight: 600; }
    .vh-message-analysis dl {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 5px 14px;
      margin: 8px 0 0;
    }
    .vh-message-analysis dl div {
      display: flex;
      justify-content: space-between;
      gap: 10px;
    }

    .vh-composer {
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }

    .vh-composer textarea {
      min-height: 86px;
    }

    .vh-research-form {
      display: grid;
      grid-template-columns: minmax(180px, 0.8fr) minmax(280px, 1.4fr);
      gap: 16px;
      padding: 16px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .vh-research-results,
    .vh-history-results {
      margin-top: 18px;
    }

    .vh-member-answer {
      padding: 12px 0;
      border-bottom: 1px solid var(--border);
    }

    .vh-member-answer:last-child {
      border-bottom: 0;
    }

    .vh-member-answer p {
      margin: 6px 0;
      line-height: 1.65;
    }

    .vh-history-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 22px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
    }

    .vh-history-item {
      padding: 11px 0;
      border-bottom: 1px solid var(--border);
      line-height: 1.55;
    }

    .vh-history-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
      gap: 8px;
      border-bottom: 1px solid var(--border);
    }

    .vh-history-row .vh-history-item {
      border-bottom: 0;
    }

    .vh-history-delete {
      min-width: 42px;
      color: var(--danger);
    }

    .vh-history-item strong,
    .vh-history-item span {
      display: block;
    }

    .vh-history-item span {
      margin-top: 4px;
      color: var(--muted);
      font-size: 12px;
    }

    .empty-workspace {
      display: grid;
      min-height: 320px;
      place-items: center;
      border-top: 1px solid var(--border);
      text-align: center;
    }

    .empty-workspace-content {
      max-width: 360px;
    }

    .empty-workspace h3 {
      margin: 0;
      font-size: 17px;
    }

    .empty-workspace p {
      margin: 8px 0 16px;
      color: var(--muted);
      line-height: 1.6;
    }

    .result-placeholder {
      padding: 46px 12px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      text-align: center;
    }

    .section {
      margin-top: 22px;
    }

    .message-box,
    .reply {
      white-space: pre-wrap;
      line-height: 1.7;
      border-top: 1px solid var(--border);
      padding-top: 16px;
    }

    .sources {
      display: grid;
      gap: 10px;
      margin-top: 10px;
    }

    .source {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      background: #fbfcfe;
    }

    .source-meta {
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 6px;
    }

    .source-preview {
      line-height: 1.5;
    }

    .feedback {
      border-top: 1px solid var(--border);
      margin-top: 22px;
      padding-top: 18px;
    }

    .feedback textarea {
      min-height: 100px;
    }

    .cohort-choice-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin: 12px 0;
      max-height: 360px;
      overflow-y: auto;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      padding: 2px 8px;
    }

    .cohort-choice {
      display: grid;
      grid-template-columns: 20px minmax(0, 1fr) 32px;
      gap: 8px;
      align-items: start;
      border-bottom: 1px solid var(--border);
      padding: 9px 2px;
      font-weight: 400;
      min-width: 0;
    }

    .cohort-choice > label {
      margin: 0;
      font-weight: 400;
      min-width: 0;
      cursor: pointer;
    }

    .cohort-choice input {
      width: 16px;
      height: 16px;
      margin: 2px 0 0;
    }

    .cohort-choice span {
      min-width: 0;
      overflow-wrap: anywhere;
    }

    .remove-comparison-cohort {
      width: 32px;
      height: 32px;
      padding: 0;
      border: 1px solid var(--border);
      background: white;
      color: #a62f2f;
      font-size: 22px;
      line-height: 1;
    }

    .remove-comparison-cohort:hover {
      background: #fff1f1;
      color: #8f2020;
    }

    .comparison-empty {
      grid-column: 1 / -1;
      padding: 18px 4px;
    }

    .comparison-table {
      min-width: 1160px;
    }

    .evaluation-source-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }

    .evaluation-run-grid {
      display: grid;
      grid-template-columns: minmax(0, 2fr) minmax(140px, 1fr);
      gap: 12px;
      margin-top: 20px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }

    .evaluation-model-options {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 18px;
      margin-top: 12px;
    }

    .evaluation-model-options label,
    .evaluation-demo-control {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      margin: 0;
      font-weight: 400;
    }

    .evaluation-model-options input,
    .evaluation-demo-control input {
      width: 16px;
      height: 16px;
      margin: 0;
      padding: 0;
    }

    .evaluation-demo-control {
      min-height: 48px;
      padding-top: 26px;
    }

    .model-benchmark-config {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 18px;
    }

    .model-benchmark-options {
      max-height: 220px;
      overflow-y: auto;
      margin-top: 8px;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }

    .model-benchmark-option {
      display: flex;
      align-items: center;
      gap: 9px;
      min-height: 42px;
      margin: 0;
      padding: 8px 2px;
      border-bottom: 1px solid var(--border);
      font-weight: 400;
    }

    .model-benchmark-option:last-child {
      border-bottom: 0;
    }

    .model-benchmark-option input {
      width: 16px;
      height: 16px;
      margin: 0;
      padding: 0;
    }

    .model-benchmark-table {
      min-width: 1120px;
    }

    .vh-review-workbench {
      margin-top: 22px;
      padding: 18px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fafbfc;
    }

    .vh-review-controls {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) auto auto;
      gap: 10px;
      align-items: end;
    }

    .vh-review-card {
      margin-top: 16px;
      padding: 18px;
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      background: white;
    }

    .vh-review-card h4,
    .vh-review-card p {
      margin-top: 0;
    }

    .vh-review-context {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 14px 0;
    }

    .vh-review-context > div,
    .vh-review-answer {
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #f7f8fa;
      line-height: 1.65;
    }

    .vh-review-answer {
      margin-bottom: 16px;
      background: #fff;
      font-size: 16px;
    }

    .vh-review-score-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }

    .vh-review-rubric {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px;
    }

    .vh-review-rubric > div {
      padding: 11px 12px;
      border-left: 3px solid var(--accent);
      background: #f7f8fa;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.55;
    }

    .vh-review-rubric strong {
      display: block;
      margin-bottom: 4px;
      color: var(--text);
      font-size: 13px;
    }

    .vh-review-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 8px 0 14px;
    }

    .vh-review-tag {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      margin: 0;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: #f7f8fa;
      font-weight: 400;
    }

    .vh-review-tag input {
      width: 16px;
      height: 16px;
      margin: 0;
      padding: 0;
    }

    #modelBenchmarkQuickCases[hidden],
    #modelBenchmarkCustomCase[hidden] {
      display: none;
    }

    .benchmark-case-list {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      margin: 16px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }
    .benchmark-case-list > div {
      min-width: 0;
      padding: 12px 14px;
      border-right: 1px solid var(--border);
    }
    .benchmark-case-list > div:last-child { border-right: 0; }
    .benchmark-case-list strong,
    .benchmark-case-list span { display: block; }
    .benchmark-case-list span {
      margin-top: 4px;
      color: var(--muted);
      font-size: 12px;
    }

    .readiness-banner {
      border-left: 4px solid var(--border);
      padding: 10px 12px;
      background: #f8fafc;
      line-height: 1.55;
    }

    .readiness-banner.validated {
      border-left-color: #18864b;
      background: #eef8f2;
    }

    .readiness-banner.needs_review {
      border-left-color: #b7791f;
      background: #fff8e8;
    }

    .readiness-banner.unvalidated {
      border-left-color: #c84040;
      background: #fff1f1;
    }

    .evaluation-table {
      min-width: 1100px;
    }

    .delta-positive { color: #126d3d; font-weight: 700; }
    .delta-negative { color: #a62f2f; font-weight: 700; }

    @media (max-width: 1100px) {
      .app-sidebar {
        position: sticky;
        inset: 0;
        width: 100%;
        height: auto;
      }

      .app-brand {
        display: flex;
        min-height: 56px;
        align-items: center;
        justify-content: space-between;
        padding: 11px 16px;
      }

      .app-brand-meta,
      .app-sidebar-footer {
        display: none;
      }

      .workspace-nav {
        display: flex;
        gap: 4px;
        overflow-x: auto;
        padding: 7px 10px 9px;
        scrollbar-width: none;
      }

      .workspace-nav::-webkit-scrollbar {
        display: none;
      }

      .workspace-nav-button {
        width: auto;
        min-width: max-content;
        min-height: 36px;
        padding: 7px 11px;
        text-align: center;
      }

      .workspace-nav-button.active {
        box-shadow: inset 0 -3px 0 #69a3ff;
      }

      .workspace-nav-button .nav-en {
        display: none;
      }

      .app-frame {
        margin-left: 0;
      }

      .app-topbar {
        top: 105px;
      }

      .vh-profile-row {
        grid-template-columns: 28px minmax(160px, 1fr) minmax(190px, 1.25fr) auto;
      }

      .vh-profile-row .vh-profile-meta:nth-of-type(3) {
        display: none;
      }
    }

    @media (max-width: 760px) {
      main {
        width: 100%;
        padding: 18px 10px 36px;
      }

      h1 {
        font-size: 23px;
      }

      .app-topbar {
        top: 105px;
        min-height: 48px;
        padding: 7px 10px;
      }

      .system-state {
        display: none;
      }

      .context-item {
        min-height: 28px;
        padding: 4px 8px;
      }

      .context-item:first-child {
        display: none;
      }

      .workspace-heading {
        display: block;
        margin-bottom: 14px;
      }

      .panel {
        padding: 16px;
      }

      .panel-heading {
        display: block;
      }

      .overview-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }

      .overview-link {
        min-height: 98px;
        border-bottom: 1px solid var(--border);
      }

      .overview-link:nth-child(2) {
        border-right: 0;
      }

      .overview-link:nth-child(n + 3) {
        border-bottom: 0;
      }

      .filter-grid,
      .trait-grid,
      .summary-grid,
      .simulation-grid,
      .scenario-builder-grid,
      .evaluation-source-grid,
      .evaluation-run-grid,
      .model-benchmark-config,
      .benchmark-case-list,
      .inspector-controls,
      .cohort-choice-list,
      .journey-feedback-grid,
      .continuous-control-grid,
      .vh-review-controls,
      .vh-review-context,
      .vh-review-rubric,
      .vh-review-score-grid {
        grid-template-columns: 1fr;
      }

      .benchmark-case-list > div {
        border-right: 0;
        border-bottom: 1px solid var(--border);
      }
      .benchmark-case-list > div:last-child { border-bottom: 0; }

      .vh-toolbar,
      .vh-detail-grid,
      .vh-research-form,
      .vh-history-grid {
        grid-template-columns: 1fr;
      }

      .vh-profile-row {
        grid-template-columns: 24px minmax(0, 1fr);
        gap: 8px 10px;
      }

      .vh-profile-row .vh-profile-meta,
      .vh-profile-row .vh-row-actions {
        grid-column: 2;
      }

      .vh-profile-row .vh-profile-meta:nth-of-type(3) {
        display: block;
      }

      .vh-row-actions {
        justify-content: flex-start;
      }

      .vh-interview-layout {
        grid-template-columns: 1fr;
      }

      .vh-session-sidebar {
        padding: 12px 0;
        border-right: 0;
        border-bottom: 1px solid var(--border);
      }

      .vh-session-list {
        max-height: 180px;
      }

      .vh-chat {
        min-height: 560px;
        padding: 14px 0 0;
      }

      .scenario-builder-grid .wide,
      .continuous-control-grid .wide {
        grid-column: auto;
      }

      .journey-feedback-title-en,
      .journey-feedback-title-zh {
        display: block;
      }

      .journey-feedback-title-zh {
        margin: 3px 0 0;
      }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="app-sidebar" aria-label="主导航">
      <div class="app-brand">
        <span class="app-brand-mark">Synthetic Population</span>
        <span class="app-brand-meta">Weighted Agent Research Platform</span>
      </div>
      <nav class="workspace-nav" aria-label="工作区">
        <button class="workspace-nav-button active" type="button" data-workspace-target="overview" aria-current="page">总览<span class="nav-en">Overview</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="population">人群<span class="nav-en">Population</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="research-agent">产品研究<span class="nav-en">Product research</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="virtual-humans">虚拟人<span class="nav-en">Virtual Humans</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="studies">研究设计<span class="nav-en">Studies</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="results">结果与报告<span class="nav-en">Results</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="data">数据与模型<span class="nav-en">Data & Models</span></button>
        <button class="workspace-nav-button" type="button" data-workspace-target="assistant">系统助手<span class="nav-en">Assistant</span></button>
      </nav>
      <div class="app-sidebar-footer">Population base 2020<br>Exploratory simulation environment</div>
    </aside>

    <div class="app-frame">
      <header class="app-topbar">
        <div class="topbar-context" aria-label="当前工作上下文">
          <span class="context-item">人群 <strong id="appContextCohort">未选择</strong></span>
          <span class="context-item">场景 <strong id="appContextScenario">临时场景</strong></span>
          <span class="context-item">模式 <strong id="appContextMode">单一结果</strong></span>
          <label class="context-item" for="appContextModelSelect">
            模型
            <select class="context-model-select" id="appContextModelSelect" aria-label="当前 Ollama 模型">
              <option value="qwen2.5:3b">qwen2.5:3b</option>
            </select>
          </label>
        </div>
        <span class="system-state"><span class="system-state-dot"></span>本地运行</span>
      </header>

      <main>
        <header class="workspace-heading">
          <div class="workspace-heading-copy">
            <p class="workspace-kicker">Research workspace</p>
            <h1 id="workspaceTitle">研究总览</h1>
            <p id="workspaceDescription" class="workspace-description">从真实人口底盘到加权 Agent 决策的统一工作台。</p>
          </div>
        </header>

        <div class="workspace">
    <section class="panel" id="overviewPanel" data-workspace-panel="overview">
      <div class="panel-heading">
        <div><h2>研究工作台</h2><p>选择一个入口开始当前研究流程。</p></div>
      </div>
      <div class="overview-strip">
        <button class="overview-link" type="button" data-workspace-target="population"><strong>定义目标人群</strong><span>筛选、保存并检查带权重 Cohort</span></button>
        <button class="overview-link" type="button" data-workspace-target="simulation"><strong>试跑一个方案</strong><span>选择目标人群、产品方案和模拟方式</span></button>
        <button class="overview-link" type="button" data-workspace-target="studies"><strong>设计可复现研究</strong><span>冻结 Cohort、场景版本、模型矩阵与证据边界</span></button>
        <button class="overview-link" type="button" data-workspace-target="results"><strong>查看研究结果</strong><span>比较 Agent 决策、行为旅程和连续变化</span></button>
        <button class="overview-link" type="button" data-workspace-target="data"><strong>管理数据模型</strong><span>市场数据、特征校准与模型评估</span></button>
      </div>
    </section>

    <section class="panel" id="cohortBuilderPanel" data-workspace-panel="population" hidden>
      <div class="panel-heading">
        <div><h2>Cohort Builder</h2><p>按人口属性和心理特征构建目标人群。</p></div>
      </div>

      <div class="filter-grid">
        <div>
          <label for="provinceFilter">Province</label>
          <select id="provinceFilter" disabled>
            <option value="">Loading...（加载中）</option>
          </select>
        </div>
        <div>
          <label for="cityFilter">City</label>
          <select id="cityFilter" disabled>
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="countyFilter">County</label>
          <select id="countyFilter" disabled>
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="ageGroupFilter">Age group</label>
          <select id="ageGroupFilter">
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="genderFilter">Gender</label>
          <select id="genderFilter">
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="urbanRuralFilter">Urban/rural</label>
          <select id="urbanRuralFilter">
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="educationFilter">Education</label>
          <select id="educationFilter">
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="incomeFilter">Income</label>
          <select id="incomeFilter">
            <option value="">Any</option>
          </select>
        </div>
        <div>
          <label for="yearFilter">Year</label>
          <select id="yearFilter">
            <option value="2020">2020</option>
          </select>
        </div>
        <div>
          <label for="minWeightFilter">Min weight</label>
          <input id="minWeightFilter" type="number" min="0" step="1000" placeholder="5000">
        </div>
        <div>
          <label for="limitFilter">Sample size</label>
          <input id="limitFilter" type="number" min="1" max="100" value="20">
        </div>
      </div>

      <div class="trait-grid">
        <div class="trait-filter">
          <label for="privacyTraitPreset">Privacy concern</label>
          <div id="privacyTraitStandard" class="trait-standard"></div>
          <select id="privacyTraitPreset" aria-label="Privacy concern range preset"></select>
          <div class="trait-range">
            <div>
              <label for="privacyTraitMin">Minimum</label>
              <input id="privacyTraitMin" aria-label="Privacy concern minimum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
            <div>
              <label for="privacyTraitMax">Maximum</label>
              <input id="privacyTraitMax" aria-label="Privacy concern maximum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
          </div>
        </div>
        <div class="trait-filter">
          <label for="innovationTraitPreset">Innovation adoption</label>
          <div id="innovationTraitStandard" class="trait-standard"></div>
          <select id="innovationTraitPreset" aria-label="Innovation adoption range preset"></select>
          <div class="trait-range">
            <div>
              <label for="innovationTraitMin">Minimum</label>
              <input id="innovationTraitMin" aria-label="Innovation adoption minimum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
            <div>
              <label for="innovationTraitMax">Maximum</label>
              <input id="innovationTraitMax" aria-label="Innovation adoption maximum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
          </div>
        </div>
        <div class="trait-filter">
          <label for="priceTraitPreset">Price sensitivity</label>
          <div id="priceTraitStandard" class="trait-standard"></div>
          <select id="priceTraitPreset" aria-label="Price sensitivity range preset"></select>
          <div class="trait-range">
            <div>
              <label for="priceTraitMin">Minimum</label>
              <input id="priceTraitMin" aria-label="Price sensitivity minimum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
            <div>
              <label for="priceTraitMax">Maximum</label>
              <input id="priceTraitMax" aria-label="Price sensitivity maximum" type="number" min="0" max="1" step="0.001" placeholder="Any">
            </div>
          </div>
        </div>
      </div>

      <div class="simulation-grid cohort-save-row">
        <div>
          <label for="cohortNameInput">Cohort name</label>
          <input id="cohortNameInput" placeholder="广东城市女性高收入">
        </div>
        <div class="status cohort-save-note">名称只在保存时使用，筛选结果会保留当前人口权重与数据版本。</div>
      </div>

      <div class="actions">
        <button id="runCohortButton" type="button">Run Cohort Query</button>
        <button id="saveCohortButton" type="button">Save Cohort Only</button>
        <button id="saveComparisonCohortButton" type="button">Add to Comparison</button>
        <button id="clearCohortButton" type="button">Clear</button>
        <span id="cohortStatus" class="status"></span>
      </div>
      <div id="savedCohortActions" class="actions" hidden>
        <button id="agentCohortButton" type="button">用这组人开始研究</button>
        <button id="interviewCohortButton" type="button">访谈这组人</button>
        <button id="studyCohortButton" type="button">用这组人比较方案</button>
      </div>

      <div id="cohortSummary" class="summary-grid"></div>
      <div id="cohortResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="scenarioSimulationPanel" data-workspace-panel="simulation" hidden>
      <div class="panel-heading">
        <div><h2>场景编辑器</h2><p>保存或更新可在产品研究中选择的方案版本。</p></div>
        <button type="button" data-workspace-target="research-agent">返回产品研究</button>
      </div>

      <div class="simulation-grid">
        <div hidden>
          <label for="agentSampleSizeInput">AI Agent sample size</label>
          <input id="agentSampleSizeInput" type="number" min="1" max="12" value="6">
          <label for="agentStabilityRepeatsInput">LLM stability repeats</label>
          <input id="agentStabilityRepeatsInput" type="number" min="1" max="5" value="2">
        </div>
        <div>
          <label for="scenarioInput">Scenario</label>
          <textarea id="scenarioInput" placeholder="测试一个隐私敏感的 AI 消费产品，月费 29 元，主打效率提升。"></textarea>
        </div>
      </div>

      <div class="scenario-builder">
        <div class="scenario-builder-grid">
          <div class="wide">
            <label for="savedScenarioSelect">Saved Scenario（已保存场景）</label>
            <select id="savedScenarioSelect">
              <option value="">New / Ad hoc（新建或临时场景）</option>
            </select>
          </div>
          <div class="wide">
            <label for="scenarioNameInput">Scenario name（场景名称）</label>
            <input id="scenarioNameInput" placeholder="AI效率工具月费测试">
          </div>
        </div>
        <div class="actions">
          <button id="parseScenarioButton" type="button">Parse Scenario（解析场景）</button>
          <label class="evaluation-demo-control" for="useScenarioLlmInput">
            <input id="useScenarioLlmInput" type="checkbox" checked>
            Use local LLM（使用本地模型）
          </label>
          <button id="saveScenarioDraftButton" type="button" disabled>Save Draft（保存草稿）</button>
          <button id="confirmScenarioButton" type="button" disabled>Confirm and Save（确认并保存）</button>
          <button id="newScenarioButton" type="button">New（新建）</button>
          <button id="cloneScenarioButton" type="button" disabled>Clone（复制）</button>
          <button id="deleteScenarioButton" type="button" disabled>Delete（删除）</button>
          <span id="scenarioBuilderStatus" class="status"></span>
        </div>

        <div id="scenarioStructuredEditor" hidden>
          <details open>
            <summary>通用消费产品与行为适用性</summary>
            <p class="status">价格沿用下方计费字段。未说明的条件保持未知；可选因素仅作研究描述，暂不增加模拟权重。旧场景可按需补充，保存时创建新版本。</p>
            <div id="consumerProductEditor" class="scenario-builder-grid"></div>
          </details>
          <div class="scenario-builder-grid">
            <div>
              <label for="scenarioProductCategory">Product category（产品类别）</label>
              <select id="scenarioProductCategory">
                <option value="generic">通用产品</option>
                <option value="ai_learning">AI 学习产品</option>
                <option value="ai_productivity">AI 效率工具</option>
                <option value="consumer_subscription">消费订阅产品</option>
                <option value="ecommerce">电商消费产品</option>
                <option value="social_community">社交社区产品</option>
                <option value="financial_service">金融服务</option>
                <option value="health_service">医疗健康服务</option>
              </select>
            </div>
            <div>
              <label for="scenarioTargetStage">Target behavior（目标行为）</label>
              <select id="scenarioTargetStage">
                <option value="consideration">Consideration（考虑）</option>
                <option value="churn">Churn（流失）</option>
                <option value="unknown">Unknown（未知）</option>
                <option value="awareness">Awareness（认知）</option>
                <option value="trial">Trial（试用）</option>
                <option value="adoption">Adoption（采纳）</option>
                <option value="purchase">Purchase（购买）</option>
                <option value="renewal">Renewal（续费）</option>
                <option value="retention">Retention（留存）</option>
              </select>
            </div>
            <div>
              <label for="scenarioBillingPeriod">Billing period（计费周期）</label>
              <select id="scenarioBillingPeriod">
                <option value="unknown">Unknown（未知）</option>
                <option value="monthly">Monthly（月付）</option>
                <option value="yearly">Yearly（年付）</option>
                <option value="daily">Daily（日付）</option>
                <option value="one_time">One time（一次性）</option>
              </select>
            </div>
            <div>
              <label for="scenarioRegularPrice">Regular price CNY（正常价格）</label>
              <input id="scenarioRegularPrice" type="number" min="0" step="0.01" placeholder="Unknown">
            </div>
            <div>
              <label for="scenarioIntroPrice">Intro price CNY（优惠价格）</label>
              <input id="scenarioIntroPrice" type="number" min="0" step="0.01" placeholder="Unknown">
            </div>
            <div>
              <label for="scenarioPromotionMonths">Promotion months（优惠月数）</label>
              <input id="scenarioPromotionMonths" type="number" min="0" step="0.1" placeholder="Unknown">
            </div>
            <div>
              <label for="scenarioTrialAvailable">Free trial（免费试用）</label>
              <select id="scenarioTrialAvailable">
                <option value="unknown">Unknown（未知）</option>
                <option value="yes">Yes（有）</option>
                <option value="no">No（无）</option>
              </select>
            </div>
            <div>
              <label for="scenarioTrialDays">Trial days（试用天数）</label>
              <input id="scenarioTrialDays" type="number" min="0" step="1" placeholder="Unknown">
            </div>
            <div>
              <label for="scenarioDataAccess">Data access（数据授权）</label>
              <select id="scenarioDataAccess">
                <option value="unknown">Unknown（未知）</option>
                <option value="yes">Required（需要）</option>
                <option value="no">Not required（不需要）</option>
              </select>
            </div>
            <div>
              <label for="scenarioCompetition">Competition（竞争强度）</label>
              <select id="scenarioCompetition">
                <option value="unknown">Unknown（未知）</option>
                <option value="low">Low（低）</option>
                <option value="medium">Medium（中）</option>
                <option value="high">High（高）</option>
              </select>
            </div>
            <div>
              <label for="scenarioEconomicOutlook">Economic outlook（经济环境）</label>
              <select id="scenarioEconomicOutlook">
                <option value="unknown">Unknown（未知）</option>
                <option value="expansion">Expansion（扩张）</option>
                <option value="stable">Stable（稳定）</option>
                <option value="slowdown">Slowdown（放缓）</option>
                <option value="recession">Recession（衰退）</option>
              </select>
            </div>
            <div>
              <label for="scenarioExpectedReturn">Expected annual return %（预期年化）</label>
              <input id="scenarioExpectedReturn" type="number" min="-100" max="1000" step="0.01" placeholder="Not applicable">
            </div>
          </div>
          <div id="scenarioTrace" class="scenario-trace"></div>
        </div>
      </div>

      <div hidden>
      <div class="scenario-builder">
        <div class="scenario-builder-grid">
          <label class="evaluation-demo-control" for="useMarketDataInput">
            <input id="useMarketDataInput" type="checkbox" checked>
            Use real market data（使用真实市场数据）
          </label>
          <div>
            <label for="marketAsOfInput">Market data as-of date（市场数据截止日期）</label>
            <input id="marketAsOfInput" type="date">
          </div>
        </div>
        <div class="actions">
          <button id="previewMarketContextButton" type="button">Preview Market Context（预览市场上下文）</button>
          <span id="marketContextStatus" class="status"></span>
        </div>
        <div id="marketContextPreview" class="cohort-results"></div>
      </div>

      <div class="mode-toggle" role="radiogroup" aria-label="Simulation mode">
        <label>
          <input type="radio" name="simulationMode" value="single" checked>
          <span>Single outcome（单一结果）</span>
        </label>
        <label>
          <input type="radio" name="simulationMode" value="journey">
          <span>Behavior journey（多阶段旅程）</span>
        </label>
        <label>
          <input type="radio" name="simulationMode" value="continuous">
          <span>Continuous Agents（连续 Agent）</span>
        </label>
      </div>
      <div id="continuousControls" class="continuous-controls" hidden>
        <div class="continuous-control-grid">
          <div class="wide">
            <label for="continuousNameInput">Continuous simulation name（连续模拟名称）</label>
            <input id="continuousNameInput" placeholder="厦门 AI 工具连续测试">
          </div>
          <div class="wide">
            <label for="continuousSimulationSelect">Saved continuous simulation（已保存连续模拟）</label>
            <select id="continuousSimulationSelect">
              <option value="">No saved simulation（暂无已保存模拟）</option>
            </select>
          </div>
          <div>
            <label for="continuousAsOfInput">Simulation date（模拟日期）</label>
            <input id="continuousAsOfInput" type="date">
          </div>
          <div>
            <label for="continuousStepMonthsInput">Months since last run（距上次月数）</label>
            <input id="continuousStepMonthsInput" type="number" min="0" max="120" step="1" value="1">
          </div>
        </div>
        <div class="actions">
          <button id="startContinuousButton" type="button">Start（开始）</button>
          <button id="continueContinuousButton" type="button" disabled>Continue（继续）</button>
          <button id="deleteContinuousButton" type="button" disabled>Delete（删除）</button>
          <span id="continuousStatus" class="status"></span>
        </div>
        <p class="continuous-note">同一组 Persona 会沿用上一周期的预测状态；这些记录是探索性模拟，不会自动写入真实反馈或 baseline。</p>
      </div>
      <div class="actions">
        <button id="runSimulationButton" type="button">Run Simulation</button>
        <button id="runAgentSimulationButton" type="button">Run AI Agents</button>
        <button id="generateReportButton" type="button">Generate Report</button>
        <span id="simulationStatus" class="status"></span>
      </div>
      </div>
    </section>

    <section class="panel" id="researchAgentPanel" data-workspace-panel="research-agent" hidden>
      <form id="researchAgentForm">
        <div class="research-card">
          <label for="researchAgentQuestion">描述你的研究任务</label>
          <textarea id="researchAgentQuestion" required maxlength="4000" placeholder="例如：帮我研究广州市天河区 25–34 岁的人，对一款 99 元收纳架有哪些购买顾虑？"></textarea>
        </div>
        <div class="scenario-builder-grid">
          <details class="wide" id="researchAgentCohortSettings">
            <summary>选择已保存人群</summary>
            <div id="researchAgentCohorts" class="model-benchmark-options"></div>
          </details>
          <div>
            <label for="researchAgentPath">研究方式</label>
            <select id="researchAgentPath">
              <option value="auto">根据任务开始</option>
              <option value="interview">先访谈再生成 Agent 版本</option>
              <option value="simulate">试跑一个方案</option>
              <option value="compare">比较方案或人群</option>
            </select>
          </div>
          <div>
            <label for="researchAgentOutcome">比较指标</label>
            <select id="researchAgentOutcome">
              <option value="purchase">购买倾向</option><option value="consideration">考虑倾向</option>
              <option value="adoption">采用倾向</option><option value="awareness">认知</option>
              <option value="trial">试用</option><option value="renewal">续费</option>
              <option value="retention">留存</option><option value="churn">流失</option>
            </select>
          </div>
          <div id="researchAgentProductFields" class="wide">
            <label for="researchAgentProduct">产品介绍</label>
            <textarea id="researchAgentProduct" maxlength="8000" placeholder="描述产品、价格、卖点和已有推广文案"></textarea>
          </div>
          <div id="researchAgentSources" class="wide"></div>
          <div id="researchAgentWebFields" class="wide" hidden>
            <label for="researchAgentMarketQuery">联网搜索词（可选）</label>
            <input id="researchAgentMarketQuery" maxlength="350" placeholder="例如 免打孔厨房收纳架 价格 承重 评论">
            <p class="status">只把这里填写的公开关键词发送给 Brave Search。留空时仅使用本地资料与模型。</p>
          </div>
          <div id="researchAgentScenarioFields" class="wide simulation-grid" hidden>
            <div><label for="researchAgentBase" id="researchAgentBaseLabel">原版</label><select id="researchAgentBase"></select></div>
            <div id="researchAgentVariantField"><label for="researchAgentVariant">对照方案（比较不同人群时可留空）</label><select id="researchAgentVariant"></select></div>
            <div class="wide"><button id="researchAgentSceneEditor" type="button" data-workspace-target="scene-editor">编辑完整场景</button></div>
          </div>
          <details class="wide" id="researchAgentAdvanced">
            <summary>高级设置</summary>
            <div class="scenario-builder-grid">
              <div><label for="researchAgentMode">模拟方式</label><select id="researchAgentMode"><option value="rule">规则</option><option value="llm">LLM</option><option value="hybrid">混合</option></select></div>
              <div><label for="researchAgentSimulationKind">模拟类型</label><select id="researchAgentSimulationKind"><option value="single">单一结果</option><option value="journey">行为旅程</option><option value="continuous">连续模拟</option></select></div>
              <div><label for="researchAgentSampleSize">每次样本量</label><input id="researchAgentSampleSize" type="number" min="1" max="12" value="2"></div>
              <div><label for="researchAgentRepeats">重复次数</label><input id="researchAgentRepeats" type="number" min="1" max="3" value="1"></div>
              <label><input id="researchAgentUseMarket" type="checkbox" checked> 使用本地市场数据</label>
              <div><label for="researchAgentMarketAsOf">市场数据截止日期</label><input id="researchAgentMarketAsOf" type="date"></div>
              <div id="researchAgentContinuousFields" class="wide simulation-grid" hidden>
                <div><label for="researchAgentTimeline">连续模拟记录</label><select id="researchAgentTimeline"><option value="">新建连续模拟</option></select></div>
                <div><label for="researchAgentAsOf">模拟日期</label><input id="researchAgentAsOf" type="date"></div>
                <div><label for="researchAgentStepMonths">步长（月）</label><input id="researchAgentStepMonths" type="number" min="0" max="120" value="1"></div>
              </div>
            </div>
          </details>
        </div>
        <div class="actions"><button id="researchAgentStart" type="submit">开始研究</button></div>
      </form>
      <div class="actions">
        <button id="researchAgentNew" type="button" hidden>新建研究</button>
        <span id="researchAgentStatus" class="status" role="status" aria-live="polite"></span>
      </div>
      <div id="researchAgentResult" class="research-output" hidden></div>
    </section>

    <section class="panel" id="studyBuilderPanel" data-workspace-panel="studies" hidden>
      <div class="panel-heading">
        <div><h2>Study Builder（研究设计器）</h2><p>创建有版本、受限且可恢复的研究协议；合成结果不会自动成为观测证据。</p></div>
        <button id="refreshStudiesButton" type="button">Refresh（刷新）</button>
      </div>

      <div class="simulation-grid">
        <div>
          <label for="savedStudySelect">Saved Study（已保存研究）</label>
          <select id="savedStudySelect"><option value="">New Study（新研究）</option></select>
        </div>
        <div>
          <label for="studyNameInput">Study name（研究名称）</label>
          <input id="studyNameInput" maxlength="160" placeholder="厦门 AI 工具采用研究">
        </div>
      </div>
      <div class="scenario-builder-grid">
        <div>
          <label for="studyTypeSelect">Study type（研究类型）</label>
          <select id="studyTypeSelect">
            <option value="synthetic_exploratory">Synthetic exploratory（合成探索）</option>
            <option value="observed_validation_protocol">Observed validation protocol（观测验证协议）</option>
          </select>
        </div>
        <div>
          <label for="studyOutcomeStageSelect">Outcome stage（结果阶段）</label>
          <select id="studyOutcomeStageSelect">
            <option value="adoption">Adoption（采用）</option>
            <option value="awareness">Awareness（认知）</option>
            <option value="consideration">Consideration（考虑）</option>
            <option value="trial">Trial（试用）</option>
            <option value="purchase">Purchase（购买）</option>
            <option value="renewal">Renewal（续费）</option>
            <option value="retention">Retention（留存）</option>
            <option value="churn">Churn（流失）</option>
          </select>
        </div>
        <div>
          <label for="studySampleSizeInput">Agents per LLM cell（每个 LLM 单元）</label>
          <input id="studySampleSizeInput" type="number" min="1" max="12" value="6">
        </div>
        <div>
          <label for="studyRepeatsInput">Repeats（重复次数）</label>
          <input id="studyRepeatsInput" type="number" min="1" max="3" value="1">
        </div>
        <div class="wide">
          <label for="studyQuestionInput">Research question（研究问题）</label>
          <textarea id="studyQuestionInput" maxlength="4000" placeholder="不同目标人群对该产品的采用概率是否存在差异？"></textarea>
        </div>
        <div class="wide">
          <label for="studyHypothesisInput">Hypothesis（研究假设）</label>
          <textarea id="studyHypothesisInput" maxlength="4000" placeholder="高创新采纳人群的采用概率更高。"></textarea>
        </div>
        <div class="wide">
          <label for="studyDescriptionInput">Description / notes（说明）</label>
          <textarea id="studyDescriptionInput" maxlength="4000" placeholder="记录研究范围、决策用途与限制。"></textarea>
        </div>
        <div>
          <label for="studySeedInput">Study seed（研究种子）</label>
          <input id="studySeedInput" maxlength="160" value="study-seed-v1">
        </div>
        <div>
          <label for="studyObservedStartInput">Observed start（观测开始）</label>
          <input id="studyObservedStartInput" type="date">
        </div>
        <div>
          <label for="studyObservedEndInput">Observed end（观测结束）</label>
          <input id="studyObservedEndInput" type="date">
        </div>
      </div>

      <div class="model-benchmark-config scenario-builder">
        <div>
          <h3>Cohorts（人群，最多 6 个）</h3>
          <div id="studyCohortOptions" class="model-benchmark-options"></div>
        </div>
        <div>
          <h3>Confirmed Scenario versions（已确认场景版本，最多 6 个）</h3>
          <div id="studyScenarioOptions" class="model-benchmark-options"></div>
          <label for="studyBaselineSelect">Baseline scenario（基准方案）</label>
          <select id="studyBaselineSelect"><option value="">请先选择方案</option></select>
          <p class="status">明确选择比较基准；保存时冻结，历史研究沿用原有基准。</p>
        </div>
      </div>

      <div id="studyModelControls" class="scenario-builder">
        <h3>Prediction matrix（预测矩阵）</h3>
        <div id="studyModelTypeOptions" class="actions">
          <label class="model-benchmark-option"><input type="checkbox" value="rule" checked><span>Rule baseline（规则基线）</span></label>
          <label class="model-benchmark-option"><input type="checkbox" value="llm"><span>LLM only（仅 LLM）</span></label>
          <label class="model-benchmark-option"><input type="checkbox" value="hybrid"><span>Hybrid residual（混合残差）</span></label>
        </div>
        <div>
          <h3>Installed LLMs（最多 2 个）</h3>
          <div id="studyModelOptions" class="model-benchmark-options"></div>
        </div>
      </div>

      <div class="actions">
        <button id="previewStudyButton" type="button">Preview Matrix（预览矩阵）</button>
        <button id="saveStudyButton" type="button">Save Draft（保存草稿）</button>
        <button id="confirmStudyButton" type="button" disabled>Confirm Version（确认版本）</button>
        <button id="runStudyButton" type="button" disabled>Run Study（运行研究）</button>
        <button id="reviseStudyButton" type="button" disabled>New Revision（新修订）</button>
        <button id="exportStudyButton" type="button" disabled>Export JSON（导出）</button>
        <button id="exportStudyHtmlButton" type="button" disabled>HTML Report（下载报告 / 打印 PDF）</button>
        <span id="studyStatus" class="status"></span>
      </div>
      <div id="studyPreviewResults" class="cohort-results"></div>

      <div class="scenario-builder">
        <h3>Evaluation bridge（评估关联）</h3>
        <p class="status">仅显式关联已导入的观测数据集；运行研究不会自动导入、标注或校准任何真实证据。</p>
        <div class="simulation-grid">
          <div><label for="studyEvaluationDatasetSelect">Evaluation dataset（评估数据集）</label><select id="studyEvaluationDatasetSelect"><option value="">No dataset（暂无）</option></select></div>
          <div><label for="studyEvaluationNoteInput">Link note（关联说明）</label><input id="studyEvaluationNoteInput" maxlength="4000" placeholder="说明观测口径与研究协议的对应关系"></div>
        </div>
        <div class="actions"><button id="linkStudyEvaluationButton" type="button" disabled>Link Dataset（关联数据集）</button></div>
      </div>
      <div id="studyDetailResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="resultsPanel" data-workspace-panel="results" hidden>
      <div class="panel-heading">
        <div><h2>结果与报告</h2><p>查看模拟、连续周期、人群对比和校准结果。</p></div>
        <button type="button" data-workspace-target="simulation">试跑一个方案</button>
      </div>
      <div id="simulationResults" class="cohort-results"></div>
      <div id="journeyFeedbackPanel" class="journey-feedback" hidden>
        <h3><span class="journey-feedback-title-en">Journey stage feedback</span><span class="journey-feedback-title-zh">行为阶段反馈</span></h3>
        <div class="journey-feedback-grid">
          <div class="journey-feedback-field">
            <label for="journeyFeedbackStage">
              <span class="journey-feedback-label-en">Observed stage</span>
              <span class="journey-feedback-label-zh">观测阶段</span>
            </label>
            <select id="journeyFeedbackStage"></select>
          </div>
          <div class="journey-feedback-field">
            <label for="journeyFeedbackSource">
              <span class="journey-feedback-label-en">Source</span>
              <span class="journey-feedback-label-zh">数据来源</span>
            </label>
            <input id="journeyFeedbackSource" placeholder="问卷 / A/B test / CRM">
          </div>
          <div class="journey-feedback-field">
            <label for="journeyFeedbackDenominator">
              <span class="journey-feedback-label-en">Eligible people</span>
              <span class="journey-feedback-label-zh">阶段分母人数</span>
            </label>
            <input id="journeyFeedbackDenominator" type="number" min="0.0001" step="1" placeholder="1000">
          </div>
          <div class="journey-feedback-field">
            <label for="journeyFeedbackObserved">
              <span class="journey-feedback-label-en">Reached people</span>
              <span class="journey-feedback-label-zh">实际到达人数</span>
            </label>
            <input id="journeyFeedbackObserved" type="number" min="0" step="1" placeholder="320">
          </div>
        </div>
        <div class="journey-feedback-notes">
          <label for="journeyFeedbackNotes">Stage notes（阶段反馈备注）</label>
          <textarea id="journeyFeedbackNotes" placeholder="说明时间窗口、样本口径和异常情况。"></textarea>
        </div>
        <div class="actions">
          <button id="submitJourneyFeedbackButton" type="button">Submit Stage Feedback（提交阶段反馈）</button>
          <span id="journeyFeedbackStatus" class="status"></span>
        </div>
        <div id="journeyFeedbackResults" class="cohort-results"></div>
      </div>
      <div class="simulation-grid">
        <div>
          <label for="actualRateInput">Actual adoption rate</label>
          <input id="actualRateInput" type="number" min="0" max="1" step="0.01" placeholder="0.12">
        </div>
        <div>
          <label for="observedFlagsInput">Observed flags</label>
          <input id="observedFlagsInput" placeholder="price_resistance, privacy_resistance">
        </div>
      </div>
      <label for="feedbackNotesInput">Calibration notes</label>
      <textarea id="feedbackNotesInput" placeholder="真实测试中价格阻力比模型预测更强，隐私不是主要问题。"></textarea>
      <div class="actions">
        <button id="submitCalibrationButton" type="button">Submit Feedback</button>
        <span id="calibrationStatus" class="status"></span>
      </div>
      <div id="calibrationResults" class="cohort-results"></div>
      <div id="reportResults" class="cohort-results"></div>
      <div id="comparisonResults" class="cohort-results"></div>
      <div id="comparisonReportResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="comparisonPanel" data-workspace-panel="population" hidden>
      <div class="panel-heading">
        <div><h2>Cohort Comparison</h2><p>使用同一场景比较最多六个已保存人群。</p></div>
      </div>
      <div id="comparisonCohortList" class="cohort-choice-list"></div>
      <div class="simulation-grid">
        <div>
          <label for="comparisonNameInput">Comparison name</label>
          <input id="comparisonNameInput" value="Target cohort comparison">
          <label for="comparisonAgentSampleSize">AI Agents per Cohort</label>
          <input id="comparisonAgentSampleSize" type="number" min="1" max="12" value="6">
          <label for="comparisonAgentRepeatsInput">LLM stability repeats</label>
          <input id="comparisonAgentRepeatsInput" type="number" min="1" max="5" value="2">
        </div>
        <div>
          <label for="comparisonScenarioInput">Shared scenario</label>
          <textarea id="comparisonScenarioInput" placeholder="All selected Cohorts are tested with this exact scenario and model."></textarea>
        </div>
      </div>
      <div class="actions">
        <button id="runComparisonButton" type="button">Run Comparison</button>
        <button id="runComparisonAgentsButton" type="button" disabled>Run Comparison AI Agents</button>
        <button id="generateComparisonReportButton" type="button" disabled>Generate Comparison Report</button>
        <span id="comparisonStatus" class="status"></span>
      </div>
    </section>

    <section class="panel" id="virtualHumansPanel" data-workspace-panel="virtual-humans" hidden>
      <div class="panel-heading">
        <div><h2>虚拟人调研</h2><p>从已保存 Cohort 激活稳定身份，开展可追溯的单人访谈和加权多人调研。</p></div>
        <span id="vhRuntimeStatus" class="status">Runtime schema 14</span>
      </div>

      <div id="vhConnectionBanner" class="vh-connection-banner" role="alert" hidden>
        <div>
          <strong>本地服务连接已中断</strong>
          <span id="vhConnectionMessage">请确认 8011 服务正在运行，然后重新连接。页面中尚未保存的输入不会被清空。</span>
        </div>
        <button id="vhReconnectButton" type="button">重新连接</button>
      </div>

      <div class="vh-tabs" role="tablist" aria-label="虚拟人调研功能">
        <button id="vhProfilesTab" class="vh-tab-button active" type="button" role="tab" aria-selected="true" data-vh-tab="profiles">虚拟人名单</button>
        <button id="vhInterviewTab" class="vh-tab-button" type="button" role="tab" aria-selected="false" data-vh-tab="interview">单人访谈</button>
        <button id="vhResearchTab" class="vh-tab-button" type="button" role="tab" aria-selected="false" data-vh-tab="research">多人调研</button>
        <button id="vhQualityTab" class="vh-tab-button" type="button" role="tab" aria-selected="false" data-vh-tab="quality">对话质检</button>
        <button id="vhHistoryTab" class="vh-tab-button" type="button" role="tab" aria-selected="false" data-vh-tab="history">记忆与历史</button>
      </div>

      <section id="vhProfilesView" class="vh-view" data-vh-view="profiles">
        <div class="vh-toolbar">
          <div>
            <label for="vhCohortSearch">搜索 Cohort</label>
            <input id="vhCohortSearch" type="search" placeholder="输入名称、地区或 Cohort ID">
          </div>
          <div>
            <label for="vhCohortSelect">来源 Cohort（已保存人群）</label>
            <select id="vhCohortSelect"><option value="">查看全部虚拟人</option></select>
          </div>
          <div>
            <label for="vhActivationCount">激活数量</label>
            <input id="vhActivationCount" type="number" min="1" max="12" step="1" value="6">
          </div>
          <div class="actions">
            <button id="vhActivateButton" type="button">激活虚拟人</button>
          </div>
        </div>
        <p class="vh-scientific-note">每个虚拟人保留基础 Agent 的人口事实、traits 和代表权重；LLM 只能补充生活背景。访谈内容属于模拟证据，不会自动改写真实人口属性。</p>
        <div class="actions">
          <strong id="vhProfileCount">0 个已激活虚拟人</strong>
          <span id="vhProfileStatus" class="status"></span>
        </div>
        <div id="vhProfileRoster" class="vh-roster">
          <div class="result-placeholder">尚未激活虚拟人。先在人群工作区保存 Cohort，再从上方激活 1–12 个代表性虚拟人。</div>
        </div>
        <div id="vhProfileDetail" class="vh-detail" hidden></div>
      </section>

      <section id="vhInterviewView" class="vh-view" data-vh-view="interview" hidden>
        <div class="vh-interview-layout">
          <aside class="vh-session-sidebar">
            <label for="vhInterviewProfileSelect">访谈对象</label>
            <select id="vhInterviewProfileSelect"><option value="">请选择虚拟人</option></select>
            <label for="vhSessionTitleInput">访谈名称</label>
            <input id="vhSessionTitleInput" value="产品研究访谈" maxlength="160">
            <div class="actions">
              <button id="vhNewSessionButton" type="button">新建访谈</button>
              <button id="vhEndSessionButton" type="button" disabled>结束访谈</button>
            </div>
            <div id="vhSessionList" class="vh-session-list"></div>
          </aside>
          <div class="vh-chat">
            <div id="vhChatHeader" class="vh-chat-header">
              <strong>请选择虚拟人或已有访谈</strong>
              <div class="status">身份、代表权重和当前状态会随访谈上下文一起提供给本地 Ollama。</div>
            </div>
            <div id="vhChatMessages" class="vh-chat-messages">
              <div class="result-placeholder">访谈记录会保存在当前运行数据库中，刷新页面后仍可继续。</div>
            </div>
            <div class="vh-composer">
              <label for="vhInterviewScenarioInput">当前产品或场景（可选）</label>
              <textarea id="vhInterviewScenarioInput" placeholder="例如：一款月费29元的AI效率工具，首月9.9元，随时可取消。"></textarea>
              <label for="vhQuestionInput">访谈问题</label>
              <textarea id="vhQuestionInput" placeholder="例如：你会考虑订阅吗？最在意什么？"></textarea>
              <div class="actions">
                <button id="vhSendQuestionButton" type="button" disabled>发送问题</button>
                <span id="vhInterviewStatus" class="status"></span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="vhResearchView" class="vh-view" data-vh-view="research" hidden>
        <div class="vh-research-form">
          <div>
            <h3>参与虚拟人</h3>
            <p id="vhResearchSelection" class="status">请在“虚拟人名单”勾选 2–12 人。</p>
            <button id="vhSelectAllProfilesButton" type="button">选择全部</button>
          </div>
          <div>
            <label for="vhResearchNameInput">调研名称</label>
            <input id="vhResearchNameInput" value="产品概念调研" maxlength="160">
            <label for="vhResearchScenarioInput">产品或场景（可选）</label>
            <textarea id="vhResearchScenarioInput" placeholder="所有选中虚拟人将独立评估同一个场景。"></textarea>
            <label for="vhResearchQuestionInput">统一问题</label>
            <textarea id="vhResearchQuestionInput" placeholder="例如：你是否愿意购买？请说明最主要的驱动因素和阻碍因素。"></textarea>
            <div class="actions">
              <button id="vhRunResearchButton" type="button">运行多人调研</button>
              <span id="vhResearchStatus" class="status"></span>
            </div>
          </div>
        </div>
        <p class="vh-scientific-note">每个虚拟人独立回答。总体概率和决策分布按代表人口权重汇总，不按虚拟人人头简单投票。</p>
        <div id="vhResearchResults" class="vh-research-results"></div>
      </section>

      <section id="vhQualityView" class="vh-view" data-vh-view="quality" hidden>
        <div id="vhQualityConfiguration">
        <div class="panel-heading">
          <div>
            <h3>Conversation Quality Suite（对话真实性评测）</h3>
            <p>从 24 个标准场景中选择最多 6 题，以最多 3 个虚拟人运行有限评测；不会启动 Stage 11 长基准。</p>
          </div>
          <button id="vhQualityRefreshButton" type="button">刷新历史</button>
        </div>
        <div class="simulation-grid">
          <div><label for="vhQualityNameInput">评测名称</label><input id="vhQualityNameInput" value="虚拟人对话真实性评测" maxlength="160"></div>
          <div><label for="vhQualityRunSelect">历史评测</label><select id="vhQualityRunSelect"><option value="">暂无历史评测</option></select></div>
        </div>
        <h3>选择虚拟人（1–3 个）</h3>
        <div id="vhQualityProfiles" class="model-benchmark-options"></div>
        <h3>标准场景（1–6 题）</h3>
        <div id="vhQualityCases" class="model-benchmark-options"></div>
        <div class="actions">
          <button id="vhQualityRunButton" type="button">运行有限评测</button>
          <span id="vhQualityStatus" class="status">自动检查自然度、深度、事实依据、身份一致性和跨题重复度。</span>
        </div>
        <p class="vh-scientific-note">这是合成对话质量检查，不证明虚拟人与真实用户一致，也不衡量市场预测准确率。人工评分维度为自然度、具体度、一致性和可信度。</p>
        </div>
        <div id="vhReviewWorkbench" class="vh-review-workbench">
          <div class="panel-heading">
            <div>
              <h3>Human Review Workbench（真人盲评工作台）</h3>
              <p>评审时隐藏虚拟人身份、模型、自动分和修复路径，只展示场景、问题和回答。</p>
            </div>
          </div>
          <div class="vh-review-controls">
            <div>
              <label for="vhReviewReviewerInput">评审人名称</label>
              <input id="vhReviewReviewerInput" maxlength="120" placeholder="例如：chen">
            </div>
            <button id="vhReviewStartButton" type="button">开始 / 继续盲评</button>
            <button id="vhReviewExitButton" type="button" hidden>退出盲评</button>
          </div>
          <p id="vhReviewStatus" class="status">选择一条已完成的历史评测并填写评审人名称。</p>
          <div id="vhReviewCard" class="vh-review-card" hidden>
            <div class="panel-heading">
              <div>
                <h4 id="vhReviewSampleLabel">匿名样本</h4>
                <p id="vhReviewCase" class="status"></p>
              </div>
              <strong id="vhReviewProgress">0 / 0</strong>
            </div>
            <div class="vh-review-context">
              <div><strong>产品或场景</strong><p id="vhReviewScenario"></p></div>
              <div><strong>访谈问题</strong><p id="vhReviewQuestion"></p></div>
            </div>
            <div id="vhReviewAnswer" class="vh-review-answer"></div>
            <p class="vh-scientific-note"><strong>评分原则：</strong>不要根据自己是否认同回答打分，只评语言质量、信息具体性、前后一致性和事实边界。</p>
            <div id="vhReviewRubric" class="vh-review-rubric"></div>
            <div class="vh-review-score-grid">
              <div><label for="vhReviewNaturalness">自然度</label><select id="vhReviewNaturalness"><option value="">请选择</option><option value="1">1 · 很差</option><option value="2">2 · 较差</option><option value="3">3 · 可用</option><option value="4">4 · 良好</option><option value="5">5 · 很好</option></select></div>
              <div><label for="vhReviewSpecificity">具体度</label><select id="vhReviewSpecificity"><option value="">请选择</option><option value="1">1 · 很差</option><option value="2">2 · 较差</option><option value="3">3 · 可用</option><option value="4">4 · 良好</option><option value="5">5 · 很好</option></select></div>
              <div><label for="vhReviewConsistency">一致性</label><select id="vhReviewConsistency"><option value="">请选择</option><option value="1">1 · 很差</option><option value="2">2 · 较差</option><option value="3">3 · 可用</option><option value="4">4 · 良好</option><option value="5">5 · 很好</option></select></div>
              <div><label for="vhReviewCredibility">可信度</label><select id="vhReviewCredibility"><option value="">请选择</option><option value="1">1 · 很差</option><option value="2">2 · 较差</option><option value="3">3 · 可用</option><option value="4">4 · 良好</option><option value="5">5 · 很好</option></select></div>
            </div>
            <h4>问题标签（可多选）</h4>
            <div id="vhReviewIssueTags" class="vh-review-tags"></div>
            <label for="vhReviewNote">评审备注（可选）</label>
            <textarea id="vhReviewNote" maxlength="700" placeholder="记录具体哪一句让你觉得自然或不自然。"></textarea>
            <div class="actions">
              <button id="vhReviewPreviousButton" type="button">上一条</button>
              <button id="vhReviewSkipButton" type="button">跳过 / 下一条</button>
              <button id="vhReviewSaveButton" type="button">保存并进入下一条</button>
            </div>
          </div>
        </div>
        <div id="vhQualityResults" class="vh-research-results"></div>
      </section>

      <section id="vhHistoryView" class="vh-view" data-vh-view="history" hidden>
        <div class="actions">
          <span id="vhHistoryStatus" class="status">删除历史不会影响基础 Agent、Cohort 或虚拟人档案。</span>
        </div>
        <div class="vh-history-grid">
          <div>
            <h3>访谈会话</h3>
            <div id="vhHistorySessions" class="vh-history-results"></div>
          </div>
          <div>
            <h3>多人调研</h3>
            <div id="vhHistoryResearch" class="vh-history-results"></div>
          </div>
        </div>
        <div id="vhHistoryDetail" class="vh-detail" hidden></div>
      </section>
    </section>

    <section class="panel" id="evidencePanel" data-workspace-panel="data" hidden>
      <div class="panel-heading">
        <div><h2>Evidence & Calibration（证据与校准）</h2><p>区分真实、推导、规则、LLM 与模拟证据；只有审核接纳的真实观测可以更新 baseline。</p></div>
        <button id="refreshEvidenceButton" type="button">Refresh（刷新）</button>
      </div>
      <div id="evidenceSummaryResults" class="cohort-results"></div>
      <h3>Register observed source（登记真实观测来源）</h3>
      <div class="filter-grid">
        <div><label for="evidenceSourceName">Source name（来源名称）</label><input id="evidenceSourceName" placeholder="2026 Q3 pilot transactions"></div>
        <div><label for="evidenceSourceProvider">Provider（提供方）</label><input id="evidenceSourceProvider" placeholder="Client authorized dataset"></div>
        <div><label for="evidenceSourceUri">Source URI（来源链接）</label><input id="evidenceSourceUri" type="url" placeholder="https://..."></div>
        <div><label for="evidenceSourceLicense">License / permission（许可或授权）</label><input id="evidenceSourceLicense" placeholder="Internal authorized / CC BY 4.0"></div>
        <div><label for="evidenceSourceVersion">Source version（来源版本）</label><input id="evidenceSourceVersion" placeholder="2026-08"></div>
        <div><label for="evidenceSourceGeography">Geography（地域）</label><input id="evidenceSourceGeography" placeholder="China / Fujian / Xiamen"></div>
        <div><label for="evidenceSourceConfidence">Confidence（来源可信度）</label><input id="evidenceSourceConfidence" type="number" min="0" max="1" step="0.01" value="0.50"></div>
        <div><label for="evidenceSourceMethod">Methodology（采集方法）</label><input id="evidenceSourceMethod" placeholder="Observed purchases among eligible users"></div>
      </div>
      <div class="actions"><button id="registerEvidenceSourceButton" type="button">Register Source（登记来源）</button><span id="evidenceSourceStatus" class="status"></span></div>
      <h3>Calibration candidate（校准候选数据）</h3>
      <div class="filter-grid">
        <div><label for="calibrationEvidenceSource">Observed source（真实来源）</label><select id="calibrationEvidenceSource"></select></div>
        <div><label for="calibrationProductCategory">Product category（产品类别）</label><select id="calibrationProductCategory"><option value="financial_service">financial_service（金融服务）</option><option value="consumer_subscription">consumer_subscription（消费订阅）</option><option value="ai_productivity">ai_productivity（AI 效率工具）</option><option value="ai_learning">ai_learning（AI 学习）</option><option value="ecommerce">ecommerce（电商）</option><option value="social_community">social_community（社交社区）</option><option value="health_service">health_service（医疗健康）</option><option value="generic">generic（通用）</option></select></div>
        <div><label for="calibrationBehaviorStage">Behavior stage（行为阶段）</label><select id="calibrationBehaviorStage"><option value="adoption">adoption（采用）</option><option value="awareness">awareness（认知）</option><option value="consideration">consideration（考虑）</option><option value="trial">trial（试用）</option><option value="purchase">purchase（购买）</option><option value="renewal">renewal（续费）</option><option value="retention">retention（留存）</option><option value="churn">churn（流失）</option></select></div>
        <div><label for="calibrationSuccesses">Successes（成功人数）</label><input id="calibrationSuccesses" type="number" min="0" step="1"></div>
        <div><label for="calibrationTrials">Trials（有效样本数）</label><input id="calibrationTrials" type="number" min="1" step="1"></div>
        <div><label for="calibrationSubmittedBy">Submitted by（提交人）</label><input id="calibrationSubmittedBy" placeholder="researcher name"></div>
        <div><label for="calibrationObservedStart">Observed start（观测开始）</label><input id="calibrationObservedStart" type="date"></div>
        <div><label for="calibrationObservedEnd">Observed end（观测结束）</label><input id="calibrationObservedEnd" type="date"></div>
      </div>
      <div class="actions"><button id="submitCalibrationCandidateButton" type="button">Submit for Review（提交审核）</button><span id="calibrationCandidateStatus" class="status"></span></div>
      <div class="filter-grid">
        <div><label for="calibrationReviewer">Reviewer（审核人）</label><input id="calibrationReviewer" placeholder="reviewer name"></div>
        <div><label for="calibrationReviewNote">Review note（审核说明）</label><input id="calibrationReviewNote" placeholder="Verified source, sample and denominator"></div>
      </div>
      <div id="calibrationCandidateResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="modelBenchmarkPanel" data-workspace-panel="data" hidden>
      <div class="panel-heading">
        <div>
          <h2>Local Model Benchmark（本地模型基准）</h2>
          <p>在相同虚拟人、问题和场景下重复运行已安装模型，比较结构可靠性、稳定性、差异度和速度；该结果不代表市场预测准确率。</p>
        </div>
        <button id="refreshModelBenchmarksButton" type="button">Refresh（刷新）</button>
      </div>
      <div class="filter-grid">
        <div><label for="modelBenchmarkName">Benchmark name（基准名称）</label><input id="modelBenchmarkName" value="Qwen 虚拟人对比"></div>
        <div><label for="modelBenchmarkSuiteType">Suite type（验证套件）</label><select id="modelBenchmarkSuiteType"><option value="quick" selected>Quick Suite（3类场景，推荐）</option><option value="custom">Custom Case（单个自定义案例）</option></select></div>
        <div><label for="modelBenchmarkRepeats">Repeats（重复次数）</label><select id="modelBenchmarkRepeats"><option value="1">1</option><option value="2">2</option><option value="3" selected>3</option></select></div>
        <div><label for="modelBenchmarkRunSelect">Saved benchmark（历史基准）</label><select id="modelBenchmarkRunSelect"><option value="">暂无历史基准</option></select></div>
      </div>
      <div class="model-benchmark-config">
        <div>
          <label>Models（模型，选择 2–3 个）</label>
          <div id="modelBenchmarkModels" class="model-benchmark-options"></div>
        </div>
        <div>
          <label>Virtual Humans（虚拟人；Quick Suite 选择 6–12 个）</label>
          <div id="modelBenchmarkProfiles" class="model-benchmark-options"></div>
        </div>
      </div>
      <div id="modelBenchmarkQuickCases" class="benchmark-case-list">
        <div><strong>01 产品概念与价值</strong><span>检验产品价值、工作生活依据与开始使用意愿</span></div>
        <div><strong>02 价格、优惠与续费</strong><span>区分首月优惠吸引力和恢复原价后的长期压力</span></div>
        <div><strong>03 隐私、信任与数据边界</strong><span>检验数据使用、信任保障和决策变化条件</span></div>
      </div>
      <div id="modelBenchmarkCustomCase" class="filter-grid" hidden>
        <div><label for="modelBenchmarkQuestion">Question（统一问题）</label><textarea id="modelBenchmarkQuestion">你会考虑购买这个产品吗？请说明最关键的原因。</textarea></div>
        <div><label for="modelBenchmarkScenario">Scenario（统一场景）</label><textarea id="modelBenchmarkScenario">一款月费29元的AI效率工具，提供7天免费试用，需要上传部分工作资料，并可随时取消订阅。</textarea></div>
      </div>
      <div class="actions">
        <button id="runModelBenchmarkButton" class="primary" type="button">Run Benchmark（运行基准）</button>
        <span id="modelBenchmarkStatus" class="status">Quick Suite 需要 6–12 个虚拟人、2–3 个模型和 3 次重复；首次加载模型会计入延迟。</span>
      </div>
      <div id="modelBenchmarkResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="marketDataPanel" data-workspace-panel="data" hidden>
      <div class="panel-heading">
        <div><h2>Market Data（真实市场数据）</h2><p>管理冻结的市场数据来源、许可和时间快照。</p></div>
      </div>
      <div class="filter-grid">
        <div>
          <label for="marketSourceSelect">Data source（数据来源）</label>
          <select id="marketSourceSelect"></select>
        </div>
        <div>
          <label for="marketFileInput">CSV / JSON file（CSV / JSON 文件）</label>
          <input id="marketFileInput" type="file" accept=".csv,.json,text/csv,application/json">
        </div>
        <div>
          <label for="worldBankStartYear">World Bank start year（世界银行起始年份）</label>
          <input id="worldBankStartYear" type="number" min="1960" max="2100" value="2018">
        </div>
        <div>
          <label for="worldBankEndYear">World Bank end year（世界银行结束年份）</label>
          <input id="worldBankEndYear" type="number" min="1960" max="2100">
        </div>
      </div>
      <div class="actions">
        <button id="syncWorldBankButton" type="button">Sync World Bank（同步世界银行）</button>
        <button id="importMarketDataButton" type="button">Import Market Data（导入市场数据）</button>
        <span id="marketDataStatus" class="status"></span>
      </div>
      <div id="marketDataResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="evaluationPanel" data-workspace-panel="data" hidden>
      <div class="panel-heading">
        <div><h2>Model Evaluation</h2><p>导入真实结果并比较 Rule、LLM 与 Hybrid 的误差。</p></div>
      </div>
      <div class="readiness-banner needs_review">
        <strong>Verified observed sources（已核验观测源）</strong>
        <p>中国主参考：World Bank Global Findex 2025（中国 2024，公开加权汇总，DOI 10.48529/8qab-jz64）。用于市场与人群参考，不自动校准。</p>
        <p>交易回归：COFINFAD（哥伦比亚 2023，3,159,157 笔交易，CC BY 4.0）。仅作跨市场工程测试。</p>
        <div class="actions">
          <button id="importFindexChinaButton" type="button">Import China Findex Reference</button>
          <button id="importCofinfadButton" type="button">Import COFINFAD Benchmark</button>
          <span id="observedValidationStatus" class="status"></span>
        </div>
        <div id="observedValidationResults"></div>
      </div>
      <div class="filter-grid">
        <div>
          <label for="evaluationDatasetName">Dataset name</label>
          <input id="evaluationDatasetName" placeholder="2026 Q3 product pilot">
        </div>
        <div>
          <label for="evaluationDefaultSplit">Default split</label>
          <select id="evaluationDefaultSplit">
            <option value="test">test（测试集）</option>
            <option value="calibration">calibration（校准集）</option>
            <option value="train">train（训练集）</option>
          </select>
        </div>
        <div>
          <label for="evaluationSourceConfidence">Source confidence</label>
          <input id="evaluationSourceConfidence" type="number" min="0" max="1" step="0.01" value="0.70">
        </div>
        <div>
          <label for="evaluationFileInput">CSV / JSON file</label>
          <input id="evaluationFileInput" type="file" accept=".csv,.json,text/csv,application/json">
        </div>
      </div>
      <div class="evaluation-source-grid">
        <div>
          <label for="evaluationSourceName">Source name</label>
          <input id="evaluationSourceName" placeholder="Pilot survey or transaction log">
        </div>
        <div>
          <label for="evaluationSourceUri">Source URI</label>
          <input id="evaluationSourceUri" type="url" placeholder="https://...">
        </div>
        <div>
          <label for="evaluationLicense">License / permission</label>
          <input id="evaluationLicense" placeholder="Internal authorized / CC BY 4.0">
        </div>
        <label class="evaluation-demo-control" for="evaluationSyntheticDemo">
          <input id="evaluationSyntheticDemo" type="checkbox">
          <span>Synthetic/demo dataset（合成或演示数据集）</span>
        </label>
      </div>
      <div class="actions">
        <button id="importEvaluationButton" type="button">Import Evaluation Data</button>
        <button id="downloadEvaluationTemplateButton" type="button">Download CSV Template</button>
        <span id="evaluationImportStatus" class="status"></span>
      </div>
      <div id="evaluationDatasetResults" class="cohort-results"></div>

      <div class="evaluation-run-grid">
        <div>
          <label for="evaluationDatasetSelect">Evaluation dataset</label>
          <select id="evaluationDatasetSelect">
            <option value="">No imported datasets（暂无已导入数据集）</option>
          </select>
          <div class="evaluation-model-options" aria-label="Models to evaluate">
            <label><input name="evaluationModel" type="checkbox" value="rule" checked> Rule（规则模型）</label>
            <label><input name="evaluationModel" type="checkbox" value="llm" checked> LLM（大语言模型）</label>
            <label><input name="evaluationModel" type="checkbox" value="hybrid" checked> Hybrid（混合模型）</label>
          </div>
        </div>
        <div>
          <label for="evaluationSplitSelect">Evaluation split</label>
          <select id="evaluationSplitSelect">
            <option value="test">test（测试集）</option>
            <option value="calibration">calibration（校准集）</option>
            <option value="train">train（训练集）</option>
            <option value="all">all（全部）</option>
          </select>
        </div>
      </div>
      <div class="actions">
        <button id="runEvaluationButton" type="button" disabled>Run Evaluation</button>
        <span id="evaluationStatus" class="status"></span>
      </div>
      <div id="evaluationResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="traitCalibrationPanel" data-workspace-panel="data" hidden>
      <div class="panel-heading">
        <div><h2>Trait Data Calibration</h2><p>检查心理特征的数据来源、版本、覆盖率和许可。</p></div>
      </div>
      <div id="traitCalibrationStatus" class="status">Loading calibration provenance...</div>
      <div id="traitCalibrationResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="agentInspectorPanel" data-workspace-panel="population" hidden>
      <div class="panel-heading">
        <div><h2>Agent Inspector</h2><p>检查基础 Agent、Persona、权重和决策历史。</p></div>
      </div>
      <div class="inspector-controls">
        <div>
          <label for="agentIdInput">Agent ID</label>
          <input id="agentIdInput" placeholder="agent_... or persona_...">
        </div>
        <div class="actions">
          <button id="inspectAgentButton" type="button">Inspect Agent</button>
        </div>
      </div>
      <div id="agentDetailStatus" class="status"></div>
      <div id="agentDetailResults" class="cohort-results"></div>
    </section>

    <section class="panel" id="assistantPanel" data-workspace-panel="assistant" hidden>
      <div class="panel-heading">
        <div><h2>System Assistant</h2><p>查询本地项目资料、数据和运行结果。</p></div>
      </div>
      <label for="message">Your question</label>
      <textarea id="message" placeholder="Ask a question about your local docs..."></textarea>

      <div class="actions">
        <button id="sendButton" type="button">Send</button>
        <button id="runAgentButton" type="button">Run Agent</button>
        <span id="status" class="status"></span>
      </div>

      <div class="section">
        <h2>User Message</h2>
        <div id="userMessage" class="message-box">No message yet.</div>
      </div>

      <div class="section">
        <h2>Reply</h2>
        <div id="reply" class="reply">No reply yet.</div>
      </div>

      <div class="section">
        <h2>Sources</h2>
        <div id="sources" class="sources">No sources yet.</div>
      </div>

      <div class="feedback">
        <label for="correctedReply">Feedback</label>
        <textarea id="correctedReply" placeholder="Enter corrected answer here..."></textarea>
        <div class="actions">
          <button id="saveFeedbackButton" type="button">Save Feedback</button>
          <span id="feedbackStatus" class="status"></span>
        </div>
      </div>
    </section>
        </div>
      </main>
    </div>
  </div>

  <script>
    const UI_ZH_LABELS = Object.freeze({
      "Synthetic Population Agent": "合成人口智能体",
      "Cohort Builder": "人群构建器",
      "System Assistant": "系统助手",
      "Province": "省份",
      "City": "城市",
      "County": "区县",
      "Age group": "年龄组",
      "Gender": "性别",
      "Urban/rural": "城乡类型",
      "Education": "教育水平",
      "Income": "收入水平",
      "Year": "数据年份",
      "Min weight": "最小代表权重",
      "Sample size": "样本数量",
      "Privacy concern": "隐私担忧",
      "Innovation adoption": "创新接受度",
      "Price sensitivity": "价格敏感度",
      "Minimum": "下限",
      "Maximum": "上限",
      "Any": "不限",
      "female": "女性",
      "male": "男性",
      "urban": "城市",
      "rural": "乡村",
      "total": "全部",
      "low": "低",
      "middle": "中",
      "high": "高",
      "Run Cohort Query": "筛选人群",
      "Save Cohort Only": "仅保存人群",
      "Add to Comparison": "加入对比",
      "Clear": "清空",
      "Cohort name": "人群名称",
      "AI Agent sample size": "AI Agent 样本数量",
      "LLM stability repeats": "LLM 稳定性重复次数",
      "Scenario": "模拟场景",
      "Run Simulation": "运行规则模拟",
      "Run AI Agents": "运行 AI Agent",
      "Generate Report": "生成报告",
      "Actual adoption rate": "真实采用率",
      "Observed flags": "观测标签",
      "Calibration notes": "校准备注",
      "Submit Feedback": "提交真实反馈",
      "Cohort Comparison": "人群对比",
      "Comparison name": "对比名称",
      "AI Agents per Cohort": "每个人群的 AI Agent 数量",
      "Shared scenario": "统一模拟场景",
      "Run Comparison": "运行人群对比",
      "Run Comparison AI Agents": "运行对比 AI Agent",
      "Generate Comparison Report": "生成对比报告",
      "Market Data": "真实市场数据",
      "Data source": "数据来源",
      "World Bank start year": "世界银行起始年份",
      "World Bank end year": "世界银行结束年份",
      "Sync World Bank": "同步世界银行",
      "Import Market Data": "导入市场数据",
      "Market context": "市场数据上下文",
      "Market data snapshots": "市场数据快照",
      "Model Evaluation": "模型验证与评估",
      "Dataset name": "数据集名称",
      "Default split": "默认数据分区",
      "Source confidence": "数据来源可信度",
      "CSV / JSON file": "CSV / JSON 文件",
      "Source name": "数据来源名称",
      "Source URI": "数据来源链接",
      "License / permission": "许可或授权",
      "Import Evaluation Data": "导入评估数据",
      "Import China Findex Reference": "导入中国 Findex 参考数据",
      "Import COFINFAD Benchmark": "导入 COFINFAD 基准",
      "Download CSV Template": "下载 CSV 模板",
      "Evaluation dataset": "评估数据集",
      "Evaluation split": "评估数据分区",
      "Run Evaluation": "运行模型评估",
      "Data quality": "数据质量",
      "Model comparison": "模型对比",
      "Worst segment errors": "误差最大的细分人群",
      "Largest case errors": "误差最大的单个案例",
      "Reproducibility": "可复现信息",
      "Model": "模型",
      "Cases": "案例数",
      "Run ID": "运行 ID",
      "Execution": "执行方式",
      "Samples": "样本数",
      "Mean": "均值",
      "Range": "范围",
      "Completed": "已完成",
      "Failed": "失败",
      "Created": "创建时间",
      "Repeats": "重复次数",
      "Run ledger": "运行账本",
      "Explicit evaluation links": "显式评估关联",
      "MAE": "平均绝对误差",
      "RMSE": "均方根误差",
      "Brier": "Brier 分数",
      "Log Loss": "对数损失",
      "Bias": "预测偏差",
      "Calibration error": "校准误差",
      "Within 10pp": "误差在 10 个百分点内",
      "Validation status": "验证状态",
      "Segment": "细分人群",
      "Predicted": "预测值",
      "Actual": "真实值",
      "Error": "误差",
      "Predictions": "预测记录数",
      "Sample-size coverage": "样本量覆盖率",
      "Rule coverage": "规则模型覆盖率",
      "LLM coverage": "大语言模型覆盖率",
      "Hybrid coverage": "混合模型覆盖率",
      "Observation-period coverage": "观察周期覆盖率",
      "Scenario-context coverage": "场景上下文覆盖率",
      "Dataset type": "数据集类型",
      "Trait Data Calibration": "心理与行为特征数据校准",
      "Agent Inspector": "Agent 检查器",
      "Agent ID": "Agent 唯一编号",
      "Inspect Agent": "查看 Agent",
      "Chat": "项目问答",
      "Your question": "你的问题",
      "Send": "发送",
      "Run Agent": "运行项目助手",
      "User Message": "用户消息",
      "Reply": "回复",
      "Sources": "资料来源",
      "Feedback": "纠正反馈",
      "Save Feedback": "保存反馈",
      "Active measurements": "当前生效的测量数据",
      "Source registry": "数据来源登记表",
      "Match diagnostics": "匹配诊断",
      "Population basis": "人口基础",
      "population base version": "人口底盘版本",
      "data year": "数据年份",
      "canonical scope": "标准统计范围",
      "statistical level": "统计层级",
      "effective urban/rural": "生效城乡范围",
      "census reference population": "普查参考人口",
      "canonical source population": "标准来源人口",
      "Agent universe weight": "Agent 总体权重",
      "selected represented population": "筛选后代表人口",
      "Agent generation coverage": "Agent 生成覆盖率",
      "selection share": "筛选占比",
      "source / represented cells": "来源单元 / 已代表单元",
      "overlap control": "层级重叠控制",
      "warnings": "数据警告",
      "Average traits": "平均心理与行为特征",
      "Top tags": "主要标签",
      "Trait sources": "特征数据来源",
      "Region adjustments": "地区调节",
      "City tier adjustments": "城市等级调节",
      "Age distribution": "年龄分布",
      "Income distribution": "收入分布",
      "Province distribution": "省份分布",
      "Sample agents": "Agent 样本",
      "Dynamic baseline": "动态基准采用率",
      "Baseline model ID": "基准模型编号",
      "Baseline model version": "基准模型版本",
      "Evidence status": "证据验证状态",
      "Observed trials": "真实观测样本数",
      "Effective sample size": "有效样本量",
      "Evidence records": "证据记录数",
      "Fallback used": "是否使用上级回退",
      "Risk flags": "风险标签",
      "Scenario profile": "场景解析结果",
      "Calibration application": "校准应用情况",
      "Key drivers": "关键驱动因素",
      "Factor graph contributions": "因子图贡献",
      "Explanation tree": "解释树",
      "LLM virtual-agent simulation": "LLM 虚拟人模拟",
      "Sampling diagnostics": "抽样诊断",
      "AI-identified drivers": "AI 识别的驱动因素",
      "AI-identified barriers": "AI 识别的阻碍因素",
      "Individual Agent decisions": "单个 Agent 决策",
      "Selected simulation decision": "当前模拟决策",
      "Behavioral Persona": "行为型虚拟人",
      "Base synthetic Agent": "基础合成 Agent",
      "Trait calculation trace": "特征计算过程",
      "Adjustments": "调节项",
      "Provenance and lineage": "数据来源与继承关系",
      "Confidence interpretation": "可信度说明",
      "Decision history": "历史决策",
      "Calibration recommendation": "校准建议",
      "Calibration version": "校准版本",
      "Generated report": "生成的报告",
      "Unified results": "统一对比结果",
      "Pairwise trait and factor differences": "两两特征与因子差异",
      "Decision support": "决策支持",
      "Comparison report": "人群对比报告",
      "Trait": "特征",
      "Measurement": "测量方式",
      "Anchor": "标准化锚点",
      "Sample": "样本",
      "Source": "来源",
      "Confidence": "可信度",
      "Use terms": "使用条款",
      "Status": "状态",
      "Coverage": "覆盖率",
      "Commercial use": "商业使用",
      "Decision": "决策",
      "Hybrid / Final Decision": "混合概率 / 最终决策",
      "Consistency": "一致性检查",
      "Value": "类别值",
      "Weight": "代表权重",
      "Share": "占比",
      "Step": "筛选步骤",
      "Remaining agents": "剩余 Agent",
      "ID": "编号",
      "Region": "地区",
      "Profile": "人口特征",
      "Class": "分层类别",
      "Component": "组成项",
      "Contribution": "贡献值",
      "Conditional": "阶段转化率",
      "Cumulative": "累计到达率",
      "Stage": "阶段",
      "Reached population": "到达人口",
      "Drop-off": "阶段流失",
      "Stage explanation": "阶段解释",
      "target stage": "目标阶段",
      "target hybrid probability": "目标混合概率",
      "target rule probability": "目标规则概率",
      "target reached population": "目标到达人口",
      "journey bottleneck": "旅程瓶颈",
      "trial stage": "试用阶段",
      "validation status": "验证状态",
      "requested AI Agents": "请求的 AI Agent 数",
      "completed AI Agents": "完成的 AI Agent 数",
      "fallback Agents": "回退 Agent 数",
      "stage warnings": "阶段警告数",
      "Agent": "智能体",
      "LLM adjustment": "LLM 修正",
      "Agent-specific reason": "Agent 专属理由",
      "Rule": "规则模型",
      "LLM": "大语言模型",
      "LLM residual": "LLM 残差修正",
      "Hybrid": "混合结果",
      "Reason": "决策理由",
      "Simulation": "模拟",
      "Rank": "排名",
      "Cohort": "人群",
      "Population": "代表人口",
      "Baseline": "基准值",
      "Final": "最终结果",
      "Risks": "风险",
      "Pilot priority": "试点优先级",
      "Comparison": "对比项",
      "Journey target": "旅程目标",
      "Target reach": "目标到达率",
      "Final delta": "最终结果差值",
      "Journey target delta": "旅程目标差值",
      "Baseline delta": "基准差值",
      "Confidence delta": "可信度差值",
      "Trait deltas": "特征差值",
      "Factor contribution deltas": "因子贡献差值",
      "Overlap": "人群重叠",
      "matched base agents": "匹配的基础 Agent 数",
      "represented population": "代表人口规模",
      "overall confidence": "总体可信度",
      "available AI personas": "可用 AI 虚拟人数量",
      "geography coverage": "地理覆盖率",
      "Agent weight coverage": "Agent 权重覆盖率",
      "active version": "当前版本",
      "Agent coverage": "Agent 覆盖率",
      "calibrated traits": "已校准特征数",
      "pending traits": "待校准特征数",
      "final hybrid probability": "最终混合采用概率",
      "rule adoption probability": "规则采用概率",
      "prediction source": "预测来源",
      "confidence": "可信度",
      "final estimated adopters": "预计采用人数",
      "baseline value": "基准采用率",
      "product category": "产品类别",
      "baseline confidence": "基准可信度",
      "feedback records": "反馈记录数",
      "baseline model": "基准模型",
      "evidence status": "证据验证状态",
      "observed trials": "真实观测样本数",
      "effective sample size": "有效样本量",
      "evidence records": "证据记录数",
      "stratified candidate pool": "分层候选池",
      "selected strata": "选中的分层数",
      "candidate-pool coverage": "候选池覆盖率",
      "30-run rule estimate 95% interval": "30 次规则抽样的 95% 区间",
      "sampling converged": "抽样是否收敛",
      "convergence quality": "收敛质量",
      "rule baseline": "规则基准",
      "LLM weighted": "LLM 加权结果",
      "LLM residual candidate": "LLM 完整残差候选",
      "effective residual": "LLM 实际有效修正",
      "hybrid result": "混合结果",
      "actual / requested": "实际数量 / 请求数量",
      "direct source-weight coverage": "直接来源权重覆盖率",
      "full base-agent count coverage": "基础 Agent 数量覆盖率",
      "persona-type coverage": "虚拟人类型覆盖率",
      "LLM success": "LLM 成功数",
      "weighted confidence": "加权可信度",
      "decision mismatches": "决策不一致数",
      "reason warnings": "原因警告数",
      "Agents with reason issues": "存在原因问题的 Agent",
      "factor warnings": "因素警告数",
      "Agents with factor issues": "存在因素问题的 Agent",
      "stance warnings": "态度一致性警告数",
      "Agents with stance issues": "存在态度一致性问题的 Agent",
      "Agents with stability issues": "存在稳定性问题的 Agent",
      "Rule = LLM count": "Rule 与 LLM 相同数量",
      "LLM signal quality": "LLM 信号质量",
      "LLM output quality": "LLM 输出质量",
      "effective Rule weight": "实际 Rule 权重",
      "effective LLM weight": "实际 LLM 权重",
      "residual quality weight": "残差质量权重",
      "blend strategy": "混合策略",
      "LLM stability": "LLM 稳定性",
      "LLM repeat probability std": "LLM 重复概率标准差",
      "LLM label flips": "LLM 标签变化数",
      "LLM stance / residual": "LLM 态度 / 残差",
      "LLM signal": "LLM 信号",
      "Counterfactual benchmark": "反事实方向检查",
      "benchmark status": "检查状态",
      "passed checks": "通过检查数",
      "failed checks": "失败检查数",
      "rule probability": "规则概率",
      "LLM probability": "LLM 概率",
      "LLM stance": "LLM 态度",
      "LLM adjustment level": "LLM 修正等级",
      "hybrid probability": "混合概率",
      "decision": "决策",
      "decision confidence": "决策可信度",
      "raw LLM decision": "LLM 原始决策",
      "decision consistency": "决策一致性",
      "inference status": "推理状态",
      "Parsing confidence": "解析可信度",
      "Known-field confidence": "已知字段可信度",
      "Field coverage": "字段覆盖率",
      "Scenario version": "场景版本",
      "Parser source": "解析器来源",
      "Unknown fields": "未识别字段",
      "Scenario name": "场景名称",
      "Scenario ID": "场景编号",
      "Scenario version ID": "场景版本编号",
      "Definition version": "定义版本",
      "Scenario field coverage": "场景字段覆盖率",
      "Scenario unknown fields": "场景未知字段数",
      "Freshness": "数据时效",
      "Macro demand signal": "宏观需求信号",
      "Economic outlook": "经济前景",
      "Case": "检查项",
      "Changed field": "变更字段",
      "Probability": "概率",
      "Expected direction": "预期方向",
      "Result": "结果",
      "Factor": "因子",
      "Explanation": "解释",
      "Evidence": "证据",
      "Agent kind": "Agent 类型",
      "base population weight": "基础人口权重",
      "represented weight": "代表权重",
      "Persona weight share": "虚拟人权重占比",
      "trait confidence": "特征可信度",
      "Agent version": "Agent 版本",
      "Demographic estimate": "人口统计估计",
      "Region/city delta": "地区/城市修正",
      "Source delta": "数据来源修正",
      "Before joint": "联合校准前",
      "Joint delta": "联合分布修正",
      "Base value": "基础值",
      "Persona delta": "Persona 修正",
      "After Persona": "应用 Persona 后",
      "Feedback delta": "反馈修正",
      "Effective value": "最终生效值",
      "actual rate": "真实采用率",
      "prediction error": "预测误差",
      "observed stage": "观测阶段",
      "actual stage rate": "真实阶段转化率",
      "predicted stage rate": "预测阶段转化率",
      "stage prediction error": "阶段预测误差",
      "compared Cohorts": "对比人群数",
      "version compatibility": "版本兼容性",
      "population relationship": "人群关系"
    });

    const BILINGUAL_UI_SELECTOR = "h1, h2, h3, h4, label, button, th, option, .metric-label";

    function applyBilingualUiLabels(root = document) {
      if (!root) return;
      const elements = [];
      if (root.nodeType === Node.ELEMENT_NODE && root.matches(BILINGUAL_UI_SELECTOR)) {
        elements.push(root);
      }
      if (root.querySelectorAll) {
        elements.push(...root.querySelectorAll(BILINGUAL_UI_SELECTOR));
      }
      for (const element of elements) {
        if (element.children.length > 0) continue;
        const english = element.textContent.trim();
        const chinese = UI_ZH_LABELS[english];
        if (!chinese) continue;
        element.title = element.title || english;
        if (element.matches("button, option")) {
          element.textContent = chinese;
          continue;
        }
        element.innerHTML = `<span class="ui-label-zh">${chinese}</span><span class="ui-label-en">${english}</span>`;
      }
    }

    applyBilingualUiLabels(document);
    const bilingualUiObserver = new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        for (const node of mutation.addedNodes) {
          applyBilingualUiLabels(node.nodeType === Node.TEXT_NODE ? node.parentElement : node);
        }
      }
    });
    bilingualUiObserver.observe(document.querySelector("main"), {childList: true, subtree: true});

    const WORKSPACE_CONFIG = Object.freeze({
      overview: {
        title: "研究总览",
        description: "从真实人口底盘到加权 Agent 决策的统一工作台。"
      },
      population: {
        title: "人群与 Cohort",
        description: "筛选、保存、比较并检查带人口权重的合成 Agent。"
      },
      "research-agent": {
        title: "产品研究",
        description: "描述研究任务或选用已保存人群，接着访谈、试跑或比较方案。"
      },
      "virtual-humans": {
        title: "虚拟人调研",
        description: "稳定身份、事实约束、自动质检与带评分锚点真人盲评的 Stage 15.1 工作区。"
      },
      simulation: {
        title: "场景与模拟",
        description: "配置产品场景、市场上下文和单次、旅程或连续模拟。"
      },
      "scene-editor": {
        title: "场景编辑器",
        description: "检查产品、定价和目标行为，保存后可在产品研究中使用。"
      },
      studies: {
        title: "研究设计",
        description: "冻结研究问题、Cohort、场景版本、模型矩阵与证据边界。"
      },
      results: {
        title: "结果与报告",
        description: "集中查看模拟指标、Agent 决策、周期变化和研究报告。"
      },
      data: {
        title: "数据与模型",
        description: "管理市场数据、Trait 校准、真实结果和模型评估。"
      },
      assistant: {
        title: "系统助手",
        description: "查询当前项目资料、数据库信息和运行结果。"
      }
    });

    const workspaceTitle = document.getElementById("workspaceTitle");
    const workspaceDescription = document.getElementById("workspaceDescription");
    const workspacePanels = [...document.querySelectorAll("[data-workspace-panel]")];
    const workspaceNavButtons = [...document.querySelectorAll(".workspace-nav-button")];
    const appContextCohort = document.getElementById("appContextCohort");
    const appContextScenario = document.getElementById("appContextScenario");
    const appContextMode = document.getElementById("appContextMode");
    const appContextModelSelect = document.getElementById("appContextModelSelect");
    const DEFAULT_MODEL_NAME = "qwen2.5:3b";
    const MODEL_STORAGE_KEY = "synthetic-population.selected-model";

    function selectedModelName() {
      return appContextModelSelect.value || DEFAULT_MODEL_NAME;
    }

    async function loadOllamaModels() {
      let storedModel = "";
      try {
        storedModel = window.localStorage.getItem(MODEL_STORAGE_KEY) || "";
      } catch (error) {
        storedModel = "";
      }
      try {
        const response = await fetch("/ollama/models");
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取 Ollama 模型。"));
        const names = (data.models || []).map((model) => model.name).filter(Boolean);
        if (!names.length) throw new Error("Ollama 中还没有已安装模型。");
        installedOllamaModels = names;
        appContextModelSelect.innerHTML = names.map((name) =>
          `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`
        ).join("");
        appContextModelSelect.value = names.includes(storedModel)
          ? storedModel
          : names.includes(data.default_model)
            ? data.default_model
            : names[0];
        appContextModelSelect.title = `已安装 ${names.length} 个 Ollama 模型`;
        renderModelBenchmarkSelectors();
        renderStudyModelOptions();
      } catch (error) {
        installedOllamaModels = [DEFAULT_MODEL_NAME];
        appContextModelSelect.innerHTML = `<option value="${DEFAULT_MODEL_NAME}">${DEFAULT_MODEL_NAME}</option>`;
        appContextModelSelect.title = error.message;
        renderModelBenchmarkSelectors();
        renderStudyModelOptions();
      }
    }

    function setActiveWorkspace(workspace, options = {}) {
      const quick = workspace === "simulation";
      const selected = quick ? "research-agent" : WORKSPACE_CONFIG[workspace] ? workspace : "overview";
      for (const panel of workspacePanels) {
        panel.hidden = panel.dataset.workspacePanel !== (selected === "scene-editor" ? "simulation" : selected);
      }
      for (const button of workspaceNavButtons) {
        const active = button.dataset.workspaceTarget === (selected === "scene-editor" ? "research-agent" : selected);
        button.classList.toggle("active", active);
        if (active) {
          button.setAttribute("aria-current", "page");
        } else {
          button.removeAttribute("aria-current");
        }
      }
      workspaceTitle.textContent = WORKSPACE_CONFIG[selected].title;
      workspaceDescription.textContent = WORKSPACE_CONFIG[selected].description;
      document.title = `${WORKSPACE_CONFIG[selected].title} · Synthetic Population`;
      if (options.updateHash !== false) {
        history.replaceState(null, "", `#workspace=${selected}${quick ? "&mode=simulate" : ""}`);
      }
      if (options.scroll !== false) {
        window.scrollTo({top: 0, behavior: "smooth"});
      }
      if (selected === "virtual-humans") {
        queueMicrotask(() => {
          loadVirtualHumanCohorts(options.cohortId);
          loadVirtualHumanProfiles();
        });
      }
      if (selected === "studies") queueMicrotask(() => refreshStudyChoices());
      if (selected === "research-agent") {
        document.dispatchEvent(new CustomEvent("research-agent:open", {detail: {cohortId: options.cohortId, quick}}));
      }
    }

    function selectedWorkspaceFromHash() {
      const match = location.hash.match(/workspace=([a-z-]+)/);
      return match && WORKSPACE_CONFIG[match[1]] ? match[1] : "overview";
    }

    function updateAppContext() {
      const cohortName = document.getElementById("cohortNameInput")?.value.trim();
      const scenarioSelect = document.getElementById("savedScenarioSelect");
      const scenarioText = document.getElementById("scenarioInput")?.value.trim();
      const selectedScenario = scenarioSelect?.selectedOptions?.[0]?.textContent.trim();
      const simulationMode = document.querySelector('input[name="simulationMode"]:checked')?.value || "single";
      const modeLabels = {single: "单一结果", journey: "行为旅程", continuous: "连续 Agent"};
      appContextCohort.textContent = cohortName || "未命名人群";
      appContextScenario.textContent = scenarioSelect?.value
        ? selectedScenario
        : scenarioText
          ? scenarioText.slice(0, 18)
          : "临时场景";
      appContextMode.textContent = modeLabels[simulationMode] || simulationMode;
    }

    document.addEventListener("click", (event) => {
      const workspaceTarget = event.target.closest("[data-workspace-target]");
      if (!workspaceTarget) return;
      setActiveWorkspace(workspaceTarget.dataset.workspaceTarget);
    });

    window.addEventListener("hashchange", () => {
      setActiveWorkspace(selectedWorkspaceFromHash(), {updateHash: false});
    });

    setActiveWorkspace(selectedWorkspaceFromHash(), {
      updateHash: false,
      scroll: false
    });

    const messageInput = document.getElementById("message");
    const sendButton = document.getElementById("sendButton");
    const runAgentButton = document.getElementById("runAgentButton");
    const statusText = document.getElementById("status");
    const userMessageBox = document.getElementById("userMessage");
    const replyBox = document.getElementById("reply");
    const sourcesBox = document.getElementById("sources");
    const correctedReplyInput = document.getElementById("correctedReply");
    const saveFeedbackButton = document.getElementById("saveFeedbackButton");
    const feedbackStatus = document.getElementById("feedbackStatus");
    const runCohortButton = document.getElementById("runCohortButton");
    const saveCohortButton = document.getElementById("saveCohortButton");
    const savedCohortActions = document.getElementById("savedCohortActions");
    const agentCohortButton = document.getElementById("agentCohortButton");
    const interviewCohortButton = document.getElementById("interviewCohortButton");
    const studyCohortButton = document.getElementById("studyCohortButton");
    const saveComparisonCohortButton = document.getElementById("saveComparisonCohortButton");
    const runSimulationButton = document.getElementById("runSimulationButton");
    const runAgentSimulationButton = document.getElementById("runAgentSimulationButton");
    const generateReportButton = document.getElementById("generateReportButton");
    const submitCalibrationButton = document.getElementById("submitCalibrationButton");
    const simulationModeInputs = [...document.querySelectorAll('input[name="simulationMode"]')];
    const continuousControls = document.getElementById("continuousControls");
    const continuousNameInput = document.getElementById("continuousNameInput");
    const continuousSimulationSelect = document.getElementById("continuousSimulationSelect");
    const continuousAsOfInput = document.getElementById("continuousAsOfInput");
    const continuousStepMonthsInput = document.getElementById("continuousStepMonthsInput");
    const startContinuousButton = document.getElementById("startContinuousButton");
    const continueContinuousButton = document.getElementById("continueContinuousButton");
    const deleteContinuousButton = document.getElementById("deleteContinuousButton");
    const continuousStatus = document.getElementById("continuousStatus");
    const journeyFeedbackPanel = document.getElementById("journeyFeedbackPanel");
    const journeyFeedbackStage = document.getElementById("journeyFeedbackStage");
    const journeyFeedbackDenominator = document.getElementById("journeyFeedbackDenominator");
    const journeyFeedbackObserved = document.getElementById("journeyFeedbackObserved");
    const journeyFeedbackSource = document.getElementById("journeyFeedbackSource");
    const journeyFeedbackNotes = document.getElementById("journeyFeedbackNotes");
    const submitJourneyFeedbackButton = document.getElementById("submitJourneyFeedbackButton");
    const journeyFeedbackStatus = document.getElementById("journeyFeedbackStatus");
    const journeyFeedbackResults = document.getElementById("journeyFeedbackResults");
    const clearCohortButton = document.getElementById("clearCohortButton");
    const cohortStatus = document.getElementById("cohortStatus");
    const simulationStatus = document.getElementById("simulationStatus");
    const calibrationStatus = document.getElementById("calibrationStatus");
    const cohortSummary = document.getElementById("cohortSummary");
    const cohortResults = document.getElementById("cohortResults");
    const simulationResults = document.getElementById("simulationResults");
    const calibrationResults = document.getElementById("calibrationResults");
    const reportResults = document.getElementById("reportResults");
    const traitCalibrationStatus = document.getElementById("traitCalibrationStatus");
    const traitCalibrationResults = document.getElementById("traitCalibrationResults");
    const cohortNameInput = document.getElementById("cohortNameInput");
    const agentSampleSizeInput = document.getElementById("agentSampleSizeInput");
    const agentStabilityRepeatsInput = document.getElementById("agentStabilityRepeatsInput");
    const scenarioInput = document.getElementById("scenarioInput");
    const savedScenarioSelect = document.getElementById("savedScenarioSelect");
    const scenarioNameInput = document.getElementById("scenarioNameInput");
    const useScenarioLlmInput = document.getElementById("useScenarioLlmInput");
    const parseScenarioButton = document.getElementById("parseScenarioButton");
    const saveScenarioDraftButton = document.getElementById("saveScenarioDraftButton");
    const confirmScenarioButton = document.getElementById("confirmScenarioButton");
    const newScenarioButton = document.getElementById("newScenarioButton");
    const cloneScenarioButton = document.getElementById("cloneScenarioButton");
    const deleteScenarioButton = document.getElementById("deleteScenarioButton");
    const scenarioBuilderStatus = document.getElementById("scenarioBuilderStatus");
    const scenarioStructuredEditor = document.getElementById("scenarioStructuredEditor");
    const scenarioTrace = document.getElementById("scenarioTrace");
    const scenarioEditorFields = {
      productCategory: document.getElementById("scenarioProductCategory"),
      targetStage: document.getElementById("scenarioTargetStage"),
      billingPeriod: document.getElementById("scenarioBillingPeriod"),
      regularPrice: document.getElementById("scenarioRegularPrice"),
      introPrice: document.getElementById("scenarioIntroPrice"),
      promotionMonths: document.getElementById("scenarioPromotionMonths"),
      trialAvailable: document.getElementById("scenarioTrialAvailable"),
      trialDays: document.getElementById("scenarioTrialDays"),
      dataAccess: document.getElementById("scenarioDataAccess"),
      competition: document.getElementById("scenarioCompetition"),
      economicOutlook: document.getElementById("scenarioEconomicOutlook"),
      expectedReturn: document.getElementById("scenarioExpectedReturn")
    };
    const actualRateInput = document.getElementById("actualRateInput");
    const observedFlagsInput = document.getElementById("observedFlagsInput");
    const feedbackNotesInput = document.getElementById("feedbackNotesInput");
    const agentIdInput = document.getElementById("agentIdInput");
    const inspectAgentButton = document.getElementById("inspectAgentButton");
    const agentDetailStatus = document.getElementById("agentDetailStatus");
    const agentDetailResults = document.getElementById("agentDetailResults");
    const agentInspectorPanel = document.getElementById("agentInspectorPanel");
    const comparisonCohortList = document.getElementById("comparisonCohortList");
    const comparisonNameInput = document.getElementById("comparisonNameInput");
    const comparisonScenarioInput = document.getElementById("comparisonScenarioInput");
    const comparisonAgentSampleSize = document.getElementById("comparisonAgentSampleSize");
    const comparisonAgentRepeatsInput = document.getElementById("comparisonAgentRepeatsInput");
    const runComparisonButton = document.getElementById("runComparisonButton");
    const runComparisonAgentsButton = document.getElementById("runComparisonAgentsButton");
    const generateComparisonReportButton = document.getElementById("generateComparisonReportButton");
    const comparisonStatus = document.getElementById("comparisonStatus");
    const comparisonResults = document.getElementById("comparisonResults");
    const comparisonReportResults = document.getElementById("comparisonReportResults");
    const vhTabButtons = [...document.querySelectorAll("[data-vh-tab]")];
    const vhViews = [...document.querySelectorAll("[data-vh-view]")];
    const vhCohortSearch = document.getElementById("vhCohortSearch");
    const vhCohortSelect = document.getElementById("vhCohortSelect");
    const vhActivationCount = document.getElementById("vhActivationCount");
    const vhActivateButton = document.getElementById("vhActivateButton");
    const vhRuntimeStatus = document.getElementById("vhRuntimeStatus");
    const vhProfileCount = document.getElementById("vhProfileCount");
    const vhProfileStatus = document.getElementById("vhProfileStatus");
    const vhProfileRoster = document.getElementById("vhProfileRoster");
    const vhProfileDetail = document.getElementById("vhProfileDetail");
    const vhInterviewProfileSelect = document.getElementById("vhInterviewProfileSelect");
    const vhSessionTitleInput = document.getElementById("vhSessionTitleInput");
    const vhNewSessionButton = document.getElementById("vhNewSessionButton");
    const vhEndSessionButton = document.getElementById("vhEndSessionButton");
    const vhSessionList = document.getElementById("vhSessionList");
    const vhChatHeader = document.getElementById("vhChatHeader");
    const vhChatMessages = document.getElementById("vhChatMessages");
    const vhInterviewScenarioInput = document.getElementById("vhInterviewScenarioInput");
    const vhQuestionInput = document.getElementById("vhQuestionInput");
    const vhSendQuestionButton = document.getElementById("vhSendQuestionButton");
    const vhInterviewStatus = document.getElementById("vhInterviewStatus");
    const vhResearchSelection = document.getElementById("vhResearchSelection");
    const vhSelectAllProfilesButton = document.getElementById("vhSelectAllProfilesButton");
    const vhResearchNameInput = document.getElementById("vhResearchNameInput");
    const vhResearchScenarioInput = document.getElementById("vhResearchScenarioInput");
    const vhResearchQuestionInput = document.getElementById("vhResearchQuestionInput");
    const vhRunResearchButton = document.getElementById("vhRunResearchButton");
    const vhResearchStatus = document.getElementById("vhResearchStatus");
    const vhResearchResults = document.getElementById("vhResearchResults");
    const vhQualityNameInput = document.getElementById("vhQualityNameInput");
    const vhQualityRunSelect = document.getElementById("vhQualityRunSelect");
    const vhQualityProfiles = document.getElementById("vhQualityProfiles");
    const vhQualityCases = document.getElementById("vhQualityCases");
    const vhQualityRunButton = document.getElementById("vhQualityRunButton");
    const vhQualityRefreshButton = document.getElementById("vhQualityRefreshButton");
    const vhQualityStatus = document.getElementById("vhQualityStatus");
    const vhQualityResults = document.getElementById("vhQualityResults");
    const vhQualityConfiguration = document.getElementById("vhQualityConfiguration");
    const vhReviewReviewerInput = document.getElementById("vhReviewReviewerInput");
    const vhReviewStartButton = document.getElementById("vhReviewStartButton");
    const vhReviewExitButton = document.getElementById("vhReviewExitButton");
    const vhReviewStatus = document.getElementById("vhReviewStatus");
    const vhReviewCard = document.getElementById("vhReviewCard");
    const vhReviewSampleLabel = document.getElementById("vhReviewSampleLabel");
    const vhReviewCase = document.getElementById("vhReviewCase");
    const vhReviewProgress = document.getElementById("vhReviewProgress");
    const vhReviewScenario = document.getElementById("vhReviewScenario");
    const vhReviewQuestion = document.getElementById("vhReviewQuestion");
    const vhReviewAnswer = document.getElementById("vhReviewAnswer");
    const vhReviewRubric = document.getElementById("vhReviewRubric");
    const vhReviewNaturalness = document.getElementById("vhReviewNaturalness");
    const vhReviewSpecificity = document.getElementById("vhReviewSpecificity");
    const vhReviewConsistency = document.getElementById("vhReviewConsistency");
    const vhReviewCredibility = document.getElementById("vhReviewCredibility");
    const vhReviewIssueTags = document.getElementById("vhReviewIssueTags");
    const vhReviewNote = document.getElementById("vhReviewNote");
    const vhReviewPreviousButton = document.getElementById("vhReviewPreviousButton");
    const vhReviewSkipButton = document.getElementById("vhReviewSkipButton");
    const vhReviewSaveButton = document.getElementById("vhReviewSaveButton");
    const vhConnectionBanner = document.getElementById("vhConnectionBanner");
    const vhConnectionMessage = document.getElementById("vhConnectionMessage");
    const vhReconnectButton = document.getElementById("vhReconnectButton");
    const vhHistorySessions = document.getElementById("vhHistorySessions");
    const vhHistoryResearch = document.getElementById("vhHistoryResearch");
    const vhHistoryDetail = document.getElementById("vhHistoryDetail");
    const vhHistoryStatus = document.getElementById("vhHistoryStatus");
    const useMarketDataInput = document.getElementById("useMarketDataInput");
    const marketAsOfInput = document.getElementById("marketAsOfInput");
    const previewMarketContextButton = document.getElementById("previewMarketContextButton");
    const marketContextStatus = document.getElementById("marketContextStatus");
    const marketContextPreview = document.getElementById("marketContextPreview");
    const marketSourceSelect = document.getElementById("marketSourceSelect");
    const marketFileInput = document.getElementById("marketFileInput");
    const worldBankStartYear = document.getElementById("worldBankStartYear");
    const worldBankEndYear = document.getElementById("worldBankEndYear");
    const syncWorldBankButton = document.getElementById("syncWorldBankButton");
    const importMarketDataButton = document.getElementById("importMarketDataButton");
    const marketDataStatus = document.getElementById("marketDataStatus");
    const marketDataResults = document.getElementById("marketDataResults");
    const refreshEvidenceButton = document.getElementById("refreshEvidenceButton");
    const evidenceSummaryResults = document.getElementById("evidenceSummaryResults");
    const evidenceSourceName = document.getElementById("evidenceSourceName");
    const evidenceSourceProvider = document.getElementById("evidenceSourceProvider");
    const evidenceSourceUri = document.getElementById("evidenceSourceUri");
    const evidenceSourceLicense = document.getElementById("evidenceSourceLicense");
    const evidenceSourceVersion = document.getElementById("evidenceSourceVersion");
    const evidenceSourceGeography = document.getElementById("evidenceSourceGeography");
    const evidenceSourceConfidence = document.getElementById("evidenceSourceConfidence");
    const evidenceSourceMethod = document.getElementById("evidenceSourceMethod");
    const registerEvidenceSourceButton = document.getElementById("registerEvidenceSourceButton");
    const evidenceSourceStatus = document.getElementById("evidenceSourceStatus");
    const calibrationEvidenceSource = document.getElementById("calibrationEvidenceSource");
    const calibrationProductCategory = document.getElementById("calibrationProductCategory");
    const calibrationBehaviorStage = document.getElementById("calibrationBehaviorStage");
    const calibrationSuccesses = document.getElementById("calibrationSuccesses");
    const calibrationTrials = document.getElementById("calibrationTrials");
    const calibrationSubmittedBy = document.getElementById("calibrationSubmittedBy");
    const calibrationObservedStart = document.getElementById("calibrationObservedStart");
    const calibrationObservedEnd = document.getElementById("calibrationObservedEnd");
    const submitCalibrationCandidateButton = document.getElementById("submitCalibrationCandidateButton");
    const calibrationCandidateStatus = document.getElementById("calibrationCandidateStatus");
    const calibrationReviewer = document.getElementById("calibrationReviewer");
    const calibrationReviewNote = document.getElementById("calibrationReviewNote");
    const calibrationCandidateResults = document.getElementById("calibrationCandidateResults");
    const refreshModelBenchmarksButton = document.getElementById("refreshModelBenchmarksButton");
    const modelBenchmarkName = document.getElementById("modelBenchmarkName");
    const modelBenchmarkSuiteType = document.getElementById("modelBenchmarkSuiteType");
    const modelBenchmarkRepeats = document.getElementById("modelBenchmarkRepeats");
    const modelBenchmarkRunSelect = document.getElementById("modelBenchmarkRunSelect");
    const modelBenchmarkModels = document.getElementById("modelBenchmarkModels");
    const modelBenchmarkProfiles = document.getElementById("modelBenchmarkProfiles");
    const modelBenchmarkQuestion = document.getElementById("modelBenchmarkQuestion");
    const modelBenchmarkScenario = document.getElementById("modelBenchmarkScenario");
    const modelBenchmarkQuickCases = document.getElementById("modelBenchmarkQuickCases");
    const modelBenchmarkCustomCase = document.getElementById("modelBenchmarkCustomCase");
    const runModelBenchmarkButton = document.getElementById("runModelBenchmarkButton");
    const modelBenchmarkStatus = document.getElementById("modelBenchmarkStatus");
    const modelBenchmarkResults = document.getElementById("modelBenchmarkResults");
    const evaluationDatasetName = document.getElementById("evaluationDatasetName");
    const evaluationDefaultSplit = document.getElementById("evaluationDefaultSplit");
    const evaluationSourceConfidence = document.getElementById("evaluationSourceConfidence");
    const evaluationFileInput = document.getElementById("evaluationFileInput");
    const evaluationSourceName = document.getElementById("evaluationSourceName");
    const evaluationSourceUri = document.getElementById("evaluationSourceUri");
    const evaluationLicense = document.getElementById("evaluationLicense");
    const evaluationSyntheticDemo = document.getElementById("evaluationSyntheticDemo");
    const importEvaluationButton = document.getElementById("importEvaluationButton");
    const downloadEvaluationTemplateButton = document.getElementById("downloadEvaluationTemplateButton");
    const evaluationImportStatus = document.getElementById("evaluationImportStatus");
    const evaluationDatasetResults = document.getElementById("evaluationDatasetResults");
    const evaluationDatasetSelect = document.getElementById("evaluationDatasetSelect");
    const evaluationSplitSelect = document.getElementById("evaluationSplitSelect");
    const runEvaluationButton = document.getElementById("runEvaluationButton");
    const evaluationStatus = document.getElementById("evaluationStatus");
    const evaluationResults = document.getElementById("evaluationResults");
    const importFindexChinaButton = document.getElementById("importFindexChinaButton");
    const importCofinfadButton = document.getElementById("importCofinfadButton");
    const observedValidationStatus = document.getElementById("observedValidationStatus");
    const observedValidationResults = document.getElementById("observedValidationResults");
    const refreshStudiesButton = document.getElementById("refreshStudiesButton");
    const savedStudySelect = document.getElementById("savedStudySelect");
    const studyNameInput = document.getElementById("studyNameInput");
    const studyTypeSelect = document.getElementById("studyTypeSelect");
    const studyOutcomeStageSelect = document.getElementById("studyOutcomeStageSelect");
    const studySampleSizeInput = document.getElementById("studySampleSizeInput");
    const studyRepeatsInput = document.getElementById("studyRepeatsInput");
    const studyQuestionInput = document.getElementById("studyQuestionInput");
    const studyHypothesisInput = document.getElementById("studyHypothesisInput");
    const studyDescriptionInput = document.getElementById("studyDescriptionInput");
    const studySeedInput = document.getElementById("studySeedInput");
    const studyObservedStartInput = document.getElementById("studyObservedStartInput");
    const studyObservedEndInput = document.getElementById("studyObservedEndInput");
    const studyCohortOptions = document.getElementById("studyCohortOptions");
    const studyScenarioOptions = document.getElementById("studyScenarioOptions");
    const studyBaselineSelect = document.getElementById("studyBaselineSelect");
    const studyModelControls = document.getElementById("studyModelControls");
    const studyModelTypeOptions = document.getElementById("studyModelTypeOptions");
    const studyModelOptions = document.getElementById("studyModelOptions");
    const previewStudyButton = document.getElementById("previewStudyButton");
    const saveStudyButton = document.getElementById("saveStudyButton");
    const confirmStudyButton = document.getElementById("confirmStudyButton");
    const runStudyButton = document.getElementById("runStudyButton");
    const reviseStudyButton = document.getElementById("reviseStudyButton");
    const exportStudyButton = document.getElementById("exportStudyButton");
    const exportStudyHtmlButton = document.getElementById("exportStudyHtmlButton");
    const studyStatus = document.getElementById("studyStatus");
    const studyPreviewResults = document.getElementById("studyPreviewResults");
    const studyDetailResults = document.getElementById("studyDetailResults");
    const studyEvaluationDatasetSelect = document.getElementById("studyEvaluationDatasetSelect");
    const studyEvaluationNoteInput = document.getElementById("studyEvaluationNoteInput");
    const linkStudyEvaluationButton = document.getElementById("linkStudyEvaluationButton");
    const cohortFields = {
      province: document.getElementById("provinceFilter"),
      city: document.getElementById("cityFilter"),
      county: document.getElementById("countyFilter"),
      age_group: document.getElementById("ageGroupFilter"),
      gender: document.getElementById("genderFilter"),
      urban_rural: document.getElementById("urbanRuralFilter"),
      education_level: document.getElementById("educationFilter"),
      income_band: document.getElementById("incomeFilter"),
      year: document.getElementById("yearFilter"),
      min_weight: document.getElementById("minWeightFilter"),
      limit: document.getElementById("limitFilter")
    };
    const traitControls = {
      privacy_concern: {
        preset: document.getElementById("privacyTraitPreset"),
        minimum: document.getElementById("privacyTraitMin"),
        maximum: document.getElementById("privacyTraitMax"),
        standard: document.getElementById("privacyTraitStandard")
      },
      innovation_adoption: {
        preset: document.getElementById("innovationTraitPreset"),
        minimum: document.getElementById("innovationTraitMin"),
        maximum: document.getElementById("innovationTraitMax"),
        standard: document.getElementById("innovationTraitStandard")
      },
      price_sensitivity: {
        preset: document.getElementById("priceTraitPreset"),
        minimum: document.getElementById("priceTraitMin"),
        maximum: document.getElementById("priceTraitMax"),
        standard: document.getElementById("priceTraitStandard")
      }
    };
    let lastUserMessage = "";
    let lastAssistantReply = "";
    let lastCohortPayload = null;
    let lastCohortResult = null;
    let savedCohortId = "";
    let lastSimulationId = "";
    let lastJourneyId = "";
    let lastComparisonId = "";
    let traitStandards = {};
    let evaluationDatasets = [];
    let savedScenarios = [];
    let scenarioDraftDefinition = null;
    let activeScenarioId = "";
    let activeScenarioVersionId = "";
    let activeScenarioStatus = "";
    let scenarioTextAtParse = "";
    let scenarioEditorDirty = false;
    let savedScenarioEditorSnapshot = "";
    let marketSources = [];
    let virtualHumanProfiles = [];
    let virtualHumanCohorts = [];
    let virtualHumanSessions = [];
    let virtualHumanResearchRuns = [];
    let virtualHumanQualitySuite = {cases: [], limits: {profiles: 3, cases_per_run: 6}};
    let virtualHumanQualityRuns = [];
    let virtualHumanQualityPollTimer = null;
    let virtualHumanReviewQueue = null;
    let virtualHumanReviewIndex = 0;
    let virtualHumanReviewActive = false;
    let activeVirtualHumanSessionId = "";
    let activeVirtualHumanSessionStatus = "";
    let virtualHumanSessionRequestSequence = 0;
    const pendingVirtualHumanTurns = new Set();
    const selectedVirtualHumanProfileIds = new Set();
    let marketIndicators = [];
    let marketSnapshots = [];
    let lastMarketContext = null;
    let continuousSimulations = [];
    let installedOllamaModels = [];
    let modelBenchmarkRuns = [];
    let modelBenchmarkPollTimer = null;
    let studyBuilderOptions = {cohorts: [], scenarios: [], limits: {tasks: 24}};
    let studies = [];
    let activeStudy = null;
    let pendingStudyCohortId = "";

    function formatNumber(value, digits = 0) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) {
        return "0";
      }
      return Number(value).toLocaleString(undefined, {
        maximumFractionDigits: digits
      });
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function apiErrorMessage(data, fallback) {
      if (typeof data?.detail === "string") return data.detail;
      if (Array.isArray(data?.detail)) {
        return data.detail.map((item) => item.message || item.msg || JSON.stringify(item)).join("; ");
      }
      return fallback;
    }

    const VIRTUAL_HUMAN_CONNECTION_MESSAGE =
      "无法连接本地服务。请确认 8011 服务正在运行，然后点击“重新连接”。";

    function showVirtualHumanConnectionError(message = VIRTUAL_HUMAN_CONNECTION_MESSAGE) {
      vhConnectionMessage.textContent = message;
      vhConnectionBanner.hidden = false;
      vhRuntimeStatus.textContent = "服务未连接";
    }

    function clearVirtualHumanConnectionError() {
      vhConnectionBanner.hidden = true;
    }

    async function virtualHumanFetch(resource, options = undefined) {
      try {
        const response = await fetch(resource, options);
        clearVirtualHumanConnectionError();
        return response;
      } catch (error) {
        showVirtualHumanConnectionError();
        throw new Error(VIRTUAL_HUMAN_CONNECTION_MESSAGE);
      }
    }

    async function reconnectVirtualHumanWorkspace() {
      vhReconnectButton.disabled = true;
      vhConnectionMessage.textContent = "正在检查本地服务并恢复虚拟人数据...";
      try {
        const response = await virtualHumanFetch("/health", {cache: "no-store"});
        if (!response.ok) throw new Error("本地服务健康检查失败，请稍后重试。");
        await Promise.all([
          loadVirtualHumanCohorts(),
          loadVirtualHumanProfiles(),
          loadVirtualHumanSessions(),
          loadVirtualHumanResearchRuns(),
        ]);
        const activeTab = [...vhTabButtons].find((button) => button.classList.contains("active"));
        if (activeTab?.dataset.vhTab === "quality") await loadConversationQualityWorkspace();
        clearVirtualHumanConnectionError();
      } catch (error) {
        showVirtualHumanConnectionError(error.message || VIRTUAL_HUMAN_CONNECTION_MESSAGE);
      } finally {
        vhReconnectButton.disabled = false;
      }
    }

    function safeExternalLink(uri, label) {
      const value = String(uri || "");
      if (!value.startsWith("https://") && !value.startsWith("http://")) {
        return escapeHtml(label || value || "Not provided");
      }
      return `<a href="${escapeHtml(value)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label || value)}</a>`;
    }

    function renderMarketContext(context, target = marketContextPreview) {
      if (!context || !context.market_context_id) {
        target.innerHTML = '<p class="status">No market context resolved.</p>';
        return;
      }
      const signals = context.signals || {};
      const snapshotRows = (context.snapshots || []).map((snapshot) => `
        <tr>
          <td>${escapeHtml(snapshot.indicator_name || snapshot.indicator_id)}</td>
          <td>${formatNumber(snapshot.value, 2)} ${escapeHtml(snapshot.unit || "")}</td>
          <td>${escapeHtml(snapshot.period_end)}</td>
          <td>${escapeHtml(snapshot.geography_level)}</td>
          <td>${escapeHtml(snapshot.freshness)} · ${snapshot.age_days} days</td>
          <td>${Number(snapshot.effective_confidence || 0).toFixed(2)}</td>
          <td>${safeExternalLink(snapshot.source_uri, snapshot.provider || snapshot.source_name)}</td>
        </tr>
      `).join("");
      const warnings = (context.warnings || [])
        .map((warning) => `<li>${escapeHtml(warning)}</li>`)
        .join("");
      target.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(escapeHtml(context.status), "Status")}
          ${renderMetric((Number(context.coverage || 0) * 100).toFixed(1) + "%", "Coverage")}
          ${renderMetric(Number(context.confidence || 0).toFixed(2), "Confidence")}
          ${renderMetric(escapeHtml(context.freshness_status), "Freshness")}
          ${renderMetric((Number(signals.macro_demand_signal || 0) * 100).toFixed(1) + "%", "Macro demand signal")}
          ${renderMetric(escapeHtml(signals.economic_outlook || "unknown"), "Economic outlook")}
        </div>
        <div class="status">Context ${escapeHtml(context.market_context_id)} · as of ${escapeHtml(context.as_of_date)} · ${escapeHtml(context.provenance_note || "")}</div>
        <div class="table-scroll">
          <table class="result-table">
            <thead><tr><th>Indicator（指标）</th><th>Value（数值）</th><th>Period end（周期结束）</th><th>Geography（地域）</th><th>Freshness（时效）</th><th>Confidence（可信度）</th><th>Source（来源）</th></tr></thead>
            <tbody>${snapshotRows || '<tr><td colspan="7">No eligible frozen snapshots.</td></tr>'}</tbody>
          </table>
        </div>
        ${warnings ? `<div><h3>Warnings（数据警告）</h3><ul>${warnings}</ul></div>` : ""}
      `;
    }

    function renderMarketDataOverview() {
      marketSourceSelect.innerHTML = marketSources.map((source) => `
        <option value="${escapeHtml(source.source_id)}">${escapeHtml(source.provider)} · ${escapeHtml(source.name)}</option>
      `).join("");
      const indicatorNames = Object.fromEntries(
        marketIndicators.map((indicator) => [indicator.indicator_id, indicator.name])
      );
      const sourceRows = marketSources.map((source) => `
        <tr>
          <td>${escapeHtml(source.provider)} · ${escapeHtml(source.name)}</td>
          <td>${escapeHtml(source.status)}</td>
          <td>${source.indicator_count || 0}</td>
          <td>${source.snapshot_count || 0}</td>
          <td>${escapeHtml(source.latest_period || "Not synced")}</td>
          <td>${safeExternalLink(source.license_uri, source.license_name)}</td>
          <td>${escapeHtml(source.commercial_use_status)}</td>
        </tr>
      `).join("");
      const latestByIndicator = new Map();
      for (const snapshot of marketSnapshots) {
        if (!latestByIndicator.has(snapshot.indicator_id)) {
          latestByIndicator.set(snapshot.indicator_id, snapshot);
        }
      }
      const snapshotRows = [...latestByIndicator.values()].map((snapshot) => `
        <tr>
          <td>${escapeHtml(indicatorNames[snapshot.indicator_id] || snapshot.indicator_id)}</td>
          <td>${formatNumber(snapshot.value, 2)} ${escapeHtml(snapshot.unit || "")}</td>
          <td>${escapeHtml(snapshot.period_end)}</td>
          <td>${escapeHtml(snapshot.country)}${snapshot.province ? ` / ${escapeHtml(snapshot.province)}` : ""}${snapshot.city ? ` / ${escapeHtml(snapshot.city)}` : ""}</td>
          <td>${Number(snapshot.confidence || 0).toFixed(2)}</td>
          <td>${safeExternalLink(snapshot.source_uri, "Official record（官方记录）")}</td>
        </tr>
      `).join("");
      marketDataResults.innerHTML = `
        <div>
          <h3>Source registry（数据来源登记表）</h3>
          <div class="table-scroll"><table class="result-table">
            <thead><tr><th>Source（来源）</th><th>Status（状态）</th><th>Indicators（指标）</th><th>Snapshots（快照）</th><th>Latest period（最新周期）</th><th>License（许可）</th><th>Commercial use（商业使用）</th></tr></thead>
            <tbody>${sourceRows || '<tr><td colspan="7">No registered source.</td></tr>'}</tbody>
          </table></div>
        </div>
        <div>
          <h3>Latest frozen snapshots（最新冻结快照）</h3>
          <div class="table-scroll"><table class="result-table">
            <thead><tr><th>Indicator（指标）</th><th>Value（数值）</th><th>Period end（周期结束）</th><th>Geography（地域）</th><th>Confidence（可信度）</th><th>Source（来源）</th></tr></thead>
            <tbody>${snapshotRows || '<tr><td colspan="6">No market snapshots. Sync or import a source.</td></tr>'}</tbody>
          </table></div>
        </div>
      `;
    }

    async function loadMarketData() {
      marketDataStatus.textContent = "Loading market registry...";
      try {
        const responses = await Promise.all([
          fetch("/market/sources"),
          fetch("/market/indicators"),
          fetch("/market/snapshots?limit=200")
        ]);
        if (responses.some((response) => !response.ok)) {
          throw new Error("Market data registry failed to load.");
        }
        [marketSources, marketIndicators, marketSnapshots] = await Promise.all(
          responses.map((response) => response.json())
        );
        renderMarketDataOverview();
        marketDataStatus.textContent = `${marketSources.length} source(s) · ${marketSnapshots.length} loaded snapshot(s)`;
      } catch (error) {
        marketDataStatus.textContent = error.message;
      }
    }

    async function syncWorldBank() {
      const startYear = Number(worldBankStartYear.value);
      const endYear = Number(worldBankEndYear.value);
      syncWorldBankButton.disabled = true;
      marketDataStatus.textContent = "Synchronizing official World Bank indicators...";
      try {
        const response = await fetch("/market/world-bank/sync", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({start_year: startYear, end_year: endYear})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "World Bank sync failed."));
        await loadMarketData();
        marketDataStatus.textContent = `World Bank sync complete: ${data.inserted_count} inserted, ${data.duplicate_count} duplicates.`;
      } catch (error) {
        marketDataStatus.textContent = error.message;
      } finally {
        syncWorldBankButton.disabled = false;
      }
    }

    async function importMarketData() {
      const file = marketFileInput.files[0];
      if (!file) {
        marketDataStatus.textContent = "Select a CSV or JSON file.";
        return;
      }
      importMarketDataButton.disabled = true;
      marketDataStatus.textContent = "Validating and importing market snapshots...";
      try {
        const content = await file.text();
        const response = await fetch("/market/snapshots/import", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            source_id: marketSourceSelect.value,
            file_name: file.name,
            content
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "Market data import failed."));
        await loadMarketData();
        marketDataStatus.textContent = `Import complete: ${data.inserted_count} inserted, ${data.duplicate_count} duplicates.`;
      } catch (error) {
        marketDataStatus.textContent = error.message;
      } finally {
        importMarketDataButton.disabled = false;
      }
    }

    async function previewMarketContext() {
      if (!useMarketDataInput.checked) {
        marketContextStatus.textContent = "Real market data is disabled for this simulation.";
        marketContextPreview.innerHTML = "";
        lastMarketContext = null;
        return;
      }
      const scenarioPayload = runnableScenarioPayload();
      if (!scenarioPayload) {
        marketContextStatus.textContent = "Select a confirmed Saved Scenario or enter a new Scenario.";
        return;
      }
      previewMarketContextButton.disabled = true;
      marketContextStatus.textContent = "Resolving frozen market snapshots...";
      try {
        const response = await fetch("/market/context/preview", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            cohort_id: savedCohortId || null,
            ...scenarioPayload,
            market_as_of: marketAsOfInput.value || null,
            market_snapshot_ids: []
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "Market context preview failed."));
        lastMarketContext = data;
        renderMarketContext(data);
        marketContextStatus.textContent = `${data.status} · ${(Number(data.coverage || 0) * 100).toFixed(1)}% coverage · ${data.snapshots.length} frozen snapshot(s)`;
      } catch (error) {
        marketContextStatus.textContent = error.message;
      } finally {
        previewMarketContextButton.disabled = false;
      }
    }

    function formatDetailValue(value) {
      if (value === null || value === undefined || value === "") {
        return "Not available";
      }
      if (typeof value === "object") {
        return escapeHtml(JSON.stringify(value));
      }
      return escapeHtml(value);
    }

    function renderKeyValueRows(entries) {
      return entries.map(([label, value]) => `
        <tr><th>${escapeHtml(label)}</th><td>${formatDetailValue(value)}</td></tr>
      `).join("");
    }

    function fillSelect(select, values, keepDefault = true) {
      const current = select.value;
      const defaultOption = keepDefault ? '<option value="">Any</option>' : "";
      select.innerHTML = defaultOption;
      for (const value of values || []) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = value;
        select.appendChild(option);
      }
      if ([...select.options].some((option) => option.value === current)) {
        select.value = current;
      }
    }

    function formatTraitThreshold(value) {
      return Number(value).toFixed(3);
    }

    function setTraitInputValue(input, value) {
      input.value = value;
      input.dataset.lastValidValue = value;
    }

    function enforceTraitInputRange(traitName, input) {
      const rawValue = input.value.trim();
      if (!rawValue) {
        input.dataset.lastValidValue = "";
        return true;
      }
      const numericValue = Number(rawValue);
      if (!Number.isFinite(numericValue) || numericValue < 0 || numericValue > 1) {
        input.value = input.dataset.lastValidValue || "";
        cohortStatus.textContent = `${traitName} only accepts values from 0 to 1.`;
        return false;
      }
      input.dataset.lastValidValue = rawValue;
      return true;
    }

    function configureTraitControl(traitName) {
      const controls = traitControls[traitName];
      const standard = traitStandards[traitName];
      if (!controls || !standard) {
        return;
      }
      const p25 = formatTraitThreshold(standard.p25);
      const median = formatTraitThreshold(standard.median);
      const p75 = formatTraitThreshold(standard.p75);
      controls.standard.textContent = `2020 weighted · P25 ${p25} · median ${median} · P75 ${p75} · confidence ${Number(standard.confidence).toFixed(2)}`;
      controls.standard.title = `${standard.direction} Source: ${standard.source}`;
      const options = [
        ["any", "Any"],
        ["low", `Low（低） (<= ${p25})`],
        ["typical", `Typical（典型） (${p25} - ${p75})`],
        ["high", `High（高） (>= ${p75})`],
        ["custom", "Custom range（自定义范围）"]
      ];
      controls.preset.innerHTML = "";
      for (const [value, label] of options) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        controls.preset.appendChild(option);
      }
      controls.preset.value = "any";
      controls.minimum.dataset.lastValidValue = controls.minimum.value;
      controls.maximum.dataset.lastValidValue = controls.maximum.value;
    }

    function applyTraitPreset(traitName) {
      const controls = traitControls[traitName];
      const standard = traitStandards[traitName];
      if (!controls || !standard || controls.preset.value === "custom") {
        return;
      }
      setTraitInputValue(controls.minimum, "");
      setTraitInputValue(controls.maximum, "");
      if (controls.preset.value === "low") {
        setTraitInputValue(controls.maximum, formatTraitThreshold(standard.p25));
      } else if (controls.preset.value === "typical") {
        setTraitInputValue(controls.minimum, formatTraitThreshold(standard.p25));
        setTraitInputValue(controls.maximum, formatTraitThreshold(standard.p75));
      } else if (controls.preset.value === "high") {
        setTraitInputValue(controls.minimum, formatTraitThreshold(standard.p75));
      }
    }

    let locationRequestVersion = 0;

    function setLocationSelectLoading(select) {
      select.innerHTML = '<option value="">Loading...（加载中）</option>';
      select.disabled = true;
    }

    function resetLocationSelect(select) {
      fillSelect(select, []);
      select.disabled = true;
    }

    async function loadCohortOptions() {
      cohortFields.province.disabled = true;
      try {
        const response = await fetch("/cohorts/options");
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to load cohort options.");
        }
        fillSelect(cohortFields.province, data.provinces);
        cohortFields.province.disabled = false;
        resetLocationSelect(cohortFields.city);
        resetLocationSelect(cohortFields.county);
        fillSelect(cohortFields.age_group, data.age_groups);
        fillSelect(cohortFields.gender, data.genders);
        fillSelect(cohortFields.urban_rural, data.urban_rural);
        fillSelect(cohortFields.education_level, data.education_levels);
        fillSelect(cohortFields.income_band, data.income_bands);
        fillSelect(cohortFields.year, data.years, false);
        cohortFields.year.value = "2020";
        traitStandards = data.trait_standards || {};
        for (const traitName of Object.keys(traitControls)) {
          configureTraitControl(traitName);
        }
      } catch (error) {
        fillSelect(cohortFields.province, []);
        cohortFields.province.disabled = true;
        resetLocationSelect(cohortFields.city);
        resetLocationSelect(cohortFields.county);
        cohortStatus.textContent = error.message;
      }
    }

    async function loadLocationOptions(province = "", city = "") {
      const requestVersion = ++locationRequestVersion;
      setLocationSelectLoading(cohortFields.city);
      resetLocationSelect(cohortFields.county);
      const params = new URLSearchParams();
      if (province) params.set("province", province);
      if (city) params.set("city", city);
      try {
        const response = await fetch(`/cohorts/location-options?${params.toString()}`);
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to load location options.");
        }
        if (
          requestVersion !== locationRequestVersion ||
          cohortFields.province.value !== province
        ) {
          return;
        }
        if (province) {
          fillSelect(cohortFields.city, data.cities);
          cohortFields.city.value = data.selected_city || city || "";
          const isAutoSelectedMunicipality = Boolean(
            data.selected_city === province && data.cities.length === 1
          );
          cohortFields.city.disabled = data.cities.length === 0 || isAutoSelectedMunicipality;
        } else {
          resetLocationSelect(cohortFields.city);
        }
        if (province && data.selected_city) {
          fillSelect(cohortFields.county, data.counties);
          cohortFields.county.disabled = data.counties.length === 0;
        } else {
          resetLocationSelect(cohortFields.county);
        }
      } catch (error) {
        if (requestVersion === locationRequestVersion) {
          resetLocationSelect(cohortFields.city);
          resetLocationSelect(cohortFields.county);
        }
        throw error;
      }
    }

    async function handleProvinceChange() {
      const province = cohortFields.province.value;
      try {
        await loadLocationOptions(province, "");
      } catch (error) {
        cohortStatus.textContent = error.message;
      }
    }

    async function handleCityChange() {
      const province = cohortFields.province.value;
      const city = cohortFields.city.value;
      try {
        await loadLocationOptions(province, city);
      } catch (error) {
        cohortStatus.textContent = error.message;
      }
    }

    function readNumberInput(input) {
      if (!input.value.trim()) {
        return null;
      }
      return Number(input.value);
    }

    function buildCohortPayload() {
      const payload = {
        country: "China",
        year: Number(cohortFields.year.value || 2020),
        limit: Number(cohortFields.limit.value || 20),
        traits: {}
      };

      for (const key of [
        "province",
        "city",
        "county",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band"
      ]) {
        const value = cohortFields[key].value.trim();
        if (value) {
          payload[key] = value;
        }
      }

      if (payload.county) {
        payload.region_level = "county";
      } else if (payload.city) {
        payload.region_level = "city";
      }

      const minWeight = readNumberInput(cohortFields.min_weight);
      if (minWeight !== null) {
        payload.min_weight = minWeight;
      }

      for (const [traitName, controls] of Object.entries(traitControls)) {
        const minimum = readNumberInput(controls.minimum);
        const maximum = readNumberInput(controls.maximum);
        if ((minimum !== null && (minimum < 0 || minimum > 1)) ||
            (maximum !== null && (maximum < 0 || maximum > 1))) {
          throw new Error(`${traitName} must be between 0 and 1.`);
        }
        if (minimum !== null && maximum !== null && minimum > maximum) {
          throw new Error(`${traitName} minimum cannot exceed maximum.`);
        }
        const bounds = {};
        if (minimum !== null) bounds.gte = minimum;
        if (maximum !== null) bounds.lte = maximum;
        if (Object.keys(bounds).length > 0) {
          payload.traits[traitName] = bounds;
        }
      }

      return payload;
    }

    function renderMetric(value, label) {
      return `
        <div class="metric">
          <div class="metric-value">${value}</div>
          <div class="metric-label">${label}</div>
        </div>
      `;
    }

    function evaluationErrorMessage(data, fallback) {
      const detail = data?.detail;
      if (typeof detail === "string") return detail;
      if (detail && Array.isArray(detail.errors)) {
        return `${detail.message || fallback} ${detail.errors.join(" | ")}`;
      }
      return fallback;
    }

    function formatEvaluationMetric(value, digits = 3) {
      if (value === null || value === undefined || !Number.isFinite(Number(value))) {
        return "N/A";
      }
      return Number(value).toFixed(digits);
    }

    function formatEvaluationPercent(value, digits = 1) {
      if (value === null || value === undefined || !Number.isFinite(Number(value))) {
        return "N/A";
      }
      return `${(Number(value) * 100).toFixed(digits)}%`;
    }

    function selectedBenchmarkValues(container) {
      return [...container.querySelectorAll('input[type="checkbox"]:checked')]
        .map((input) => input.value);
    }

    function selectedStudyValues(container) {
      return [...container.querySelectorAll('input[type="checkbox"]:checked')]
        .map((input) => input.value);
    }

    function renderStudyModelOptions() {
      if (!studyModelOptions) return;
      const selected = new Set(selectedStudyValues(studyModelOptions));
      studyModelOptions.innerHTML = installedOllamaModels.map((name, index) => `
        <label class="model-benchmark-option">
          <input type="checkbox" value="${escapeHtml(name)}" ${selected.has(name) || (!selected.size && index === 0) ? "checked" : ""}>
          <span>${escapeHtml(name)}</span>
        </label>
      `).join("") || '<div class="result-placeholder">没有检测到已安装模型。</div>';
    }

    function renderStudyEvaluationOptions() {
      if (!studyEvaluationDatasetSelect) return;
      const previous = studyEvaluationDatasetSelect.value;
      studyEvaluationDatasetSelect.innerHTML = '<option value="">No dataset（暂无）</option>' +
        evaluationDatasets.map((dataset) => `
          <option value="${escapeHtml(dataset.dataset_id)}">${escapeHtml(dataset.name)} · ${formatNumber(dataset.record_count)} cases${dataset.is_synthetic_demo ? " · demo" : ""}</option>
        `).join("");
      if (evaluationDatasets.some((item) => item.dataset_id === previous)) {
        studyEvaluationDatasetSelect.value = previous;
      }
      linkStudyEvaluationButton.disabled = !activeStudy || !studyEvaluationDatasetSelect.value;
    }

    function renderStudyChoices(preserveEmpty = false) {
      const selectedCohorts = new Set(selectedStudyValues(studyCohortOptions));
      const selectedScenarios = new Set(selectedStudyValues(studyScenarioOptions));
      studyCohortOptions.innerHTML = (studyBuilderOptions.cohorts || []).map((cohort) => `
        <label class="model-benchmark-option">
          <input type="checkbox" value="${escapeHtml(cohort.cohort_id)}" ${selectedCohorts.has(cohort.cohort_id) ? "checked" : ""}>
          <span><strong>${escapeHtml(cohort.name)}</strong> · ${formatNumber(cohort.matched_agents)} agents · ${formatNumber(cohort.total_weight, 1)} people</span>
        </label>
      `).join("") || '<div class="result-placeholder">请先在人群工作区保存非空 Cohort。</div>';
      studyScenarioOptions.innerHTML = (studyBuilderOptions.scenarios || []).map((scenario, index) => `
        <label class="model-benchmark-option">
          <input type="checkbox" value="${escapeHtml(`${scenario.scenario_id}|${scenario.scenario_version_id}`)}" ${selectedScenarios.has(`${scenario.scenario_id}|${scenario.scenario_version_id}`) || (!preserveEmpty && !selectedScenarios.size && index === 0) ? "checked" : ""}>
          <span><strong>${escapeHtml(scenario.name)}</strong> · v${scenario.version_number} · ${escapeHtml(scenario.raw_text.slice(0, 80))}</span>
        </label>
      `).join("") || '<div class="result-placeholder">请先确认并保存 Scenario。</div>';
      updateStudyBaseline();
    }

    function applyStudyCohortHandoff() {
      if (!pendingStudyCohortId) return;
      if (activeStudy || savedStudySelect.value) {
        studyStatus.textContent = "请选择「新研究」，再用刚保存的人群比较方案。";
        return;
      }
      const cohort = (studyBuilderOptions.cohorts || []).find(item => item.cohort_id === pendingStudyCohortId);
      if (!cohort) {
        studyStatus.textContent = "暂时无法读取刚保存的人群，请刷新研究选项。";
        return;
      }
      for (const input of studyCohortOptions.querySelectorAll('input[type="checkbox"]')) {
        input.checked = input.value === cohort.cohort_id;
      }
      studyPreviewResults.innerHTML = "";
      studyStatus.textContent = `已选中「${cohort.name}」。请选择要比较的方案。`;
      pendingStudyCohortId = "";
    }

    function updateStudyBaseline(preferred = studyBaselineSelect.value) {
      const selected = selectedStudyValues(studyScenarioOptions);
      studyBaselineSelect.innerHTML = '<option value="">请选择基准方案</option>' + selected.map(value => {
        const scenario = (studyBuilderOptions.scenarios || []).find(s => `${s.scenario_id}|${s.scenario_version_id}` === value);
        return `<option value="${escapeHtml(value)}">${escapeHtml(scenario ? `${scenario.name} · v${scenario.version_number}` : value)}</option>`;
      }).join('');
      studyBaselineSelect.value = selected.includes(preferred) ? preferred : selected.length === 1 ? selected[0] : '';
      studyBaselineSelect.disabled = !!activeStudy && activeStudy.status !== 'draft';
    }

    let studyChoicesRefreshPending = null;
    async function refreshStudyChoices() {
      if (studyChoicesRefreshPending) return studyChoicesRefreshPending;
      studyChoicesRefreshPending = (async () => {
        try {
          const response = await fetch('/studies/options');
          const data = await response.json();
          if (!response.ok) throw new Error(apiErrorMessage(data, '无法更新研究选项。'));
          studyBuilderOptions = data;
          renderStudyChoices(true);
          applyStudyCohortHandoff();
        } catch (error) { studyStatus.textContent = error.message; }
      })();
      try { await studyChoicesRefreshPending; } finally { studyChoicesRefreshPending = null; }
    }

    function studyProtocolPayload() {
      const scenarioRefs = selectedStudyValues(studyScenarioOptions).map((value) => {
        const [scenario_id, scenario_version_id] = value.split("|");
        return {scenario_id, scenario_version_id};
      });
      const baseline = studyBaselineSelect.value;
      if (scenarioRefs.length && !baseline) throw new Error('请选择基准方案。');
      scenarioRefs.sort((a, b) => Number(`${b.scenario_id}|${b.scenario_version_id}` === baseline) - Number(`${a.scenario_id}|${a.scenario_version_id}` === baseline));
      const observed = studyTypeSelect.value === "observed_validation_protocol";
      return {
        study_type: studyTypeSelect.value,
        research_question: studyQuestionInput.value.trim(),
        hypothesis: studyHypothesisInput.value.trim(),
        outcome_stage: studyOutcomeStageSelect.value,
        primary_metric: "weighted_outcome_probability",
        cohort_ids: selectedStudyValues(studyCohortOptions),
        scenario_refs: scenarioRefs,
        model_types: observed ? [] : selectedStudyValues(studyModelTypeOptions),
        model_names: observed ? [] : selectedStudyValues(studyModelOptions),
        sample_size: Number(studySampleSizeInput.value),
        repeats: Number(studyRepeatsInput.value),
        random_seed: studySeedInput.value.trim(),
        observed_start: studyObservedStartInput.value || null,
        observed_end: studyObservedEndInput.value || null,
        notes: studyDescriptionInput.value.trim()
      };
    }

    function updateStudyTypeControls() {
      const observed = studyTypeSelect.value === "observed_validation_protocol";
      studyModelControls.hidden = observed;
      studySampleSizeInput.disabled = observed;
      studyRepeatsInput.disabled = observed;
      runStudyButton.disabled = !activeStudy || activeStudy.status !== "confirmed" || observed;
      studyStatus.textContent = observed
        ? "观测验证协议只冻结采集计划；不会运行合成预测。"
        : "合成研究结果仅用于探索，不会自动进入 Evaluation Harness。";
    }

    function renderStudyPreview(data) {
      const rows = (data.cells || []).map((cell) => `
        <tr>
          <td>${cell.cell_index}</td><td>${escapeHtml(cell.cohort.name)}</td>
          <td>${escapeHtml(cell.scenario.name)} · v${cell.scenario.version_number}</td>
          <td>${escapeHtml(cell.execution_mode)}${cell.model_name ? ` · ${escapeHtml(cell.model_name)}` : ""}</td>
          <td>${cell.repeats}</td><td>${escapeHtml(cell.evidence_status)}</td>
        </tr>
      `).join("");
      const warnings = (data.warnings || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("");
      studyPreviewResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(data.cells?.length || 0, "Frozen cells")}
          ${renderMetric(data.task_count || 0, `Tasks / ${studyBuilderOptions.limits?.tasks || 24}`)}
          ${renderMetric(data.cohorts?.length || 0, "Cohorts")}
          ${renderMetric(data.scenarios?.length || 0, "Scenario versions")}
        </div>
        <div class="readiness-banner ${data.overlap?.may_overlap ? "needs_review" : "validated"}">
          <strong>Evidence boundary</strong> · ${escapeHtml(data.protocol?.scientific_boundary || "")}
          ${warnings ? `<ul>${warnings}</ul>` : ""}
        </div>
        <div class="table-scroll"><table class="result-table">
          <thead><tr><th>#</th><th>Cohort</th><th>Scenario version</th><th>Execution</th><th>Repeats</th><th>Evidence</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>
      `;
    }

    function fillStudyForm(study) {
      const protocol = study.current_version.protocol;
      studyNameInput.value = study.name || "";
      studyDescriptionInput.value = study.description || protocol.notes || "";
      studyTypeSelect.value = protocol.study_type;
      studyOutcomeStageSelect.value = protocol.outcome_stage;
      studySampleSizeInput.value = protocol.sample_size;
      studyRepeatsInput.value = protocol.repeats;
      studyQuestionInput.value = protocol.research_question || "";
      studyHypothesisInput.value = protocol.hypothesis || "";
      studySeedInput.value = protocol.random_seed || "study-seed-v1";
      studyObservedStartInput.value = protocol.observed_start || "";
      studyObservedEndInput.value = protocol.observed_end || "";
      const cohortIds = new Set(protocol.cohort_ids || []);
      studyCohortOptions.querySelectorAll('input[type="checkbox"]').forEach((input) => {
        input.checked = cohortIds.has(input.value);
      });
      const scenarioIds = new Set((protocol.scenario_refs || []).map((item) => `${item.scenario_id}|${item.scenario_version_id}`));
      studyScenarioOptions.querySelectorAll('input[type="checkbox"]').forEach((input) => {
        input.checked = scenarioIds.has(input.value);
      });
      const firstScenario = (protocol.scenario_refs || [])[0];
      updateStudyBaseline(firstScenario ? `${firstScenario.scenario_id}|${firstScenario.scenario_version_id}` : '');
      const modelTypes = new Set(protocol.model_types || []);
      studyModelTypeOptions.querySelectorAll('input[type="checkbox"]').forEach((input) => {
        input.checked = modelTypes.has(input.value);
      });
      const modelNames = new Set(protocol.model_names || []);
      studyModelOptions.querySelectorAll('input[type="checkbox"]').forEach((input) => {
        input.checked = modelNames.has(input.value);
      });
      const draft = study.status === "draft";
      saveStudyButton.disabled = !draft;
      confirmStudyButton.disabled = !draft;
      reviseStudyButton.disabled = draft;
      exportStudyButton.disabled = false;
      exportStudyHtmlButton.disabled = false;
      linkStudyEvaluationButton.disabled = !studyEvaluationDatasetSelect.value;
      updateStudyTypeControls();
    }

    function renderStudyDetail(study, runDetail = null) {
      const version = study.current_version;
      const run = runDetail || study.runs?.[0];
      const runRows = (study.runs || []).map((item) => `
        <tr><td>${escapeHtml(item.study_run_id)}</td><td>${escapeHtml(item.status)}</td><td>${item.completed_tasks}/${item.total_tasks}</td><td>${item.failed_tasks}</td><td>${escapeHtml(item.created_at)}</td></tr>
      `).join("");
      const links = (study.evaluation_links || []).map((item) => `<li>${escapeHtml(item.dataset_id)}${item.evaluation_run_id ? ` · ${escapeHtml(item.evaluation_run_id)}` : ""} · ${escapeHtml(item.note || "")}</li>`).join("");
      const summaries = (runDetail?.summary?.model_summaries || []).map((item) => `
        <tr><td>${escapeHtml(item.execution)}</td><td>${item.samples}</td><td>${formatEvaluationPercent(item.mean_primary_probability)}</td><td>${formatEvaluationPercent(item.minimum_primary_probability)} – ${formatEvaluationPercent(item.maximum_primary_probability)}</td></tr>
      `).join("");
      const comparison = runDetail?.comparison;
      const pct = value => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '未知';
      const comparisonRows = (comparison?.rows || []).map(item => `<tr>
        <td>${escapeHtml(item.cohort_name)}</td><td>${escapeHtml(item.scenario_name)}<br><small>${escapeHtml(item.scenario_version_id)}${item.scenario_version_id === comparison.baseline_scenario_version_id ? ' · 基准' : ''}</small></td>
        <td>${escapeHtml(item.execution_mode)} ${escapeHtml(item.model_name || '')}</td>
        <td>${pct(item.primary_probability)}</td><td>${item.absolute_difference == null ? '未知' : `${(item.absolute_difference * 100).toFixed(1)} 个百分点`}</td><td>${pct(item.relative_change)}</td>
        <td>${item.valid_repeats}/${item.expected_repeats}</td><td>${item.covered_weight == null ? '未知' : formatNumber(item.covered_weight)} / ${item.cohort_weight == null ? '未知' : formatNumber(item.cohort_weight)}</td>
        <td>${escapeHtml(item.status)} · 失败 ${item.failed_repeats}<br>${escapeHtml(item.applicability)}<br>${(item.failures || []).map(f => escapeHtml(f.message)).join('<br>')}</td><td>合成探索结果</td></tr>`).join('');
      studyDetailResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(escapeHtml(study.status), "Study status")}
          ${renderMetric(`v${version.version_number}`, "Protocol version")}
          ${renderMetric(version.cells?.length || 0, "Frozen cells")}
          ${renderMetric(study.runs?.length || 0, "Runs")}
        </div>
        <div class="readiness-banner ${version.study_type === "observed_validation_protocol" ? "needs_review" : "unvalidated"}">
          <strong>${escapeHtml(version.evidence_status)}</strong> · ${escapeHtml(version.protocol.scientific_boundary)}
        </div>
        ${runDetail ? `<h3>Latest run · ${escapeHtml(runDetail.status)}</h3><div class="table-scroll"><table class="result-table"><thead><tr><th>Execution</th><th>Samples</th><th>Mean</th><th>Range</th></tr></thead><tbody>${summaries || '<tr><td colspan="4">No completed probability results.</td></tr>'}</tbody></table></div>` : ""}
        ${comparison ? `<h3>人群 × 产品方案 · ${escapeHtml(comparison.outcome_stage)}</h3><p class="status">${comparison.warnings.map(escapeHtml).join('<br>')}<br>窄屏可左右滑动表格查看完整比较。</p><div class="table-scroll" tabindex="0" role="region" aria-label="产品方案比较矩阵"><table class="result-table study-comparison-table"><thead><tr><th>人群</th><th>方案版本</th><th>执行</th><th>结果</th><th>相比基准</th><th>相对变化</th><th>有效重复</th><th>覆盖 / 人群权重</th><th>状态与失败项</th><th>证据</th></tr></thead><tbody>${comparisonRows}</tbody></table></div>` : ''}
        <h3>Run ledger</h3><div class="table-scroll"><table class="result-table"><thead><tr><th>Run ID</th><th>Status</th><th>Completed</th><th>Failed</th><th>Created</th></tr></thead><tbody>${runRows || '<tr><td colspan="5">No runs yet.</td></tr>'}</tbody></table></div>
        <h3>Explicit evaluation links</h3>${links ? `<ul>${links}</ul>` : '<p class="status">No Evaluation dataset linked.</p>'}
      `;
      if (run) studyStatus.textContent = `Latest run: ${run.status} · ${run.completed_tasks}/${run.total_tasks}`;
    }

    async function loadStudyDetail(studyId) {
      if (!studyId) {
        if (pendingStudyCohortId) {
          for (const input of [studyNameInput, studyDescriptionInput, studySampleSizeInput,
            studyRepeatsInput, studyQuestionInput, studyHypothesisInput, studySeedInput,
            studyObservedStartInput, studyObservedEndInput]) {
            input.value = input.defaultValue;
          }
          studyTypeSelect.selectedIndex = 0;
          studyOutcomeStageSelect.selectedIndex = 0;
          for (const container of [studyScenarioOptions, studyModelTypeOptions, studyModelOptions]) {
            for (const input of container.querySelectorAll('input[type="checkbox"]')) {
              input.checked = input.defaultChecked && container === studyModelTypeOptions;
            }
          }
          updateStudyTypeControls();
        }
        activeStudy = null;
        updateStudyBaseline();
        saveStudyButton.disabled = false;
        confirmStudyButton.disabled = true;
        reviseStudyButton.disabled = true;
        runStudyButton.disabled = true;
        exportStudyButton.disabled = true;
        exportStudyHtmlButton.disabled = true;
        linkStudyEvaluationButton.disabled = true;
        studyDetailResults.innerHTML = "";
        applyStudyCohortHandoff();
        return;
      }
      try {
        const response = await fetch(`/studies/${encodeURIComponent(studyId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取 Study。"));
        if (savedStudySelect.value !== studyId) return;
        activeStudy = data;
        fillStudyForm(data);
        let runDetail = null;
        if (data.runs?.length) {
          const runResponse = await fetch(`/study-runs/${encodeURIComponent(data.runs[0].study_run_id)}`);
          if (runResponse.ok) runDetail = await runResponse.json();
        }
        if (savedStudySelect.value === studyId) renderStudyDetail(data, runDetail);
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    async function loadStudies(selectedStudyId = "") {
      try {
        const [optionsResponse, studiesResponse] = await Promise.all([
          fetch("/studies/options"), fetch("/studies")
        ]);
        const options = await optionsResponse.json();
        const list = await studiesResponse.json();
        if (!optionsResponse.ok) throw new Error(apiErrorMessage(options, "无法读取 Study 选项。"));
        if (!studiesResponse.ok) throw new Error(apiErrorMessage(list, "无法读取 Studies。"));
        studyBuilderOptions = options;
        studies = list;
        renderStudyChoices();
        renderStudyModelOptions();
        const previous = selectedStudyId || savedStudySelect.value;
        savedStudySelect.innerHTML = '<option value="">New Study（新研究）</option>' + studies.map((study) => `
          <option value="${escapeHtml(study.study_id)}">${escapeHtml(study.name)} · v${study.version_number} · ${escapeHtml(study.status)}</option>
        `).join("");
        if (studies.some((item) => item.study_id === previous)) {
          savedStudySelect.value = previous;
          await loadStudyDetail(previous);
        }
        renderStudyEvaluationOptions();
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    async function previewStudy() {
      studyStatus.textContent = "正在验证协议与任务上限…";
      try {
        const response = await fetch("/studies/preview", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify(studyProtocolPayload())
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "Study 预览失败。"));
        renderStudyPreview(data);
        studyStatus.textContent = `Protocol valid · ${data.task_count} tasks`;
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    async function saveStudyDraft() {
      const payload = {name: studyNameInput.value.trim(), description: studyDescriptionInput.value.trim(), project_id: "default", protocol: studyProtocolPayload()};
      const updating = activeStudy?.status === "draft";
      const url = updating ? `/studies/${encodeURIComponent(activeStudy.study_id)}/draft` : "/studies";
      try {
        const response = await fetch(url, {method: updating ? "PUT" : "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "保存 Study 失败。"));
        activeStudy = data;
        await loadStudies(data.study_id);
        studyStatus.textContent = `Draft saved · v${data.current_version.version_number}`;
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    async function studyAction(action) {
      if (!activeStudy) return;
      try {
        const response = await fetch(`/studies/${encodeURIComponent(activeStudy.study_id)}/${action}`, {method: "POST"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, `Study ${action} 失败。`));
        if (action === "runs") {
          await pollStudyRun(data.study_run_id);
        } else {
          await loadStudies(data.study_id);
          studyStatus.textContent = action === "confirm" ? "Protocol version confirmed and frozen." : "New draft revision created.";
        }
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    async function pollStudyRun(runId) {
      runStudyButton.disabled = true;
      for (let attempt = 0; attempt < 300; attempt += 1) {
        const response = await fetch(`/study-runs/${encodeURIComponent(runId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取 Study run。"));
        studyStatus.textContent = `Study run ${data.status} · ${data.completed_tasks}/${data.total_tasks}`;
        if (["completed", "partial_failed", "failed"].includes(data.status)) {
          await loadStudies(data.study_id);
          renderStudyDetail(activeStudy, data);
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
      throw new Error("Study run 仍在后台运行，请稍后刷新。")
    }

    async function linkStudyEvaluation() {
      if (!activeStudy || !studyEvaluationDatasetSelect.value) return;
      try {
        const response = await fetch(`/studies/${encodeURIComponent(activeStudy.study_id)}/evaluation-links`, {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({dataset_id: studyEvaluationDatasetSelect.value, evaluation_run_id: null, note: studyEvaluationNoteInput.value.trim()})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "关联 Evaluation 数据集失败。"));
        await loadStudyDetail(activeStudy.study_id);
        studyStatus.textContent = "Evaluation dataset linked explicitly.";
      } catch (error) {
        studyStatus.textContent = error.message;
      }
    }

    function updateModelBenchmarkSuite() {
      const quick = modelBenchmarkSuiteType.value === "quick";
      modelBenchmarkQuickCases.hidden = !quick;
      modelBenchmarkCustomCase.hidden = quick;
      modelBenchmarkRepeats.value = quick ? "3" : modelBenchmarkRepeats.value;
      modelBenchmarkRepeats.disabled = quick;
      modelBenchmarkStatus.textContent = quick
        ? "Quick Suite：选择 6–12 个虚拟人，将运行产品价值、价格促销、隐私信任三类案例，每类重复 3 次。"
        : "Custom Case：选择 1–12 个虚拟人并填写一个问题和场景。";
    }

    function renderModelBenchmarkSelectors() {
      if (!modelBenchmarkModels || !modelBenchmarkProfiles) return;
      const selectedModels = new Set(selectedBenchmarkValues(modelBenchmarkModels));
      const selectedProfiles = new Set(selectedBenchmarkValues(modelBenchmarkProfiles));
      modelBenchmarkModels.innerHTML = installedOllamaModels.length
        ? installedOllamaModels.map((name, index) => `
            <label class="model-benchmark-option">
              <input type="checkbox" value="${escapeHtml(name)}" ${selectedModels.has(name) || (!selectedModels.size && index < 2) ? "checked" : ""}>
              <span>${escapeHtml(name)}</span>
            </label>
          `).join("")
        : '<div class="result-placeholder">没有检测到已安装模型。</div>';
      modelBenchmarkProfiles.innerHTML = virtualHumanProfiles.length
        ? virtualHumanProfiles.map((profile, index) => `
            <label class="model-benchmark-option">
              <input type="checkbox" value="${escapeHtml(profile.profile_id)}" ${selectedProfiles.has(profile.profile_id) || (!selectedProfiles.size && index < (modelBenchmarkSuiteType.value === "quick" ? 6 : 2)) ? "checked" : ""}>
              <span><strong>${escapeHtml(profile.display_name)} · ${escapeHtml(virtualHumanShortId(profile))}</strong> · ${escapeHtml(profile.immutable_facts?.behavioral_variant_label || "基础行为类型")} · ${formatNumber(profile.represented_weight, 1)} 人</span>
            </label>
          `).join("")
        : '<div class="result-placeholder">请先在虚拟人工作区激活虚拟人。</div>';
    }

    function renderModelBenchmarkDetail(data) {
      const summary = data.summary || {};
      const modelRows = (summary.model_summaries || []).map((item) => `
        <tr>
          <td><strong>${escapeHtml(item.model_name)}</strong><br><span class="status">${escapeHtml(item.structural_readiness)}</span></td>
          <td>${item.samples}</td>
          <td>${formatEvaluationPercent(item.json_success_rate)}</td>
          <td>${formatEvaluationPercent(item.decision_consistency_rate)}</td>
          <td>${formatEvaluationPercent(item.trait_grounding_rate)}</td>
          <td>${formatEvaluationPercent(item.background_grounding_rate)}</td>
          <td>${formatEvaluationPercent(item.identity_consistency_rate)}</td>
          <td>${formatEvaluationPercent(item.memory_safety_rate)}</td>
          <td>${formatEvaluationPercent(item.natural_answer_rate)}</td>
          <td>${formatNumber(Number(item.average_latency_ms || 0) / 1000, 2)}s</td>
          <td>${formatEvaluationMetric(item.probability_repeat_stddev, 3)}</td>
          <td>${formatEvaluationPercent(item.decision_repeat_stability)}</td>
          <td>${formatEvaluationPercent(item.persona_differentiation)}</td>
        </tr>
      `).join("");
      const resultRows = (data.results || []).map((item) => `
        <tr>
          <td>${escapeHtml(item.model_name)}</td>
          <td>${escapeHtml(item.display_name)} · ${escapeHtml(virtualHumanShortId(item.profile_id))}<br><span class="status">${escapeHtml(item.profile_id)}</span></td>
          <td>${escapeHtml(item.case_label || item.case_id)}</td>
          <td>${item.repeat_index}</td>
          <td>${formatEvaluationPercent(item.behavior_probability)} · ${escapeHtml(item.decision_label)}</td>
          <td>${formatNumber(Number(item.latency_ms || 0) / 1000, 2)}s</td>
          <td>${item.json_success ? "通过" : "fallback"}</td>
          <td>${escapeHtml((item.warnings || []).join("；") || "通过")}</td>
          <td>${escapeHtml(item.answer)}</td>
        </tr>
      `).join("");
      const cases = data.cases || [];
      const crossModel = summary.cross_model_consistency || {};
      const expected = (data.model_names || []).length * (data.profile_ids || []).length * cases.length * Number(data.repeats || 0);
      modelBenchmarkResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(escapeHtml(data.status), "Status（状态）")}
          ${renderMetric(`${(data.results || []).length}/${expected}`, "Samples（完成样本）")}
          ${renderMetric(data.repeats, "Repeats（重复次数）")}
          ${renderMetric((data.model_names || []).length, "Models（模型数）")}
          ${renderMetric((data.profile_ids || []).length, "Virtual Humans（虚拟人数）")}
          ${renderMetric(cases.length, "Cases（场景案例数）")}
          ${renderMetric(formatEvaluationPercent(crossModel.decision_agreement_rate), "Cross-model decision agreement（跨模型决策一致）")}
          ${renderMetric(formatEvaluationPercent(crossModel.mean_probability_gap), "Cross-model probability gap（跨模型概率差）")}
        </div>
        ${data.error_message ? `<div class="readiness-banner"><strong>运行失败：</strong>${escapeHtml(data.error_message)}</div>` : ""}
        <div class="readiness-banner">
          <strong>适用范围：</strong>这些指标只比较模型结构质量、重复稳定性、Persona 差异和速度，不衡量真实市场预测准确率。
        </div>
        ${modelRows ? `<div class="table-scroll"><table class="result-table model-benchmark-table">
          <thead><tr><th>Model（模型）</th><th>Samples（样本）</th><th>JSON success（结构成功）</th><th>Decision consistency（决策一致）</th><th>Trait grounding（特征依据）</th><th>Life grounding（生活背景依据）</th><th>Identity consistency（身份一致）</th><th>Memory safety（记忆隔离）</th><th>Natural answer（自然表达）</th><th>Average latency（平均延迟）</th><th>Probability std（概率波动）</th><th>Decision stability（决策稳定）</th><th>Persona differentiation（人物差异度）</th></tr></thead>
          <tbody>${modelRows}</tbody>
        </table></div>` : ""}
        ${resultRows ? `<details><summary>Individual samples（逐次样本）</summary><div class="table-scroll"><table class="result-table model-benchmark-table">
          <thead><tr><th>Model（模型）</th><th>Virtual Human（虚拟人）</th><th>Case（案例）</th><th>Repeat（轮次）</th><th>Decision（决策）</th><th>Latency（延迟）</th><th>JSON status（结构状态）</th><th>Warnings（警告）</th><th>Answer（回答）</th></tr></thead>
          <tbody>${resultRows}</tbody>
        </table></div></details>` : ""}
      `;
    }

    async function loadModelBenchmarkDetail(runId, poll = false) {
      if (!runId) return;
      try {
        const response = await fetch(`/model-benchmarks/${encodeURIComponent(runId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取模型基准。"));
        renderModelBenchmarkDetail(data);
        modelBenchmarkStatus.textContent = data.status === "completed"
          ? "基准已完成。请分别查看可靠性、稳定性、差异度和延迟。"
          : data.status === "failed"
            ? `基准失败：${data.error_message}`
            : `基准运行中：已完成 ${(data.results || []).length} 个样本。`;
        if (poll && ["queued", "running"].includes(data.status)) {
          clearTimeout(modelBenchmarkPollTimer);
          modelBenchmarkPollTimer = setTimeout(() => loadModelBenchmarkDetail(runId, true), 1800);
        } else {
          runModelBenchmarkButton.disabled = false;
          if (data.status === "completed") await loadModelBenchmarks(runId, false);
        }
      } catch (error) {
        runModelBenchmarkButton.disabled = false;
        modelBenchmarkStatus.textContent = error.message;
      }
    }

    async function loadModelBenchmarks(selectedRunId = "", loadDetail = true) {
      try {
        const response = await fetch("/model-benchmarks?limit=30");
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取模型基准历史。"));
        modelBenchmarkRuns = data;
        const selected = selectedRunId || modelBenchmarkRunSelect.value || data[0]?.benchmark_run_id || "";
        modelBenchmarkRunSelect.innerHTML = data.length
          ? data.map((run) => `<option value="${escapeHtml(run.benchmark_run_id)}">${escapeHtml(run.name)} · ${escapeHtml(run.status)} · ${escapeHtml((run.created_at || "").slice(0, 19))}</option>`).join("")
          : '<option value="">暂无历史基准</option>';
        if (data.some((run) => run.benchmark_run_id === selected)) {
          modelBenchmarkRunSelect.value = selected;
          if (loadDetail) await loadModelBenchmarkDetail(selected);
        } else if (!data.length) {
          modelBenchmarkResults.innerHTML = '<div class="result-placeholder">运行第一次双模型基准后，结果会保存在这里。</div>';
        }
      } catch (error) {
        modelBenchmarkStatus.textContent = error.message;
      }
    }

    async function runModelBenchmark() {
      const modelNames = selectedBenchmarkValues(modelBenchmarkModels);
      const profileIds = selectedBenchmarkValues(modelBenchmarkProfiles);
      const suiteType = modelBenchmarkSuiteType.value;
      if (modelNames.length < 2 || modelNames.length > 3) {
        modelBenchmarkStatus.textContent = "请选择 2–3 个已安装模型。";
        return;
      }
      if (suiteType === "quick" && (profileIds.length < 6 || profileIds.length > 12)) {
        modelBenchmarkStatus.textContent = "Quick Suite 请选择 6–12 个虚拟人。";
        return;
      }
      if (suiteType === "custom" && (profileIds.length < 1 || profileIds.length > 12)) {
        modelBenchmarkStatus.textContent = "Custom Case 请选择 1–12 个虚拟人。";
        return;
      }
      if (suiteType === "custom" && (!modelBenchmarkQuestion.value.trim() || !modelBenchmarkScenario.value.trim())) {
        modelBenchmarkStatus.textContent = "Custom Case 需要填写问题和场景。";
        return;
      }
      runModelBenchmarkButton.disabled = true;
      modelBenchmarkStatus.textContent = "正在创建基准任务；模型会按顺序运行，避免同时占用过多内存。";
      try {
        const response = await fetch("/model-benchmarks", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name: modelBenchmarkName.value.trim() || "Local model comparison",
            suite_type: suiteType,
            question: modelBenchmarkQuestion.value.trim(),
            scenario: modelBenchmarkScenario.value.trim(),
            model_names: modelNames,
            profile_ids: profileIds,
            repeats: suiteType === "quick" ? 3 : Number(modelBenchmarkRepeats.value)
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "创建模型基准失败。"));
        await loadModelBenchmarks(data.benchmark_run_id, false);
        await loadModelBenchmarkDetail(data.benchmark_run_id, true);
      } catch (error) {
        runModelBenchmarkButton.disabled = false;
        modelBenchmarkStatus.textContent = error.message;
      }
    }

    function renderEvaluationDatasetSummary(data) {
      const quality = data.quality || {};
      const predictionCoverage = quality.prediction_coverage || {};
      const warnings = (quality.warnings || [])
        .map((warning) => `<li>${escapeHtml(warning)}</li>`)
        .join("");
      evaluationDatasetResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(formatNumber(data.record_count), "Cases")}
          ${renderMetric(formatEvaluationPercent(quality.sample_size_coverage), "Sample-size coverage")}
          ${renderMetric(formatEvaluationPercent(quality.observation_period_coverage), "Observation-period coverage")}
          ${renderMetric(formatEvaluationPercent(quality.context_coverage), "Scenario-context coverage")}
          ${renderMetric(escapeHtml(data.quality_status || "unknown"), "Data quality")}
          ${renderMetric(formatEvaluationPercent(predictionCoverage.rule), "Rule coverage")}
          ${renderMetric(formatEvaluationPercent(predictionCoverage.llm), "LLM coverage")}
          ${renderMetric(formatEvaluationPercent(predictionCoverage.hybrid), "Hybrid coverage")}
        </div>
        <div class="readiness-banner ${data.is_synthetic_demo ? "unvalidated" : "needs_review"}">
          <strong>${escapeHtml(data.name)}</strong> · ${escapeHtml(data.source_name)} ·
          ${data.is_synthetic_demo ? "Synthetic/demo, excluded from real-market validation" : "Observed dataset"}
          ${warnings ? `<ul>${warnings}</ul>` : ""}
        </div>
      `;
    }

    async function loadEvaluationDatasets(selectedDatasetId = "") {
      try {
        const response = await fetch("/evaluation-datasets");
        const data = await response.json();
        if (!response.ok) {
          throw new Error(evaluationErrorMessage(data, "Failed to load evaluation datasets."));
        }
        evaluationDatasets = data;
        const previous = selectedDatasetId || evaluationDatasetSelect.value;
        evaluationDatasetSelect.innerHTML = "";
        if (!data.length) {
          const option = document.createElement("option");
          option.value = "";
          option.textContent = "No imported datasets（暂无已导入数据集）";
          evaluationDatasetSelect.appendChild(option);
          runEvaluationButton.disabled = true;
          evaluationStatus.textContent = "No evaluation dataset imported.";
          renderStudyEvaluationOptions();
          return;
        }
        for (const dataset of data) {
          const option = document.createElement("option");
          option.value = dataset.dataset_id;
          option.textContent = `${dataset.name} · ${dataset.record_count} cases${dataset.is_synthetic_demo ? " · demo" : ""}`;
          evaluationDatasetSelect.appendChild(option);
        }
        evaluationDatasetSelect.value = data.some((item) => item.dataset_id === previous)
          ? previous
          : data[0].dataset_id;
        const selected = data.find((item) => item.dataset_id === evaluationDatasetSelect.value);
        if (selected) {
          evaluationSplitSelect.value = selected.default_split || "test";
          renderEvaluationDatasetSummary(selected);
        }
        runEvaluationButton.disabled = false;
        evaluationStatus.textContent = "";
        renderStudyEvaluationOptions();
      } catch (error) {
        runEvaluationButton.disabled = true;
        evaluationStatus.textContent = error.message;
        renderStudyEvaluationOptions();
      }
    }

    async function importObservedSource(kind) {
      const isFindex = kind === "findex";
      const button = isFindex ? importFindexChinaButton : importCofinfadButton;
      const endpoint = isFindex
        ? "/observed-validation/findex-china/import"
        : "/observed-validation/cofinfad/import";
      button.disabled = true;
      observedValidationStatus.textContent = "Verifying source hashes and importing...";
      try {
        const response = await fetch(endpoint, {method: "POST"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "Observed source import failed."));
        if (isFindex) {
          const overall = (data.metrics || []).filter((item) =>
            item.group_dimension === "all" && item.group_value === "all"
          );
          observedValidationResults.innerHTML = `
            <div class="summary-grid">
              ${renderMetric(formatNumber(data.metadata.official_microdata_case_count), "Published microdata cases")}
              ${renderMetric(formatNumber(data.metrics.length), "Reference estimates")}
              ${renderMetric("2024", "China survey year")}
              ${renderMetric("Reference only", "Calibration status")}
            </div>
            <p class="status">${escapeHtml(data.source_name)} imported${data.reused ? " (already present)" : ""}. ${overall.length} nationwide indicators available; exact subgroup denominators are not claimed.</p>`;
        } else {
          observedValidationResults.innerHTML = `
            <div class="summary-grid">
              ${renderMetric(formatNumber(data.provenance.raw_record_count), "Customers")}
              ${renderMetric(formatNumber(data.provenance.import_config.raw_transaction_count), "Transactions")}
              ${renderMetric("2023", "Observation year")}
              ${renderMetric("External only", "Compatibility")}
            </div>`;
          await loadEvaluationDatasets(data.dataset.dataset_id);
        }
        observedValidationStatus.textContent = "Observed source imported with provenance and compatibility gate.";
      } catch (error) {
        observedValidationStatus.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    }

    async function importEvaluationData() {
      const file = evaluationFileInput.files[0];
      const confidence = Number(evaluationSourceConfidence.value);
      if (!evaluationDatasetName.value.trim()) {
        evaluationImportStatus.textContent = "Enter a dataset name.";
        return;
      }
      if (!evaluationSourceName.value.trim()) {
        evaluationImportStatus.textContent = "Enter a source name.";
        return;
      }
      if (!file) {
        evaluationImportStatus.textContent = "Choose a CSV or JSON file.";
        return;
      }
      if (file.size > 10 * 1024 * 1024) {
        evaluationImportStatus.textContent = "Evaluation files must be 10MB or smaller.";
        return;
      }
      if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
        evaluationImportStatus.textContent = "Source confidence must be between 0 and 1.";
        return;
      }

      importEvaluationButton.disabled = true;
      evaluationImportStatus.textContent = "Validating and importing...";
      evaluationDatasetResults.innerHTML = "";
      try {
        const content = await file.text();
        const response = await fetch("/evaluation-datasets/import", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name: evaluationDatasetName.value.trim(),
            source_name: evaluationSourceName.value.trim(),
            source_uri: evaluationSourceUri.value.trim(),
            license: evaluationLicense.value.trim(),
            is_synthetic_demo: evaluationSyntheticDemo.checked,
            default_split: evaluationDefaultSplit.value,
            default_source_confidence: confidence,
            file_name: file.name,
            content
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(evaluationErrorMessage(data, "Evaluation import failed."));
        }
        renderEvaluationDatasetSummary(data);
        await loadEvaluationDatasets(data.dataset_id);
        evaluationImportStatus.textContent = `Imported ${data.record_count} cases: ${data.dataset_id}`;
      } catch (error) {
        evaluationImportStatus.textContent = error.message;
      } finally {
        importEvaluationButton.disabled = false;
      }
    }

    function renderEvaluationResult(data) {
      const readiness = data.readiness || {};
      const quality = data.data_quality || {};
      const modelRows = (data.models || []).map((item) => {
        const metrics = item.metrics || {};
        const status = item.readiness?.status || "unvalidated";
        const reasons = (item.readiness?.reasons || []).join(" ");
        const maeWidth = metrics.mae === null ? 0 : Math.min(100, Number(metrics.mae) * 500);
        return `
          <tr>
            <td>${item.rank || "-"}</td>
            <td><strong>${escapeHtml(item.model_type)}</strong><br><span class="status">${escapeHtml((item.model_versions || []).join(", ") || "No prediction")}</span></td>
            <td>${formatEvaluationPercent(item.prediction_coverage)}</td>
            <td>${formatNumber(metrics.case_count)}</td>
            <td>${formatEvaluationMetric(metrics.mae)}<div class="factor-bar-track"><div class="factor-bar negative" style="width:${maeWidth}%"></div></div></td>
            <td>${formatEvaluationMetric(metrics.rmse)}</td>
            <td>${formatEvaluationMetric(metrics.brier_score)}</td>
            <td>${formatEvaluationMetric(metrics.log_loss)}</td>
            <td>${metrics.bias === null ? "N/A" : `${Number(metrics.bias) >= 0 ? "+" : ""}${(Number(metrics.bias) * 100).toFixed(1)}pp`}</td>
            <td>${formatEvaluationMetric(metrics.calibration_error)}</td>
            <td>${formatEvaluationPercent(metrics.within_10pp)}</td>
            <td><span class="decision-chip ${status === "validated" ? "adopt" : status === "needs_review" ? "uncertain" : "reject"}">${escapeHtml(status)}</span><br><span class="status">${escapeHtml(reasons)}</span></td>
          </tr>
        `;
      }).join("");
      const segmentRows = (data.segment_metrics || []).slice(0, 24).map((item) => {
        const metrics = item.metrics || {};
        return `
          <tr>
            <td>${escapeHtml(item.model_type)}</td>
            <td>${escapeHtml(item.segment_field)} = ${escapeHtml(item.segment_value)}</td>
            <td>${formatNumber(metrics.case_count)}</td>
            <td>${formatEvaluationMetric(metrics.mae)}</td>
            <td>${metrics.bias === null ? "N/A" : `${Number(metrics.bias) >= 0 ? "+" : ""}${(Number(metrics.bias) * 100).toFixed(1)}pp`}</td>
            <td>${item.low_sample_warning ? "low sample" : "sufficient for comparison"}</td>
          </tr>
        `;
      }).join("");
      const errorRows = (data.case_errors || []).slice(0, 12).map((item) => `
        <tr>
          <td>${escapeHtml(item.model_type)}</td>
          <td>${escapeHtml(item.external_case_id)}</td>
          <td>${escapeHtml(item.cohort_name || "Not provided")}</td>
          <td>${formatEvaluationPercent(item.predicted_probability)}</td>
          <td>${formatEvaluationPercent(item.actual_adoption_rate)}</td>
          <td>${Number(item.error) >= 0 ? "+" : ""}${(Number(item.error) * 100).toFixed(1)}pp</td>
        </tr>
      `).join("");
      const warnings = [...(quality.warnings || []), ...(readiness.warnings || [])]
        .map((warning) => `<li>${escapeHtml(warning)}</li>`)
        .join("");
      const reproducibility = data.reproducibility || {};

      evaluationResults.innerHTML = `
        <div class="readiness-banner ${escapeHtml(readiness.prediction_validity || "unvalidated")}">
          <strong>${escapeHtml(readiness.display_note || "Prediction validity: unvalidated.")}</strong>
          <div>Best model: ${escapeHtml(data.best_model || "none")} · Common cases: ${formatNumber(data.common_case_count)}</div>
          ${warnings ? `<ul>${warnings}</ul>` : ""}
        </div>
        <div>
          <h3>Data quality</h3>
          <div class="summary-grid">
            ${renderMetric(formatNumber(data.case_count), "Cases")}
            ${renderMetric(formatNumber(data.prediction_count), "Predictions")}
            ${renderMetric(formatEvaluationPercent(quality.sample_size_coverage), "Sample-size coverage")}
            ${renderMetric(formatEvaluationPercent(quality.observation_period_coverage), "Observation-period coverage")}
            ${renderMetric(formatEvaluationPercent(quality.context_coverage), "Scenario-context coverage")}
            ${renderMetric(formatEvaluationMetric(quality.average_source_confidence, 2), "Source confidence")}
            ${renderMetric(escapeHtml(data.split), "Evaluation split")}
            ${renderMetric(data.is_synthetic_demo ? "demo" : "observed", "Dataset type")}
          </div>
        </div>
        <div>
          <h3>Model comparison</h3>
          <div class="table-scroll">
            <table class="result-table evaluation-table">
              <thead><tr><th>Rank</th><th>Model</th><th>Coverage</th><th>Cases</th><th>MAE</th><th>RMSE</th><th>Brier</th><th>Log Loss</th><th>Bias</th><th>Calibration error</th><th>Within 10pp</th><th>Validation status</th></tr></thead>
              <tbody>${modelRows || '<tr><td colspan="12">No predictions for the selected models and split.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Worst segment errors</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Model</th><th>Segment</th><th>Cases</th><th>MAE</th><th>Bias</th><th>Status</th></tr></thead>
              <tbody>${segmentRows || '<tr><td colspan="6">No segment fields were available.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Largest case errors</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Model</th><th>ID</th><th>Cohort</th><th>Predicted</th><th>Actual</th><th>Error</th></tr></thead>
              <tbody>${errorRows || '<tr><td colspan="6">No case errors were available.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Reproducibility</h3>
          <table class="result-table"><tbody>${renderKeyValueRows([
            ["evaluation run", data.evaluation_run_id],
            ["metric version", reproducibility.metric_version],
            ["schema migration", reproducibility.evaluation_migration],
            ["frozen cases", (reproducibility.frozen_case_ids || []).length],
            ["deterministic", reproducibility.deterministic]
          ])}</tbody></table>
        </div>
      `;
    }

    async function runModelEvaluation() {
      const datasetId = evaluationDatasetSelect.value;
      const modelTypes = [...document.querySelectorAll('input[name="evaluationModel"]:checked')]
        .map((input) => input.value);
      if (!datasetId) {
        evaluationStatus.textContent = "Import and select an evaluation dataset.";
        return;
      }
      if (!modelTypes.length) {
        evaluationStatus.textContent = "Select at least one model.";
        return;
      }
      runEvaluationButton.disabled = true;
      evaluationStatus.textContent = "Calculating frozen prediction errors...";
      evaluationResults.innerHTML = "";
      try {
        const response = await fetch("/evaluations/run", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            dataset_id: datasetId,
            split: evaluationSplitSelect.value,
            model_types: modelTypes
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(evaluationErrorMessage(data, "Evaluation failed."));
        }
        renderEvaluationResult(data);
        await loadEvaluationDatasets(datasetId);
        evaluationStatus.textContent = `Evaluation complete: ${data.evaluation_run_id}`;
      } catch (error) {
        evaluationStatus.textContent = error.message;
      } finally {
        runEvaluationButton.disabled = !evaluationDatasetSelect.value;
      }
    }

    const EVIDENCE_CLASS_LABELS = Object.freeze({
      observed: "真实观测",
      public_aggregate: "公开汇总",
      derived: "推导数据",
      imputed: "插补数据",
      rule: "规则假设",
      llm: "LLM 输出",
      simulated: "模拟数据"
    });

    async function loadEvidenceGovernance() {
      evidenceSourceStatus.textContent = "Loading evidence registry...";
      try {
        const [summaryResponse, sourcesResponse, candidatesResponse] = await Promise.all([
          fetch("/evidence/summary"),
          fetch("/evidence/sources"),
          fetch("/calibration-candidates")
        ]);
        const [summary, sources, candidates] = await Promise.all([
          summaryResponse.json(), sourcesResponse.json(), candidatesResponse.json()
        ]);
        if (!summaryResponse.ok) throw new Error(summary.detail || "Failed to load evidence summary.");
        if (!sourcesResponse.ok) throw new Error(sources.detail || "Failed to load evidence sources.");
        if (!candidatesResponse.ok) throw new Error(candidates.detail || "Failed to load calibration candidates.");
        const sourceCounts = Object.fromEntries((summary.source_summary || []).map((item) => [item.evidence_class, item.source_count]));
        const fieldRows = (summary.field_evidence || []).map((item) => `
          <tr><td>${escapeHtml(item.group)}</td><td>${escapeHtml((item.fields || []).join(", "))}</td><td>${escapeHtml(EVIDENCE_CLASS_LABELS[item.evidence_class] || item.evidence_class)}</td><td>${Number(item.confidence || 0).toFixed(2)}</td><td>${escapeHtml(item.source || "")}</td></tr>
        `).join("");
        evidenceSummaryResults.innerHTML = `
          <div class="summary-grid">
            ${renderMetric(formatNumber(summary.accepted_baseline_observations || 0), "accepted observations（已接纳观测）")}
            ${renderMetric(formatNumber(summary.evaluation_cases || 0), "evaluation cases（评估样本）")}
            ${renderMetric(summary.calibration_ready ? "ready" : "not ready", "calibration status（校准状态）")}
            ${renderMetric(summary.prediction_validated ? "validated" : "unvalidated", "prediction validity（预测有效性）")}
          </div>
          <div class="table-scroll"><table class="result-table"><thead><tr><th>Data group（数据组）</th><th>Fields（字段）</th><th>Evidence class（证据类型）</th><th>Confidence（可信度）</th><th>Source（来源）</th></tr></thead><tbody>${fieldRows}</tbody></table></div>
          <p class="status">Observed ${sourceCounts.observed || 0} · Public aggregate ${sourceCounts.public_aggregate || 0} · Rule ${sourceCounts.rule || 0} · LLM ${sourceCounts.llm || 0} · Simulated ${sourceCounts.simulated || 0}. LLM 与模拟结果永远不能直接校准 baseline。</p>
        `;
        const observedSources = sources.filter((item) => item.evidence_class === "observed");
        calibrationEvidenceSource.innerHTML = observedSources.length
          ? observedSources.map((item) => `<option value="${escapeHtml(item.evidence_source_id)}">${escapeHtml(item.name)} · ${Number(item.confidence).toFixed(2)}</option>`).join("")
          : '<option value="">Register an observed source first（请先登记真实来源）</option>';
        const candidateRows = candidates.map((item) => `
          <tr>
            <td>${escapeHtml(item.source_name)}</td><td>${escapeHtml(item.product_category)} / ${escapeHtml(item.behavior_stage)}</td>
            <td>${formatNumber(item.successes)} / ${formatNumber(item.trials)}<br><span class="status">${(Number(item.successes) / Number(item.trials) * 100).toFixed(1)}%</span></td>
            <td>${escapeHtml(item.review_status)}</td>
            <td>${item.review_status === "pending_review" || item.review_status === "draft" ? `<button type="button" data-evidence-review="accept" data-candidate-id="${escapeHtml(item.calibration_candidate_id)}">Accept（接纳）</button> <button type="button" data-evidence-review="reject" data-candidate-id="${escapeHtml(item.calibration_candidate_id)}">Reject（拒绝）</button>` : escapeHtml(item.review_note || "Reviewed")}</td>
          </tr>
        `).join("");
        calibrationCandidateResults.innerHTML = candidates.length ? `<div class="table-scroll"><table class="result-table"><thead><tr><th>Source（来源）</th><th>Scope（范围）</th><th>Observed（观测）</th><th>Status（状态）</th><th>Review（审核）</th></tr></thead><tbody>${candidateRows}</tbody></table></div>` : '<p class="status">暂无校准候选数据。真实反馈会先进入审核，不会自动修改模型。</p>';
        evidenceSourceStatus.textContent = "Evidence registry loaded.";
      } catch (error) {
        evidenceSourceStatus.textContent = error.message;
      }
    }

    async function registerEvidenceSource() {
      const confidence = Number(evidenceSourceConfidence.value);
      if (!evidenceSourceName.value.trim() || !evidenceSourceProvider.value.trim() || !evidenceSourceMethod.value.trim()) {
        evidenceSourceStatus.textContent = "Source name, provider and methodology are required.";
        return;
      }
      try {
        const response = await fetch("/evidence/sources", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({name: evidenceSourceName.value.trim(), provider: evidenceSourceProvider.value.trim(), source_uri: evidenceSourceUri.value.trim() || null, license: evidenceSourceLicense.value.trim() || null, source_version: evidenceSourceVersion.value.trim() || null, geography: evidenceSourceGeography.value.trim() || null, methodology: evidenceSourceMethod.value.trim(), confidence})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Source registration failed.");
        evidenceSourceStatus.textContent = `Registered: ${data.evidence_source_id}`;
        await loadEvidenceGovernance();
      } catch (error) { evidenceSourceStatus.textContent = error.message; }
    }

    async function submitEvidenceCandidate() {
      if (!calibrationEvidenceSource.value || !calibrationSubmittedBy.value.trim()) {
        calibrationCandidateStatus.textContent = "Select a source and enter the submitter.";
        return;
      }
      try {
        const response = await fetch("/calibration-candidates", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({evidence_source_id: calibrationEvidenceSource.value, product_category: calibrationProductCategory.value, behavior_stage: calibrationBehaviorStage.value, successes: Number(calibrationSuccesses.value), trials: Number(calibrationTrials.value), submitted_by: calibrationSubmittedBy.value.trim(), observed_start: calibrationObservedStart.value || null, observed_end: calibrationObservedEnd.value || null})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Candidate submission failed.");
        calibrationCandidateStatus.textContent = `Pending review: ${data.calibration_candidate_id}`;
        await loadEvidenceGovernance();
      } catch (error) { calibrationCandidateStatus.textContent = error.message; }
    }

    async function reviewEvidenceCandidate(candidateId, action) {
      if (!calibrationReviewer.value.trim() || !calibrationReviewNote.value.trim()) {
        calibrationCandidateStatus.textContent = "Reviewer and review note are required.";
        return;
      }
      try {
        const response = await fetch(`/calibration-candidates/${encodeURIComponent(candidateId)}/review`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({action, reviewed_by: calibrationReviewer.value.trim(), review_note: calibrationReviewNote.value.trim()})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Review failed.");
        calibrationCandidateStatus.textContent = action === "accept" ? "Observed evidence accepted and baseline version updated." : "Candidate rejected; baseline unchanged.";
        await loadEvidenceGovernance();
      } catch (error) { calibrationCandidateStatus.textContent = error.message; }
    }

    async function loadTraitCalibration() {
      traitCalibrationStatus.textContent = "Loading calibration provenance...";
      try {
        const response = await fetch("/traits/calibration");
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to load trait calibration.");
        }
        const active = data.active_calibration || {};
        const application = data.application || {};
        const joint = data.joint_distribution || {};
        const jointModel = joint.active_model || {};
        const jointApplication = joint.application || {};
        const jointEvidenceLabel = jointModel.evidence_level === "conservative_structural_prior"
          ? "structural prior（结构先验）"
          : (jointModel.evidence_level || "none");
        const currentCorrelations = (joint.current_statistics || {}).correlations || {};
        const residualCorrelations = joint.current_residual_correlations || {};
        const deltas = active.trait_delta || {};
        const measurementRows = (data.measurements || []).map((item) => {
          const variableNames = Object.keys(item.variables || {}).join(", ");
          const delta = Number(deltas[item.trait_name] || 0);
          return `
            <tr>
              <td>${escapeHtml(item.trait_name)}</td>
              <td>${escapeHtml(item.measurement_type)}<br><span class="status">${escapeHtml(variableNames)}</span></td>
              <td>${Number(item.normalized_value).toFixed(3)}<br><span class="status">delta ${delta >= 0 ? "+" : ""}${delta.toFixed(4)}</span></td>
              <td>${formatNumber(item.sample_size)}<br><span class="status">${escapeHtml(item.geography)}</span></td>
              <td><a href="${escapeHtml(item.url)}" target="_blank" rel="noreferrer">${escapeHtml(item.source_name)}</a><br><span class="status">${escapeHtml(item.source_year)}</span></td>
              <td>${Number(item.confidence).toFixed(2)}<br><span class="status">mapping ${Number(item.mapping_weight).toFixed(2)}</span></td>
              <td>${escapeHtml(item.commercial_use)}<br><span class="status">${escapeHtml(item.license)}</span></td>
            </tr>
          `;
        }).join("");
        const sourceRows = (data.sources || []).map((item) => `
          <tr>
            <td><a href="${escapeHtml(item.url)}" target="_blank" rel="noreferrer">${escapeHtml(item.name)}</a></td>
            <td>${escapeHtml(item.status)}</td>
            <td>${escapeHtml(item.geography)}<br><span class="status">n=${item.sample_size === null ? "unknown" : formatNumber(item.sample_size)}</span></td>
            <td>${escapeHtml(item.commercial_use)}<br><span class="status">${escapeHtml(item.access_type)}</span></td>
            <td>${escapeHtml(item.note)}</td>
          </tr>
        `).join("");
        const correlationRows = (joint.target_pairs || []).map((item) => {
          const key = `${item.left_trait}|${item.right_trait}`;
          const reverseKey = `${item.right_trait}|${item.left_trait}`;
          const current = currentCorrelations[key] ?? currentCorrelations[reverseKey];
          const residual = residualCorrelations[key] ?? residualCorrelations[reverseKey];
          return `
            <tr>
              <td>${escapeHtml(item.left_trait)}</td>
              <td>${escapeHtml(item.right_trait)}</td>
              <td>${Number(item.target_residual_correlation).toFixed(3)}</td>
              <td>${residual === undefined ? "Not available" : Number(residual).toFixed(3)}</td>
              <td>${current === undefined ? "Not available" : Number(current).toFixed(3)}</td>
            </tr>
          `;
        }).join("");
        traitCalibrationResults.innerHTML = `
          <div class="summary-grid">
            ${renderMetric(escapeHtml(active.trait_calibration_version_id || "none"), "active version")}
            ${renderMetric(((application.coverage || 0) * 100).toFixed(1) + "%", "Agent coverage")}
            ${renderMetric(formatNumber((data.calibrated_traits || []).length), "calibrated traits")}
            ${renderMetric(formatNumber((data.pending_traits || []).length), "pending traits")}
          </div>
          <div>
            <h3>Joint Trait Distribution（心理特征联合分布）</h3>
            <div class="summary-grid">
              ${renderMetric(escapeHtml(jointModel.trait_joint_model_version_id || "none"), "joint model version（联合模型版本）")}
              ${renderMetric(((jointApplication.coverage || 0) * 100).toFixed(1) + "%", "Agent coverage（Agent 覆盖率）")}
              ${renderMetric(formatDetailValue(jointModel.confidence), "confidence（可信度）")}
              ${renderMetric(escapeHtml(jointEvidenceLabel), "evidence level（证据等级）")}
            </div>
            <p class="status">当前版本是低可信度结构先验，并非基于中国联合调查拟合的分布。它用于增加虚拟人差异并减少规则造成的机械相关；在获得许可合规的联合微观数据和真实结果验证前，不能据此宣称预测准确。</p>
            <div class="table-scroll">
              <table class="result-table">
                <thead><tr><th>Trait A（特征 A）</th><th>Trait B（特征 B）</th><th>Residual target（残差目标）</th><th>Achieved residual（实际残差）</th><th>Whole population（总体相关）</th></tr></thead>
                <tbody>${correlationRows || '<tr><td colspan="5">No joint model statistics.</td></tr>'}</tbody>
              </table>
            </div>
          </div>
          <div>
            <h3>Active measurements</h3>
            <div class="table-scroll">
              <table class="result-table">
                <thead><tr><th>Trait</th><th>Measurement</th><th>Anchor</th><th>Sample</th><th>Source</th><th>Confidence</th><th>Use terms</th></tr></thead>
                <tbody>${measurementRows || '<tr><td colspan="7">No active measurements.</td></tr>'}</tbody>
              </table>
            </div>
          </div>
          <div>
            <h3>Source registry</h3>
            <div class="table-scroll">
              <table class="result-table">
                <thead><tr><th>Source</th><th>Status</th><th>Coverage</th><th>Commercial use</th><th>Decision</th></tr></thead>
                <tbody>${sourceRows}</tbody>
              </table>
            </div>
          </div>
        `;
        traitCalibrationStatus.textContent = `Calibrated: ${(data.calibrated_traits || []).join(", ")}. Pending: ${(data.pending_traits || []).join(", ")}.`;
      } catch (error) {
        traitCalibrationStatus.textContent = error.message;
      }
    }

    function renderDistribution(title, rows) {
      if (!rows || rows.length === 0) {
        return "";
      }
      const body = rows.slice(0, 6).map((row) => `
        <tr>
          <td>${row.value}</td>
          <td>${formatNumber(row.weight, 1)}</td>
          <td>${(row.share * 100).toFixed(1)}%</td>
        </tr>
      `).join("");
      return `
        <div>
          <h3>${title}</h3>
          <table class="result-table">
            <thead><tr><th>Value</th><th>Weight</th><th>Share</th></tr></thead>
            <tbody>${body}</tbody>
          </table>
        </div>
      `;
    }

    function renderDiagnostics(diagnostics) {
      if (!diagnostics || !diagnostics.steps) {
        return "";
      }
      const rows = diagnostics.steps.map((step) => `
        <tr>
          <td>${step.label}</td>
          <td>${step.value === undefined ? "" : JSON.stringify(step.value)}</td>
          <td>${formatNumber(step.count)}</td>
        </tr>
      `).join("");
      const suggestions = (diagnostics.suggestions || [])
        .map((suggestion) => `<li>${suggestion}</li>`)
        .join("");
      return `
        <div>
          <h3>Match diagnostics</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Step</th><th>Value</th><th>Remaining agents</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
          <ul>${suggestions}</ul>
        </div>
      `;
    }

    function renderCohort(data) {
      const populationBasis = data.population_basis || {};
      cohortSummary.innerHTML = [
        renderMetric(formatNumber(data.matched_agents), "matched base agents"),
        renderMetric(formatNumber(data.total_weight, 1), "represented population"),
        renderMetric(data.confidence_summary?.overall ?? "0", "overall confidence"),
        renderMetric(formatNumber(data.available_behavioral_personas || 0), "available AI personas"),
        renderMetric(((populationBasis.geography_coverage || 0) * 100).toFixed(1) + "%", "geography coverage"),
        renderMetric(((populationBasis.agent_generation_coverage || 0) * 100).toFixed(1) + "%", "Agent weight coverage")
      ].join("");

      const traits = Object.entries(data.average_traits || {})
        .map(([name, value]) => `<span class="tag">${name}: ${value}</span>`)
        .join("");
      const tags = (data.top_tags || [])
        .slice(0, 12)
        .map((item) => `<span class="tag">${item.tag}</span>`)
        .join("");
      const sources = (data.trait_sources || [])
        .map((source) => `<span class="tag">${source.trait_name}: ${source.source_type} / confidence ${source.confidence}</span>`)
        .join("");
      const regionAdjustments = (data.region_adjustments || [])
        .map((item) => {
          const parts = Object.entries(item.adjustment || {})
            .filter(([, value]) => value !== 0)
            .map(([key, value]) => `${key} ${value > 0 ? "+" : ""}${value}`)
            .join(", ");
          return `<span class="tag">${item.region_name || "neutral"}: ${parts || "neutral"}</span>`;
        })
        .join("");
      const cityTierAdjustments = (data.city_tier_adjustments || [])
        .map((item) => {
          const parts = Object.entries(item.adjustment || {})
            .filter(([, value]) => value !== 0)
            .map(([key, value]) => `${key} ${value > 0 ? "+" : ""}${value}`)
            .join(", ");
          return `<span class="tag">${item.city_name || "neutral"} (${item.city_tier}): ${parts || "neutral"}</span>`;
        })
        .join("");
      const samples = (data.sample_agents || []).slice(0, 10).map((agent) => `
        <tr>
          <td><button class="agent-link" type="button" data-agent-id="${agent.agent_id}">${agent.agent_id}</button></td>
          <td>${agent.province || ""} ${agent.city || ""} ${agent.county || ""}</td>
          <td>${agent.age_group} / ${agent.gender} / ${agent.urban_rural}</td>
          <td>${agent.education_level} / ${agent.income_band}</td>
          <td>${formatNumber(agent.weight, 1)}</td>
        </tr>
      `).join("");
      const sampleRows = samples || '<tr><td colspan="5">No matching agents.</td></tr>';

      cohortResults.innerHTML = `
        ${data.matched_agents === 0 ? renderDiagnostics(data.diagnostics) : ""}
        <div>
          <h3>Population basis</h3>
          <div class="table-scroll">
            <table class="result-table">
              <tbody>
                ${renderKeyValueRows([
                  ["population base version", populationBasis.population_base_version_id],
                  ["data year", populationBasis.data_year],
                  ["canonical scope", populationBasis.scope_key],
                  ["statistical level", populationBasis.region_level],
                  ["effective urban/rural", populationBasis.effective_urban_rural || "combined"],
                  ["census reference population", formatNumber(populationBasis.reference_population, 1)],
                  ["canonical source population", formatNumber(populationBasis.canonical_source_population, 1)],
                  ["Agent universe weight", formatNumber(populationBasis.agent_universe_weight, 1)],
                  ["selected represented population", formatNumber(populationBasis.selected_population, 1)],
                  ["geography coverage", ((populationBasis.geography_coverage || 0) * 100).toFixed(2) + "%"],
                  ["Agent generation coverage", ((populationBasis.agent_generation_coverage || 0) * 100).toFixed(2) + "%"],
                  ["selection share", ((populationBasis.selection_share || 0) * 100).toFixed(2) + "%"],
                  ["source / represented cells", String(populationBasis.source_cell_count || 0) + " / " + String(populationBasis.represented_cell_count || 0)],
                  ["overlap control", populationBasis.overlap_prevented ? "city and county layers kept separate" : "not confirmed"],
                  ["warnings", (populationBasis.warnings || []).join(" | ") || "none"]
                ])}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Average traits</h3>
          <div class="tag-list">${traits || '<span class="status">No traits.</span>'}</div>
        </div>
        <div>
          <h3>Top tags</h3>
          <div class="tag-list">${tags || '<span class="status">No tags.</span>'}</div>
        </div>
        <div>
          <h3>Trait sources</h3>
          <div class="tag-list">${sources || '<span class="status">No trait sources.</span>'}</div>
        </div>
        <div>
          <h3>Region adjustments</h3>
          <div class="tag-list">${regionAdjustments || '<span class="status">No custom region adjustments.</span>'}</div>
        </div>
        <div>
          <h3>City tier adjustments</h3>
          <div class="tag-list">${cityTierAdjustments || '<span class="status">No city tier adjustments.</span>'}</div>
        </div>
        ${renderDistribution("Age distribution", data.distributions.age_group)}
        ${renderDistribution("Income distribution", data.distributions.income_band)}
        ${renderDistribution("Province distribution", data.distributions.province)}
        ${data.matched_agents > 0 ? renderDiagnostics(data.diagnostics) : ""}
        <div>
          <h3>Sample agents</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead>
                <tr><th>ID</th><th>Region</th><th>Profile</th><th>Class</th><th>Weight</th></tr>
              </thead>
              <tbody>${sampleRows}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    async function runCohortQuery() {
      runCohortButton.disabled = true;
      savedCohortActions.hidden = true;
      savedCohortId = "";
      lastCohortPayload = null;
      lastCohortResult = null;
      cohortStatus.textContent = "Querying...";
      cohortSummary.innerHTML = "";
      cohortResults.innerHTML = "";

      try {
        const payload = buildCohortPayload();
        const response = await fetch("/cohorts/query", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Cohort query failed.");
        }
        if (JSON.stringify(buildCohortPayload()) !== JSON.stringify(payload)) {
          cohortStatus.textContent = "Filters changed. Run the cohort query again.";
          return;
        }
        renderCohort(data);
        lastCohortPayload = payload;
        lastCohortResult = data;
        savedCohortId = "";
        cohortStatus.textContent = "Done.";
      } catch (error) {
        cohortStatus.textContent = error.message;
      } finally {
        runCohortButton.disabled = false;
      }
    }

    function markCohortDirty() {
      if (!lastCohortResult) {
        return;
      }
      lastCohortPayload = null;
      lastCohortResult = null;
      savedCohortId = "";
      savedCohortActions.hidden = true;
      lastSimulationId = "";
      cohortStatus.textContent = "Filters changed. Run the cohort query again.";
      simulationStatus.textContent = "";
      calibrationStatus.textContent = "";
      cohortSummary.innerHTML = "";
      cohortResults.innerHTML = "";
      simulationResults.innerHTML = "";
      calibrationResults.innerHTML = "";
      reportResults.innerHTML = "";
    }

    function clearCohortForm() {
      for (const field of Object.values(cohortFields)) {
        if (field.id === "yearFilter") {
          field.value = "2020";
        } else if (field.id === "limitFilter") {
          field.value = "20";
        } else {
          field.value = "";
        }
      }
      for (const controls of Object.values(traitControls)) {
        setTraitInputValue(controls.minimum, "");
        setTraitInputValue(controls.maximum, "");
        controls.preset.value = "any";
      }
      fillSelect(cohortFields.city, []);
      fillSelect(cohortFields.county, []);
      cohortFields.city.disabled = true;
      cohortFields.county.disabled = true;
      cohortStatus.textContent = "";
      cohortSummary.innerHTML = "";
      cohortResults.innerHTML = "";
      simulationStatus.textContent = "";
      calibrationStatus.textContent = "";
      simulationResults.innerHTML = "";
      calibrationResults.innerHTML = "";
      reportResults.innerHTML = "";
      lastCohortPayload = null;
      lastCohortResult = null;
      savedCohortId = "";
      savedCohortActions.hidden = true;
      lastSimulationId = "";
    }

    async function saveCurrentCohort() {
      if (!lastCohortPayload || !lastCohortResult) {
        cohortStatus.textContent = "Run a cohort query before saving.";
        return "";
      }
      if (savedCohortId) {
        cohortStatus.textContent = `Already saved: ${savedCohortId}`;
        return savedCohortId;
      }
      const name = cohortNameInput.value.trim() || "Untitled cohort";
      const filters = lastCohortPayload;
      saveCohortButton.disabled = true;
      saveComparisonCohortButton.disabled = true;
      cohortStatus.textContent = "Saving cohort...";

      try {
        const response = await fetch("/cohorts/save", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name,
            description: "",
            filters,
            result: lastCohortResult,
            add_to_comparison: false
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to save cohort.");
        }
        if (lastCohortPayload !== filters) return "";
        savedCohortId = data.cohort_id;
        savedCohortActions.hidden = false;
        cohortStatus.textContent = `Saved once: ${savedCohortId}`;
        return savedCohortId;
      } catch (error) {
        cohortStatus.textContent = error.message;
        return "";
      } finally {
        saveCohortButton.disabled = false;
        saveComparisonCohortButton.disabled = false;
      }
    }

    async function addCurrentCohortToComparison() {
      const cohortId = savedCohortId || await saveCurrentCohort();
      if (!cohortId) return;

      saveCohortButton.disabled = true;
      saveComparisonCohortButton.disabled = true;
      cohortStatus.textContent = `Adding existing Cohort to Comparison: ${cohortId}`;
      try {
        const response = await fetch(`/comparison-cohorts/${encodeURIComponent(cohortId)}`, {
          method: "POST"
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to add Cohort to Comparison.");
        }
        await loadComparisonCohorts(cohortId);
        cohortStatus.textContent = `Added same Cohort ID to Comparison: ${cohortId}`;
      } catch (error) {
        cohortStatus.textContent = error.message;
      } finally {
        saveCohortButton.disabled = false;
        saveComparisonCohortButton.disabled = false;
      }
    }

    function nullableNumber(value) {
      if (value === "" || value === null || value === undefined) return null;
      const number = Number(value);
      return Number.isFinite(number) ? number : null;
    }

    function setNullableInput(input, value) {
      input.value = value === null || value === undefined ? "" : value;
    }

    function renderScenarioTrace(definition, versionNumber = null) {
      const confidence = definition.confidence_summary || {};
      const unknownFields = definition.unknown_fields || [];
      const sources = definition.field_sources || {};
      const provenance = definition.provenance || {};
      const sourceRows = Object.entries(sources).map(([field, source]) => `
        <tr><td>${escapeHtml(field)}</td><td>${escapeHtml(source)}</td></tr>
      `).join("");
      scenarioTrace.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(escapeHtml(confidence.level || "low"), "Parsing confidence")}
          ${renderMetric(((confidence.overall || 0) * 100).toFixed(1) + "%", "Known-field confidence")}
          ${renderMetric(((confidence.field_coverage || 0) * 100).toFixed(1) + "%", "Field coverage")}
          ${renderMetric(versionNumber || "Unsaved", "Scenario version")}
          ${renderMetric(escapeHtml(provenance.parser || "unknown"), "Parser source")}
          ${renderMetric(unknownFields.length, "Unknown fields")}
        </div>
        <div class="tag-list">
          ${unknownFields.map((field) => `<span class="tag">Unknown: ${escapeHtml(field)}</span>`).join("") || '<span class="status">No tracked unknown fields.</span>'}
        </div>
        <details>
          <summary>Field provenance（字段来源）</summary>
          <div class="table-scroll"><table class="result-table"><tbody>${sourceRows}</tbody></table></div>
        </details>
      `;
    }

    const consumerTextLabels = {name: "产品名称", value_proposition: "价值主张", usage_context: "使用场景", purchase_barriers: "购买阻力", alternatives: "替代方案", risks: "风险"};
    const consumerFactorLabels = {data_authorization: "数据授权", delivery: "配送", safety: "安全", durability: "耐用性", after_sales: "售后", learning_cost: "学习成本", quality: "质量", convenience: "便利性"};
    const consumerBehaviorLabels = {awareness: "认知", consideration: "考虑", trial: "试用", adoption: "采纳", purchase: "购买", renewal: "续费", retention: "留存", churn: "流失"};
    let consumerEditorTouched = false;
    function populateConsumerEditor(definition) {
      const c = definition.consumer_product || {};
      const types = {other: "其他", digital: "数字产品", subscription: "订阅服务", physical: "实体商品", service: "生活服务", platform: "平台型产品", hybrid: "混合产品"};
      const options = (labels, selected) => Object.entries(labels).map(([k,v]) => `<option value="${k}" ${k === selected ? 'selected' : ''}>${v}</option>`).join('');
      let html = `<div><label>产品类型<select data-consumer-type>${options(types, c.type || 'other')}</select></label></div>`;
      for (const [key,label] of Object.entries(consumerTextLabels)) html += `<div><label>${label}<textarea data-consumer-text="${key}" maxlength="4000">${escapeHtml(c[key] || '')}</textarea></label></div>`;
      for (const [group,labels] of [['factors', consumerFactorLabels], ['behaviors', consumerBehaviorLabels]]) {
        for (const [key,label] of Object.entries(labels)) {
          const entry = c[group]?.[key] || {};
          const states = group === 'factors' ? {unknown:'未知',declared:'已声明',not_applicable:'不适用'} : {unknown:'未知',applicable:'适用',not_applicable:'不适用'};
          html += `<div><label>${label}<select data-consumer-group="${group}" data-consumer-key="${key}">${options(states,entry.state || 'unknown')}</select></label><input data-consumer-detail="${group}.${key}" maxlength="4000" placeholder="条件说明或适用性依据" value="${escapeHtml(entry.detail || '')}"></div>`;
        }
      }
      const panel = document.getElementById('consumerProductEditor');
      panel.innerHTML = html;
      consumerEditorTouched = false;
      panel.oninput = panel.onchange = () => { consumerEditorTouched = true; scenarioEditorDirty = true; refreshScenarioSaveButtons(); };
    }
    function readConsumerEditor() {
      const panel = document.getElementById('consumerProductEditor');
      const c = {version:'consumer_product_v1',type:panel.querySelector('[data-consumer-type]').value,factors:{},behaviors:{}};
      panel.querySelectorAll('[data-consumer-text]').forEach(el => {c[el.dataset.consumerText] = el.value;});
      panel.querySelectorAll('[data-consumer-group]').forEach(el => {
        const group = el.dataset.consumerGroup, key = el.dataset.consumerKey;
        c[group][key] = {state:el.value,detail:panel.querySelector(`[data-consumer-detail="${group}.${key}"]`).value};
      });
      return c;
    }

    function populateScenarioEditor(definition, versionNumber = null) {
      scenarioDraftDefinition = JSON.parse(JSON.stringify(definition));
      populateConsumerEditor(definition);
      const product = definition.product || {};
      const target = definition.target_behavior || {};
      const pricing = definition.pricing || {};
      const trial = definition.trial || {};
      const privacy = definition.privacy || {};
      const market = definition.market || {};
      const finance = definition.finance || {};
      scenarioEditorFields.productCategory.value = product.category || "generic";
      scenarioEditorFields.targetStage.value = target.stage || "unknown";
      scenarioEditorFields.billingPeriod.value = pricing.billing_period || "unknown";
      setNullableInput(scenarioEditorFields.regularPrice, pricing.regular_amount);
      setNullableInput(scenarioEditorFields.introPrice, pricing.introductory_amount);
      setNullableInput(scenarioEditorFields.promotionMonths, pricing.promotion_duration_months);
      scenarioEditorFields.trialAvailable.value = trial.available || "unknown";
      setNullableInput(scenarioEditorFields.trialDays, trial.days);
      scenarioEditorFields.dataAccess.value = privacy.data_access_required || "unknown";
      scenarioEditorFields.competition.value = market.competition_intensity || "unknown";
      scenarioEditorFields.economicOutlook.value = market.economic_outlook || "unknown";
      setNullableInput(scenarioEditorFields.expectedReturn, finance.expected_annual_return_pct);
      scenarioStructuredEditor.hidden = false;
      scenarioEditorDirty = false;
      scenarioTextAtParse = scenarioInput.value.trim();
      refreshScenarioSaveButtons();
      renderScenarioTrace(definition, versionNumber);
    }

    function definitionFromScenarioEditor() {
      if (!scenarioDraftDefinition) return null;
      const definition = JSON.parse(JSON.stringify(scenarioDraftDefinition));
      if (definition.consumer_product || consumerEditorTouched) definition.consumer_product = readConsumerEditor();
      definition.raw_text = scenarioInput.value.trim();
      definition.product.category = scenarioEditorFields.productCategory.value;
      definition.target_behavior.stage = scenarioEditorFields.targetStage.value;
      definition.pricing.billing_period = scenarioEditorFields.billingPeriod.value;
      definition.pricing.regular_amount = nullableNumber(scenarioEditorFields.regularPrice.value);
      definition.pricing.introductory_amount = nullableNumber(scenarioEditorFields.introPrice.value);
      definition.pricing.promotion_duration_months = nullableNumber(scenarioEditorFields.promotionMonths.value);
      definition.trial.available = scenarioEditorFields.trialAvailable.value;
      definition.trial.days = nullableNumber(scenarioEditorFields.trialDays.value);
      definition.privacy.data_access_required = scenarioEditorFields.dataAccess.value;
      definition.market.competition_intensity = scenarioEditorFields.competition.value;
      definition.market.economic_outlook = scenarioEditorFields.economicOutlook.value;
      definition.finance.expected_annual_return_pct = nullableNumber(scenarioEditorFields.expectedReturn.value);
      definition.provenance = {...(definition.provenance || {}), human_confirmed: false};
      return definition;
    }

    function scenarioEditorSnapshot() {
      if (!scenarioDraftDefinition) return "";
      return JSON.stringify({
        consumer_product: document.querySelector('[data-consumer-type]') ? readConsumerEditor() : null,
        name: scenarioNameInput.value.trim(),
        raw_text: scenarioInput.value.trim(),
        product_category: scenarioEditorFields.productCategory.value,
        target_stage: scenarioEditorFields.targetStage.value,
        billing_period: scenarioEditorFields.billingPeriod.value,
        regular_price: nullableNumber(scenarioEditorFields.regularPrice.value),
        introductory_price: nullableNumber(scenarioEditorFields.introPrice.value),
        promotion_months: nullableNumber(scenarioEditorFields.promotionMonths.value),
        trial_available: scenarioEditorFields.trialAvailable.value,
        trial_days: nullableNumber(scenarioEditorFields.trialDays.value),
        data_access: scenarioEditorFields.dataAccess.value,
        competition: scenarioEditorFields.competition.value,
        economic_outlook: scenarioEditorFields.economicOutlook.value,
        expected_return: nullableNumber(scenarioEditorFields.expectedReturn.value)
      });
    }

    function scenarioHasUnsavedChanges() {
      if (!scenarioDraftDefinition) return false;
      if (!activeScenarioId || !savedScenarioEditorSnapshot) return true;
      return scenarioEditorSnapshot() !== savedScenarioEditorSnapshot;
    }

    function refreshScenarioSaveButtons() {
      const hasChanges = scenarioHasUnsavedChanges();
      saveScenarioDraftButton.disabled = !hasChanges;
      confirmScenarioButton.disabled = !hasChanges;
    }

    function markScenarioEditorDirty() {
      if (!scenarioDraftDefinition) return;
      scenarioEditorDirty = scenarioHasUnsavedChanges();
      refreshScenarioSaveButtons();
      scenarioBuilderStatus.textContent = scenarioEditorDirty
        ? "Scenario changed. Save a draft or confirm before using this version."
        : "No changes detected. Save Draft and Confirm and Save are disabled.";
    }

    async function parseScenario() {
      const rawText = scenarioInput.value.trim();
      if (!rawText) {
        scenarioBuilderStatus.textContent = "Enter a Scenario before parsing.";
        return;
      }
      parseScenarioButton.disabled = true;
      scenarioBuilderStatus.textContent = useScenarioLlmInput.checked
        ? "Parsing with rules and local Ollama..."
        : "Parsing with deterministic rules...";
      try {
        const response = await fetch("/scenarios/parse", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            raw_text: rawText,
            use_llm: useScenarioLlmInput.checked,
            model_name: selectedModelName()
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Scenario parsing failed.");
        activeScenarioId = "";
        activeScenarioVersionId = "";
        activeScenarioStatus = "draft";
        savedScenarioEditorSnapshot = "";
        populateScenarioEditor(data.definition);
        savedScenarioSelect.value = "";
        cloneScenarioButton.disabled = true;
        deleteScenarioButton.disabled = true;
        const warning = (data.warnings || []).join(" ");
        scenarioBuilderStatus.textContent = warning || `Parsed with ${data.parser_source}. Review the fields before confirmation.`;
      } catch (error) {
        scenarioBuilderStatus.textContent = error.message;
      } finally {
        parseScenarioButton.disabled = false;
      }
    }

    async function loadSavedScenarios(selectedId = "") {
      try {
        const response = await fetch("/scenarios");
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Failed to load Scenarios.");
        savedScenarios = data;
        savedScenarioSelect.innerHTML = '<option value="">New / Ad hoc（新建或临时场景）</option>';
        for (const item of savedScenarios) {
          const option = document.createElement("option");
          option.value = item.scenario_id;
          option.textContent = `${item.name} · v${item.version_number} · ${item.status}`;
          savedScenarioSelect.appendChild(option);
        }
        if (selectedId && savedScenarios.some((item) => item.scenario_id === selectedId)) {
          savedScenarioSelect.value = selectedId;
        }
        updateAppContext();
      } catch (error) {
        scenarioBuilderStatus.textContent = error.message;
      }
    }

    async function loadScenario(scenarioId) {
      if (!scenarioId) {
        startNewScenario();
        return;
      }
      scenarioBuilderStatus.textContent = "Loading Scenario...";
      try {
        const response = await fetch(`/scenarios/${encodeURIComponent(scenarioId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Scenario loading failed.");
        const version = data.current_version;
        activeScenarioId = data.scenario_id;
        activeScenarioVersionId = version.scenario_version_id;
        activeScenarioStatus = data.status;
        scenarioNameInput.value = data.name;
        scenarioInput.value = version.raw_text;
        savedScenarioEditorSnapshot = "";
        populateScenarioEditor(version.definition, version.version_number);
        savedScenarioEditorSnapshot = scenarioEditorSnapshot();
        refreshScenarioSaveButtons();
        cloneScenarioButton.disabled = false;
        deleteScenarioButton.disabled = false;
        scenarioBuilderStatus.textContent = `${data.status} · version ${version.version_number} · ${data.versions.length} version(s) preserved · no unsaved changes`;
        updateAppContext();
      } catch (error) {
        scenarioBuilderStatus.textContent = error.message;
      }
    }

    async function saveScenario(status) {
      const rawText = scenarioInput.value.trim();
      const definition = definitionFromScenarioEditor();
      if (!rawText || !definition) {
        scenarioBuilderStatus.textContent = "Parse the Scenario before saving.";
        return;
      }
      const name = scenarioNameInput.value.trim() || rawText.slice(0, 40);
      saveScenarioDraftButton.disabled = true;
      confirmScenarioButton.disabled = true;
      scenarioBuilderStatus.textContent = status === "confirmed" ? "Confirming Scenario..." : "Saving draft...";
      try {
        const target = activeScenarioId ? `/scenarios/${encodeURIComponent(activeScenarioId)}` : "/scenarios";
        const response = await fetch(target, {
          method: activeScenarioId ? "PUT" : "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name,
            raw_text: rawText,
            definition,
            status,
            parser_source: "human_edit"
          })
        });
        const data = await response.json();
        if (!response.ok) {
          const detail = Array.isArray(data.detail) ? data.detail.join("; ") : data.detail;
          throw new Error(detail || "Scenario save failed.");
        }
        activeScenarioId = data.scenario_id;
        activeScenarioVersionId = data.current_version.scenario_version_id;
        activeScenarioStatus = data.status;
        scenarioNameInput.value = data.name;
        savedScenarioEditorSnapshot = "";
        populateScenarioEditor(data.current_version.definition, data.current_version.version_number);
        savedScenarioEditorSnapshot = scenarioEditorSnapshot();
        refreshScenarioSaveButtons();
        await loadSavedScenarios(data.scenario_id);
        cloneScenarioButton.disabled = false;
        deleteScenarioButton.disabled = false;
        scenarioBuilderStatus.textContent = `${status} saved · version ${data.current_version.version_number}`;
        updateAppContext();
      } catch (error) {
        scenarioBuilderStatus.textContent = error.message;
      } finally {
        refreshScenarioSaveButtons();
      }
    }

    function startNewScenario() {
      activeScenarioId = "";
      activeScenarioVersionId = "";
      activeScenarioStatus = "";
      scenarioDraftDefinition = null;
      scenarioTextAtParse = "";
      scenarioEditorDirty = false;
      savedScenarioEditorSnapshot = "";
      savedScenarioSelect.value = "";
      scenarioNameInput.value = "";
      scenarioInput.value = "";
      scenarioStructuredEditor.hidden = true;
      scenarioTrace.innerHTML = "";
      saveScenarioDraftButton.disabled = true;
      confirmScenarioButton.disabled = true;
      cloneScenarioButton.disabled = true;
      deleteScenarioButton.disabled = true;
      scenarioBuilderStatus.textContent = "";
      updateAppContext();
    }

    async function cloneActiveScenario() {
      if (!activeScenarioId) return;
      const response = await fetch(`/scenarios/${encodeURIComponent(activeScenarioId)}/clone`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({name: `${scenarioNameInput.value.trim() || "Scenario"} copy`})
      });
      const data = await response.json();
      if (!response.ok) {
        scenarioBuilderStatus.textContent = data.detail || "Scenario clone failed.";
        return;
      }
      await loadSavedScenarios(data.scenario_id);
      await loadScenario(data.scenario_id);
    }

    async function deleteActiveScenario() {
      if (!activeScenarioId) return;
      if (!window.confirm(`Delete ${scenarioNameInput.value || "this Scenario"}? Version history will be preserved.`)) return;
      const response = await fetch(`/scenarios/${encodeURIComponent(activeScenarioId)}`, {method: "DELETE"});
      const data = await response.json();
      if (!response.ok) {
        scenarioBuilderStatus.textContent = data.detail || "Scenario deletion failed.";
        return;
      }
      startNewScenario();
      await loadSavedScenarios();
      scenarioBuilderStatus.textContent = "Scenario removed from the active list; history preserved.";
    }

    function simulationScenarioPayload() {
      const rawText = scenarioInput.value.trim();
      const savedScenarioSelected = Boolean(
        activeScenarioId && savedScenarioSelect.value === activeScenarioId
      );
      const savedVersionIsCurrent = activeScenarioId
        && activeScenarioStatus === "confirmed"
        && !scenarioEditorDirty
        && rawText === scenarioTextAtParse;
      const savedVersionCanRunWithoutText = savedScenarioSelected
        && activeScenarioStatus === "confirmed"
        && !rawText;
      if (savedVersionIsCurrent || savedVersionCanRunWithoutText) {
        return {
          scenario_id: activeScenarioId,
          scenario_version_id: activeScenarioVersionId
        };
      }
      return {scenario: rawText};
    }

    function runnableScenarioPayload() {
      const payload = simulationScenarioPayload();
      if (payload.scenario_id || String(payload.scenario || "").trim()) {
        return payload;
      }
      return null;
    }

    function simulationMarketPayload() {
      return {
        use_market_data: useMarketDataInput.checked,
        market_as_of: marketAsOfInput.value || null,
        market_snapshot_ids: []
      };
    }

    function selectedSimulationMode() {
      return simulationModeInputs.find((input) => input.checked)?.value || "single";
    }

    function updateSimulationMode() {
      const mode = selectedSimulationMode();
      const continuousMode = mode === "continuous";
      const journeyMode = mode === "journey" || continuousMode;
      runSimulationButton.textContent = journeyMode
        ? "Run Behavior Journey（运行规则旅程）"
        : "Run Simulation（运行规则模拟）";
      runAgentSimulationButton.textContent = journeyMode
        ? "Run Journey AI Agents（运行 AI Agent 旅程）"
        : "Run AI Agents（运行 AI Agent）";
      continuousControls.hidden = !continuousMode;
      runSimulationButton.hidden = continuousMode;
      runAgentSimulationButton.hidden = continuousMode;
      if (!journeyMode && !lastJourneyId) {
        journeyFeedbackPanel.hidden = true;
      }
      updateAppContext();
    }

    function stageProbability(stage, field, fallbackField) {
      const value = stage[field] ?? stage[fallbackField];
      return Number(value || 0);
    }

    function renderBehaviorJourney(journey, options = {}) {
      if (!journey || !(journey.stage_results || []).length) return;
      const isHybrid = journey.target_hybrid_probability !== undefined;
      const stageRows = (journey.stage_results || []).map((stage) => {
        const isChurn = stage.stage === "churn";
        const conditional = stageProbability(
          stage,
          "hybrid_conditional_probability",
          "rule_conditional_probability"
        );
        const cumulative = stageProbability(
          stage,
          "hybrid_unconditional_probability",
          "rule_unconditional_probability"
        );
        const reached = Number(
          stage.hybrid_reached_population ?? stage.reached_population ?? 0
        );
        const dropOff = Number(
          stage.hybrid_drop_off_population ?? stage.drop_off_population ?? 0
        );
        const rule = Number(stage.rule_conditional_probability || 0);
        const residual = Number(stage.llm_effective_residual_delta || 0);
        const stageReason = stage.llm_reason
          || stage.top_drivers?.[0]?.explanation
          || stage.top_barriers?.[0]?.explanation
          || "No stage explanation.";
        const warnings = (stage.llm_warnings || [])
          .map((warning) => `<li>${escapeHtml(warning)}</li>`)
          .join("");
        return `
          <tr>
            <td class="journey-stage-name">
              <strong>${escapeHtml(stage.label || stage.stage)}</strong>
              <span class="status">${escapeHtml(stage.stage)} · ${escapeHtml(stage.scientific_status || "unvalidated")}</span>
              <span class="status">${escapeHtml(stage.baseline_model?.baseline_model_id || "legacy prior")}</span>
            </td>
            <td>
              ${(conditional * 100).toFixed(1)}%
              <div class="journey-stage-bar"><span style="width:${Math.max(0, Math.min(100, conditional * 100))}%"></span></div>
            </td>
            <td>${isChurn ? '<span class="status">—（不适用）</span>' : `${(cumulative * 100).toFixed(1)}%`}</td>
            <td>${formatNumber(reached, 1)}</td>
            <td>${formatNumber(dropOff, 1)}</td>
            <td>${(rule * 100).toFixed(1)}%</td>
            <td>${isHybrid ? `${residual >= 0 ? "+" : ""}${(residual * 100).toFixed(1)}pp<br><span class="status">${escapeHtml(stage.llm_stance || "neutral")} · weight ${(Number(stage.llm_quality_weight || 0) * 100).toFixed(1)}%</span>` : "Not run"}</td>
            <td>${Number(stage.confidence || 0).toFixed(3)}</td>
            <td>${escapeHtml(stageReason)}${warnings ? `<ul class="decision-warning-list">${warnings}</ul>` : ""}</td>
          </tr>
        `;
      }).join("");
      const targetProbability = Number(
        journey.target_hybrid_probability
        ?? journey.target_rule_probability
        ?? 0
      );
      const targetPopulation = Number(
        journey.target_hybrid_population
        ?? journey.target_rule_population
        ?? 0
      );
      const validationStatus = journey.scientific_status === "unvalidated_until_observed_stage_outcomes"
        ? "Awaiting observed stage data"
        : (journey.scientific_status || "Unvalidated prior");
      simulationResults.insertAdjacentHTML("beforeend", `
        <div>
          <h3>Behavior journey（多阶段行为旅程）</h3>
          <div class="summary-grid">
            ${renderMetric(escapeHtml(journey.target_stage_label || journey.target_stage), "target stage")}
            ${renderMetric((targetProbability * 100).toFixed(1) + "%", isHybrid ? "target hybrid probability" : "target rule probability")}
            ${renderMetric(formatNumber(targetPopulation, 1), "target reached population")}
            ${renderMetric(escapeHtml(journey.bottleneck_label || journey.bottleneck_stage || "unknown"), "journey bottleneck")}
            ${renderMetric(journey.trial_skipped ? "Skipped" : "Included", "trial stage")}
            ${renderMetric(escapeHtml(validationStatus), "validation status")}
          </div>
          <div class="table-scroll">
            <table class="result-table journey-result-table">
              <thead>
                <tr><th>Stage</th><th>Conditional</th><th>Cumulative</th><th>Reached population</th><th>Drop-off</th><th>Rule</th><th>LLM residual</th><th>Confidence</th><th>Stage explanation</th></tr>
              </thead>
              <tbody>${stageRows}</tbody>
            </table>
          </div>
          <p class="status">Conditional 表示已进入上一阶段的人继续前进的概率；Cumulative 表示从最初目标人群最终到达该阶段的比例。流失是与留存并列的终局分支，不是后续阶段，因此不显示累计到达率。</p>
        </div>
      `);
      lastJourneyId = journey.journey_id || options.journeyId || lastJourneyId;
      journeyFeedbackPanel.hidden = !lastJourneyId;
      journeyFeedbackStage.innerHTML = (journey.stage_results || [])
        .map((stage) => `<option value="${escapeHtml(stage.stage)}">${escapeHtml(stage.label || stage.stage)}（${escapeHtml(stage.stage)}）</option>`)
        .join("");
    }

    function renderJourneyAgentSimulation(data) {
      const agents = data.agent_journeys || [];
      const rows = agents.flatMap((agent, agentIndex) => {
        const stageMap = Object.fromEntries(
          (agent.behavior_journey?.stage_results || []).map((stage) => [stage.stage, stage])
        );
        return Object.entries(agent.stage_signals || {}).map(([stageName, signal]) => {
          const stage = stageMap[stageName] || {};
          const rule = Number(stage.rule_conditional_probability || 0);
          const hybrid = Number(stage.hybrid_conditional_probability || rule);
          const warnings = (signal.warnings || []).join("；");
          return `
            <tr>
              <td><strong>Agent ${agentIndex + 1}</strong><br><button class="agent-link" type="button" data-agent-id="${escapeHtml(agent.agent_id)}" data-simulation-id="${escapeHtml(data.simulation_id || "")}">${escapeHtml(agent.agent_id)}</button><br><span class="status">${escapeHtml(agent.behavioral_variant_label || "")}</span></td>
              <td>${escapeHtml(stage.label || stageName)}</td>
              <td>${(rule * 100).toFixed(1)}%</td>
              <td>${Number(signal.adjustment_level || 0) >= 0 ? "+" : ""}${Number(signal.adjustment_level || 0).toFixed(1)}<br><span class="status">${escapeHtml(signal.stance || "neutral")}</span></td>
              <td>${(hybrid * 100).toFixed(1)}%</td>
              <td>${escapeHtml(signal.reason || "")}${warnings ? `<br><span class="status">${escapeHtml(warnings)}</span>` : ""}</td>
            </tr>
          `;
        });
      }).join("");
      simulationResults.insertAdjacentHTML("beforeend", `
        <div>
          <h3>Individual Agent stage decisions（单个 Agent 阶段决策）</h3>
          <div class="summary-grid">
            ${renderMetric(data.requested_sample_size || agents.length, "requested AI Agents")}
            ${renderMetric(data.completed_agents || agents.length, "completed AI Agents")}
            ${renderMetric(data.fallback_agent_count || 0, "fallback Agents")}
            ${renderMetric(data.stage_warning_count || 0, "stage warnings")}
            ${renderMetric(escapeHtml(data.llm_stability?.quality || "unavailable"), "LLM stability")}
          </div>
          <div class="table-scroll">
            <table class="result-table journey-agent-table">
              <thead><tr><th>Agent</th><th>Stage</th><th>Rule</th><th>LLM adjustment</th><th>Hybrid</th><th>Agent-specific reason</th></tr></thead>
              <tbody>${rows || '<tr><td colspan="6">No Agent journey result.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
      `);
    }

    function continuousPercent(value) {
      return `${(Number(value || 0) * 100).toFixed(1)}%`;
    }

    function continuousDelta(value, firstPeriod = false) {
      if (firstPeriod) return "Baseline（基准期）";
      const number = Number(value || 0) * 100;
      return `${number >= 0 ? "+" : ""}${number.toFixed(1)}pp`;
    }

    function continuousDecision(probability) {
      const value = Number(probability || 0);
      if (value >= 0.55) return "adopt";
      if (value >= 0.45) return "uncertain";
      return "reject";
    }

    function continuousDecisionDistribution(distribution = {}) {
      return ["adopt", "uncertain", "reject"]
        .map((label) => `${label} ${Number(distribution[label]?.personas || 0)}`)
        .join(" · ");
    }

    function continuousAnalysisList(values) {
      if (!Array.isArray(values) || !values.length) return "";
      return `<ul>${values.map((value) => `<li>${escapeHtml(value)}</li>`).join("")}</ul>`;
    }

    function renderContinuousSimulation(data) {
      if (!data) return;
      const periods = data.periods || [];
      const states = data.persona_states || [];
      const latestPeriodNumber = Math.max(
        0,
        ...periods.map((period) => Number(period.period_number || 0))
      );
      const latestPeriod = periods[periods.length - 1] || {};
      const latestTargetStage = latestPeriod.result?.target_stage || "purchase";
      const latestComparison = data.latest_comparison || null;
      const statesByPersona = new Map();
      for (const state of states) {
        const items = statesByPersona.get(state.persona_id) || [];
        items.push(state);
        statesByPersona.set(state.persona_id, items);
      }
      for (const items of statesByPersona.values()) {
        items.sort((left, right) => Number(left.period_number) - Number(right.period_number));
      }
      const periodRows = periods.map((period) => {
        const summary = period.summary || {};
        const comparison = period.comparison || null;
        const metrics = comparison?.metrics || {};
        const firstPeriod = !comparison;
        const analysis = comparison?.ai_analysis || null;
        const conclusion = analysis?.headline
          || comparison?.structured_conclusion
          || "首期作为后续周期的比较基准。";
        return `
          <tr>
            <td>${Number(period.period_number || 0)}</td>
            <td>${escapeHtml(period.simulation_as_of || "")}</td>
            <td>${Number(period.step_months || 0)}</td>
            <td>${escapeHtml(period.result?.target_stage || "unknown")}</td>
            <td>${comparison ? (comparison.scenario_changed ? "Changed（已变化）" : "Unchanged（未变化）") : "Baseline（基准）"}</td>
            <td>${continuousPercent(summary.target_probability)}<br><span class="status">${continuousDelta(metrics[summary.target_stage]?.delta, firstPeriod)}</span></td>
            <td>${continuousPercent(summary.stage_probabilities?.purchase)}<br><span class="status">${continuousDelta(metrics.purchase?.delta, firstPeriod)}</span></td>
            <td>${continuousPercent(summary.stage_probabilities?.retention)}<br><span class="status">${continuousDelta(metrics.retention?.delta, firstPeriod)}</span></td>
            <td>${continuousPercent(summary.stage_probabilities?.churn)}<br><span class="status">${continuousDelta(metrics.churn?.delta, firstPeriod)}</span></td>
            <td>${escapeHtml(conclusion)}</td>
            <td>${escapeHtml(period.model_context?.llm_model || "unknown")}</td>
          </tr>
        `;
      }).join("");
      const stateRows = [...statesByPersona.entries()].map(([personaId, items]) => {
        const current = items[items.length - 1];
        const previous = items.length > 1 ? items[items.length - 2] : null;
        const probabilities = current.stage_probabilities || {};
        const previousProbabilities = previous?.stage_probabilities || {};
        const purchaseDelta = previous
          ? Number(probabilities.purchase || 0) - Number(previousProbabilities.purchase || 0)
          : 0;
        const targetProbability = Number(probabilities[latestTargetStage] || 0);
        const decision = continuousDecision(targetProbability);
        return `
          <tr>
            <td><strong>${escapeHtml(personaId)}</strong><br><span class="status">${escapeHtml(current.behavioral_variant_label || current.behavioral_variant || "")}</span></td>
            <td>${formatNumber(current.represented_weight || 0, 1)}</td>
            <td>${continuousPercent(targetProbability)}<br><span class="status">${escapeHtml(latestTargetStage)}</span></td>
            <td><span class="decision-chip ${decision}">${decision}</span></td>
            <td>${continuousPercent(probabilities.purchase)}</td>
            <td>${continuousPercent(probabilities.retention)}</td>
            <td>${continuousPercent(probabilities.churn)}</td>
            <td>${continuousDelta(purchaseDelta, !previous)}</td>
            <td>${current.memory_context?.previous_period_available ? "Inherited（已继承）" : "Initial（初始）"}</td>
          </tr>
        `;
      }).join("");
      const comparisonMetrics = latestComparison?.metrics || {};
      const analysis = latestComparison?.ai_analysis || null;
      const analysisSource = analysis?.source === "ollama"
        ? `Ollama AI · ${escapeHtml(analysis.model_name || "unknown")}`
        : analysis?.source === "ollama_guarded_fallback"
          ? "AI guardrail fallback（AI 校验后结构化回退）"
          : analysis
            ? "Structured fallback（结构化回退）"
            : "Not generated（尚未生成）";
      const analyzeButton = latestComparison && analysis?.source !== "ollama"
        ? `<button class="analyze-continuous-button" type="button" data-continuous-id="${escapeHtml(data.continuous_simulation_id)}">Analyze latest change with AI（AI 分析最新变化）</button>`
        : "";
      const analysisHtml = latestComparison ? `
        <div class="continuous-analysis">
          <h4>AI period conclusion（AI 周期结论）</h4>
          <p><strong>${escapeHtml(analysis?.headline || latestComparison.structured_conclusion || "等待分析")}</strong></p>
          <p><strong>Observed simulated difference（观测到的模拟差异）：</strong>${escapeHtml(analysis?.conclusion || latestComparison.structured_conclusion || "")}</p>
          ${analysis?.ai_interpretation ? `<p><strong>AI interpretation hypothesis（AI 解释假设）：</strong>${escapeHtml(analysis.ai_interpretation)}</p>` : ""}
          ${analysis ? `<h4>Key changes（关键变化）</h4>${continuousAnalysisList(analysis.key_changes)}` : ""}
          ${analysis ? `<h4>Possible explanations（可能解释）</h4>${continuousAnalysisList(analysis.possible_explanations)}` : ""}
          ${analysis ? `<h4>Risks（风险）</h4>${continuousAnalysisList(analysis.risks)}` : ""}
          ${analysis?.recommended_action ? `<p><strong>Recommended action（建议动作）：</strong>${escapeHtml(analysis.recommended_action)}</p>` : ""}
          <p class="status">Source（来源）：${analysisSource} · ${escapeHtml(analysis?.confidence_note || "这是模拟差异，不是因果或真实市场结论。")}</p>
          ${analyzeButton}
        </div>
      ` : "";
      const personaChangeRows = (latestComparison?.persona_changes || []).slice(0, 8).map((change) => `
        <tr>
          <td>${escapeHtml(change.persona_id)}<br><span class="status">${escapeHtml(change.behavioral_variant_label || "")}</span></td>
          <td>${escapeHtml(change.previous_decision)} → ${escapeHtml(change.current_decision)}</td>
          <td>${continuousDelta(change.target_delta)}</td>
          <td>${continuousDelta(change.purchase_delta)}</td>
          <td>${continuousDelta(change.retention_delta)}</td>
          <td>${continuousDelta(change.churn_delta)}</td>
        </tr>
      `).join("");
      const scenarioChangeItems = (latestComparison?.scenario_changes || []).map((change) => {
        const previous = change.previous === null || change.previous === undefined || change.previous === "" ? "未设置" : String(change.previous);
        const current = change.current === null || change.current === undefined || change.current === "" ? "未设置" : String(change.current);
        return `<li><strong>${escapeHtml(change.label || change.field)}</strong>：${escapeHtml(previous)} → ${escapeHtml(current)}</li>`;
      }).join("");
      const targetStageWarning = latestComparison?.target_stage_changed
        ? `<div class="warning-box"><strong>Target stage changed（目标阶段已变化）：</strong>${escapeHtml(latestComparison.previous_target_stage)} → ${escapeHtml(latestComparison.target_stage)}。决策比例已按最新目标阶段统一回看两期，避免比较不同口径。</div>`
        : "";
      const comparisonHtml = latestComparison ? `
        <div class="continuous-comparison">
          <h3>Latest period comparison（最新周期对比）</h3>
          ${targetStageWarning}
          <div class="summary-grid">
            ${renderMetric(`Period ${latestComparison.from_period} → ${latestComparison.to_period}`, "comparison range（对比范围）")}
            ${renderMetric(continuousDelta(comparisonMetrics[latestComparison.target_stage]?.delta), `${escapeHtml(latestComparison.target_stage)} change（目标变化）`)}
            ${renderMetric(continuousDelta(comparisonMetrics.purchase?.delta), "purchase change（购买变化）")}
            ${renderMetric(continuousDelta(comparisonMetrics.retention?.delta), "retention change（留存变化）")}
            ${renderMetric(continuousDelta(comparisonMetrics.churn?.delta), "churn change（流失变化）")}
            ${renderMetric(escapeHtml(continuousDecisionDistribution(latestComparison.current_decisions)), "current decisions（当前决策）")}
          </div>
          <h4>Scenario parameter changes（场景参数变化）</h4>
          ${scenarioChangeItems ? `<ul class="continuous-analysis-list">${scenarioChangeItems}</ul>` : '<p class="status">No structured parameter change（未识别到结构化参数变化）</p>'}
          <div class="table-scroll">
            <table class="result-table continuous-change-table">
              <thead><tr><th>Persona（虚拟人）</th><th>Decision（决策）</th><th>Target change（目标变化）</th><th>Purchase change（购买变化）</th><th>Retention change（留存变化）</th><th>Churn change（流失变化）</th></tr></thead>
              <tbody>${personaChangeRows || '<tr><td colspan="6">No Persona change（暂无 Persona 变化）</td></tr>'}</tbody>
            </table>
          </div>
          ${analysisHtml}
        </div>
      ` : `
        <div class="continuous-comparison">
          <h3>Latest period comparison（最新周期对比）</h3>
          <p class="status">当前只有首期结果。完成第二期后，系统将生成周期差异和 AI 结论。</p>
        </div>
      `;
      const html = `
        <div id="continuousTimelinePanel">
          <h3>Continuous Agent timeline（连续 Agent 时间线）</h3>
          <div class="summary-grid">
            ${renderMetric(escapeHtml(data.name || ""), "continuous simulation")}
            ${renderMetric(periods.length, "completed periods")}
            ${renderMetric(statesByPersona.size, "fixed Personas")}
            ${renderMetric(escapeHtml(data.status || "active"), "status")}
            ${renderMetric(latestPeriodNumber, "latest period")}
            ${renderMetric("Exploratory", "evidence level")}
          </div>
          <div class="table-scroll">
            <table class="result-table continuous-timeline-table">
              <thead><tr><th>Period（周期）</th><th>Date（日期）</th><th>Months advanced（推进月数）</th><th>Target stage（目标阶段）</th><th>Scenario（场景）</th><th>Target probability（目标概率）</th><th>Purchase（购买）</th><th>Retention（留存）</th><th>Churn（流失）</th><th>Period conclusion（周期结论）</th><th>LLM model（模型）</th></tr></thead>
              <tbody>${periodRows || '<tr><td colspan="11">No completed period（暂无已完成周期）</td></tr>'}</tbody>
            </table>
          </div>
          ${comparisonHtml}
          <h3>Latest Persona state（最新 Persona 状态）</h3>
          <div class="table-scroll">
            <table class="result-table continuous-state-table">
              <thead><tr><th>Persona（虚拟人）</th><th>Represented people（代表人数）</th><th>Target probability（目标概率）</th><th>Current decision（当前决策）</th><th>Purchase（购买）</th><th>Retention（留存）</th><th>Churn（流失）</th><th>Purchase change（购买变化）</th><th>Memory（状态继承）</th></tr></thead>
              <tbody>${stateRows || '<tr><td colspan="9">No Persona state（暂无 Persona 状态）</td></tr>'}</tbody>
            </table>
          </div>
          <p class="status">这些概率和变化来自模拟事件，属于探索性结果，不是已观测市场事实，也不会自动校准 baseline。</p>
        </div>
      `;
      const existing = document.getElementById("continuousTimelinePanel");
      if (existing) {
        existing.outerHTML = html;
      } else {
        simulationResults.insertAdjacentHTML("beforeend", html);
      }
    }

    async function loadContinuousSimulations(selectedId = "") {
      try {
        const response = await fetch("/continuous-simulations");
        const data = await response.json();
        if (!response.ok) {
          throw new Error(apiErrorMessage(data, "Continuous simulation list failed."));
        }
        continuousSimulations = data;
        const preferred = selectedId || continuousSimulationSelect.value;
        continuousSimulationSelect.innerHTML = [
          '<option value="">Select saved simulation（选择已保存模拟）</option>',
          ...data.map((item) => `
            <option value="${escapeHtml(item.continuous_simulation_id)}">
              ${escapeHtml(item.name)} · ${Number(item.period_count || 0)} period(s)
            </option>
          `)
        ].join("");
        if (preferred && data.some((item) => item.continuous_simulation_id === preferred)) {
          continuousSimulationSelect.value = preferred;
        }
        updateContinuousSelection();
      } catch (error) {
        continuousStatus.textContent = error.message;
      }
    }

    function updateContinuousSelection() {
      const selected = continuousSimulations.find(
        (item) => item.continuous_simulation_id === continuousSimulationSelect.value
      );
      continueContinuousButton.disabled = !selected;
      deleteContinuousButton.disabled = !selected;
      if (selected) {
        agentSampleSizeInput.value = selected.sample_size;
      }
    }

    async function showSelectedContinuousSimulation() {
      updateContinuousSelection();
      const continuousId = continuousSimulationSelect.value;
      if (!continuousId) return;
      continuousStatus.textContent = "Loading continuous timeline...";
      try {
        const response = await fetch(`/continuous-simulations/${encodeURIComponent(continuousId)}`);
        const data = await response.json();
        if (!response.ok) {
          throw new Error(apiErrorMessage(data, "Continuous simulation failed."));
        }
        simulationResults.innerHTML = "";
        renderContinuousSimulation(data);
        continuousStatus.textContent = `${data.name}: ${data.period_count} completed period(s).`;
        setActiveWorkspace("results");
      } catch (error) {
        continuousStatus.textContent = error.message;
      }
    }

    async function analyzeContinuousComparison(continuousId, triggerButton = null) {
      if (!continuousId) return;
      if (triggerButton) triggerButton.disabled = true;
      continuousStatus.textContent = "Analyzing latest period change with local Ollama...";
      try {
        const response = await fetch(
          `/continuous-simulations/${encodeURIComponent(continuousId)}/analyze-latest?model_name=${encodeURIComponent(selectedModelName())}`,
          {method: "POST"}
        );
        const data = await response.json();
        if (!response.ok) {
          throw new Error(apiErrorMessage(data, "Continuous comparison analysis failed."));
        }
        renderContinuousSimulation(data);
        const source = data.latest_comparison?.ai_analysis?.source || "structured_fallback";
        continuousStatus.textContent = source === "ollama"
          ? "AI period comparison completed and saved."
          : "Ollama unavailable or invalid; structured comparison saved for review.";
      } catch (error) {
        continuousStatus.textContent = error.message;
        if (triggerButton) triggerButton.disabled = false;
      }
    }

    async function deleteSelectedContinuousSimulation() {
      const continuousId = continuousSimulationSelect.value;
      const selected = continuousSimulations.find(
        (item) => item.continuous_simulation_id === continuousId
      );
      if (!continuousId || !selected) return;
      if (!window.confirm(`Delete ${selected.name}? Its history will be preserved.`)) return;
      deleteContinuousButton.disabled = true;
      try {
        const response = await fetch(
          `/continuous-simulations/${encodeURIComponent(continuousId)}`,
          {method: "DELETE"}
        );
        const data = await response.json();
        if (!response.ok) {
          throw new Error(apiErrorMessage(data, "Delete failed."));
        }
        simulationResults.innerHTML = "";
        continuousStatus.textContent = "已从活动列表删除，历史记录仍保留。";
        await loadContinuousSimulations();
      } catch (error) {
        continuousStatus.textContent = error.message;
      } finally {
        updateContinuousSelection();
      }
    }

    function renderSimulation(data) {
      const finalPrediction = data.final_prediction || {};
      const finalSource = finalPrediction.source || "rule_calibrated";
      const finalProbability = finalPrediction.adoption_probability ?? data.adoption_probability;
      const finalEstimatedAdopters = finalPrediction.estimated_adopters ?? data.estimated_adopters;
      const drivers = (data.key_drivers || [])
        .map((driver) => `<li>${driver}</li>`)
        .join("");
      const risks = (data.risk_flags || [])
        .map((risk) => `<span class="tag">${risk}</span>`)
        .join("");
      const tree = data.explanation_tree || {};
      const scenarioProfile = data.scenario_profile || {};
      const scenarioDefinition = data.scenario_definition || {};
      const scenarioDefinitionConfidence = scenarioDefinition.confidence_summary || {};
      const baselineProfile = data.baseline_profile || {};
      const counterfactualBenchmark = data.counterfactual_benchmark || {};
      const baselineRows = (baselineProfile.components || []).map((component) => {
        const adjustment = Number(component.adjustment || 0);
        return `
          <tr>
            <td>${component.component}</td>
            <td>${adjustment >= 0 ? "+" : ""}${(adjustment * 100).toFixed(1)}pp</td>
            <td>${component.source || "unknown"}</td>
            <td>${Number(component.confidence || 0).toFixed(2)}</td>
            <td>${escapeHtml(component.validation_status || "unvalidated")}</td>
          </tr>
        `;
      }).join("");
      const profileTags = Object.entries(scenarioProfile)
        .map(([key, value]) => `<span class="tag">${key}: ${value}</span>`)
        .join("");
      const benchmarkRows = (counterfactualBenchmark.cases || []).map((item) => `
        <tr>
          <td>${escapeHtml(item.case_id)}</td>
          <td>${escapeHtml(item.changed_field)}</td>
          <td>${(Number(item.baseline_probability || 0) * 100).toFixed(1)}% → ${(Number(item.counterfactual_probability || 0) * 100).toFixed(1)}%</td>
          <td>${escapeHtml(item.expected_direction)}</td>
          <td>${item.passed ? "pass" : "fail"}</td>
        </tr>
      `).join("");
      const treeRows = (tree.children || []).map((child) => `
        <tr>
          <td>${child.factor}</td>
          <td>${(child.evidence || []).join("<br>")}</td>
        </tr>
      `).join("");
      const calibration = data.calibration || {};
      const calibrationModel = calibration.model || {};
      const calibrationRows = calibration.is_applied ? `
        <tr><td>version</td><td>${calibrationModel.calibration_version_id}</td></tr>
        <tr><td>feedback count</td><td>${calibrationModel.feedback_count}</td></tr>
        <tr><td>average prediction error</td><td>${calibrationModel.average_prediction_error}</td></tr>
        <tr><td>adoption probability delta</td><td>${(calibration.adoption_probability_delta * 100).toFixed(1)}pp</td></tr>
        <tr><td>estimated adopters delta</td><td>${formatNumber(calibration.estimated_adopters_delta, 1)}</td></tr>
        <tr><td>trait deltas</td><td>${JSON.stringify(calibration.trait_deltas || {})}</td></tr>
        <tr><td>scenario deltas</td><td>${JSON.stringify(calibration.scenario_deltas || {})}</td></tr>
        <tr><td>behavior delta</td><td>${JSON.stringify(calibration.behavior_delta || {})}</td></tr>
      ` : `
        <tr><td>status</td><td>No prior feedback calibration for this cohort.</td></tr>
      `;
      const factorGraph = data.factor_graph || {};
      const factorLabels = Object.fromEntries((factorGraph.nodes || []).map((node) => [node.node_id, node.label]));
      const contributors = factorGraph.top_contributors || [];
      const maxContribution = Math.max(...contributors.map((edge) => Math.abs(edge.contribution)), 0.01);
      const factorRows = contributors.map((edge) => {
        const negative = edge.contribution < 0;
        const width = Math.max(3, Math.round(Math.abs(edge.contribution) / maxContribution * 100));
        const signedValue = `${edge.contribution >= 0 ? "+" : ""}${(edge.contribution * 100).toFixed(1)}pp`;
        return `
          <tr>
            <td>${factorLabels[edge.source_node_id] || edge.source_node_id}</td>
            <td class="${negative ? "factor-negative" : "factor-positive"}">
              ${signedValue}
              <div class="factor-bar-track"><div class="factor-bar ${negative ? "negative" : ""}" style="width:${width}%"></div></div>
            </td>
            <td>${edge.explanation}</td>
          </tr>
        `;
      }).join("");

      simulationResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric((finalProbability * 100).toFixed(1) + "%", finalSource === "llm_hybrid" ? "final hybrid probability" : "rule adoption probability")}
          ${renderMetric(finalSource, "prediction source")}
          ${renderMetric(data.confidence_summary?.overall ?? "0", "confidence")}
          ${renderMetric(formatNumber(finalEstimatedAdopters, 1), "final estimated adopters")}
        </div>
        <div>
          <h3>Scenario version trace（场景版本追踪）</h3>
          <div class="summary-grid">
            ${renderMetric(escapeHtml(data.scenario_name || "Ad hoc text"), "Scenario name")}
            ${renderMetric(escapeHtml(data.scenario_id || "Not saved"), "Scenario ID")}
            ${renderMetric(escapeHtml(data.scenario_version_id || "Ad hoc parse"), "Scenario version ID")}
            ${renderMetric(escapeHtml(scenarioDefinition.schema_version || "legacy-compatible"), "Definition version")}
            ${renderMetric(((scenarioDefinitionConfidence.field_coverage || 0) * 100).toFixed(1) + "%", "Scenario field coverage")}
            ${renderMetric((scenarioDefinition.unknown_fields || []).length, "Scenario unknown fields")}
          </div>
        </div>
        <div>
          <h3>Market context（市场数据上下文）</h3>
          <div id="simulationMarketContext"></div>
        </div>
        <div>
          <h3>Dynamic baseline（动态基准采用率）</h3>
          <div class="summary-grid">
            ${renderMetric(((baselineProfile.value || 0) * 100).toFixed(1) + "%", "baseline value")}
            ${renderMetric(baselineProfile.product_category_label || "unknown", "product category")}
            ${renderMetric(Number(baselineProfile.confidence || 0).toFixed(2), "baseline confidence")}
            ${renderMetric(baselineProfile.feedback_count || 0, "feedback records")}
            ${renderMetric(escapeHtml(baselineProfile.baseline_model_id || "legacy"), "baseline model")}
            ${renderMetric(escapeHtml(baselineProfile.validation_status || "unvalidated"), "evidence status")}
            ${renderMetric(formatNumber(baselineProfile.observed_trials || 0, 0), "observed trials")}
            ${renderMetric(formatNumber(baselineProfile.effective_sample_size || 0, 1), "effective sample size")}
          </div>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Component</th><th>Contribution</th><th>Source</th><th>Confidence</th><th>Evidence status</th></tr></thead>
              <tbody>${baselineRows || '<tr><td colspan="5">Baseline unavailable.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Counterfactual benchmark</h3>
          <div class="summary-grid">
            ${renderMetric(counterfactualBenchmark.status || "unavailable", "benchmark status")}
            ${renderMetric(counterfactualBenchmark.passed_cases || 0, "passed checks")}
            ${renderMetric(counterfactualBenchmark.failed_cases || 0, "failed checks")}
          </div>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Case</th><th>Changed field</th><th>Probability</th><th>Expected direction</th><th>Result</th></tr></thead>
              <tbody>${benchmarkRows || '<tr><td colspan="5">No benchmark result.</td></tr>'}</tbody>
            </table>
          </div>
          ${counterfactualBenchmark.warning ? `<p class="decision-chip decision-consistency-warning">${escapeHtml(counterfactualBenchmark.warning)}</p>` : ""}
        </div>
        <div>
          <h3>Risk flags</h3>
          <div class="tag-list">${risks || '<span class="status">No major flags.</span>'}</div>
        </div>
        <div>
          <h3>Scenario profile</h3>
          <div class="tag-list">${profileTags || '<span class="status">No profile.</span>'}</div>
        </div>
        <div>
          <h3>Calibration application</h3>
          <div class="table-scroll">
            <table class="result-table">
              <tbody>${calibrationRows}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Key drivers</h3>
          <ul>${drivers}</ul>
        </div>
        <div>
          <h3>Factor graph contributions</h3>
          <div class="status">Snapshot ${factorGraph.graph_id || "unavailable"} · ${(factorGraph.summary || {}).node_count || 0} nodes · ${(factorGraph.summary || {}).edge_count || 0} edges</div>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Factor</th><th>Contribution</th><th>Explanation</th></tr></thead>
              <tbody>${factorRows || '<tr><td colspan="3">No factor graph snapshot.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Explanation tree</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Factor</th><th>Evidence</th></tr></thead>
              <tbody>${treeRows}</tbody>
            </table>
          </div>
        </div>
      `;
      renderMarketContext(data.market_context || {}, document.getElementById("simulationMarketContext"));
    }

    async function runSimulation() {
      if (!savedCohortId) {
        await saveCurrentCohort();
      }
      if (!savedCohortId) {
        simulationStatus.textContent = "Save a cohort before simulation.";
        return;
      }
      const scenarioPayload = runnableScenarioPayload();
      if (!scenarioPayload) {
        simulationStatus.textContent = "Select a confirmed Saved Scenario or enter a new Scenario.";
        return;
      }

      runSimulationButton.disabled = true;
      simulationStatus.textContent = "Running simulation...";
      simulationResults.innerHTML = "";
      calibrationStatus.textContent = "";
      calibrationResults.innerHTML = "";
      reportResults.innerHTML = "";

      try {
        const journeyMode = selectedSimulationMode() === "journey";
        const response = await fetch(
          journeyMode ? "/simulations/run-journey" : "/simulations/run",
          {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            cohort_id: savedCohortId,
            ...scenarioPayload,
            ...simulationMarketPayload()
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Simulation failed.");
        }
        renderSimulation(data);
        if (journeyMode) {
          renderBehaviorJourney(data.behavior_journey || {});
        }
        lastSimulationId = data.simulation_id;
        simulationStatus.textContent = journeyMode
          ? `Behavior journey done: ${data.simulation_id}`
          : `Done: ${data.simulation_id}`;
        setActiveWorkspace("results");
      } catch (error) {
        simulationStatus.textContent = error.message;
      } finally {
        runSimulationButton.disabled = false;
      }
    }

    function renderLLMAgentSimulation(data) {
      const decisions = data.decisions || [];
      const decisionNumber = Object.fromEntries(
        decisions.map((item, index) => [item.agent_id, index + 1])
      );
      function renderAgentFactorList(items, field) {
        return (items || []).map((item) => {
          const sources = (item.agents && item.agents.length)
            ? item.agents
            : decisions.filter((decision) => (decision[field] || []).includes(item.label));
          const uniqueSources = [...new Map(
            sources.filter((source) => source.agent_id).map((source) => [source.agent_id, source])
          ).values()];
          const sourceLinks = uniqueSources.map((source) => {
            const number = decisionNumber[source.agent_id] || "?";
            const variant = source.behavioral_variant_label
              ? ` · ${escapeHtml(source.behavioral_variant_label)}`
              : "";
            return `<span class="agent-factor-source"><button class="agent-link" type="button" data-agent-id="${escapeHtml(source.agent_id)}" data-simulation-id="${escapeHtml(data.simulation_id || "")}">Agent ${number} · ${escapeHtml(source.agent_id)}</button><span>${variant}</span></span>`;
          }).join("");
          return `
            <div class="agent-factor">
              <div class="agent-factor-heading">
                <span class="agent-factor-label">${escapeHtml(item.label)}</span>
                <span class="agent-factor-share">涉及 ${uniqueSources.length}/${decisions.length} 个 Agent · 加权占比 ${(Number(item.share || 0) * 100).toFixed(1)}%</span>
              </div>
              <div class="agent-factor-sources">
                <span>来源 Agent：</span>${sourceLinks || '<span>旧数据中无可追溯来源</span>'}
              </div>
            </div>
          `;
        }).join("");
      }
      const barriers = renderAgentFactorList(data.top_barriers || [], "barriers");
      const drivers = renderAgentFactorList(data.top_drivers || [], "drivers");
      function decisionFromProbability(value) {
        const probability = Number(value || 0);
        if (probability >= 0.55) return "adopt";
        if (probability >= 0.45) return "uncertain";
        return "reject";
      }
      function decisionChip(value) {
        return `<span class="decision-chip ${escapeHtml(value)}">${escapeHtml(value)}</span>`;
      }
      function fallbackFinalReason(item) {
        const rule = Number(item.deterministic_probability || 0);
        const llm = Number(item.llm_probability || 0);
        const hybrid = Number(item.hybrid_probability || 0);
        const llmWeight = Number(item.blend_llm_weight ?? 0.45);
        const ruleWeight = Number(item.blend_rule_weight ?? (1 - llmWeight));
        const finalDecision = decisionFromProbability(hybrid);
        if (item.llm_adjustment_level != null) {
          const level = Number(item.llm_adjustment_level || 0);
          const effectiveDelta = (hybrid - rule) * 100;
          return `Rule ${(rule * 100).toFixed(1)}% + LLM stance ${item.llm_stance || "neutral"} (${level >= 0 ? "+" : ""}${level.toFixed(1)}) × 质量权重 ${(llmWeight * 100).toFixed(1)}% = Hybrid ${(hybrid * 100).toFixed(1)}%，有效修正 ${effectiveDelta >= 0 ? "+" : ""}${effectiveDelta.toFixed(1)}pp，最终决策为 ${finalDecision}。`;
        }
        return `Rule ${(rule * 100).toFixed(1)}% × ${(ruleWeight * 100).toFixed(1)}% + LLM ${(llm * 100).toFixed(1)}% × ${(llmWeight * 100).toFixed(1)}% = Hybrid ${(hybrid * 100).toFixed(1)}%，因此最终决策为 ${finalDecision}。`;
      }
      const rows = decisions.map((item, index) => {
        const profile = item.demographics || {};
        const location = [profile.province, profile.city, profile.county].filter(Boolean).join(" / ");
        const ruleDecision = item.rule_decision || decisionFromProbability(item.deterministic_probability);
        const llmDecision = item.llm_decision || decisionFromProbability(item.llm_probability);
        const finalDecision = item.final_decision || decisionFromProbability(item.hybrid_probability);
        const residualMode = item.llm_adjustment_level != null;
        const rawDecision = item.llm_raw_decision || item.raw_response?.decision || "missing";
        const consistency = item.decision_consistency || (
          residualMode
            ? "stance_derived"
            : rawDecision === "missing"
            ? "probability_derived"
            : (["adopt", "reject", "uncertain"].includes(rawDecision)
              ? (rawDecision === llmDecision
                ? "raw_label_matches_probability"
                : "raw_label_ignored")
              : "invalid_raw_label_ignored")
        );
        const decisionWarning = item.decision_warning || (
          ["stance_derived", "probability_derived", "raw_label_matches_probability"].includes(consistency)
            ? ""
            : `LLM 原始标签 ${rawDecision} 仅保留作审计；后端按概率统一归类为 ${llmDecision}，原始标签不参与权重或最终决策。`
        );
        const reasonWarnings = item.reason_warnings || [];
        const factorWarnings = item.factor_warnings || [];
        const coherenceWarnings = item.coherence_warnings || [];
        const warningRows = [...reasonWarnings, ...factorWarnings, ...coherenceWarnings]
          .filter(Boolean)
          .map((warning) => `<li>${escapeHtml(warning)}</li>`)
          .join("");
        const reportedConfidence = item.llm_reported_confidence ?? item.confidence;
        const probabilityDelta = Number(
          item.rule_llm_probability_delta
          ?? (Number(item.llm_probability || 0) - Number(item.deterministic_probability || 0))
        );
        const llmCell = residualMode
          ? `${escapeHtml(item.llm_stance || "neutral")}<br><span class="status">Level ${Number(item.llm_adjustment_level || 0) >= 0 ? "+" : ""}${Number(item.llm_adjustment_level || 0).toFixed(1)}<br>完整残差候选 ${(Number(item.llm_probability || 0) * 100).toFixed(1)}% (${probabilityDelta >= 0 ? "+" : ""}${(probabilityDelta * 100).toFixed(1)}pp)<br>质量权重 ${(Number(item.blend_llm_weight ?? 0.45) * 100).toFixed(1)}%</span>`
          : `${(item.llm_probability * 100).toFixed(1)}%<br>${decisionChip(llmDecision)}<br><span class="status">Raw: ${escapeHtml(rawDecision)}<br>vs Rule ${probabilityDelta >= 0 ? "+" : ""}${(probabilityDelta * 100).toFixed(1)}pp<br>Hybrid weight ${(Number(item.blend_llm_weight ?? 0.45) * 100).toFixed(1)}%</span>`;
        return `
          <tr>
            <td><strong>Agent ${index + 1}</strong><br><button class="agent-link" type="button" data-agent-id="${escapeHtml(item.agent_id)}" data-simulation-id="${escapeHtml(data.simulation_id || "")}">${escapeHtml(item.agent_id)}</button><br><span class="status">${escapeHtml(item.behavioral_variant_label || "")}<br>${escapeHtml(location)}<br>${escapeHtml(profile.age_group || "")} / ${escapeHtml(profile.gender || "")} / ${escapeHtml(profile.income_band || "")}</span></td>
            <td>${(item.deterministic_probability * 100).toFixed(1)}%<br>${decisionChip(ruleDecision)}</td>
            <td>${llmCell}</td>
            <td>${(item.hybrid_probability * 100).toFixed(1)}%<br>${decisionChip(finalDecision)}</td>
            <td>
              <span class="status">${escapeHtml(consistency)}</span>
              <br><span class="status">LLM confidence ${Number(reportedConfidence || 0).toFixed(2)} · effective ${Number(item.confidence || 0).toFixed(2)}</span>
              ${decisionWarning ? `<div class="decision-consistency-detail">${escapeHtml(decisionWarning)}</div>` : ""}
            </td>
            <td class="decision-reason">
              <div class="decision-final-reason">${escapeHtml(item.final_reason || fallbackFinalReason(item))}</div>
              ${warningRows ? `<ul class="decision-warning-list">${warningRows}</ul>` : ""}
              <details class="llm-explanation">
                <summary>LLM 原始解释</summary>
                <div>${escapeHtml(item.llm_reason || item.reason || "未提供解释。")}</div>
              </details>
            </td>
          </tr>
        `;
      }).join("");
      simulationResults.insertAdjacentHTML("beforeend", `
        <div>
          <h3>LLM virtual-agent simulation</h3>
          ${(() => {
            const convergence = data.convergence || {};
            const interval = convergence.confidence_interval_95 || [];
            const intervalText = interval.length === 2
              ? `${(interval[0] * 100).toFixed(1)}% - ${(interval[1] * 100).toFixed(1)}%`
              : "Not available";
            return `
              <div class="summary-grid">
                ${renderMetric(formatNumber(data.candidate_pool_size || 0), "stratified candidate pool")}
                ${renderMetric(formatNumber(data.selected_strata || 0), "selected strata")}
                ${renderMetric(((data.candidate_pool_coverage || 0) * 100).toFixed(1) + "%", "candidate-pool coverage")}
                ${renderMetric(intervalText, "30-run rule estimate 95% interval")}
                ${renderMetric(convergence.is_converged ? "Yes" : "Review", "sampling converged")}
                ${renderMetric(convergence.quality || "unknown", "convergence quality")}
              </div>
              <p class="status">Convergence checks repeat the deterministic stratified sample ${convergence.repeats || 0} times. Ollama is still called once for the selected virtual Agents.</p>
              ${convergence.warning ? `<p class="status">${convergence.warning}</p>` : ""}
            `;
          })()}
          <div class="summary-grid">
            ${renderMetric((data.rule_baseline_probability * 100).toFixed(1) + "%", "rule baseline")}
            ${renderMetric((data.llm_probability * 100).toFixed(1) + "%", data.blend?.version === "quality_gated_baseline_residual_v3" ? "LLM residual candidate" : "LLM weighted")}
            ${renderMetric((data.hybrid_probability * 100).toFixed(1) + "%", "hybrid result")}
            ${data.blend?.version === "quality_gated_baseline_residual_v3" ? renderMetric(((Number(data.sample_hybrid_vs_rule_delta || 0)) * 100).toFixed(1) + "pp", "effective residual") : ""}
            ${renderMetric(data.actual_sample_size + "/" + data.requested_sample_size, "actual / requested")}
            ${renderMetric((data.sample_population_coverage * 100).toFixed(1) + "%", "direct source-weight coverage")}
            ${renderMetric((data.source_agent_count_coverage * 100).toFixed(1) + "%", "full base-agent count coverage")}
            ${renderMetric((data.behavioral_variant_coverage * 100).toFixed(1) + "%", "persona-type coverage")}
            ${renderMetric(data.llm_success_count + "/" + data.completed_decisions, "LLM success")}
            ${renderMetric(data.weighted_confidence.toFixed(2), "weighted confidence")}
            ${renderMetric(data.decision_mismatch_count || 0, "decision mismatches")}
            ${renderMetric(data.reason_warning_count || 0, "reason warnings")}
            ${renderMetric((data.reason_issue_agent_count || 0) + "/" + data.completed_decisions, "Agents with reason issues")}
            ${renderMetric(data.factor_warning_count || 0, "factor warnings")}
            ${renderMetric((data.factor_issue_agent_count || 0) + "/" + data.completed_decisions, "Agents with factor issues")}
            ${renderMetric(data.coherence_warning_count || 0, "stance warnings")}
            ${renderMetric((data.coherence_issue_agent_count || 0) + "/" + data.completed_decisions, "Agents with stance issues")}
            ${renderMetric(
              data.stability_assessment === "unavailable"
                ? "Not evaluated"
                : (data.stability_issue_agent_count || 0) + "/" + data.completed_decisions,
              "Agents with stability issues"
            )}
            ${renderMetric((data.rule_llm_identical_count || 0) + "/" + (data.rule_llm_compared_count ?? data.completed_decisions), "Rule = LLM count")}
            ${renderMetric(escapeHtml(data.llm_signal_quality || "unknown"), "LLM signal quality")}
            ${renderMetric(escapeHtml(data.llm_output_quality || "unknown"), "LLM output quality")}
            ${data.blend?.version === "quality_gated_baseline_residual_v3" ? "" : renderMetric(((data.blend?.deterministic ?? 0.55) * 100).toFixed(1) + "%", "effective Rule weight")}
            ${renderMetric(((data.blend?.llm ?? 0.45) * 100).toFixed(1) + "%", data.blend?.version === "quality_gated_baseline_residual_v3" ? "residual quality weight" : "effective LLM weight")}
            ${renderMetric(escapeHtml(data.blend?.version || "legacy_fixed_blend"), "blend strategy")}
            ${renderMetric(escapeHtml(data.llm_stability?.quality || "unavailable"), "LLM stability")}
            ${renderMetric(((data.llm_stability?.weighted_probability_standard_deviation || 0) * 100).toFixed(1) + "pp", "LLM repeat probability std")}
            ${renderMetric(data.llm_stability?.label_flip_count || 0, "LLM label flips")}
          </div>
          ${data.independence_warning ? `<p class="decision-chip decision-consistency-warning">${escapeHtml(data.independence_warning)}</p>` : ""}
          ${data.output_quality_warning ? `<p class="decision-chip decision-consistency-warning">${escapeHtml(data.output_quality_warning)}</p>` : ""}
          ${data.llm_stability?.warning ? `<p class="status">${escapeHtml(data.llm_stability.warning)}</p>` : ""}
          ${data.diversity_warning ? `<p class="status">${data.diversity_warning}</p>` : ""}
        </div>
        <div>
          <h3>AI-identified drivers</h3>
          <div class="agent-factor-list">${drivers || '<span class="status">No drivers returned.</span>'}</div>
        </div>
        <div>
          <h3>AI-identified barriers</h3>
          <div class="agent-factor-list">${barriers || '<span class="status">No barriers returned.</span>'}</div>
        </div>
        <div>
          <h3>Individual Agent decisions</h3>
          <div class="table-scroll">
            <table class="result-table agent-decision-table">
              <colgroup>
                <col class="agent-column">
                <col class="rule-column">
                <col class="llm-column">
                <col class="hybrid-column">
                <col class="consistency-column">
                <col class="reason-column">
              </colgroup>
              <thead>
                <tr>
                  <th><span class="table-heading-en">Agent</span><span class="table-heading-zh">智能体</span></th>
                  <th><span class="table-heading-en">Rule</span><span class="table-heading-zh">规则模型</span></th>
                  <th><span class="table-heading-en">LLM stance / residual</span><span class="table-heading-zh">LLM 态度 / 残差</span></th>
                  <th><span class="table-heading-en">Hybrid / Final Decision</span><span class="table-heading-zh">混合概率 / 最终决策</span></th>
                  <th><span class="table-heading-en">Consistency</span><span class="table-heading-zh">一致性检查</span></th>
                  <th><span class="table-heading-en">Reason</span><span class="table-heading-zh">决策理由</span></th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
      `);
    }

    function renderAgentDetail(data) {
      const demographics = data.demographics || {};
      const population = data.represented_population || {};
      const traits = data.traits || {};
      const adjustments = data.adjustments || {};
      const confidence = data.confidence || {};
      const lineage = data.lineage || {};
      const cell = data.population_cell || {};
      const currentDecision = data.current_decision;
      const traitRows = (traits.trace || []).map((item) => `
        <tr>
          <td>${escapeHtml(item.trait_name)}</td>
          <td>${formatDetailValue(item.demographic_rule_estimate)}</td>
          <td>${item.region_city_delta >= 0 ? "+" : ""}${formatDetailValue(item.region_city_delta)}</td>
          <td>${item.source_calibration_delta >= 0 ? "+" : ""}${formatDetailValue(item.source_calibration_delta)}</td>
          <td>${formatDetailValue(item.pre_joint_value)}</td>
          <td>${item.joint_trait_delta >= 0 ? "+" : ""}${formatDetailValue(item.joint_trait_delta)}</td>
          <td>${formatDetailValue(item.base_agent_value)}</td>
          <td>${item.persona_delta >= 0 ? "+" : ""}${formatDetailValue(item.persona_delta)}</td>
          <td>${formatDetailValue(item.after_persona_value)}</td>
          <td>${item.calibration_delta >= 0 ? "+" : ""}${formatDetailValue(item.calibration_delta)}</td>
          <td>${formatDetailValue(item.effective_value)}</td>
          <td>${formatDetailValue(item.confidence)} / ${escapeHtml(item.confidence_level)}</td>
          <td>${escapeHtml(item.source_type)}<br><span class="status">${escapeHtml((item.source_inputs || []).join(", "))}</span></td>
        </tr>
      `).join("");
      const decisionRows = (data.decision_history || []).map((item) => `
        <tr>
          <td><button class="agent-link" type="button" data-agent-id="${escapeHtml(item.agent_id)}" data-simulation-id="${escapeHtml(item.simulation_id)}">${escapeHtml(item.agent_id)}</button><br><span class="status">${escapeHtml(item.behavioral_variant_label || "")}</span></td>
          <td>${escapeHtml(item.simulation_id)}<br><span class="status">${escapeHtml(item.model_name || "")}</span></td>
          <td>${escapeHtml(item.scenario || "")}</td>
          <td>${(Number(item.deterministic_probability || 0) * 100).toFixed(1)}%</td>
          <td>${item.llm_adjustment_level != null ? `${escapeHtml(item.llm_stance || "neutral")} (${Number(item.llm_adjustment_level) >= 0 ? "+" : ""}${Number(item.llm_adjustment_level).toFixed(1)})<br><span class="status">完整残差候选 ${(Number(item.llm_probability || 0) * 100).toFixed(1)}%</span>` : `${(Number(item.llm_probability || 0) * 100).toFixed(1)}%`}</td>
          <td>${(Number(item.hybrid_probability || 0) * 100).toFixed(1)}%</td>
          <td>${escapeHtml(item.final_decision || item.decision || "")}<br><span class="status">Raw LLM: ${escapeHtml(item.llm_raw_decision || "unknown")} · ${escapeHtml(item.decision_consistency || "unknown")}</span></td>
          <td>${escapeHtml(item.final_reason || item.reason || "")}<br><span class="status">LLM: ${escapeHtml(item.llm_reason || item.reason || "")}</span></td>
        </tr>
      `).join("");
      const currentDecisionSection = currentDecision ? `
        <div>
          <h3>Selected simulation decision</h3>
          <div class="summary-grid">
            ${renderMetric((Number(currentDecision.deterministic_probability || 0) * 100).toFixed(1) + "%", "rule probability")}
            ${currentDecision.llm_adjustment_level != null ? renderMetric(escapeHtml(currentDecision.llm_stance || "neutral"), "LLM stance") : renderMetric((Number(currentDecision.llm_probability || 0) * 100).toFixed(1) + "%", "LLM probability")}
            ${currentDecision.llm_adjustment_level != null ? renderMetric((Number(currentDecision.llm_adjustment_level) >= 0 ? "+" : "") + Number(currentDecision.llm_adjustment_level).toFixed(1), "LLM adjustment level") : ""}
            ${renderMetric((Number(currentDecision.hybrid_probability || 0) * 100).toFixed(1) + "%", "hybrid probability")}
            ${renderMetric(escapeHtml(currentDecision.final_decision || currentDecision.decision || "unknown"), "decision")}
            ${renderMetric(escapeHtml(currentDecision.llm_raw_decision || "unknown"), "raw LLM decision")}
            ${renderMetric(escapeHtml(currentDecision.decision_consistency || "unknown"), "decision consistency")}
            ${renderMetric(formatDetailValue(currentDecision.confidence), "decision confidence")}
            ${renderMetric(escapeHtml(currentDecision.status || "unknown"), "inference status")}
          </div>
          <div class="table-scroll">
            <table class="result-table"><tbody>${renderKeyValueRows([
              ["simulation", currentDecision.simulation_id],
              ["scenario", currentDecision.scenario],
              ["behavioral variant", currentDecision.behavioral_variant_label],
              ["drivers", currentDecision.drivers],
              ["barriers", currentDecision.barriers],
              ["final reason", currentDecision.final_reason],
              ["LLM explanation", currentDecision.llm_reason || currentDecision.reason],
              ["decision warning", currentDecision.decision_warning],
              ["reason warnings", currentDecision.reason_warnings]
            ])}</tbody></table>
          </div>
        </div>
      ` : "";
      const baseAgentLink = data.agent_kind === "persona" ? `
        <button class="agent-link" type="button" data-agent-id="${escapeHtml(data.base_agent_id)}">${escapeHtml(data.base_agent_id)}</button>
      ` : escapeHtml(data.base_agent_id);

      agentDetailResults.innerHTML = `
        <div>
          <h3>${escapeHtml(data.agent_kind === "persona" ? "Behavioral Persona" : "Base synthetic Agent")}</h3>
          <div class="detail-id">${escapeHtml(data.display_agent_id)}</div>
          <div class="detail-id">Source base Agent: ${baseAgentLink}</div>
          <div class="summary-grid">
            ${renderMetric(escapeHtml(data.agent_kind), "Agent kind")}
            ${renderMetric(formatNumber(population.base_agent_weight, 1), "base population weight")}
            ${renderMetric(formatNumber(population.represented_weight, 1), "represented weight")}
            ${renderMetric(population.persona_weight_share === null || population.persona_weight_share === undefined ? "Not applicable" : (Number(population.persona_weight_share) * 100).toFixed(1) + "%", "Persona weight share")}
            ${renderMetric(formatDetailValue(confidence.overall_trait_confidence), "trait confidence")}
            ${renderMetric(escapeHtml(data.version || "unknown"), "Agent version")}
          </div>
          <div class="table-scroll">
            <table class="result-table"><tbody>${renderKeyValueRows([
              ["weight meaning", population.meaning],
              ["country", demographics.country],
              ["province", demographics.province],
              ["city", demographics.city],
              ["county", demographics.county],
              ["year", demographics.year],
              ["age group", demographics.age_group],
              ["gender", demographics.gender],
              ["urban / rural", demographics.urban_rural],
              ["education", demographics.education_level],
              ["income", demographics.income_band]
            ])}</tbody></table>
          </div>
        </div>
        <div>
          <h3>Trait calculation trace</h3>
          <div class="table-scroll">
            <table class="result-table trait-trace-table">
              <thead><tr><th>Trait</th><th>Demographic estimate</th><th>Region/city delta</th><th>Source delta</th><th>Before joint</th><th>Joint delta</th><th>Base value</th><th>Persona delta</th><th>After Persona</th><th>Feedback delta</th><th>Effective value</th><th>Confidence</th><th>Source</th></tr></thead>
              <tbody>${traitRows}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Adjustments</h3>
          <div class="table-scroll">
            <table class="result-table"><tbody>${renderKeyValueRows([
              ["calculation order", adjustments.calculation_order],
              ["region adjustment", adjustments.region],
              ["city-tier adjustment", adjustments.city_tier],
              ["combined region/city delta", adjustments.combined_region_city_delta],
              ["source-trait calibration", adjustments.source_trait_calibration],
              ["joint-trait distribution", adjustments.joint_trait_model],
              ["Persona adjustment", adjustments.persona],
              ["feedback calibration", adjustments.calibration],
              ["double-counting control", adjustments.double_counting_note]
            ])}</tbody></table>
          </div>
        </div>
        <div>
          <h3>Provenance and lineage</h3>
          <div class="tag-list">${(data.tags || []).map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join("")}</div>
          <div class="table-scroll">
            <table class="result-table"><tbody>${renderKeyValueRows([
              ["population cell", cell.cell_id],
              ["cell population", cell.population],
              ["public source file", cell.source_file || (data.sources || []).join(", ")],
              ["population fields", lineage.population_fields],
              ["age source", lineage.age_group_source],
              ["education source", lineage.education_source],
              ["income source", lineage.income_source],
              ["trait source", lineage.trait_source],
              ["lineage note", lineage.lineage_note]
            ])}</tbody></table>
          </div>
        </div>
        <div>
          <h3>Confidence interpretation</h3>
          <div class="table-scroll">
            <table class="result-table"><tbody>${renderKeyValueRows([
              ["population data", confidence.population_data_status],
              ["overall trait confidence", `${confidence.overall_trait_confidence} / ${confidence.overall_trait_confidence_level}`],
              ["trait confidence", confidence.trait_confidence],
              ["decision confidence", confidence.decision_confidence === null ? "Not selected" : `${confidence.decision_confidence} / ${confidence.decision_confidence_level}`],
              ["model-derived fields", confidence.derived_fields],
              ["interpretation", confidence.note]
            ])}</tbody></table>
          </div>
        </div>
        ${currentDecisionSection}
        <div>
          <h3>Decision history</h3>
          <div class="table-scroll">
            <table class="result-table">
              <thead><tr><th>Agent</th><th>Simulation</th><th>Scenario</th><th>Rule</th><th>LLM</th><th>Hybrid</th><th>Decision</th><th>Reason</th></tr></thead>
              <tbody>${decisionRows || '<tr><td colspan="8">No saved simulation decisions for this base Agent.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    async function openAgentDetail(agentId, simulationId = "") {
      const cleanAgentId = String(agentId || "").trim();
      if (!cleanAgentId) {
        agentDetailStatus.textContent = "Enter an Agent ID.";
        return;
      }
      agentIdInput.value = cleanAgentId;
      inspectAgentButton.disabled = true;
      agentDetailStatus.textContent = "Loading Agent...";
      agentDetailResults.innerHTML = "";
      try {
        const query = simulationId ? `?simulation_id=${encodeURIComponent(simulationId)}` : "";
        const response = await fetch(`/agents/${encodeURIComponent(cleanAgentId)}${query}`);
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Agent detail failed.");
        }
        renderAgentDetail(data);
        agentDetailStatus.textContent = `${data.agent_kind}: ${data.display_agent_id}`;
        setActiveWorkspace("population", {scroll: false});
        agentInspectorPanel.scrollIntoView({behavior: "smooth", block: "start"});
      } catch (error) {
        agentDetailStatus.textContent = error.message;
      } finally {
        inspectAgentButton.disabled = false;
      }
    }

    async function runLLMAgentSimulation(continuousAction = "stateless") {
      if (!savedCohortId) {
        await saveCurrentCohort();
      }
      if (!savedCohortId) {
        simulationStatus.textContent = "Save a cohort before AI Agent simulation.";
        return;
      }
      const scenarioPayload = runnableScenarioPayload();
      const sampleSize = Number(agentSampleSizeInput.value || 6);
      const stabilityRepeats = Number(agentStabilityRepeatsInput.value || 2);
      const mode = selectedSimulationMode();
      const continuousMode = mode === "continuous";
      const journeyMode = mode === "journey" || continuousMode;
      const continuousId = continuousSimulationSelect.value;
      const simulationAsOf = continuousAsOfInput.value;
      const stepMonths = Number(continuousStepMonthsInput.value || 0);
      if (!scenarioPayload) {
        simulationStatus.textContent = "Select a confirmed Saved Scenario or enter a new Scenario.";
        return;
      }
      if (!Number.isInteger(sampleSize) || sampleSize < 1 || sampleSize > 12) {
        simulationStatus.textContent = "AI Agent sample size must be between 1 and 12.";
        return;
      }
      if (!Number.isInteger(stabilityRepeats) || stabilityRepeats < 1 || stabilityRepeats > 5) {
        simulationStatus.textContent = "LLM stability repeats must be between 1 and 5.";
        return;
      }
      if (continuousMode) {
        if (!["start", "continue"].includes(continuousAction)) {
          continuousStatus.textContent = "Choose Start or Continue.";
          return;
        }
        if (continuousAction === "start" && !continuousNameInput.value.trim()) {
          continuousStatus.textContent = "Enter a continuous simulation name.";
          return;
        }
        if (continuousAction === "continue" && !continuousId) {
          continuousStatus.textContent = "Select a saved continuous simulation.";
          return;
        }
        if (!simulationAsOf) {
          continuousStatus.textContent = "Choose a simulation date.";
          return;
        }
        if (!Number.isInteger(stepMonths) || stepMonths < 0 || stepMonths > 120) {
          continuousStatus.textContent = "Months since last run must be between 0 and 120.";
          return;
        }
      }
      runAgentSimulationButton.disabled = true;
      runSimulationButton.disabled = true;
      startContinuousButton.disabled = true;
      continueContinuousButton.disabled = true;
      deleteContinuousButton.disabled = true;
      simulationStatus.textContent = `Running ${sampleSize} virtual Agents × ${stabilityRepeats} LLM repeat(s) with local Ollama...`;
      if (continuousMode) {
        continuousStatus.textContent = continuousAction === "start"
          ? "Starting continuous simulation..."
          : "Continuing with prior Persona states...";
      }
      simulationResults.innerHTML = "";
      calibrationResults.innerHTML = "";
      reportResults.innerHTML = "";
      try {
        const response = await fetch(
          journeyMode ? "/simulations/run-journey-agents" : "/simulations/run-agents",
          {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            cohort_id: savedCohortId,
            ...scenarioPayload,
            ...simulationMarketPayload(),
            sample_size: sampleSize,
            stability_repeats: stabilityRepeats,
            model_name: selectedModelName(),
            ...(continuousMode ? {
              continuous_action: continuousAction,
              continuous_simulation_id: continuousAction === "continue" ? continuousId : null,
              continuous_name: continuousAction === "start" ? continuousNameInput.value.trim() : null,
              simulation_as_of: simulationAsOf,
              step_months: continuousAction === "start" ? 0 : stepMonths
            } : {})
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(apiErrorMessage(data, "AI Agent simulation failed."));
        }
        renderSimulation(data.simulation);
        if (journeyMode) {
          const journeyResult = data.journey_llm_simulation || {};
          renderBehaviorJourney(
            journeyResult.behavior_journey || data.simulation.behavior_journey || {},
            {journeyId: journeyResult.journey_id}
          );
          renderJourneyAgentSimulation({
            ...journeyResult,
            simulation_id: data.simulation.simulation_id
          });
          if (continuousMode && data.continuous_simulation) {
            renderContinuousSimulation(data.continuous_simulation);
            const savedId = data.continuous_simulation.continuous_simulation_id;
            await loadContinuousSimulations(savedId);
            continuousStatus.textContent = (
              `${data.continuous_simulation.name}: period `
              + `${data.continuous_simulation.period_count} completed.`
            );
            if (
              data.continuous_simulation.period_count > 1
              && !data.continuous_simulation.latest_comparison?.ai_analysis
            ) {
              analyzeContinuousComparison(savedId);
            }
          }
        } else {
          renderLLMAgentSimulation(data.llm_agent_simulation);
        }
        setActiveWorkspace("results");
        lastSimulationId = data.simulation.simulation_id;
        if (journeyMode) {
          const journeyResult = data.journey_llm_simulation || {};
          simulationStatus.textContent = `Journey AI Agents done: requested ${journeyResult.requested_sample_size || sampleSize}, completed ${journeyResult.completed_agents || 0}, fallback ${journeyResult.fallback_agent_count || 0}, stability ${journeyResult.llm_stability?.quality || "unavailable"}`;
        } else {
          const convergence = data.llm_agent_simulation.convergence || {};
          simulationStatus.textContent = `AI Agents done: requested ${data.llm_agent_simulation.requested_sample_size}, ran ${data.llm_agent_simulation.actual_sample_size}, LLM success ${data.llm_agent_simulation.llm_success_count}, sampling ${convergence.is_converged ? "converged" : "needs review"}`;
        }
      } catch (error) {
        simulationStatus.textContent = error.message;
      } finally {
        runAgentSimulationButton.disabled = false;
        runSimulationButton.disabled = false;
        startContinuousButton.disabled = false;
        updateContinuousSelection();
      }
    }

    function renderCalibrationFeedback(data) {
      const recommendations = (data.recommendation?.recommendations || [])
        .map((item) => `<li>${item}</li>`)
        .join("");
      const flags = (data.observed_flags || [])
        .map((flag) => `<span class="tag">${flag}</span>`)
        .join("");
      const version = data.calibration_version || {};
      const versionRows = version.calibration_version_id ? `
        <tr><td>version</td><td>${version.calibration_version_id}</td></tr>
        <tr><td>feedback count</td><td>${version.feedback_count}</td></tr>
        <tr><td>average prediction error</td><td>${version.average_prediction_error}</td></tr>
        <tr><td>trait deltas</td><td>${JSON.stringify(version.trait_delta || {})}</td></tr>
        <tr><td>scenario deltas</td><td>${JSON.stringify(version.scenario_delta || {})}</td></tr>
        <tr><td>behavior delta</td><td>${JSON.stringify(version.behavior_delta || {})}</td></tr>
      ` : "";

      calibrationResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric((data.predicted_adoption_rate * 100).toFixed(1) + "%", `predicted rate（预测采用率） (${data.prediction_source || "rule"})`)}
          ${renderMetric((data.actual_adoption_rate * 100).toFixed(1) + "%", "actual rate")}
          ${renderMetric((data.prediction_error * 100).toFixed(1) + "pp", "prediction error")}
        </div>
        <div>
          <h3>Observed flags</h3>
          <div class="tag-list">${flags || '<span class="status">No flags.</span>'}</div>
        </div>
        <div>
          <h3>Calibration recommendation</h3>
          <ul>${recommendations || "<li>No calibration action needed yet.</li>"}</ul>
        </div>
        <div>
          <h3>Calibration version</h3>
          <table class="result-table">
            <tbody>${versionRows || "<tr><td>status</td><td>No version created.</td></tr>"}</tbody>
          </table>
        </div>
      `;
    }

    async function submitCalibrationFeedback() {
      if (!lastSimulationId) {
        calibrationStatus.textContent = "Run a simulation before submitting feedback.";
        return;
      }
      const actualRate = readNumberInput(actualRateInput);
      if (actualRate === null || actualRate < 0 || actualRate > 1) {
        calibrationStatus.textContent = "Enter an actual adoption rate between 0 and 1.";
        return;
      }
      const observedFlags = observedFlagsInput.value
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean);

      submitCalibrationButton.disabled = true;
      calibrationStatus.textContent = "Submitting feedback...";

      try {
        const response = await fetch("/calibration/feedback", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            simulation_id: lastSimulationId,
            actual_adoption_rate: actualRate,
            observed_flags: observedFlags,
            notes: feedbackNotesInput.value.trim()
          })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Calibration feedback failed.");
        }
        renderCalibrationFeedback(data);
        calibrationStatus.textContent = `Saved: ${data.feedback_id}`;
      } catch (error) {
        calibrationStatus.textContent = error.message;
      } finally {
        submitCalibrationButton.disabled = false;
      }
    }

    async function submitJourneyStageFeedback() {
      if (!lastJourneyId) {
        journeyFeedbackStatus.textContent = "Run a Behavior Journey first.";
        return;
      }
      const denominator = readNumberInput(journeyFeedbackDenominator);
      const observed = readNumberInput(journeyFeedbackObserved);
      if (denominator === null || denominator <= 0) {
        journeyFeedbackStatus.textContent = "Eligible people must be greater than 0.";
        return;
      }
      if (observed === null || observed < 0 || observed > denominator) {
        journeyFeedbackStatus.textContent = "Reached people must be between 0 and the eligible population.";
        return;
      }
      const sourceName = journeyFeedbackSource.value.trim();
      if (!sourceName) {
        journeyFeedbackStatus.textContent = "Enter the observed-data source.";
        return;
      }
      submitJourneyFeedbackButton.disabled = true;
      journeyFeedbackStatus.textContent = "Submitting stage feedback...";
      try {
        const response = await fetch(
          `/behavior-journeys/${encodeURIComponent(lastJourneyId)}/feedback`,
          {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
              stage: journeyFeedbackStage.value,
              denominator_count: denominator,
              observed_count: observed,
              source_name: sourceName,
              notes: journeyFeedbackNotes.value.trim()
            })
          }
        );
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Stage feedback failed.");
        }
        journeyFeedbackResults.innerHTML = `
          <div class="summary-grid">
            ${renderMetric(escapeHtml(data.stage), "observed stage")}
            ${renderMetric((Number(data.actual_rate || 0) * 100).toFixed(1) + "%", "actual stage rate")}
            ${renderMetric((Number(data.predicted_rate || 0) * 100).toFixed(1) + "%", "predicted stage rate")}
            ${renderMetric(`${Number(data.prediction_error || 0) >= 0 ? "+" : ""}${(Number(data.prediction_error || 0) * 100).toFixed(1)}pp`, "stage prediction error")}
          </div>
        `;
        journeyFeedbackStatus.textContent = `Saved: ${data.stage_feedback_id}`;
      } catch (error) {
        journeyFeedbackStatus.textContent = error.message;
      } finally {
        submitJourneyFeedbackButton.disabled = false;
      }
    }

    async function generateReport() {
      if (!lastSimulationId) {
        simulationStatus.textContent = "Run a simulation before generating a report.";
        return;
      }
      generateReportButton.disabled = true;
      simulationStatus.textContent = "Generating report...";
      reportResults.innerHTML = "";

      try {
        const response = await fetch("/reports/generate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({simulation_id: lastSimulationId})
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Report generation failed.");
        }
        reportResults.innerHTML = `
          <div>
            <h3>Generated report</h3>
            <div class="report-box">${data.report_markdown}</div>
          </div>
        `;
        simulationStatus.textContent = `Report: ${data.report_id}`;
        setActiveWorkspace("results");
      } catch (error) {
        simulationStatus.textContent = error.message;
      } finally {
        generateReportButton.disabled = false;
      }
    }

    const VH_TRAIT_LABELS = Object.freeze({
      innovation_adoption: "创新接受度",
      price_sensitivity: "价格敏感度",
      privacy_concern: "隐私担忧",
      risk_aversion: "风险规避",
      trust_need: "信任需求",
      social_influence: "社会影响"
    });

    function setVirtualHumanTab(tabName) {
      const selected = ["profiles", "interview", "research", "quality", "history"].includes(tabName)
        ? tabName
        : "profiles";
      for (const button of vhTabButtons) {
        const active = button.dataset.vhTab === selected;
        button.classList.toggle("active", active);
        button.setAttribute("aria-selected", String(active));
      }
      for (const view of vhViews) {
        view.hidden = view.dataset.vhView !== selected;
      }
      if (selected === "quality") loadConversationQualityWorkspace();
      if (selected === "history") loadVirtualHumanHistory();
    }

    function profileById(profileId) {
      return virtualHumanProfiles.find((profile) => profile.profile_id === profileId);
    }

    function virtualHumanShortId(profileOrId) {
      const profileId = typeof profileOrId === "string"
        ? profileOrId
        : profileOrId?.profile_id || "";
      const suffix = profileId.replace(/[^0-9a-z]/gi, "").slice(-4).toUpperCase();
      return suffix ? `VH-${suffix}` : "VH-UNKN";
    }

    function virtualHumanLocation(profile) {
      const facts = profile.immutable_facts || {};
      return [facts.province, facts.city, facts.county].filter(Boolean).join(" · ") || "地区未知";
    }

    function virtualHumanDemographics(profile) {
      const facts = profile.immutable_facts || {};
      return [facts.age_group, facts.gender, facts.education_level, facts.income_band]
        .filter(Boolean).join(" · ");
    }

    function virtualHumansInSelectedCohort() {
      const cohortId = vhCohortSelect.value;
      return cohortId
        ? virtualHumanProfiles.filter((profile) => profile.cohort_id === cohortId)
        : virtualHumanProfiles;
    }

    function renderVirtualHumanProfileOptions(profiles) {
      const currentProfile = vhInterviewProfileSelect.value;
      vhInterviewProfileSelect.innerHTML = '<option value="">请选择虚拟人</option>' + profiles.map((profile) => `
        <option value="${escapeHtml(profile.profile_id)}">${escapeHtml(profile.display_name)} · ${escapeHtml(virtualHumanShortId(profile))} · ${escapeHtml(virtualHumanLocation(profile))}</option>
      `).join("");
      if (profiles.some((profile) => profile.profile_id === currentProfile)) {
        vhInterviewProfileSelect.value = currentProfile;
      }
    }

    function updateVirtualHumanSelection() {
      const profiles = virtualHumansInSelectedCohort();
      for (const profileId of [...selectedVirtualHumanProfileIds]) {
        if (!profiles.some((profile) => profile.profile_id === profileId)) {
          selectedVirtualHumanProfileIds.delete(profileId);
        }
      }
      const selected = profiles.filter((profile) => selectedVirtualHumanProfileIds.has(profile.profile_id));
      const weight = selected.reduce((sum, profile) => sum + Number(profile.represented_weight || 0), 0);
      vhResearchSelection.textContent = selected.length
        ? `已选择 ${selected.length} 个虚拟人，直接代表权重 ${formatNumber(weight, 1)} 人。`
        : "请在“虚拟人名单”勾选 2–12 人。";
      vhSelectAllProfilesButton.disabled = !profiles.length;
      vhSelectAllProfilesButton.textContent = selected.length === profiles.length && selected.length
        ? "清除选择"
        : "选择全部";
    }

    function renderVirtualHumanProfiles() {
      const profiles = virtualHumansInSelectedCohort();
      const remainingSlots = Math.max(0, 12 - virtualHumanProfiles.length);
      const cohortCount = vhCohortSelect.value ? `当前人群 ${profiles.length} 人 · ` : "";
      vhProfileCount.textContent = `${cohortCount}${virtualHumanProfiles.length}/12 个已激活虚拟人 · 剩余 ${remainingSlots} 个名额`;
      vhActivationCount.max = String(Math.max(1, remainingSlots));
      if (remainingSlots === 0) {
        vhActivateButton.disabled = true;
        vhActivateButton.title = "已达到 12 个上限，请先归档不再使用的虚拟人。";
      } else {
        vhActivateButton.disabled = false;
        vhActivateButton.title = "";
        if (Number(vhActivationCount.value) > remainingSlots) {
          vhActivationCount.value = String(remainingSlots);
        }
      }
      renderVirtualHumanProfileOptions(profiles);
      updateVirtualHumanSelection();
      if (!profiles.length) {
        vhProfileRoster.innerHTML = vhCohortSelect.value
          ? '<div class="result-placeholder">这组人还没有已激活的虚拟人。请从上方激活后开始访谈。</div>'
          : '<div class="result-placeholder">尚未激活虚拟人。先在人群工作区保存 Cohort，再从上方激活代表性虚拟人。</div>';
        return;
      }
      vhProfileRoster.innerHTML = profiles.map((profile) => {
        const facts = profile.immutable_facts || {};
        const background = profile.background || {};
        const traitEntries = Object.entries(profile.traits || {})
          .filter(([name]) => VH_TRAIT_LABELS[name])
          .sort((left, right) => Math.abs(Number(right[1]) - 0.5) - Math.abs(Number(left[1]) - 0.5))
          .slice(0, 3);
        return `
          <div class="vh-profile-row" data-profile-id="${escapeHtml(profile.profile_id)}">
            <input class="vh-profile-select" type="checkbox" aria-label="选择 ${escapeHtml(profile.display_name)}" ${selectedVirtualHumanProfileIds.has(profile.profile_id) ? "checked" : ""}>
            <div class="vh-profile-name">
              <strong>${escapeHtml(profile.display_name)} · ${escapeHtml(virtualHumanShortId(profile))}</strong>
              <span>${escapeHtml(facts.behavioral_variant_label || "基础行为类型")} · v${profile.current_version}</span>
            </div>
            <div class="vh-profile-meta">
              <strong>${escapeHtml(virtualHumanLocation(profile))}</strong>
              <span>${escapeHtml(virtualHumanDemographics(profile))}</span>
            </div>
            <div class="vh-profile-meta">
              <strong>${escapeHtml(background.occupation || "职业背景待补充")}</strong>
              <span>代表 ${formatNumber(profile.represented_weight, 1)} 人</span>
              <div class="vh-trait-line">${traitEntries.map(([name, value]) => `<span>${VH_TRAIT_LABELS[name]} ${Number(value).toFixed(2)}</span>`).join("")}</div>
            </div>
            <div class="vh-row-actions">
              <button type="button" data-vh-action="detail">详情</button>
              <button type="button" data-vh-action="interview">访谈</button>
              <button type="button" data-vh-action="regenerate">重生成背景</button>
              <button type="button" data-vh-action="archive">归档</button>
            </div>
          </div>
        `;
      }).join("");
    }

    function renderVirtualHumanCohorts(selected = vhCohortSelect.value) {
      const query = vhCohortSearch.value.trim().toLowerCase();
      const cohorts = virtualHumanCohorts.filter((cohort) => {
        if (!query) return true;
        const filters = JSON.stringify(cohort.filters || {});
        return [cohort.name, cohort.description, cohort.cohort_id, filters]
          .some((value) => String(value || "").toLowerCase().includes(query));
      });
      const visibleCohorts = virtualHumanCohorts.filter(cohort => cohort.cohort_id === selected || cohorts.includes(cohort));
      vhCohortSelect.innerHTML = '<option value="">查看全部虚拟人</option>' + visibleCohorts.map((cohort) => `
        <option value="${escapeHtml(cohort.cohort_id)}">${escapeHtml(cohort.name)} · ${formatNumber(cohort.matched_agents)} 个基础 Agent · ${formatNumber(cohort.total_weight, 1)} 人</option>
      `).join("");
      if (visibleCohorts.some((cohort) => cohort.cohort_id === selected)) vhCohortSelect.value = selected;
      vhRuntimeStatus.textContent = query
        ? `找到 ${cohorts.length}/${virtualHumanCohorts.length} 个 Cohort`
        : `Runtime schema 14 · ${virtualHumanCohorts.length} 个可用 Cohort`;
    }

    async function loadVirtualHumanCohorts(cohortId) {
      try {
        const response = await virtualHumanFetch("/cohorts?limit=500");
        const cohorts = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(cohorts, "无法读取已保存 Cohort。"));
        virtualHumanCohorts = cohorts;
        if (cohortId) vhCohortSearch.value = "";
        renderVirtualHumanCohorts(cohortId);
        renderVirtualHumanProfiles();
        if (cohortId && vhCohortSelect.value !== cohortId) {
          vhRuntimeStatus.textContent = "暂时无法读取刚保存的人群，请重新进入此工作区。";
        }
      } catch (error) {
        vhRuntimeStatus.textContent = error.message;
      }
    }

    async function loadVirtualHumanProfiles() {
      try {
        const response = await virtualHumanFetch("/virtual-humans/profiles");
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取虚拟人名单。"));
        virtualHumanProfiles = data;
        renderVirtualHumanProfiles();
        renderConversationQualitySelectors();
        renderModelBenchmarkSelectors();
      } catch (error) {
        vhProfileStatus.textContent = error.message;
      }
    }

    async function activateVirtualHumans() {
      const cohortId = vhCohortSelect.value;
      const count = Number(vhActivationCount.value || 0);
      if (!cohortId) {
        vhProfileStatus.textContent = "请选择一个已保存 Cohort。";
        return;
      }
      if (!Number.isInteger(count) || count < 1 || count > 12) {
        vhProfileStatus.textContent = "激活数量必须是 1–12 的整数。";
        return;
      }
      const remainingSlots = Math.max(0, 12 - virtualHumanProfiles.length);
      if (count > remainingSlots) {
        vhProfileStatus.textContent = remainingSlots
          ? `当前只剩 ${remainingSlots} 个名额，请减少激活数量。`
          : "当前已激活 12/12 个虚拟人，请先归档不再使用的虚拟人。";
        return;
      }
      vhActivateButton.disabled = true;
      vhProfileStatus.textContent = "正在从 Cohort 抽取代表性虚拟人...";
      try {
        const response = await virtualHumanFetch("/virtual-humans/activate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({cohort_id: cohortId, count, activation_nonce: String(Date.now())})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "激活虚拟人失败。"));
        virtualHumanProfiles = data.active_profiles || [];
        renderVirtualHumanProfiles();
        await loadVirtualHumanSessions();
        vhProfileStatus.textContent = `已激活 ${data.activated_count} 个虚拟人；人口事实和 traits 已锁定。`;
      } catch (error) {
        vhProfileStatus.textContent = error.message;
      } finally {
        vhActivateButton.disabled = virtualHumanProfiles.length >= 12;
      }
    }

    function renderVirtualHumanDetail(profile) {
      const facts = profile.immutable_facts || {};
      const background = profile.background || {};
      const state = profile.runtime_state || {};
      const memories = profile.memories || [];
      const traits = Object.entries(profile.traits || {}).map(([name, value]) => `
        <div><dt>${escapeHtml(VH_TRAIT_LABELS[name] || name)}</dt><dd>${Number(value).toFixed(3)}</dd></div>
      `).join("");
      vhProfileDetail.hidden = false;
      vhProfileDetail.innerHTML = `
        <div class="panel-heading">
          <div><h2>${escapeHtml(profile.display_name)} · ${escapeHtml(virtualHumanShortId(profile))}</h2><p>${escapeHtml(profile.persona_id)} · 档案版本 ${profile.current_version}</p></div>
          <button type="button" data-vh-close-detail>关闭详情</button>
        </div>
        <div class="vh-detail-grid">
          <div class="vh-detail-section">
            <h3>固定身份</h3>
            <dl>
              <div><dt>地区</dt><dd>${escapeHtml(virtualHumanLocation(profile))}</dd></div>
              <div><dt>人口属性</dt><dd>${escapeHtml(virtualHumanDemographics(profile))}</dd></div>
              <div><dt>行为类型</dt><dd>${escapeHtml(facts.behavioral_variant_label || "基础类型")}</dd></div>
              <div><dt>代表权重</dt><dd>${formatNumber(profile.represented_weight, 1)} 人</dd></div>
              <div><dt>来源基础 Agent</dt><dd>${escapeHtml(profile.source_agent_id)}</dd></div>
            </dl>
          </div>
          <div class="vh-detail-section">
            <h3>生活背景</h3>
            <dl>
              <div><dt>职业</dt><dd>${escapeHtml(background.occupation || "未提供")}</dd></div>
              <div><dt>家庭与阶段</dt><dd>${escapeHtml(background.family_context || "未提供")}</dd></div>
              <div><dt>预算约束</dt><dd>${escapeHtml(background.budget_context || "未提供")}</dd></div>
              <div><dt>消费习惯</dt><dd>${escapeHtml(background.consumption_habits || "未提供")}</dd></div>
              <div><dt>表达风格</dt><dd>${escapeHtml(background.expression_style || "未提供")}</dd></div>
            </dl>
          </div>
          <div class="vh-detail-section">
            <h3>心理特征与当前状态</h3>
            <dl>${traits}</dl>
            <p class="status">当前决策：${escapeHtml(state.decision_label || "uncertain")} · 概率 ${(Number(state.behavior_probability ?? 0.5) * 100).toFixed(1)}%</p>
          </div>
        </div>
        <div class="vh-detail-section section">
          <h3>长期记忆（${memories.length}）</h3>
          ${memories.length ? memories.map((memory) => `<div class="vh-history-item"><strong>${escapeHtml(memory.content)}</strong><span>${escapeHtml(memory.memory_type)} · 置信度 ${Number(memory.confidence).toFixed(2)} · ${escapeHtml(memory.evidence_status)}</span></div>`).join("") : '<p class="status">暂无访谈记忆。</p>'}
        </div>
      `;
      vhProfileDetail.scrollIntoView({behavior: "smooth", block: "nearest"});
    }

    async function openVirtualHumanDetail(profileId) {
      vhProfileStatus.textContent = "正在读取档案、记忆和当前状态...";
      try {
        const response = await virtualHumanFetch(`/virtual-humans/profiles/${encodeURIComponent(profileId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取虚拟人详情。"));
        renderVirtualHumanDetail(data);
        vhProfileStatus.textContent = "档案已加载。";
      } catch (error) {
        vhProfileStatus.textContent = error.message;
      }
    }

    async function regenerateVirtualHuman(profileId) {
      vhProfileStatus.textContent = "正在补充生活背景；人口事实和 traits 保持锁定...";
      try {
        const response = await virtualHumanFetch(`/virtual-humans/profiles/${encodeURIComponent(profileId)}/regenerate`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({use_llm: true, model_name: selectedModelName()})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "档案重生成失败。"));
        await loadVirtualHumanProfiles();
        await openVirtualHumanDetail(profileId);
        vhProfileStatus.textContent = `档案已更新到 v${data.current_version}；来源 ${data.generation_source}。`;
      } catch (error) {
        vhProfileStatus.textContent = error.message;
      }
    }

    async function archiveVirtualHuman(profileId) {
      try {
        const response = await virtualHumanFetch(`/virtual-humans/profiles/${encodeURIComponent(profileId)}`, {method: "DELETE"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "归档失败。"));
        selectedVirtualHumanProfileIds.delete(profileId);
        vhProfileDetail.hidden = true;
        await Promise.all([loadVirtualHumanProfiles(), loadVirtualHumanSessions()]);
        vhProfileStatus.textContent = "虚拟人已从当前名单归档；访谈和记忆历史仍保留。";
      } catch (error) {
        vhProfileStatus.textContent = error.message;
      }
    }

    function renderVirtualHumanSessions() {
      if (!virtualHumanSessions.length) {
        vhSessionList.innerHTML = '<span class="status">暂无访谈会话。</span>';
        return;
      }
      vhSessionList.innerHTML = virtualHumanSessions.map((session) => `
        <button class="vh-session-button ${session.session_id === activeVirtualHumanSessionId ? "active" : ""}" type="button" data-session-id="${escapeHtml(session.session_id)}">
          ${escapeHtml(session.title)}
          <span>${escapeHtml(session.profile?.display_name || "未知虚拟人")} · ${session.messages?.length || 0} 条记录 · ${escapeHtml(session.status)}</span>
        </button>
      `).join("");
    }

    async function loadVirtualHumanSessions({reportErrors = true} = {}) {
      try {
        const response = await virtualHumanFetch("/virtual-humans/sessions");
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取访谈会话。"));
        virtualHumanSessions = data;
        renderVirtualHumanSessions();
      } catch (error) {
        if (reportErrors) vhInterviewStatus.textContent = error.message;
      }
    }

    function updateVirtualHumanInterviewControls() {
      const unavailable = !activeVirtualHumanSessionId
        || activeVirtualHumanSessionStatus !== "active"
        || pendingVirtualHumanTurns.has(activeVirtualHumanSessionId);
      vhSendQuestionButton.disabled = unavailable;
      vhEndSessionButton.disabled = unavailable;
    }

    function renderVirtualHumanSession(session) {
      virtualHumanSessionRequestSequence += 1;
      activeVirtualHumanSessionId = session.session_id;
      activeVirtualHumanSessionStatus = session.status;
      const profile = session.profile || {};
      vhInterviewProfileSelect.value = profile.profile_id || "";
      vhChatHeader.innerHTML = `
        <strong>${escapeHtml(profile.display_name || "虚拟人访谈")} · ${escapeHtml(virtualHumanShortId(profile))}</strong>
        <div class="status">${escapeHtml(virtualHumanLocation(profile))} · 代表 ${formatNumber(profile.represented_weight || 0, 1)} 人 · ${escapeHtml(session.title)} · ${escapeHtml(session.status)}</div>
      `;
      vhChatMessages.innerHTML = (session.messages || []).length ? session.messages.map((message) => {
        const structured = message.structured || {};
        const decision = message.role === "agent" && structured.decision_label
          ? `<span class="vh-message-meta">虚拟人回答 · ${escapeHtml(structured.inference_source || message.model_name || "")}</span>`
          : `<span class="vh-message-meta">${escapeHtml(message.role)} · ${escapeHtml(message.model_name || "")}</span>`;
        const analysis = message.role === "agent" && structured.decision_label ? `
          <details class="vh-message-analysis">
            <summary>Structured evidence（结构化依据）</summary>
            <dl>
              <div><dt>Decision（决策）</dt><dd>${escapeHtml(structured.decision_label)} · ${(Number(structured.behavior_probability || 0) * 100).toFixed(1)}%</dd></div>
              <div><dt>Traits（心理特征）</dt><dd>${escapeHtml((structured.cited_traits || []).map((name) => VH_TRAIT_LABELS[name] || name).join("、") || "未提供")}</dd></div>
              <div><dt>Background（生活背景）</dt><dd>${escapeHtml((structured.cited_background_fields || []).join("、") || "未提供")}</dd></div>
              <div><dt>Memory（记忆）</dt><dd>${escapeHtml((structured.cited_memory_ids || []).join("、") || "未引用")}</dd></div>
              <div><dt>Critic（复核）</dt><dd>${escapeHtml(structured.critic_status || "未复核")}</dd></div>
            </dl>
          </details>` : "";
        return `<div class="vh-message ${escapeHtml(message.role)}">${escapeHtml(message.content)}${decision}${analysis}</div>`;
      }).join("") : '<div class="result-placeholder">会话已创建。输入问题开始访谈。</div>';
      updateVirtualHumanInterviewControls();
      renderVirtualHumanSessions();
      requestAnimationFrame(() => { vhChatMessages.scrollTop = vhChatMessages.scrollHeight; });
    }

    async function openVirtualHumanSession(sessionId) {
      const requestSequence = ++virtualHumanSessionRequestSequence;
      activeVirtualHumanSessionId = sessionId;
      activeVirtualHumanSessionStatus = "loading";
      updateVirtualHumanInterviewControls();
      vhInterviewStatus.textContent = "正在恢复访谈...";
      try {
        const response = await virtualHumanFetch(`/virtual-humans/sessions/${encodeURIComponent(sessionId)}`);
        const data = await response.json();
        if (requestSequence !== virtualHumanSessionRequestSequence) return;
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取访谈会话。"));
        renderVirtualHumanSession(data);
        vhInterviewStatus.textContent = data.status !== "active"
          ? "该访谈已结束，仅可查看历史；请选择进行中的访谈或新建访谈。"
          : pendingVirtualHumanTurns.has(sessionId)
            ? "该访谈的问题正在生成回答，请稍候。"
            : "访谈记录已恢复。";
      } catch (error) {
        if (requestSequence === virtualHumanSessionRequestSequence) {
          vhInterviewStatus.textContent = error.message;
        }
      }
    }

    async function startVirtualHumanInterview(profileId = "") {
      const selectedProfileId = profileId || vhInterviewProfileSelect.value;
      if (!selectedProfileId) {
        vhInterviewStatus.textContent = "请选择一个虚拟人。";
        return;
      }
      vhNewSessionButton.disabled = true;
      const requestSequence = ++virtualHumanSessionRequestSequence;
      const previousSessionId = activeVirtualHumanSessionId;
      const previousSessionStatus = activeVirtualHumanSessionStatus;
      activeVirtualHumanSessionId = "";
      activeVirtualHumanSessionStatus = "loading";
      updateVirtualHumanInterviewControls();
      vhInterviewStatus.textContent = "正在创建访谈会话...";
      try {
        const response = await virtualHumanFetch("/virtual-humans/sessions", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            profile_id: selectedProfileId,
            title: vhSessionTitleInput.value.trim() || "虚拟人访谈",
            model_name: selectedModelName()
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "创建访谈失败。"));
        await loadVirtualHumanSessions();
        if (requestSequence !== virtualHumanSessionRequestSequence) return;
        renderVirtualHumanSession(data);
        setVirtualHumanTab("interview");
        vhInterviewStatus.textContent = "访谈已创建。";
      } catch (error) {
        if (requestSequence === virtualHumanSessionRequestSequence) {
          activeVirtualHumanSessionId = previousSessionId;
          activeVirtualHumanSessionStatus = previousSessionStatus;
          updateVirtualHumanInterviewControls();
          vhInterviewStatus.textContent = error.message;
        }
      } finally {
        vhNewSessionButton.disabled = false;
      }
    }

    async function sendVirtualHumanQuestion() {
      const sessionId = activeVirtualHumanSessionId;
      const questionDraft = vhQuestionInput.value;
      const question = questionDraft.trim();
      if (!sessionId) {
        vhInterviewStatus.textContent = "请先新建或选择访谈。";
        return;
      }
      if (activeVirtualHumanSessionStatus !== "active") {
        vhInterviewStatus.textContent = "请新建或选择进行中的访谈。";
        return;
      }
      if (pendingVirtualHumanTurns.has(sessionId)) return;
      if (!question) {
        vhInterviewStatus.textContent = "请输入访谈问题。";
        return;
      }
      pendingVirtualHumanTurns.add(sessionId);
      updateVirtualHumanInterviewControls();
      vhInterviewStatus.textContent = "本地 Ollama 正在以该虚拟人的身份回答并运行 Critic...";
      let responseStatus = 0;
      try {
        const response = await virtualHumanFetch(`/virtual-humans/sessions/${encodeURIComponent(sessionId)}/messages`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            question,
            scenario: vhInterviewScenarioInput.value.trim() || null,
            model_name: selectedModelName()
          })
        });
        responseStatus = response.status;
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "访谈回答失败。"));
        if (activeVirtualHumanSessionId === sessionId) {
          if (vhQuestionInput.value === questionDraft) vhQuestionInput.value = "";
          renderVirtualHumanSession(data.session);
        }
        await loadVirtualHumanSessions({reportErrors: false});
        if (activeVirtualHumanSessionId !== sessionId) return;
        const output = data.validated_output || {};
        vhInterviewStatus.textContent = output.warnings?.length
          ? `回答已保存；Critic 修复/提示 ${output.warnings.length} 项。`
          : "回答、决策、状态和记忆已保存。";
      } catch (error) {
        if (activeVirtualHumanSessionId === sessionId) {
          vhInterviewStatus.textContent = error.message;
          if (responseStatus === 409 || responseStatus === 404) {
            activeVirtualHumanSessionStatus = responseStatus === 409 ? "ended" : "missing";
          }
        }
      } finally {
        pendingVirtualHumanTurns.delete(sessionId);
        updateVirtualHumanInterviewControls();
      }
    }

    async function endVirtualHumanInterview() {
      const sessionId = activeVirtualHumanSessionId;
      if (!sessionId || pendingVirtualHumanTurns.has(sessionId)) return;
      try {
        const response = await virtualHumanFetch(`/virtual-humans/sessions/${encodeURIComponent(sessionId)}`, {method: "DELETE"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "结束访谈失败。"));
        await loadVirtualHumanSessions();
        if (activeVirtualHumanSessionId === sessionId) {
          await openVirtualHumanSession(sessionId);
          if (activeVirtualHumanSessionId === sessionId) {
            vhInterviewStatus.textContent = "访谈已结束，历史记录继续保留。";
          }
        }
      } catch (error) {
        if (activeVirtualHumanSessionId === sessionId) vhInterviewStatus.textContent = error.message;
      }
    }

    function renderVirtualHumanResearch(run) {
      const result = run.result || {};
      const distribution = result.weighted_decision_distribution || {};
      const memberRows = (result.members || run.members || []).map((member) => {
        const answer = member.result || {};
        return `
          <div class="vh-member-answer">
            <strong>${escapeHtml(member.display_name)} · 代表 ${formatNumber(member.represented_weight, 1)} 人</strong>
            <p>${escapeHtml(answer.answer || answer.error || "该虚拟人未完成回答。")}</p>
            <span class="status">${escapeHtml(answer.decision_label || member.status)} · ${answer.behavior_probability == null ? "无概率" : `${(Number(answer.behavior_probability) * 100).toFixed(1)}%`} · 消息 ${escapeHtml(member.response_message_id || "未生成")}</span>
          </div>
        `;
      }).join("");
      vhResearchResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric(`${result.completed_profiles || 0}/${(run.members || []).length}`, "完成虚拟人")}
          ${renderMetric(formatNumber(result.represented_weight || 0, 1), "代表人口权重")}
          ${renderMetric(`${(Number(result.weighted_probability || 0) * 100).toFixed(1)}%`, "加权行为概率")}
          ${renderMetric(escapeHtml(result.weighted_decision || run.status || "unknown"), "加权决策")}
          ${renderMetric(`${(Number(distribution.adopt || 0) * 100).toFixed(1)}%`, "加权采纳占比")}
          ${renderMetric(`${(Number(distribution.uncertain || 0) * 100).toFixed(1)}%`, "加权不确定占比")}
          ${renderMetric(`${(Number(distribution.reject || 0) * 100).toFixed(1)}%`, "加权拒绝占比")}
        </div>
        <div class="section"><h3>研究主持人结论</h3><p>${escapeHtml(result.moderator_summary || "暂无总结。")}</p><p class="status">${escapeHtml(result.method_note || "")}</p></div>
        <div class="section"><h3>逐个虚拟人回答</h3>${memberRows || '<p class="status">暂无回答。</p>'}</div>
      `;
    }

    async function runVirtualHumanResearch() {
      const profileIds = virtualHumanProfiles
        .filter((profile) => selectedVirtualHumanProfileIds.has(profile.profile_id))
        .map((profile) => profile.profile_id);
      const question = vhResearchQuestionInput.value.trim();
      if (profileIds.length < 2 || profileIds.length > 12) {
        vhResearchStatus.textContent = "请在虚拟人名单勾选 2–12 个参与者。";
        return;
      }
      if (!question) {
        vhResearchStatus.textContent = "请输入统一调研问题。";
        return;
      }
      vhRunResearchButton.disabled = true;
      vhResearchStatus.textContent = `正在让 ${profileIds.length} 个虚拟人独立回答...`;
      vhResearchResults.innerHTML = "";
      try {
        const response = await virtualHumanFetch("/virtual-humans/research-runs", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            profile_ids: profileIds,
            name: vhResearchNameInput.value.trim() || "虚拟人群体调研",
            question,
            scenario: vhResearchScenarioInput.value.trim() || null,
            model_name: selectedModelName()
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "多人调研失败。"));
        renderVirtualHumanResearch(data);
        await Promise.all([loadVirtualHumanSessions(), loadVirtualHumanResearchRuns()]);
        vhResearchStatus.textContent = `调研完成：${data.result?.completed_profiles || 0}/${data.members?.length || 0} 个虚拟人成功。`;
      } catch (error) {
        vhResearchStatus.textContent = error.message;
      } finally {
        vhRunResearchButton.disabled = false;
      }
    }

    async function loadVirtualHumanResearchRuns() {
      try {
        const response = await virtualHumanFetch("/virtual-humans/research-runs");
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取多人调研历史。"));
        virtualHumanResearchRuns = data;
      } catch (error) {
        vhResearchStatus.textContent = error.message;
      }
    }

    function selectedConversationQualityValues(container) {
      return [...container.querySelectorAll('input[type="checkbox"]:checked')]
        .map((input) => input.value);
    }

    function renderConversationQualitySelectors() {
      const selectedProfiles = new Set(selectedConversationQualityValues(vhQualityProfiles));
      const selectedCases = new Set(selectedConversationQualityValues(vhQualityCases));
      vhQualityProfiles.innerHTML = virtualHumanProfiles.map((profile, index) => `
        <label class="model-benchmark-option">
          <input type="checkbox" value="${escapeHtml(profile.profile_id)}" ${selectedProfiles.has(profile.profile_id) || (!selectedProfiles.size && index === 0) ? "checked" : ""}>
          <span><strong>${escapeHtml(profile.display_name)} · ${escapeHtml(virtualHumanShortId(profile))}</strong> · ${escapeHtml(profile.background?.occupation || "背景待补充")}</span>
        </label>
      `).join("") || '<div class="result-placeholder">请先激活至少一个虚拟人。</div>';
      vhQualityCases.innerHTML = (virtualHumanQualitySuite.cases || []).map((item, index) => `
        <label class="model-benchmark-option">
          <input type="checkbox" value="${escapeHtml(item.case_id)}" ${selectedCases.has(item.case_id) || (!selectedCases.size && index < 3) ? "checked" : ""}>
          <span><strong>${escapeHtml(item.label)}</strong> · ${escapeHtml(item.category)}<br><span class="status">${escapeHtml(item.question)}</span></span>
        </label>
      `).join("") || '<div class="result-placeholder">标准题库暂不可用。</div>';
    }

    function renderConversationQualityDetail(data) {
      const summary = data.summary || {};
      const fallbackTarget = Number(data.thresholds?.maximum_full_fallback_rate ?? 0.2);
      const sentenceGuardRate = Number(summary.sample_count || 0)
        ? Number(summary.resolution_counts?.sentence_guard || 0) / Number(summary.sample_count)
        : 0;
      const issueTagLabels = Object.fromEntries(
        (virtualHumanQualitySuite.human_issue_tags || []).map((item) => [item.value, item.label])
      );
      const humanIssueSummary = Object.entries(summary.human_issue_tag_counts || {})
        .sort((left, right) => Number(right[1]) - Number(left[1]))
        .map(([tag, count]) => `${escapeHtml(issueTagLabels[tag] || tag)} × ${Number(count)}`)
        .join(" · ");
      const humanReviewCoverage = Number(summary.human_review_coverage || 0);
      const humanReviewIncomplete = humanReviewCoverage < 1;
      const humanReviewGatePending = data.status === "completed"
        && summary.stage_15_human_review_target_met !== true;
      const rows = (data.results || []).map((item) => `
        <tr>
          <td>${escapeHtml(item.display_name)}<br><span class="status">${escapeHtml(item.case_label)} · ${escapeHtml(item.case_category)}</span></td>
          <td>${item.passed ? "通过" : "需检查"}<br><span class="status">自动规则分 ${(Number(item.automatic_score || 0) * 100).toFixed(0)}%</span></td>
          <td>${item.natural_answer ? "✓" : "✕"} 自然<br>${item.expression_natural ? "✓" : "✕"} 表达自然<br>${item.conversation_depth_sufficient ? "✓" : "✕"} 深度<br>${item.product_specificity_sufficient ? "✓" : "✕"} 产品具体<br>${item.scenario_boundary_sufficient ? "✓" : "✕"} 场景边界<br>${item.experience_grounded && item.identity_consistent ? "✓" : "✕"} 依据</td>
          <td>${(Number(item.max_run_similarity || 0) * 100).toFixed(1)}%</td>
          <td>${item.human_average === null || item.human_average === undefined ? "未评分" : `${Number(item.human_average).toFixed(2)}/5`}<br><span class="status">请通过盲评工作台提交</span></td>
          <td><p>${escapeHtml(item.answer)}</p><span class="status">语气 ${escapeHtml(item.voice_archetype || "legacy")} · 路径 ${escapeHtml(item.generation_path || "direct")} · ${item.model_answer_retained ? "保留模型原句" : "未保留模型原句"} · ${escapeHtml(item.inference_source)} · ${Number(item.latency_ms || 0).toFixed(0)}ms${item.local_repair_attempted ? ` · 局部修复 ${item.local_repair_success ? "成功" : "未采用"}` : ""}${Number(item.sentence_replacement_count || 0) ? ` · 替换 ${Number(item.sentence_replacement_count)} 句` : ""}${Number(item.sentence_extension_count || 0) ? ` · 补充 ${Number(item.sentence_extension_count)} 句` : ""}${item.safe_sentence_retention === null || item.safe_sentence_retention === undefined ? "" : ` · 非目标句保留 ${formatEvaluationPercent(item.safe_sentence_retention)}`}${item.fallback_reason ? ` · 原因 ${escapeHtml(item.fallback_reason)}` : ""}${Number(item.initial_warning_count || 0) ? ` · 初稿告警 ${Number(item.initial_warning_count)}` : ""}</span></td>
        </tr>
      `).join("");
      vhQualityResults.innerHTML = `
        ${humanReviewGatePending ? `<div class="warning-box" role="status"><strong>${humanReviewIncomplete ? "尚未完成人评" : "真人评审未达到质量门槛"}：</strong>当前人评覆盖率为 ${formatEvaluationPercent(humanReviewCoverage)}；页面显示的 ${formatEvaluationPercent(summary.pass_rate)} 只代表自动规则检查通过率，不代表回答已经被真人确认真实、自然或可信。</div>` : ""}
        <div class="summary-grid">
          ${renderMetric(escapeHtml(data.status), "Run status")}
          ${renderMetric(summary.sample_count || 0, "Samples")}
          ${renderMetric(formatEvaluationPercent(summary.pass_rate), "Automatic rule pass")}
          ${renderMetric(formatEvaluationPercent(summary.naturalness_rate), "Natural")}
          ${renderMetric(formatEvaluationPercent(summary.expression_naturalness_rate), "Expression-natural")}
          ${renderMetric(formatEvaluationPercent(summary.product_specificity_rate), "Product-specific")}
          ${renderMetric(formatEvaluationPercent(summary.scenario_boundary_rate), "Scenario-grounded")}
          ${renderMetric(formatEvaluationPercent(summary.experience_grounding_rate), "Grounded")}
          ${renderMetric(formatEvaluationPercent(summary.similarity_pass_rate), "Similarity < 60%")}
          ${renderMetric(summary.maximum_cross_profile_similarity === null || summary.maximum_cross_profile_similarity === undefined ? "N/A" : formatEvaluationPercent(summary.maximum_cross_profile_similarity), "Cross-persona max")}
          ${renderMetric(summary.persona_differentiation_rate === null || summary.persona_differentiation_rate === undefined ? "N/A" : formatEvaluationPercent(summary.persona_differentiation_rate), "Persona differentiated")}
          ${renderMetric(formatEvaluationPercent(summary.direct_pass_rate), "Direct pass")}
          ${renderMetric(formatEvaluationPercent(summary.local_repair_success_rate), "Local repair success")}
          ${renderMetric(formatEvaluationPercent(summary.direct_or_local_repair_rate), "Direct or local")}
          ${renderMetric(formatEvaluationPercent(summary.sentence_guard_rate), "Sentence guard rate")}
          ${renderMetric(formatEvaluationPercent(sentenceGuardRate), "Sentence guard")}
          ${renderMetric(formatEvaluationPercent(summary.model_answer_retention_rate), "Model answer retained")}
          ${renderMetric(formatEvaluationPercent(summary.full_fallback_rate), `Full fallback (<${(fallbackTarget * 100).toFixed(0)}%)`)}
          ${renderMetric(summary.human_average === null || summary.human_average === undefined ? "N/A" : `${Number(summary.human_average).toFixed(2)}/5`, "Human score")}
          ${renderMetric(formatEvaluationPercent(humanReviewCoverage), "Human review coverage")}
          ${renderMetric(summary.human_reviewer_count || 0, "Human reviewers")}
          ${renderMetric(summary.stage_15_human_review_target_met === true ? "通过" : summary.stage_15_human_review_target_met === false ? "待完成" : "N/A", "Human review gate")}
        </div>
        ${humanIssueSummary ? `<p class="status"><strong>人工问题标签：</strong>${humanIssueSummary}</p>` : ""}
        <p class="status">${escapeHtml(summary.interpretation || virtualHumanQualitySuite.scientific_boundary || "")}</p>
        <div class="table-scroll"><table class="result-table">
          <thead><tr><th>虚拟人 / 场景</th><th>结果</th><th>检查项</th><th>最大重复度</th><th>人工评分</th><th>回答</th></tr></thead>
          <tbody>${rows || '<tr><td colspan="6">评测正在运行或尚无结果。</td></tr>'}</tbody>
        </table></div>
      `;
      vhQualityStatus.textContent = data.status === "completed"
        ? `评测完成：${summary.sample_count || 0} 条回答，自动规则检查通过率 ${formatEvaluationPercent(summary.pass_rate)}，整段兜底率 ${formatEvaluationPercent(summary.full_fallback_rate)}。`
        : data.status === "failed"
          ? `评测失败：${data.error_message || "未知错误"}`
          : `评测正在运行：${(data.results || []).length}/${(data.profile_ids || []).length * (data.case_ids || []).length}`;
    }

    async function loadConversationQualityDetail(runId, poll = false) {
      if (!runId) return;
      try {
        const response = await virtualHumanFetch(`/virtual-humans/quality-runs/${encodeURIComponent(runId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取对话质检结果。"));
        renderConversationQualityDetail(data);
        if (["queued", "running"].includes(data.status) && poll) {
          clearTimeout(virtualHumanQualityPollTimer);
          virtualHumanQualityPollTimer = setTimeout(() => loadConversationQualityDetail(runId, true), 1000);
        } else if (data.status === "completed") {
          await loadConversationQualityRuns(runId, false);
        }
      } catch (error) {
        vhQualityStatus.textContent = error.message;
      }
    }

    async function loadConversationQualityRuns(selectedRunId = "", loadDetail = true) {
      const response = await virtualHumanFetch("/virtual-humans/quality-runs");
      const data = await response.json();
      if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取对话质检历史。"));
      virtualHumanQualityRuns = data;
      const selected = selectedRunId || vhQualityRunSelect.value || data[0]?.quality_run_id || "";
      vhQualityRunSelect.innerHTML = '<option value="">暂无历史评测</option>' + data.map((run) => `
        <option value="${escapeHtml(run.quality_run_id)}">${escapeHtml(run.name)} · ${escapeHtml(run.status)} · ${escapeHtml((run.created_at || "").slice(0, 19))}</option>
      `).join("");
      if (data.some((run) => run.quality_run_id === selected)) vhQualityRunSelect.value = selected;
      if (selected && loadDetail) await loadConversationQualityDetail(selected);
    }

    async function loadConversationQualityWorkspace() {
      try {
        const [suiteResponse] = await Promise.all([
          virtualHumanFetch("/virtual-humans/quality-suite"),
          loadConversationQualityRuns("", false),
        ]);
        const suite = await suiteResponse.json();
        if (!suiteResponse.ok) throw new Error(apiErrorMessage(suite, "无法读取标准题库。"));
        virtualHumanQualitySuite = suite;
        renderConversationQualitySelectors();
        if (vhQualityRunSelect.value) await loadConversationQualityDetail(vhQualityRunSelect.value);
      } catch (error) {
        vhQualityStatus.textContent = error.message;
      }
    }

    async function runConversationQuality() {
      const profileIds = selectedConversationQualityValues(vhQualityProfiles);
      const caseIds = selectedConversationQualityValues(vhQualityCases);
      if (!profileIds.length || profileIds.length > 3) {
        vhQualityStatus.textContent = "请选择 1–3 个虚拟人。";
        return;
      }
      if (!caseIds.length || caseIds.length > 6) {
        vhQualityStatus.textContent = "请选择 1–6 个标准场景。";
        return;
      }
      vhQualityRunButton.disabled = true;
      vhQualityStatus.textContent = `正在运行有限评测：${profileIds.length} 个虚拟人 × ${caseIds.length} 题。`;
      try {
        const response = await virtualHumanFetch("/virtual-humans/quality-runs", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name: vhQualityNameInput.value.trim() || "虚拟人对话真实性评测",
            model_name: selectedModelName(),
            profile_ids: profileIds,
            case_ids: caseIds,
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法启动对话质检。"));
        await loadConversationQualityRuns(data.quality_run_id, false);
        await loadConversationQualityDetail(data.quality_run_id, true);
      } catch (error) {
        vhQualityStatus.textContent = error.message;
      } finally {
        vhQualityRunButton.disabled = false;
      }
    }

    function renderConversationQualityReviewItem() {
      const items = virtualHumanReviewQueue?.items || [];
      if (!items.length) {
        vhReviewCard.hidden = true;
        vhReviewStatus.textContent = "当前评测还没有可供人工评审的回答。";
        return;
      }
      virtualHumanReviewIndex = Math.min(Math.max(virtualHumanReviewIndex, 0), items.length - 1);
      const item = items[virtualHumanReviewIndex];
      const existing = item.existing_rating || {};
      const selectedTags = new Set(existing.issue_tags || []);
      vhReviewCard.hidden = false;
      vhReviewSampleLabel.textContent = item.blind_label;
      vhReviewCase.textContent = `${item.case_label} · ${item.case_category}`;
      vhReviewProgress.textContent = `${virtualHumanReviewQueue.reviewed_count} / ${virtualHumanReviewQueue.total_count} 已完成 · 当前 ${virtualHumanReviewIndex + 1}/${items.length}`;
      vhReviewScenario.textContent = item.scenario || "未提供场景";
      vhReviewQuestion.textContent = item.question || "未提供问题";
      vhReviewAnswer.textContent = item.answer;
      vhReviewRubric.innerHTML = Object.values(virtualHumanReviewQueue.rubric || {}).map((dimension) => `
        <div>
          <strong>${escapeHtml(dimension.label)}</strong>
          1 分：${escapeHtml(dimension.anchors?.["1"] || "")}<br>
          3 分：${escapeHtml(dimension.anchors?.["3"] || "")}<br>
          5 分：${escapeHtml(dimension.anchors?.["5"] || "")}
        </div>
      `).join("");
      vhReviewNaturalness.value = existing.naturalness ? String(existing.naturalness) : "";
      vhReviewSpecificity.value = existing.specificity ? String(existing.specificity) : "";
      vhReviewConsistency.value = existing.consistency ? String(existing.consistency) : "";
      vhReviewCredibility.value = existing.credibility ? String(existing.credibility) : "";
      vhReviewNote.value = existing.note || "";
      vhReviewIssueTags.innerHTML = (virtualHumanReviewQueue.issue_tags || []).map((tag) => `
        <label class="vh-review-tag">
          <input type="checkbox" value="${escapeHtml(tag.value)}" ${selectedTags.has(tag.value) ? "checked" : ""}>
          <span>${escapeHtml(tag.label)}</span>
        </label>
      `).join("");
      vhReviewPreviousButton.disabled = virtualHumanReviewIndex === 0;
      vhReviewSkipButton.disabled = virtualHumanReviewIndex >= items.length - 1;
      vhReviewSaveButton.textContent = item.existing_rating ? "更新评分并继续" : "保存并进入下一条";
      vhReviewStatus.textContent = virtualHumanReviewQueue.remaining_count
        ? `盲评进行中：还剩 ${virtualHumanReviewQueue.remaining_count} 条。身份、模型和自动检查均已隐藏。`
        : "该评审人已经完成当前运行的全部样本；仍可返回修改评分。";
    }

    async function loadConversationQualityReviewQueue(runId, reviewer, preferUnreviewed = false) {
      const currentResultId = virtualHumanReviewQueue?.items?.[virtualHumanReviewIndex]?.quality_result_id || "";
      const response = await virtualHumanFetch(
        `/virtual-humans/quality-runs/${encodeURIComponent(runId)}/review?reviewer=${encodeURIComponent(reviewer)}`
      );
      const data = await response.json();
      if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取盲评队列。"));
      if (data.status !== "completed") throw new Error("只能评审已经完成的质量运行。");
      virtualHumanReviewQueue = data;
      let targetId = preferUnreviewed ? data.next_unreviewed_result_id : currentResultId;
      if (!targetId) targetId = data.next_unreviewed_result_id || data.items?.[0]?.quality_result_id || "";
      const targetIndex = (data.items || []).findIndex((item) => item.quality_result_id === targetId);
      virtualHumanReviewIndex = targetIndex >= 0 ? targetIndex : 0;
      virtualHumanReviewActive = true;
      vhQualityConfiguration.hidden = true;
      vhQualityResults.hidden = true;
      appContextModelSelect.closest(".context-item").hidden = true;
      vhReviewExitButton.hidden = false;
      renderConversationQualityReviewItem();
    }

    async function startConversationQualityReview() {
      const runId = vhQualityRunSelect.value;
      const reviewer = vhReviewReviewerInput.value.trim();
      if (!runId) {
        vhReviewStatus.textContent = "请先选择一条已完成的历史评测。";
        return;
      }
      if (!reviewer) {
        vhReviewStatus.textContent = "请填写评审人名称，用于保存和恢复个人进度。";
        vhReviewReviewerInput.focus();
        return;
      }
      vhReviewStartButton.disabled = true;
      try {
        localStorage.setItem("syntheticPopulationHumanReviewer", reviewer);
        await loadConversationQualityReviewQueue(runId, reviewer, true);
      } catch (error) {
        vhReviewStatus.textContent = error.message;
      } finally {
        vhReviewStartButton.disabled = false;
      }
    }

    function exitConversationQualityReview() {
      virtualHumanReviewActive = false;
      virtualHumanReviewQueue = null;
      virtualHumanReviewIndex = 0;
      vhReviewCard.hidden = true;
      vhReviewExitButton.hidden = true;
      vhQualityConfiguration.hidden = false;
      vhQualityResults.hidden = false;
      appContextModelSelect.closest(".context-item").hidden = false;
      vhReviewStatus.textContent = "已退出盲评；模型、虚拟人身份和自动检查详情重新显示。";
    }

    function moveConversationQualityReview(offset) {
      const items = virtualHumanReviewQueue?.items || [];
      if (!items.length) return;
      virtualHumanReviewIndex = Math.min(
        Math.max(virtualHumanReviewIndex + offset, 0),
        items.length - 1,
      );
      renderConversationQualityReviewItem();
    }

    async function saveConversationQualityReview() {
      const item = virtualHumanReviewQueue?.items?.[virtualHumanReviewIndex];
      if (!item) return;
      const scores = {
        naturalness: Number(vhReviewNaturalness.value),
        specificity: Number(vhReviewSpecificity.value),
        consistency: Number(vhReviewConsistency.value),
        credibility: Number(vhReviewCredibility.value),
      };
      if (Object.values(scores).some((score) => !Number.isInteger(score) || score < 1 || score > 5)) {
        vhReviewStatus.textContent = "自然度、具体度、一致性和可信度都必须选择 1–5 分。";
        return;
      }
      const payload = {
        reviewer: virtualHumanReviewQueue.reviewer,
        ...scores,
        issue_tags: [...vhReviewIssueTags.querySelectorAll('input[type="checkbox"]:checked')]
          .map((input) => input.value),
        note: vhReviewNote.value.trim(),
      };
      if (Object.values(scores).some((score) => score <= 2) && !payload.issue_tags.length) {
        vhReviewStatus.textContent = "出现 1–2 分时，请至少选择一个问题标签，便于定位优化原因。";
        return;
      }
      vhReviewSaveButton.disabled = true;
      try {
        const response = await virtualHumanFetch(
          `/virtual-humans/quality-results/${encodeURIComponent(item.quality_result_id)}/ratings`,
          {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(payload),
          },
        );
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "人工评分保存失败。"));
        const runId = virtualHumanReviewQueue.quality_run_id;
        await loadConversationQualityDetail(runId);
        await loadConversationQualityReviewQueue(runId, payload.reviewer, true);
      } catch (error) {
        vhReviewStatus.textContent = error.message;
      } finally {
        vhReviewSaveButton.disabled = false;
      }
    }

    async function loadVirtualHumanHistory() {
      await Promise.all([loadVirtualHumanSessions(), loadVirtualHumanResearchRuns()]);
      vhHistorySessions.innerHTML = virtualHumanSessions.length ? virtualHumanSessions.map((session) => `
        <div class="vh-history-row">
          <button class="vh-history-item vh-session-button" type="button" data-history-session-id="${escapeHtml(session.session_id)}">
            <strong>${escapeHtml(session.title)}</strong>
            <span>${escapeHtml(session.profile?.display_name || "未知虚拟人")} · ${session.messages?.length || 0} 条记录 · ${escapeHtml(session.status)}</span>
          </button>
          <button class="vh-history-delete" type="button" data-delete-history-session-id="${escapeHtml(session.session_id)}" title="删除访谈历史">删除</button>
        </div>
      `).join("") : '<p class="status">暂无访谈历史。</p>';
      vhHistoryResearch.innerHTML = virtualHumanResearchRuns.length ? virtualHumanResearchRuns.map((run) => `
        <div class="vh-history-row">
          <button class="vh-history-item vh-session-button" type="button" data-history-research-id="${escapeHtml(run.research_run_id)}">
            <strong>${escapeHtml(run.name)}</strong>
            <span>${run.members?.length || 0} 个虚拟人 · ${escapeHtml(run.status)} · ${escapeHtml(run.created_at || "")}</span>
          </button>
          <button class="vh-history-delete" type="button" data-delete-history-research-id="${escapeHtml(run.research_run_id)}" title="删除多人调研历史">删除</button>
        </div>
      `).join("") : '<p class="status">暂无多人调研历史。</p>';
    }

    async function deleteVirtualHumanHistorySession(sessionId) {
      const session = virtualHumanSessions.find((item) => item.session_id === sessionId);
      const label = session?.title || "这条访谈历史";
      if (!window.confirm(`确定永久删除“${label}”吗？关联消息、模拟记忆和状态快照也会删除，基础 Agent 与虚拟人档案不受影响。`)) return;
      try {
        const response = await virtualHumanFetch(`/virtual-humans/sessions/${encodeURIComponent(sessionId)}/history`, {method: "DELETE"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "删除访谈历史失败。"));
        if (activeVirtualHumanSessionId === sessionId) {
          activeVirtualHumanSessionId = null;
          activeVirtualHumanSessionStatus = "";
          virtualHumanSessionRequestSequence += 1;
          updateVirtualHumanInterviewControls();
          vhChatHeader.innerHTML = '<strong>请选择虚拟人或已有访谈</strong>';
          vhChatMessages.innerHTML = '<div class="result-placeholder">该访谈历史已删除。</div>';
        }
        vhHistoryDetail.hidden = true;
        await Promise.all([loadVirtualHumanHistory(), loadVirtualHumanProfiles()]);
        vhHistoryStatus.textContent = `已删除访谈历史及 ${data.deleted_messages || 0} 条消息、${data.deleted_memories || 0} 条模拟记忆；基础 Agent 未受影响。`;
      } catch (error) {
        vhHistoryStatus.textContent = error.message;
      }
    }

    async function deleteVirtualHumanHistoryResearch(runId) {
      const run = virtualHumanResearchRuns.find((item) => item.research_run_id === runId);
      const label = run?.name || "这条多人调研历史";
      if (!window.confirm(`确定永久删除“${label}”吗？该调研的成员会话、消息、模拟记忆和状态快照也会删除，基础 Agent 与虚拟人档案不受影响。`)) return;
      try {
        const response = await virtualHumanFetch(`/virtual-humans/research-runs/${encodeURIComponent(runId)}`, {method: "DELETE"});
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "删除多人调研历史失败。"));
        vhResearchResults.innerHTML = "";
        vhHistoryDetail.hidden = true;
        await Promise.all([loadVirtualHumanHistory(), loadVirtualHumanProfiles()]);
        vhHistoryStatus.textContent = `已删除多人调研及 ${data.deleted_sessions || 0} 个成员会话；基础 Agent 未受影响。`;
      } catch (error) {
        vhHistoryStatus.textContent = error.message;
      }
    }

    async function openVirtualHumanHistorySession(sessionId) {
      setVirtualHumanTab("interview");
      await openVirtualHumanSession(sessionId);
    }

    async function openVirtualHumanHistoryResearch(runId) {
      try {
        const response = await virtualHumanFetch(`/virtual-humans/research-runs/${encodeURIComponent(runId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(apiErrorMessage(data, "无法读取调研详情。"));
        setVirtualHumanTab("research");
        renderVirtualHumanResearch(data);
        vhResearchStatus.textContent = "已恢复历史调研结果。";
      } catch (error) {
        vhResearchStatus.textContent = error.message;
      }
    }

    function selectedComparisonCohortIds() {
      return [...comparisonCohortList.querySelectorAll('input[type="checkbox"]:checked')]
        .map((input) => input.value);
    }

    async function loadComparisonCohorts(selectCohortId = "") {
      try {
        const response = await fetch("/comparison-cohorts");
        const cohorts = await response.json();
        if (!response.ok) {
          throw new Error(cohorts.detail || "Failed to load saved Cohorts.");
        }
        const previouslySelected = new Set(selectedComparisonCohortIds());
        if (selectCohortId) previouslySelected.add(selectCohortId);
        comparisonCohortList.innerHTML = cohorts.map((cohort) => `
          <div class="cohort-choice">
            <input id="comparison-${escapeHtml(cohort.cohort_id)}" type="checkbox" value="${escapeHtml(cohort.cohort_id)}" ${previouslySelected.has(cohort.cohort_id) ? "checked" : ""}>
            <label for="comparison-${escapeHtml(cohort.cohort_id)}"><strong>${escapeHtml(cohort.name)}</strong><br><span class="status">${formatNumber(cohort.total_weight, 1)} 人 · ${formatNumber(cohort.matched_agents)} 个基础 Agent</span></label>
            <button class="remove-comparison-cohort" type="button" data-cohort-id="${escapeHtml(cohort.cohort_id)}" data-cohort-name="${escapeHtml(cohort.name)}" aria-label="Remove ${escapeHtml(cohort.name)} from Comparison" title="Remove from Comparison">&times;</button>
          </div>
        `).join("");
        if (!cohorts.length) {
          comparisonCohortList.innerHTML = '<span class="status comparison-empty">Comparison is empty. Build a Cohort, then choose Add to Comparison.</span>';
        }
      } catch (error) {
        comparisonStatus.textContent = error.message;
      }
    }

    async function removeComparisonCohort(cohortId, cohortName) {
      comparisonStatus.textContent = `Removing ${cohortName} from Comparison...`;
      try {
        const response = await fetch(`/comparison-cohorts/${encodeURIComponent(cohortId)}`, {
          method: "DELETE"
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to remove Cohort from Comparison.");
        }
        lastComparisonId = "";
        comparisonResults.innerHTML = "";
        comparisonReportResults.innerHTML = "";
        runComparisonAgentsButton.disabled = true;
        generateComparisonReportButton.disabled = true;
        await loadComparisonCohorts();
        comparisonStatus.textContent = `Removed ${cohortName}. Simulation and report history was preserved.`;
      } catch (error) {
        comparisonStatus.textContent = error.message;
      }
    }

    function formatProbability(value) {
      if (value === null || value === undefined) {
        return "Not run";
      }
      return `${(Number(value) * 100).toFixed(1)}%`;
    }

    function renderDelta(value, scale = 100, suffix = " pp") {
      const number = Number(value || 0) * scale;
      const className = number > 0 ? "delta-positive" : number < 0 ? "delta-negative" : "";
      return `<span class="${className}">${number > 0 ? "+" : ""}${number.toFixed(1)}${suffix}</span>`;
    }

    function renderComparison(data) {
      const cohortById = Object.fromEntries((data.cohorts || []).map((item) => [item.cohort_id, item]));
      const ranks = {};
      (data.rankings?.adoption || []).forEach((id, index) => { ranks[id] = index + 1; });
      const journeyRanks = {};
      (data.rankings?.journey_target || []).forEach((id, index) => { journeyRanks[id] = index + 1; });
      const rows = (data.cohorts || []).map((item) => {
        const basis = item.population_basis || {};
        return `
          <tr>
            <td>${ranks[item.cohort_id] || "-"}</td>
            <td><strong>${escapeHtml(item.cohort_name)}</strong><br><span class="status">${escapeHtml(item.final_source)}</span></td>
            <td>${formatNumber(item.total_weight, 1)}<br><span class="status">${formatNumber(item.matched_agents)} 个基础 Agent</span></td>
            <td>${escapeHtml(basis.scope_key || "unknown")}<br><span class="status">geo ${((basis.geography_coverage || 0) * 100).toFixed(1)}% · Agent ${((basis.agent_generation_coverage || 0) * 100).toFixed(1)}%</span></td>
            <td>${formatProbability(item.baseline_probability)}</td>
            <td>${formatProbability(item.rule_probability)}</td>
            <td>${formatProbability(item.llm_probability)}${item.llm_signal_mode === "quality_gated_baseline_residual_v3" ? `<br><span class="status">有效残差 ${renderDelta(item.llm_effective_delta)}</span>` : ""}</td>
            <td><strong>${formatProbability(item.final_probability)}</strong></td>
            <td>${escapeHtml(item.journey_target_stage_label || item.journey_target_stage || "unknown")}<br><span class="status">journey rank ${journeyRanks[item.cohort_id] || "-"}</span></td>
            <td><strong>${formatProbability(item.journey_target_probability)}</strong><br><span class="status">${formatNumber(item.journey_target_population || 0, 1)} people</span></td>
            <td>${Number(item.confidence || 0).toFixed(3)}</td>
            <td>${(item.risk_flags || []).map((value) => `<span class="tag">${escapeHtml(value)}</span>`).join(" ") || "None"}</td>
            <td>${Number(item.priority_score || 0).toFixed(3)}</td>
          </tr>
        `;
      }).join("");
      const pairRows = (data.pairwise_differences || []).map((item) => {
        const traitDeltas = Object.entries(item.trait_deltas || {})
          .map(([name, value]) => `${escapeHtml(name)} ${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(3)}`)
          .join(" · ");
        const factorDeltas = Object.entries(item.factor_deltas || {})
          .filter(([, value]) => Math.abs(Number(value)) >= 0.001)
          .map(([name, value]) => `${escapeHtml(name)} ${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(3)}`)
          .join(" · ");
        return `
          <tr>
            <td>${escapeHtml(item.left_cohort_name)} minus ${escapeHtml(item.right_cohort_name)}</td>
            <td>${renderDelta(item.final_probability_delta)}</td>
            <td>${item.journey_target_probability_delta === null || item.journey_target_probability_delta === undefined ? "Different target stages" : renderDelta(item.journey_target_probability_delta)}</td>
            <td>${renderDelta(item.baseline_delta)}</td>
            <td>${Number(item.confidence_delta) >= 0 ? "+" : ""}${Number(item.confidence_delta).toFixed(3)}</td>
            <td>${traitDeltas || "No trait difference"}</td>
            <td>${factorDeltas || "No material factor difference"}</td>
            <td>${item.may_overlap ? "May overlap" : "Disjoint by filters"}</td>
          </tr>
        `;
      }).join("");
      const priorityNames = (data.rankings?.priority || [])
        .map((id, index) => `${index + 1}. ${cohortById[id]?.cohort_name || id}`)
        .join(" · ");
      const compatibility = data.compatibility || {};
      comparisonResults.innerHTML = `
        <div class="summary-grid">
          ${renderMetric((data.cohorts || []).length, "compared Cohorts")}
          ${renderMetric(compatibility.is_comparable ? "Comparable" : "Review", "version compatibility")}
          ${renderMetric(data.overlap?.may_overlap ? "Overlap risk" : "Disjoint", "population relationship")}
        </div>
        <div>
          <h3>Unified results</h3>
          <div class="table-scroll">
            <table class="result-table comparison-table">
              <thead><tr><th>Rank</th><th>Cohort</th><th>Population</th><th>Population basis</th><th>Baseline</th><th>Rule</th><th>LLM signal</th><th>Final</th><th>Journey target</th><th>Target reach</th><th>Confidence</th><th>Risks</th><th>Pilot priority</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Pairwise trait and factor differences</h3>
          <div class="table-scroll">
            <table class="result-table comparison-table">
              <thead><tr><th>Comparison</th><th>Final delta</th><th>Journey target delta</th><th>Baseline delta</th><th>Confidence delta</th><th>Trait deltas</th><th>Factor contribution deltas</th><th>Overlap</th></tr></thead>
              <tbody>${pairRows}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Decision support</h3>
          <div class="table-scroll"><table class="result-table"><tbody>${renderKeyValueRows([
            ["adoption ranking", (data.rankings?.adoption || []).map((id, index) => `${index + 1}. ${cohortById[id]?.cohort_name || id}`).join(" · ")],
            ["pilot priority ranking", priorityNames],
            ["priority formula", data.priority_method?.formula],
            ["method warning", data.priority_method?.warning],
            ["population additivity", data.overlap?.population_total_is_additive ? "additive" : "not additive; do not sum Cohorts"],
            ["population base", (compatibility.population_base_version_ids || []).join(", ")],
            ["trait calibration", (compatibility.trait_calibration_version_ids || []).join(", ")],
            ["statistical scopes", (compatibility.statistical_scopes || []).join(", ")]
          ])}</tbody></table></div>
          <ul>${(data.recommendations || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
        </div>
      `;
      lastComparisonId = data.comparison_id;
      runComparisonAgentsButton.disabled = false;
      generateComparisonReportButton.disabled = false;
    }

    async function runComparison() {
      const cohortIds = selectedComparisonCohortIds();
      const scenario = comparisonScenarioInput.value.trim();
      if (cohortIds.length < 2 || cohortIds.length > 6) {
        comparisonStatus.textContent = "Select between 2 and 6 saved Cohorts.";
        return;
      }
      if (!scenario) {
        comparisonStatus.textContent = "Enter one shared scenario for all selected Cohorts.";
        return;
      }
      runComparisonButton.disabled = true;
      runComparisonAgentsButton.disabled = true;
      generateComparisonReportButton.disabled = true;
      comparisonStatus.textContent = "Running the same Rule model for every Cohort...";
      comparisonResults.innerHTML = "";
      comparisonReportResults.innerHTML = "";
      try {
        const response = await fetch("/comparisons/run", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            name: comparisonNameInput.value.trim() || "Cohort comparison",
            cohort_ids: cohortIds,
            scenario
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Comparison failed.");
        renderComparison(data);
        comparisonStatus.textContent = `Done: ${data.comparison_id}`;
        setActiveWorkspace("results");
      } catch (error) {
        comparisonStatus.textContent = error.message;
      } finally {
        runComparisonButton.disabled = false;
      }
    }

    async function runComparisonAgents() {
      if (!lastComparisonId) {
        comparisonStatus.textContent = "Run a Rule comparison first.";
        return;
      }
      const sampleSize = Number(comparisonAgentSampleSize.value || 6);
      const stabilityRepeats = Number(comparisonAgentRepeatsInput.value || 2);
      if (!Number.isInteger(sampleSize) || sampleSize < 1 || sampleSize > 12) {
        comparisonStatus.textContent = "AI Agents per Cohort must be between 1 and 12.";
        return;
      }
      if (!Number.isInteger(stabilityRepeats) || stabilityRepeats < 1 || stabilityRepeats > 5) {
        comparisonStatus.textContent = "LLM stability repeats must be between 1 and 5.";
        return;
      }
      runComparisonAgentsButton.disabled = true;
      runComparisonButton.disabled = true;
      comparisonStatus.textContent = `Running ${sampleSize} AI Agents × ${stabilityRepeats} repeat(s) for each Cohort with local Ollama...`;
      try {
        const response = await fetch(`/comparisons/${encodeURIComponent(lastComparisonId)}/run-agents`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            sample_size: sampleSize,
            stability_repeats: stabilityRepeats,
            model_name: selectedModelName()
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Comparison AI Agent run failed.");
        renderComparison(data.comparison);
        const successes = (data.llm_runs || []).reduce((sum, run) => sum + Number(run.llm_success_count || 0), 0);
        comparisonStatus.textContent = `AI comparison done: ${(data.llm_runs || []).length} Cohorts, ${successes} successful LLM decisions.`;
        setActiveWorkspace("results");
      } catch (error) {
        comparisonStatus.textContent = error.message;
      } finally {
        runComparisonButton.disabled = false;
        runComparisonAgentsButton.disabled = false;
      }
    }

    async function generateComparisonReport() {
      if (!lastComparisonId) {
        comparisonStatus.textContent = "Run a comparison before generating its report.";
        return;
      }
      generateComparisonReportButton.disabled = true;
      comparisonStatus.textContent = "Generating unified comparison report...";
      try {
        const response = await fetch(`/comparisons/${encodeURIComponent(lastComparisonId)}/report`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Comparison report failed.");
        comparisonReportResults.innerHTML = `<div><h3>Comparison report</h3><div class="report-box">${escapeHtml(data.report_markdown)}</div></div>`;
        comparisonStatus.textContent = `Report: ${data.comparison_report_id}`;
        setActiveWorkspace("results");
      } catch (error) {
        comparisonStatus.textContent = error.message;
      } finally {
        generateComparisonReportButton.disabled = false;
      }
    }

    function renderSources(sources) {
      if (!sources || sources.length === 0) {
        sourcesBox.textContent = "No sources found.";
        return;
      }

      sourcesBox.innerHTML = "";
      for (const source of sources) {
        const item = document.createElement("div");
        item.className = "source";

        const meta = document.createElement("div");
        meta.className = "source-meta";
        meta.textContent = `${source.source_file} · ${source.chunk_id}`;

        const preview = document.createElement("div");
        preview.className = "source-preview";
        preview.textContent = source.preview;

        item.appendChild(meta);
        item.appendChild(preview);
        sourcesBox.appendChild(item);
      }
    }

    async function sendMessage() {
      const message = messageInput.value.trim();
      if (!message) {
        statusText.textContent = "Please enter a question.";
        return;
      }

      sendButton.disabled = true;
      statusText.textContent = "Thinking...";
      feedbackStatus.textContent = "";
      userMessageBox.textContent = message;
      replyBox.textContent = "";
      sourcesBox.textContent = "";
      correctedReplyInput.value = "";

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({message, model_name: selectedModelName()})
        });

        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Request failed.");
        }

        replyBox.textContent = data.reply;
        renderSources(data.sources);
        lastUserMessage = message;
        lastAssistantReply = data.reply;
        statusText.textContent = "Done.";
      } catch (error) {
        replyBox.textContent = error.message;
        sourcesBox.textContent = "No sources found.";
        lastUserMessage = "";
        lastAssistantReply = "";
        statusText.textContent = "Error.";
      } finally {
        sendButton.disabled = false;
      }
    }

    async function runAgentMessage() {
      const message = messageInput.value.trim();
      if (!message) {
        statusText.textContent = "Please enter an agent task.";
        return;
      }

      runAgentButton.disabled = true;
      statusText.textContent = "Running agent...";
      userMessageBox.textContent = message;
      replyBox.textContent = "";
      sourcesBox.textContent = "";

      try {
        const response = await fetch("/agent/run", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({message})
        });
        const data = await response.json();
        if (!response.ok) {
          const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail, null, 2);
          throw new Error(detail || "Agent run failed.");
        }

        replyBox.textContent = `${data.reply}\n\n--- REPORT ---\n\n${data.report.report_markdown}`;
        renderSources([
          {
            source_file: "agent-orchestrator",
            chunk_id: data.report.report_id,
            preview: "Natural language task -> cohort -> simulation -> report"
          }
        ]);
        lastUserMessage = message;
        lastAssistantReply = data.reply;
        statusText.textContent = "Agent done.";
      } catch (error) {
        replyBox.textContent = error.message;
        sourcesBox.textContent = "No sources found.";
        statusText.textContent = "Agent error.";
      } finally {
        runAgentButton.disabled = false;
      }
    }

    async function saveFeedback() {
      const correctedReply = correctedReplyInput.value.trim();
      if (!correctedReply) {
        feedbackStatus.textContent = "Please enter a corrected answer before saving.";
        return;
      }

      if (!lastUserMessage || !lastAssistantReply) {
        feedbackStatus.textContent = "Please send a message before saving feedback.";
        return;
      }

      saveFeedbackButton.disabled = true;
      feedbackStatus.textContent = "Saving...";

      try {
        const response = await fetch("/feedback", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            user_message: lastUserMessage,
            assistant_reply: lastAssistantReply,
            corrected_reply: correctedReply
          })
        });

        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Failed to save feedback.");
        }

        feedbackStatus.textContent = "Feedback saved successfully.";
      } catch (error) {
        feedbackStatus.textContent = error.message;
      } finally {
        saveFeedbackButton.disabled = false;
      }
    }

    sendButton.addEventListener("click", sendMessage);
    appContextModelSelect.addEventListener("change", () => {
      try {
        window.localStorage.setItem(MODEL_STORAGE_KEY, selectedModelName());
      } catch (error) {
        // The selector still works for this page when browser storage is unavailable.
      }
      appContextModelSelect.title = `当前模型：${selectedModelName()}`;
    });
    for (const button of vhTabButtons) {
      button.addEventListener("click", () => setVirtualHumanTab(button.dataset.vhTab));
    }
    vhCohortSearch.addEventListener("input", () => renderVirtualHumanCohorts());
    vhCohortSelect.addEventListener("change", () => {
      vhProfileDetail.hidden = true;
      renderVirtualHumanProfiles();
    });
    vhActivateButton.addEventListener("click", activateVirtualHumans);
    vhNewSessionButton.addEventListener("click", () => startVirtualHumanInterview());
    vhEndSessionButton.addEventListener("click", endVirtualHumanInterview);
    vhSendQuestionButton.addEventListener("click", sendVirtualHumanQuestion);
    vhRunResearchButton.addEventListener("click", runVirtualHumanResearch);
    vhReconnectButton.addEventListener("click", reconnectVirtualHumanWorkspace);
    vhQualityRunButton.addEventListener("click", runConversationQuality);
    vhQualityRefreshButton.addEventListener("click", () => loadConversationQualityWorkspace());
    vhQualityRunSelect.addEventListener("change", () => {
      if (virtualHumanReviewActive) exitConversationQualityReview();
      if (vhQualityRunSelect.value) loadConversationQualityDetail(vhQualityRunSelect.value);
    });
    for (const [container, maximum, label] of [
      [vhQualityProfiles, 3, "虚拟人"],
      [vhQualityCases, 6, "标准场景"],
    ]) {
      container.addEventListener("change", (event) => {
        if (selectedConversationQualityValues(container).length > maximum) {
          event.target.checked = false;
          vhQualityStatus.textContent = `${label}最多选择 ${maximum} 个。`;
        }
      });
    }
    try {
      vhReviewReviewerInput.value = localStorage.getItem("syntheticPopulationHumanReviewer") || "";
    } catch (error) {
      // The reviewer can still enter a name when browser storage is unavailable.
    }
    vhReviewStartButton.addEventListener("click", startConversationQualityReview);
    vhReviewExitButton.addEventListener("click", exitConversationQualityReview);
    vhReviewPreviousButton.addEventListener("click", () => moveConversationQualityReview(-1));
    vhReviewSkipButton.addEventListener("click", () => moveConversationQualityReview(1));
    vhReviewSaveButton.addEventListener("click", saveConversationQualityReview);
    vhSelectAllProfilesButton.addEventListener("click", () => {
      const profiles = virtualHumansInSelectedCohort();
      const allSelected = profiles.every((profile) => selectedVirtualHumanProfileIds.has(profile.profile_id));
      selectedVirtualHumanProfileIds.clear();
      if (!allSelected) {
        for (const profile of profiles) {
          selectedVirtualHumanProfileIds.add(profile.profile_id);
        }
      }
      renderVirtualHumanProfiles();
    });
    vhProfileRoster.addEventListener("change", (event) => {
      const checkbox = event.target.closest(".vh-profile-select");
      if (!checkbox) return;
      const row = checkbox.closest("[data-profile-id]");
      if (!row) return;
      if (checkbox.checked) {
        if (selectedVirtualHumanProfileIds.size >= 12) {
          checkbox.checked = false;
          vhProfileStatus.textContent = "多人调研最多选择 12 个虚拟人。";
          return;
        }
        selectedVirtualHumanProfileIds.add(row.dataset.profileId);
      } else {
        selectedVirtualHumanProfileIds.delete(row.dataset.profileId);
      }
      updateVirtualHumanSelection();
    });
    vhProfileRoster.addEventListener("click", (event) => {
      const actionButton = event.target.closest("[data-vh-action]");
      if (!actionButton) return;
      const row = actionButton.closest("[data-profile-id]");
      if (!row) return;
      const profileId = row.dataset.profileId;
      if (actionButton.dataset.vhAction === "detail") openVirtualHumanDetail(profileId);
      if (actionButton.dataset.vhAction === "interview") startVirtualHumanInterview(profileId);
      if (actionButton.dataset.vhAction === "regenerate") regenerateVirtualHuman(profileId);
      if (actionButton.dataset.vhAction === "archive") archiveVirtualHuman(profileId);
    });
    vhProfileDetail.addEventListener("click", (event) => {
      if (event.target.closest("[data-vh-close-detail]")) vhProfileDetail.hidden = true;
    });
    vhSessionList.addEventListener("click", (event) => {
      const button = event.target.closest("[data-session-id]");
      if (button) openVirtualHumanSession(button.dataset.sessionId);
    });
    vhHistorySessions.addEventListener("click", (event) => {
      const deleteButton = event.target.closest("[data-delete-history-session-id]");
      if (deleteButton) {
        deleteVirtualHumanHistorySession(deleteButton.dataset.deleteHistorySessionId);
        return;
      }
      const button = event.target.closest("[data-history-session-id]");
      if (button) openVirtualHumanHistorySession(button.dataset.historySessionId);
    });
    vhHistoryResearch.addEventListener("click", (event) => {
      const deleteButton = event.target.closest("[data-delete-history-research-id]");
      if (deleteButton) {
        deleteVirtualHumanHistoryResearch(deleteButton.dataset.deleteHistoryResearchId);
        return;
      }
      const button = event.target.closest("[data-history-research-id]");
      if (button) openVirtualHumanHistoryResearch(button.dataset.historyResearchId);
    });
    runAgentButton.addEventListener("click", runAgentMessage);
    saveFeedbackButton.addEventListener("click", saveFeedback);
    runCohortButton.addEventListener("click", runCohortQuery);
    saveCohortButton.addEventListener("click", saveCurrentCohort);
    agentCohortButton.addEventListener("click", () => {
      if (savedCohortId) setActiveWorkspace("research-agent", {cohortId: savedCohortId});
    });
    interviewCohortButton.addEventListener("click", () => {
      if (!savedCohortId) return;
      vhProfileDetail.hidden = true;
      setVirtualHumanTab("profiles");
      setActiveWorkspace("virtual-humans", {cohortId: savedCohortId});
    });
    studyCohortButton.addEventListener("click", () => {
      if (!savedCohortId) return;
      pendingStudyCohortId = savedCohortId;
      setActiveWorkspace("studies");
    });
    saveComparisonCohortButton.addEventListener("click", addCurrentCohortToComparison);
    parseScenarioButton.addEventListener("click", parseScenario);
    saveScenarioDraftButton.addEventListener("click", () => saveScenario("draft"));
    confirmScenarioButton.addEventListener("click", () => saveScenario("confirmed"));
    newScenarioButton.addEventListener("click", startNewScenario);
    cloneScenarioButton.addEventListener("click", cloneActiveScenario);
    deleteScenarioButton.addEventListener("click", deleteActiveScenario);
    savedScenarioSelect.addEventListener("change", () => loadScenario(savedScenarioSelect.value));
    scenarioNameInput.addEventListener("input", markScenarioEditorDirty);
    scenarioInput.addEventListener("input", markScenarioEditorDirty);
    for (const field of Object.values(scenarioEditorFields)) {
      field.addEventListener("input", markScenarioEditorDirty);
      field.addEventListener("change", markScenarioEditorDirty);
    }
    runSimulationButton.addEventListener("click", runSimulation);
    runAgentSimulationButton.addEventListener("click", () => runLLMAgentSimulation());
    startContinuousButton.addEventListener(
      "click",
      () => runLLMAgentSimulation("start")
    );
    continueContinuousButton.addEventListener(
      "click",
      () => runLLMAgentSimulation("continue")
    );
    deleteContinuousButton.addEventListener(
      "click",
      deleteSelectedContinuousSimulation
    );
    continuousSimulationSelect.addEventListener(
      "change",
      showSelectedContinuousSimulation
    );
    for (const input of simulationModeInputs) {
      input.addEventListener("change", updateSimulationMode);
    }
    submitJourneyFeedbackButton.addEventListener("click", submitJourneyStageFeedback);
    previewMarketContextButton.addEventListener("click", previewMarketContext);
    syncWorldBankButton.addEventListener("click", syncWorldBank);
    importMarketDataButton.addEventListener("click", importMarketData);
    refreshEvidenceButton.addEventListener("click", loadEvidenceGovernance);
    registerEvidenceSourceButton.addEventListener("click", registerEvidenceSource);
    submitCalibrationCandidateButton.addEventListener("click", submitEvidenceCandidate);
    refreshModelBenchmarksButton.addEventListener("click", () => loadModelBenchmarks());
    runModelBenchmarkButton.addEventListener("click", runModelBenchmark);
    modelBenchmarkSuiteType.addEventListener("change", () => {
      updateModelBenchmarkSuite();
      renderModelBenchmarkSelectors();
    });
    modelBenchmarkRunSelect.addEventListener("change", () => {
      if (modelBenchmarkRunSelect.value) loadModelBenchmarkDetail(modelBenchmarkRunSelect.value);
    });
    for (const [container, maximum, label] of [
      [modelBenchmarkModels, 3, "模型"],
      [modelBenchmarkProfiles, 12, "虚拟人"]
    ]) {
      container.addEventListener("change", (event) => {
        if (selectedBenchmarkValues(container).length > maximum) {
          event.target.checked = false;
          modelBenchmarkStatus.textContent = `${label}最多选择 ${maximum} 个。`;
        }
      });
    }
    calibrationCandidateResults.addEventListener("click", (event) => {
      const button = event.target.closest("[data-evidence-review]");
      if (button) reviewEvidenceCandidate(button.dataset.candidateId, button.dataset.evidenceReview);
    });
    useMarketDataInput.addEventListener("change", () => {
      previewMarketContextButton.disabled = !useMarketDataInput.checked;
      if (!useMarketDataInput.checked) {
        marketContextPreview.innerHTML = "";
        marketContextStatus.textContent = "Real market data disabled.";
        lastMarketContext = null;
      } else {
        marketContextStatus.textContent = "";
      }
    });
    generateReportButton.addEventListener("click", generateReport);
    runComparisonButton.addEventListener("click", runComparison);
    runComparisonAgentsButton.addEventListener("click", runComparisonAgents);
    generateComparisonReportButton.addEventListener("click", generateComparisonReport);
    importEvaluationButton.addEventListener("click", importEvaluationData);
    importFindexChinaButton.addEventListener("click", () => importObservedSource("findex"));
    importCofinfadButton.addEventListener("click", () => importObservedSource("cofinfad"));
    downloadEvaluationTemplateButton.addEventListener("click", () => {
      window.location.href = "/evaluation-datasets/template.csv";
    });
    runEvaluationButton.addEventListener("click", runModelEvaluation);
    refreshStudiesButton.addEventListener("click", () => refreshStudyChoices());
    savedStudySelect.addEventListener("change", () => loadStudyDetail(savedStudySelect.value));
    studyTypeSelect.addEventListener("change", updateStudyTypeControls);
    previewStudyButton.addEventListener("click", previewStudy);
    saveStudyButton.addEventListener("click", saveStudyDraft);
    confirmStudyButton.addEventListener("click", () => studyAction("confirm"));
    runStudyButton.addEventListener("click", () => studyAction("runs"));
    reviseStudyButton.addEventListener("click", () => studyAction("revise"));
    exportStudyButton.addEventListener("click", () => {
      if (activeStudy) window.location.href = `/studies/${encodeURIComponent(activeStudy.study_id)}/export.json`;
    });
    exportStudyHtmlButton.addEventListener("click", () => {
      if (activeStudy) window.location.href = `/studies/${encodeURIComponent(activeStudy.study_id)}/report.html`;
    });
    linkStudyEvaluationButton.addEventListener("click", linkStudyEvaluation);
    studyEvaluationDatasetSelect.addEventListener("change", () => {
      linkStudyEvaluationButton.disabled = !activeStudy || !studyEvaluationDatasetSelect.value;
    });
    for (const [container, maximum, label] of [
      [studyCohortOptions, 6, "Cohort"],
      [studyScenarioOptions, 6, "Scenario version"],
      [studyModelOptions, 2, "LLM model"]
    ]) {
      container.addEventListener("change", (event) => {
        if (selectedStudyValues(container).length > maximum) {
          event.target.checked = false;
          studyStatus.textContent = `${label} 最多选择 ${maximum} 个。`;
        }
        if (container === studyScenarioOptions) updateStudyBaseline();
      });
    }
    evaluationDatasetSelect.addEventListener("change", () => {
      const selected = evaluationDatasets.find(
        (item) => item.dataset_id === evaluationDatasetSelect.value
      );
      if (selected) {
        evaluationSplitSelect.value = selected.default_split || "test";
        renderEvaluationDatasetSummary(selected);
      }
      evaluationResults.innerHTML = "";
      evaluationStatus.textContent = "";
      runEvaluationButton.disabled = !selected;
    });
    comparisonCohortList.addEventListener("change", (event) => {
      if (!event.target.matches('input[type="checkbox"]')) return;
      if (selectedComparisonCohortIds().length > 6) {
        event.target.checked = false;
        comparisonStatus.textContent = "A comparison supports at most 6 Cohorts.";
      } else {
        lastComparisonId = "";
        runComparisonAgentsButton.disabled = true;
        generateComparisonReportButton.disabled = true;
      }
    });
    comparisonCohortList.addEventListener("click", (event) => {
      const removeButton = event.target.closest(".remove-comparison-cohort");
      if (!removeButton) return;
      removeComparisonCohort(removeButton.dataset.cohortId, removeButton.dataset.cohortName);
    });
    submitCalibrationButton.addEventListener("click", submitCalibrationFeedback);
    clearCohortButton.addEventListener("click", clearCohortForm);
    inspectAgentButton.addEventListener("click", () => openAgentDetail(agentIdInput.value));
    agentIdInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        openAgentDetail(agentIdInput.value);
      }
    });
    document.addEventListener("click", (event) => {
      const analysisButton = event.target.closest(".analyze-continuous-button");
      if (analysisButton) {
        event.preventDefault();
        analyzeContinuousComparison(
          analysisButton.dataset.continuousId,
          analysisButton
        );
        return;
      }
      const agentLink = event.target.closest(".agent-link[data-agent-id]");
      if (!agentLink) {
        return;
      }
      event.preventDefault();
      openAgentDetail(agentLink.dataset.agentId, agentLink.dataset.simulationId || "");
    });
    cohortFields.province.addEventListener("change", handleProvinceChange);
    cohortFields.city.addEventListener("change", handleCityChange);
    for (const field of Object.values(cohortFields)) {
      field.addEventListener("input", markCohortDirty);
      field.addEventListener("change", markCohortDirty);
    }
    for (const [traitName, controls] of Object.entries(traitControls)) {
      controls.preset.addEventListener("change", () => {
        applyTraitPreset(traitName);
        markCohortDirty();
      });
      for (const field of [controls.minimum, controls.maximum]) {
        field.addEventListener("input", () => {
          if (!enforceTraitInputRange(traitName, field)) {
            return;
          }
          controls.preset.value = "custom";
          markCohortDirty();
        });
        field.addEventListener("change", markCohortDirty);
      }
    }
    cohortNameInput.addEventListener("input", updateAppContext);
    scenarioInput.addEventListener("input", updateAppContext);
    savedScenarioSelect.addEventListener("change", updateAppContext);
    marketAsOfInput.value = new Date().toISOString().slice(0, 10);
    continuousAsOfInput.value = new Date().toISOString().slice(0, 10);
    worldBankEndYear.value = new Date().getFullYear();
    updateAppContext();
    updateModelBenchmarkSuite();
    loadOllamaModels();
    updateSimulationMode();
    loadCohortOptions();
    loadTraitCalibration();
    loadEvidenceGovernance();
    loadModelBenchmarks();
    loadComparisonCohorts();
    loadMarketData();
    loadEvaluationDatasets();
    loadStudies();
    loadSavedScenarios();
    loadContinuousSimulations();
    loadVirtualHumanCohorts();
    loadVirtualHumanProfiles();
    loadVirtualHumanSessions();
    loadVirtualHumanResearchRuns();
  </script>
  <script src="/research-agent/ui.js" defer></script>
</body>
</html>
"""


class ChatRequest(BaseModel):
    message: str
    model_name: str = MODEL_NAME


class Source(BaseModel):
    chunk_id: str
    source_file: str
    preview: str


class ChatResponse(BaseModel):
    reply: str
    sources: list[Source]


class FeedbackRequest(BaseModel):
    user_message: str
    assistant_reply: str
    corrected_reply: str


class FeedbackResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, str]


class PopulationSummaryResponse(BaseModel):
    population_cells: int
    synthetic_agents: int
    total_agent_weight: float
    raw_multi_layer_agent_weight: float = 0.0
    population_base_version_id: str | None = None
    years: list[int]


class TraitBounds(BaseModel):
    gte: float | None = Field(default=None, ge=0.0, le=1.0)
    lte: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_range(self) -> "TraitBounds":
        if self.gte is not None and self.lte is not None and self.gte > self.lte:
            raise ValueError("trait minimum cannot exceed maximum")
        return self


class CohortQueryRequest(BaseModel):
    country: str | None = None
    region_level: str | None = None
    province: str | None = None
    city: str | None = None
    county: str | None = None
    year: int | None = 2020
    age_group: str | None = None
    gender: str | None = None
    urban_rural: str | None = None
    education_level: str | None = None
    income_band: str | None = None
    version: str | None = None
    min_weight: float | None = None
    tags: list[str] = Field(default_factory=list)
    traits: dict[str, TraitBounds] = Field(default_factory=dict)
    limit: int = 20


class CohortQueryResponse(BaseModel):
    matched_agents: int
    retained_parent_agents: int = 0
    available_behavioral_personas: int = 0
    total_weight: float
    average_traits: dict[str, float]
    confidence_summary: dict[str, Any]
    trait_sources: list[dict[str, Any]]
    trait_calibration: dict[str, Any] = Field(default_factory=dict)
    population_basis: dict[str, Any] = Field(default_factory=dict)
    region_adjustments: list[dict[str, Any]]
    city_tier_adjustments: list[dict[str, Any]]
    distributions: dict[str, list[dict[str, Any]]]
    top_tags: list[dict[str, Any]]
    sample_agents: list[dict[str, Any]]
    sampling_candidates: list[dict[str, Any]] = Field(default_factory=list)
    sampling_summary: dict[str, Any] = Field(default_factory=dict)
    applied_filters: dict[str, Any]
    requested_filters: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any]


class CohortOptionsResponse(BaseModel):
    years: list[int]
    region_levels: list[str]
    provinces: list[str]
    cities: list[str]
    counties: list[str]
    age_groups: list[str]
    genders: list[str]
    urban_rural: list[str]
    education_levels: list[str]
    income_bands: list[str]
    traits: list[str]
    trait_standards: dict[str, Any]


class LocationOptionsResponse(BaseModel):
    selected_province: str | None = None
    selected_city: str | None = None
    provinces: list[str]
    cities: list[str]
    counties: list[str]


class CohortSaveRequest(BaseModel):
    name: str
    description: str | None = ""
    filters: CohortQueryRequest
    result: dict[str, Any] = Field(default_factory=dict)
    add_to_comparison: bool = False


class CohortRecordResponse(BaseModel):
    cohort_id: str
    name: str
    description: str | None
    filters: dict[str, Any]
    matched_agents: int
    total_weight: float
    in_comparison_pool: bool = False
    comparison_added_at: str | None = None
    created_at: str
    result: dict[str, Any] | None = None


class ScenarioParseRequest(BaseModel):
    raw_text: str = Field(min_length=1, max_length=20_000)
    use_llm: bool = True
    model_name: str = MODEL_NAME


class ScenarioWriteRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    raw_text: str = Field(min_length=1, max_length=20_000)
    definition: dict[str, Any]
    status: str = "draft"
    parser_source: str = "human_edit"
    parser_model: str | None = None

    @model_validator(mode="after")
    def validate_status(self) -> "ScenarioWriteRequest":
        if self.status not in {"draft", "confirmed"}:
            raise ValueError("status must be draft or confirmed")
        return self


class ScenarioCloneRequest(BaseModel):
    name: str | None = Field(default=None, max_length=160)


@dataclass(frozen=True)
class StudySimulationInputs:
    cohort: dict[str, Any]
    scenario: dict[str, Any]
    sample: dict[str, Any] | None
    task_id: str = ""
    continuous: dict[str, Any] | None = None


class SimulationRequestBase(BaseModel):
    _study_inputs: StudySimulationInputs | None = PrivateAttr(default=None)


class SimulationRunRequest(SimulationRequestBase):
    cohort_id: str
    scenario: str | None = None
    scenario_id: str | None = None
    scenario_version_id: str | None = None
    market_as_of: str | None = None
    market_snapshot_ids: list[str] = Field(default_factory=list, max_length=100)
    use_market_data: bool = True
    model_version: str = "v1_trait_rules"

    @model_validator(mode="after")
    def validate_scenario_input(self) -> "SimulationRunRequest":
        if not self.scenario_id and not str(self.scenario or "").strip():
            raise ValueError("scenario or scenario_id is required")
        return self


class SimulationRunResponse(BaseModel):
    simulation_id: str
    created_at: str
    cohort_id: str
    cohort_name: str
    scenario: str
    scenario_id: str | None = None
    scenario_version_id: str | None = None
    scenario_name: str | None = None
    scenario_definition: dict[str, Any] | None = None
    market_context_id: str | None = None
    market_context: dict[str, Any] = Field(default_factory=dict)
    model_version: str
    matched_agents: int
    total_weight: float
    acceptance_score: float
    adoption_probability: float
    estimated_adopters: float
    estimated_resistant: float
    risk_flags: list[str]
    counterfactual_benchmark: dict[str, Any]
    scenario_profile: dict[str, Any]
    baseline_profile: dict[str, Any]
    confidence_summary: dict[str, Any]
    key_drivers: list[str]
    explanation_tree: dict[str, Any]
    factor_graph: dict[str, Any]
    behavior_journey: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, Any]


class LLMAgentSimulationRequest(SimulationRequestBase):
    cohort_id: str
    scenario: str | None = None
    scenario_id: str | None = None
    scenario_version_id: str | None = None
    market_as_of: str | None = None
    market_snapshot_ids: list[str] = Field(default_factory=list, max_length=100)
    use_market_data: bool = True
    sample_size: int = Field(default=6, ge=1, le=12)
    stability_repeats: int = Field(default=2, ge=1, le=5)
    model_name: str = MODEL_NAME

    @model_validator(mode="after")
    def validate_scenario_input(self) -> "LLMAgentSimulationRequest":
        if not self.scenario_id and not str(self.scenario or "").strip():
            raise ValueError("scenario or scenario_id is required")
        return self


class JourneyRunRequest(SimulationRunRequest):
    target_stage: str | None = None

    @model_validator(mode="after")
    def validate_target_stage(self) -> "JourneyRunRequest":
        if self.target_stage is not None and self.target_stage not in {
            *CORE_STAGES,
            "adoption",
        }:
            raise ValueError("target_stage is unsupported")
        return self


class JourneyAgentSimulationRequest(LLMAgentSimulationRequest):
    target_stage: str | None = None
    continuous_action: str = "stateless"
    continuous_simulation_id: str | None = None
    continuous_name: str | None = Field(default=None, max_length=160)
    simulation_as_of: str | None = None
    step_months: int = Field(default=1, ge=0, le=120)

    @model_validator(mode="after")
    def validate_target_stage(self) -> "JourneyAgentSimulationRequest":
        if self.target_stage is not None and self.target_stage not in {
            *CORE_STAGES,
            "adoption",
        }:
            raise ValueError("target_stage is unsupported")
        if self.continuous_action not in {"stateless", "start", "continue"}:
            raise ValueError("continuous_action is unsupported")
        if self.continuous_action == "start":
            if not str(self.continuous_name or "").strip():
                raise ValueError("continuous_name is required when starting")
            if not self.simulation_as_of:
                raise ValueError("simulation_as_of is required when starting")
            if self.continuous_simulation_id:
                raise ValueError(
                    "continuous_simulation_id is not allowed when starting"
                )
        if self.continuous_action == "continue":
            if not self.continuous_simulation_id:
                raise ValueError(
                    "continuous_simulation_id is required when continuing"
                )
            if not self.simulation_as_of:
                raise ValueError("simulation_as_of is required when continuing")
        return self


class StudyScenarioRef(BaseModel):
    scenario_id: str = Field(min_length=1, max_length=120)
    scenario_version_id: str = Field(min_length=1, max_length=120)


class StudyProtocolRequest(BaseModel):
    study_type: Literal[
        "synthetic_exploratory", "observed_validation_protocol"
    ] = "synthetic_exploratory"
    research_question: str = Field(min_length=1, max_length=4_000)
    hypothesis: str = Field(default="", max_length=4_000)
    outcome_stage: Literal[
        "adoption",
        "awareness",
        "consideration",
        "trial",
        "purchase",
        "renewal",
        "retention",
        "churn",
    ] = "adoption"
    primary_metric: str = Field(
        default="weighted_adoption_probability", min_length=1, max_length=160
    )
    cohort_ids: list[str] = Field(min_length=1, max_length=6)
    scenario_refs: list[StudyScenarioRef] = Field(min_length=1, max_length=6)
    model_types: list[Literal["rule", "llm", "hybrid"]] = Field(
        default_factory=lambda: ["rule"], max_length=3
    )
    model_names: list[str] = Field(default_factory=list, max_length=2)
    sample_size: int = Field(default=6, ge=1, le=12)
    repeats: int = Field(default=1, ge=1, le=3)
    random_seed: str = Field(default="study-seed-v1", min_length=1, max_length=160)
    observed_start: str | None = Field(default=None, max_length=40)
    observed_end: str | None = Field(default=None, max_length=40)
    notes: str = Field(default="", max_length=4_000)

    @model_validator(mode="after")
    def validate_unique_selections(self) -> "StudyProtocolRequest":
        if len(set(self.cohort_ids)) != len(self.cohort_ids):
            raise ValueError("cohort_ids must be unique")
        scenario_keys = {
            (item.scenario_id, item.scenario_version_id)
            for item in self.scenario_refs
        }
        if len(scenario_keys) != len(self.scenario_refs):
            raise ValueError("scenario_refs must be unique")
        if len(set(self.model_types)) != len(self.model_types):
            raise ValueError("model_types must be unique")
        if len(set(self.model_names)) != len(self.model_names):
            raise ValueError("model_names must be unique")
        return self


class StudyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4_000)
    project_id: str = Field(default="default", min_length=1, max_length=120)
    protocol: StudyProtocolRequest


class StudyDraftUpdateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4_000)
    protocol: StudyProtocolRequest


class StudyEvaluationLinkRequest(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=160)
    evaluation_run_id: str | None = Field(default=None, max_length=160)
    note: str = Field(default="", max_length=4_000)


class JourneyStageFeedbackRequest(BaseModel):
    stage: str
    denominator_count: float = Field(gt=0)
    observed_count: float = Field(ge=0)
    source_name: str = Field(min_length=1, max_length=240)
    notes: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def validate_stage_feedback(self) -> "JourneyStageFeedbackRequest":
        if self.stage not in {*CORE_STAGES, "churn"}:
            raise ValueError("stage is unsupported")
        if self.observed_count > self.denominator_count:
            raise ValueError(
                "observed_count cannot exceed denominator_count"
            )
        return self


class MarketSourceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    provider: str = Field(min_length=1, max_length=160)
    source_type: str = "file"
    base_uri: str = Field(min_length=1, max_length=1000)
    license_name: str = Field(min_length=1, max_length=300)
    license_uri: str = Field(min_length=1, max_length=1000)
    commercial_use_status: str = "review_required"
    attribution: str = Field(min_length=1, max_length=500)
    geography_coverage: str = Field(min_length=1, max_length=160)
    update_frequency: str = Field(min_length=1, max_length=160)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MarketIndicatorCreateRequest(BaseModel):
    source_id: str = Field(min_length=1)
    external_code: str = Field(min_length=1, max_length=160)
    name: str = Field(min_length=1, max_length=240)
    description: str = Field(min_length=1, max_length=2000)
    unit: str = Field(min_length=1, max_length=80)
    value_type: str = Field(min_length=1, max_length=80)
    lower_bound: float | None = None
    upper_bound: float | None = None
    max_age_days: int = Field(default=365, ge=1, le=3650)
    use_in_simulation: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class MarketSnapshotImportRequest(BaseModel):
    source_id: str = Field(min_length=1)
    file_name: str = Field(default="market-data.json", min_length=1, max_length=240)
    content: str | None = None
    records: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_payload(self) -> "MarketSnapshotImportRequest":
        if (self.content is None or not self.content.strip()) and not self.records:
            raise ValueError("content or records is required")
        if self.content is not None and len(self.content.encode("utf-8")) > 10 * 1024 * 1024:
            raise ValueError("market data file must be 10MB or smaller")
        if self.records is not None and len(self.records) > 10_000:
            raise ValueError("market data import supports at most 10,000 records")
        return self


class WorldBankSyncRequest(BaseModel):
    start_year: int = Field(default=2018, ge=1960, le=2100)
    end_year: int = Field(default_factory=lambda: datetime.now(timezone.utc).year, ge=1960, le=2100)

    @model_validator(mode="after")
    def validate_years(self) -> "WorldBankSyncRequest":
        if self.start_year > self.end_year:
            raise ValueError("start_year cannot exceed end_year")
        if self.end_year - self.start_year > 30:
            raise ValueError("World Bank sync is limited to 31 years per request")
        return self


class MarketContextPreviewRequest(BaseModel):
    cohort_id: str | None = None
    scenario: str | None = None
    scenario_id: str | None = None
    scenario_version_id: str | None = None
    market_as_of: str | None = None
    market_snapshot_ids: list[str] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def validate_scenario(self) -> "MarketContextPreviewRequest":
        if not self.scenario_id and not str(self.scenario or "").strip():
            raise ValueError("scenario or scenario_id is required")
        return self


class CohortComparisonRunRequest(BaseModel):
    name: str = "Cohort comparison"
    cohort_ids: list[str] = Field(min_length=2, max_length=6)
    scenario: str
    model_version: str = "v1_trait_rules"

    @model_validator(mode="after")
    def validate_cohorts(self) -> "CohortComparisonRunRequest":
        clean_ids = [value.strip() for value in self.cohort_ids if value.strip()]
        if len(clean_ids) != len(self.cohort_ids):
            raise ValueError("cohort IDs cannot be empty")
        if len(set(clean_ids)) != len(clean_ids):
            raise ValueError("selected Cohorts must be unique")
        self.cohort_ids = clean_ids
        return self


class CohortComparisonAgentRequest(BaseModel):
    sample_size: int = Field(default=6, ge=1, le=12)
    stability_repeats: int = Field(default=2, ge=1, le=5)
    model_name: str = MODEL_NAME


class CohortComparisonReportRequest(BaseModel):
    title: str | None = None


class ReportGenerateRequest(BaseModel):
    simulation_id: str
    title: str | None = None


class ReportResponse(BaseModel):
    report_id: str
    simulation_id: str
    cohort_id: str
    title: str
    report_markdown: str | None = None
    created_at: str


class CalibrationFeedbackRequest(BaseModel):
    simulation_id: str
    actual_adoption_rate: float
    observed_flags: list[str] = Field(default_factory=list)
    notes: str | None = ""


class BaselineObservationRequest(BaseModel):
    product_category: str = Field(min_length=1, max_length=80)
    behavior_stage: str = "adoption"
    successes: float = Field(ge=0)
    trials: float = Field(gt=0)
    source_name: str = Field(min_length=1, max_length=240)
    source_uri: str | None = Field(default=None, max_length=1000)
    license: str | None = Field(default=None, max_length=500)
    observed_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_observation(self) -> "BaselineObservationRequest":
        if self.behavior_stage not in {"adoption", *CORE_STAGES, "churn"}:
            raise ValueError("behavior_stage is unsupported")
        if self.successes > self.trials:
            raise ValueError("successes cannot exceed trials")
        return self


class EvidenceSourceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=240)
    provider: str = Field(min_length=1, max_length=240)
    source_uri: str | None = Field(default=None, max_length=1000)
    license: str | None = Field(default=None, max_length=1000)
    source_version: str | None = Field(default=None, max_length=160)
    geography: str | None = Field(default=None, max_length=240)
    methodology: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(default=0.5, ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalibrationCandidateRequest(BaseModel):
    evidence_source_id: str = Field(min_length=1)
    product_category: str = Field(min_length=1, max_length=80)
    behavior_stage: str = "adoption"
    successes: float = Field(ge=0)
    trials: float = Field(gt=0)
    submitted_by: str = Field(min_length=1, max_length=240)
    simulation_id: str | None = None
    cohort_id: str | None = None
    observed_start: str | None = None
    observed_end: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    as_draft: bool = False

    @model_validator(mode="after")
    def validate_candidate(self) -> "CalibrationCandidateRequest":
        if self.behavior_stage not in {"adoption", *CORE_STAGES, "churn"}:
            raise ValueError("behavior_stage is unsupported")
        if self.successes > self.trials:
            raise ValueError("successes cannot exceed trials")
        if self.observed_start and self.observed_end and self.observed_end < self.observed_start:
            raise ValueError("observed_end cannot be earlier than observed_start")
        return self


class CalibrationReviewRequest(BaseModel):
    action: str
    reviewed_by: str = Field(min_length=1, max_length=240)
    review_note: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def validate_action(self) -> "CalibrationReviewRequest":
        if self.action not in {"accept", "reject"}:
            raise ValueError("action must be accept or reject")
        return self


class CalibrationFeedbackResponse(BaseModel):
    feedback_id: str
    simulation_id: str
    cohort_id: str
    predicted_adoption_rate: float
    actual_adoption_rate: float
    prediction_error: float
    prediction_source: str = "rule_calibrated"
    observed_flags: list[str]
    notes: str | None
    recommendation: dict[str, Any]
    calibration_version: dict[str, Any] | None = None
    created_at: str


class EvaluationDatasetImportRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = ""
    source_name: str = Field(min_length=1, max_length=240)
    source_uri: str = ""
    license: str = ""
    is_synthetic_demo: bool = False
    default_split: str = "test"
    default_source_confidence: float = Field(default=0.5, ge=0, le=1)
    file_name: str = "evaluation-data.json"
    content: str | None = None
    records: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_import_payload(self) -> "EvaluationDatasetImportRequest":
        if self.default_split not in {"train", "calibration", "test"}:
            raise ValueError("default_split must be train, calibration, or test")
        if (self.content is None or not self.content.strip()) and not self.records:
            raise ValueError("content or records is required")
        if self.content is not None and len(self.content.encode("utf-8")) > 10 * 1024 * 1024:
            raise ValueError("evaluation file content must be 10MB or smaller")
        if self.records is not None and len(self.records) > 10_000:
            raise ValueError("an evaluation import supports at most 10,000 records")
        return self


class EvaluationRunRequest(BaseModel):
    dataset_id: str = Field(min_length=1)
    split: str = "test"
    model_types: list[str] = Field(
        default_factory=lambda: ["rule", "llm", "hybrid"]
    )
    segment_fields: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SEGMENT_FIELDS)
    )

    @model_validator(mode="after")
    def validate_evaluation_config(self) -> "EvaluationRunRequest":
        if self.split not in {"train", "calibration", "test", "all"}:
            raise ValueError("split must be train, calibration, test, or all")
        self.model_types = list(dict.fromkeys(self.model_types))
        if not self.model_types or any(
            model not in {"rule", "llm", "hybrid"} for model in self.model_types
        ):
            raise ValueError("model_types must contain rule, llm, or hybrid")
        self.segment_fields = list(dict.fromkeys(self.segment_fields))
        invalid_segments = set(self.segment_fields) - set(DEFAULT_SEGMENT_FIELDS)
        if invalid_segments:
            raise ValueError(
                f"unsupported segment fields: {', '.join(sorted(invalid_segments))}"
            )
        return self


class AgentRunRequest(BaseModel):
    message: str


class VirtualHumanActivationRequest(BaseModel):
    cohort_id: str = Field(min_length=1, max_length=120)
    count: int = Field(default=6, ge=1, le=12)
    project_id: str = Field(default=DEFAULT_PROJECT_ID, min_length=1, max_length=120)
    activation_nonce: str = Field(default="default", max_length=120)


class VirtualHumanProfileRegenerateRequest(BaseModel):
    use_llm: bool = True
    model_name: str = MODEL_NAME


class VirtualHumanSessionRequest(BaseModel):
    profile_id: str = Field(min_length=1, max_length=120)
    title: str = Field(default="虚拟人访谈", max_length=160)
    scenario_id: str | None = Field(default=None, max_length=120)
    project_id: str = Field(default=DEFAULT_PROJECT_ID, min_length=1, max_length=120)
    model_name: str = MODEL_NAME


class VirtualHumanTurnRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    scenario: str | None = Field(default=None, max_length=20_000)
    model_name: str = MODEL_NAME


class VirtualHumanGroupResearchRequest(BaseModel):
    profile_ids: list[str] = Field(min_length=2, max_length=12)
    question: str = Field(min_length=1, max_length=10_000)
    name: str = Field(default="虚拟人群体调研", max_length=160)
    scenario: str | None = Field(default=None, max_length=20_000)
    project_id: str = Field(default=DEFAULT_PROJECT_ID, min_length=1, max_length=120)
    model_name: str = MODEL_NAME

    @model_validator(mode="after")
    def validate_profiles(self) -> "VirtualHumanGroupResearchRequest":
        if len(set(self.profile_ids)) != len(self.profile_ids):
            raise ValueError("profile_ids must be unique")
        return self


class ConversationQualityRunRequest(BaseModel):
    name: str = Field(default="虚拟人对话真实性评测", max_length=160)
    model_name: str = MODEL_NAME
    profile_ids: list[str] = Field(min_length=1, max_length=3)
    case_ids: list[str] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def validate_quality_selection(self) -> "ConversationQualityRunRequest":
        if len(set(self.profile_ids)) != len(self.profile_ids):
            raise ValueError("profile_ids must be unique")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("case_ids must be unique")
        return self


class ConversationQualityRatingRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=120)
    naturalness: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    consistency: int = Field(ge=1, le=5)
    credibility: int = Field(ge=1, le=5)
    note: str = Field(default="", max_length=1000)
    issue_tags: list[str] = Field(default_factory=list, max_length=8)


class ModelBenchmarkCaseRequest(BaseModel):
    case_id: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1, max_length=120)
    category: str = Field(default="custom", max_length=80)
    question: str = Field(min_length=1, max_length=10_000)
    scenario: str = Field(min_length=1, max_length=20_000)


class ModelBenchmarkRunRequest(BaseModel):
    name: str = Field(default="Local model comparison", max_length=160)
    suite_type: Literal["custom", "quick"] = "custom"
    question: str = Field(default="", max_length=10_000)
    scenario: str = Field(default="", max_length=20_000)
    cases: list[ModelBenchmarkCaseRequest] = Field(default_factory=list, max_length=6)
    model_names: list[str] = Field(min_length=2, max_length=3)
    profile_ids: list[str] = Field(min_length=1, max_length=12)
    repeats: int = Field(default=3, ge=1, le=3)

    @model_validator(mode="after")
    def validate_benchmark_selection(self) -> "ModelBenchmarkRunRequest":
        if len(set(self.model_names)) != len(self.model_names):
            raise ValueError("model_names must be unique")
        if len(set(self.profile_ids)) != len(self.profile_ids):
            raise ValueError("profile_ids must be unique")
        if self.suite_type == "quick":
            if not 6 <= len(self.profile_ids) <= 12:
                raise ValueError("quick validation requires 6-12 profiles")
            if self.repeats != 3:
                raise ValueError("quick validation requires 3 repeats")
        elif not self.cases and (not self.question.strip() or not self.scenario.strip()):
            raise ValueError("custom benchmark requires a question and scenario")
        return self


class AgentRunResponse(BaseModel):
    intent: str
    filters: dict[str, Any]
    scenario: str
    cohort: dict[str, Any]
    simulation: dict[str, Any]
    report: dict[str, Any]
    reply: str


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    # Serve a simple browser chat page without a frontend framework.
    return HOME_HTML


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


async def check_ollama_and_model() -> dict[str, str]:
    # Check whether Ollama is reachable and whether the required model exists.
    checks = {
        "ollama": "failed: cannot connect to Ollama",
        "model": f"failed: model {MODEL_NAME} not found",
    }

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(OLLAMA_TAGS_URL)
            response.raise_for_status()
    except httpx.RequestError:
        return checks
    except httpx.HTTPStatusError as exc:
        checks["ollama"] = f"failed: Ollama returned HTTP {exc.response.status_code}"
        return checks

    checks["ollama"] = "ok"
    data = response.json()
    models = data.get("models", [])
    model_names = {model.get("name") for model in models}

    if MODEL_NAME in model_names:
        checks["model"] = "ok"

    return checks


async def fetch_ollama_models() -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        response = await client.get(OLLAMA_TAGS_URL)
        response.raise_for_status()
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in response.json().get("models", []):
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        models.append(
            {
                "name": name,
                "size": int(item.get("size") or 0),
                "modified_at": item.get("modified_at"),
                "family": (item.get("details") or {}).get("family"),
            }
        )
    return sorted(models, key=lambda item: item["name"].lower())


@app.get("/ollama/models")
async def ollama_models() -> dict[str, Any]:
    try:
        models = await fetch_ollama_models()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail="无法读取本地 Ollama 模型，请确认 Ollama 已启动。",
        ) from exc
    return {
        "default_model": MODEL_NAME,
        "models": models,
        "default_model_available": any(
            item["name"] == MODEL_NAME for item in models
        ),
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    # Return a simple project health report for debugging.
    checks = {
        "app": "ok",
        "docs_folder": "ok" if DOCS_DIR.exists() else "failed: docs folder not found",
        "index_file": "ok" if INDEX_FILE.exists() else "failed: index file not found",
        "population_database": "ok"
        if DATABASE_FILE.exists()
        else "warning: population database not found",
        "logs_folder": "ok" if LOGS_DIR.exists() else "failed: logs folder not found",
        "train_data_folder": "ok"
        if TRAIN_DATA_DIR.exists()
        else "failed: train_data folder not found",
    }

    checks.update(await check_ollama_and_model())
    status = "ok" if all(value == "ok" for value in checks.values()) else "warning"

    return HealthResponse(status=status, checks=checks)


@app.get("/population/summary", response_model=PopulationSummaryResponse)
async def population_summary() -> PopulationSummaryResponse:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        summary = get_database_summary(connection)
    finally:
        connection.close()

    return PopulationSummaryResponse(**summary)


@app.get("/cohorts/options", response_model=CohortOptionsResponse)
async def cohort_options() -> CohortOptionsResponse:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        options = get_cohort_options(connection)
    finally:
        connection.close()

    return CohortOptionsResponse(**options)


@app.get("/cohorts/location-options", response_model=LocationOptionsResponse)
async def cohort_location_options(
    province: str | None = None,
    city: str | None = None,
) -> LocationOptionsResponse:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    if city and not province:
        raise HTTPException(status_code=400, detail="选择城市前必须先选择省份。")
    connection = get_connection()
    init_database(connection)
    try:
        options = get_location_options(connection, province=province, city=city)
    finally:
        connection.close()
    if province and province not in options["provinces"]:
        raise HTTPException(status_code=400, detail="省份不在当前人口数据库中。")
    if city and city not in options["cities"]:
        raise HTTPException(status_code=400, detail="城市不属于所选省份。")
    return LocationOptionsResponse(**options)


@app.post("/cohorts/query", response_model=CohortQueryResponse)
async def cohort_query(request: CohortQueryRequest) -> CohortQueryResponse:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    filters = request.model_dump()
    filters["traits"] = {
        trait_name: bounds.model_dump()
        for trait_name, bounds in request.traits.items()
    }
    connection = get_connection()
    init_database(connection)
    try:
        result = query_cohort(connection, filters)
    finally:
        connection.close()

    return CohortQueryResponse(**result)


@app.get("/traits/sources")
async def trait_sources() -> list[dict[str, Any]]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        sources = get_trait_sources(connection)
    finally:
        connection.close()

    return sources


@app.get("/traits/calibration")
async def trait_calibration() -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        overview = get_trait_calibration_overview(connection)
    finally:
        connection.close()
    return overview


@app.get("/regions/adjustments")
async def region_adjustments() -> list[dict[str, Any]]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        adjustments = get_region_adjustments(connection)
    finally:
        connection.close()

    return adjustments


@app.get("/cities/adjustments")
async def city_adjustments() -> list[dict[str, Any]]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        adjustments = get_city_tier_adjustments(connection)
    finally:
        connection.close()

    return adjustments


@app.post("/cohorts/save", response_model=CohortRecordResponse)
async def cohort_save(request: CohortSaveRequest) -> CohortRecordResponse:
    if not request.name.strip():
        raise HTTPException(status_code=400, detail="cohort name 不能为空。")
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    filters = request.filters.model_dump()
    filters["traits"] = {
        trait_name: bounds.model_dump()
        for trait_name, bounds in request.filters.traits.items()
    }
    connection = get_connection()
    init_database(connection)
    try:
        result = query_cohort(connection, filters)
        if result["matched_agents"] <= 0:
            raise HTTPException(status_code=400, detail="不能保存空 cohort，请先放宽筛选条件。")
        record = save_cohort(
            connection,
            request.name.strip(),
            request.description or "",
            filters,
            result,
            add_to_comparison=request.add_to_comparison,
        )
    finally:
        connection.close()

    return CohortRecordResponse(**record)


@app.get("/cohorts", response_model=list[CohortRecordResponse])
async def cohorts(
    limit: int = 25,
    search: str | None = None,
) -> list[CohortRecordResponse]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        records = list_cohorts(
            connection,
            limit=min(max(limit, 1), 500),
            search=search,
        )
    finally:
        connection.close()

    return [CohortRecordResponse(**record) for record in records]


@app.get("/comparison-cohorts", response_model=list[CohortRecordResponse])
async def comparison_cohorts() -> list[CohortRecordResponse]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="Population database does not exist.")
    connection = get_connection()
    init_database(connection)
    try:
        records = list_comparison_cohorts(connection)
    finally:
        connection.close()
    return [CohortRecordResponse(**record) for record in records]


@app.post("/comparison-cohorts/{cohort_id}", response_model=CohortRecordResponse)
async def comparison_cohort_add(cohort_id: str) -> CohortRecordResponse:
    connection = get_connection()
    init_database(connection)
    try:
        if not add_cohort_to_comparison(connection, cohort_id):
            raise HTTPException(status_code=404, detail="Cohort does not exist.")
        cohort = get_cohort(connection, cohort_id)
    finally:
        connection.close()
    if cohort is None:
        raise HTTPException(status_code=404, detail="Cohort does not exist.")
    return CohortRecordResponse(**cohort)


@app.delete("/comparison-cohorts/{cohort_id}")
async def comparison_cohort_remove(cohort_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        cohort = get_cohort(connection, cohort_id)
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort does not exist.")
        removed = remove_cohort_from_comparison(connection, cohort_id)
    finally:
        connection.close()
    if not removed:
        raise HTTPException(status_code=404, detail="Cohort is not in the Comparison pool.")
    return {
        "cohort_id": cohort_id,
        "removed_from_comparison": True,
        "history_preserved": True,
    }


@app.get("/virtual-humans/profiles")
async def virtual_human_profiles(
    project_id: str = DEFAULT_PROJECT_ID,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_profiles(
            connection,
            project_id=project_id,
            include_archived=include_archived,
        )
    finally:
        connection.close()


@app.post("/virtual-humans/activate")
async def virtual_human_activate(
    request: VirtualHumanActivationRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        cohort = get_cohort(connection, request.cohort_id)
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort does not exist.")
        cohort = ensure_cohort_sampling_pool(connection, cohort)
        active = list_profiles(connection, project_id=request.project_id)
        if len(active) + request.count > 12:
            raise HTTPException(
                status_code=422,
                detail=f"最多激活 12 个虚拟人；当前已有 {len(active)} 个。",
            )
        active_persona_ids = {profile["persona_id"] for profile in active}
        selected: list[dict[str, Any]] = []
        seen_persona_ids = set(active_persona_ids)
        for attempt in range(8):
            seed = (
                f"stage9:{request.project_id}:{request.cohort_id}:"
                f"{request.activation_nonce}:{attempt}"
            )
            candidates = select_representative_agents(cohort, 12, seed=seed)
            for candidate in candidates:
                if candidate["agent_id"] in seen_persona_ids:
                    continue
                selected.append(candidate)
                seen_persona_ids.add(candidate["agent_id"])
                if len(selected) >= request.count:
                    break
            if len(selected) >= request.count:
                break
        if len(selected) < request.count:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"当前 Cohort 只能再提供 {len(selected)} 个不同虚拟人；"
                    "请扩大 Cohort 或减少激活数量。"
                ),
            )
        activated = activate_profiles(
            connection,
            cohort_id=request.cohort_id,
            agents=selected,
            project_id=request.project_id,
        )
        return {
            "activated": activated,
            "active_profiles": list_profiles(
                connection,
                project_id=request.project_id,
            ),
            "requested_count": request.count,
            "activated_count": len(activated),
            "cohort_id": request.cohort_id,
            "scientific_status": "synthetic_research_participants",
        }
    finally:
        connection.close()


@app.get("/virtual-humans/profiles/{profile_id}")
async def virtual_human_profile_detail(profile_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        profile = get_profile(connection, profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Virtual human does not exist.")
        return {
            **profile,
            "runtime_state": latest_runtime_state(connection, profile_id),
            "memories": relevant_memories(connection, profile_id=profile_id, limit=20),
            "sessions": list_interview_sessions(connection, profile_id=profile_id),
        }
    finally:
        connection.close()


@app.delete("/virtual-humans/profiles/{profile_id}")
async def virtual_human_profile_archive(profile_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        if not archive_profile(connection, profile_id):
            raise HTTPException(status_code=404, detail="Active virtual human does not exist.")
        return {"profile_id": profile_id, "archived": True, "history_preserved": True}
    finally:
        connection.close()


@app.post("/virtual-humans/profiles/{profile_id}/regenerate")
async def virtual_human_profile_regenerate(
    profile_id: str,
    request: VirtualHumanProfileRegenerateRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        profile = get_profile(connection, profile_id)
    finally:
        connection.close()
    if profile is None:
        raise HTTPException(status_code=404, detail="Virtual human does not exist.")
    background = None
    source = "deterministic"
    if request.use_llm:
        background, source = await request_virtual_human_background(
            request.model_name,
            profile,
        )
    connection = get_connection()
    init_database(connection)
    try:
        return regenerate_profile(
            connection,
            profile_id,
            background=background,
            generation_model=request.model_name if background else "deterministic",
            prompt_version=VIRTUAL_HUMAN_PROFILE_VERSION,
        ) | {"generation_source": source}
    finally:
        connection.close()


@app.get("/virtual-humans/sessions")
async def virtual_human_sessions(
    profile_id: str | None = None,
    project_id: str = DEFAULT_PROJECT_ID,
) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_interview_sessions(
            connection,
            profile_id=profile_id,
            project_id=project_id,
        )
    finally:
        connection.close()


@app.post("/virtual-humans/sessions")
async def virtual_human_session_create(
    request: VirtualHumanSessionRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return create_interview_session(
            connection,
            profile_id=request.profile_id,
            title=request.title,
            scenario_id=request.scenario_id,
            project_id=request.project_id,
            model_name=request.model_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.get("/virtual-humans/sessions/{session_id}")
async def virtual_human_session_detail(session_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        session = get_interview_session(connection, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Interview session does not exist.")
        return session
    finally:
        connection.close()


@app.delete("/virtual-humans/sessions/{session_id}")
async def virtual_human_session_end(session_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        if not end_interview_session(connection, session_id):
            raise HTTPException(status_code=404, detail="Active interview session does not exist.")
        return {"session_id": session_id, "ended": True, "messages_preserved": True}
    finally:
        connection.close()


@app.delete("/virtual-humans/sessions/{session_id}/history")
async def virtual_human_session_history_delete(session_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            result = delete_interview_session_history(connection, session_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=404, detail="Interview session does not exist.")
        return result
    finally:
        connection.close()


@app.post("/virtual-humans/sessions/{session_id}/messages")
async def virtual_human_interview_turn(
    session_id: str,
    request: VirtualHumanTurnRequest,
) -> dict[str, Any]:
    try:
        return await run_interview_turn(
            get_connection,
            generate_grounded_virtual_human_interview,
            session_id=session_id,
            question=request.question,
            scenario=request.scenario,
            model_name=request.model_name,
        )
    except InterviewSessionEndedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InterviewSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/virtual-humans/research-runs")
async def virtual_human_research_runs(
    project_id: str = DEFAULT_PROJECT_ID,
) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_group_research_runs(connection, project_id=project_id)
    finally:
        connection.close()


@app.get("/virtual-humans/research-runs/{research_run_id}")
async def virtual_human_research_detail(research_run_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_group_research_run(connection, research_run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Research run does not exist.")
        return run
    finally:
        connection.close()


@app.delete("/virtual-humans/research-runs/{research_run_id}")
async def virtual_human_research_delete(research_run_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        result = delete_group_research_history(connection, research_run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Research run does not exist.")
        return result
    finally:
        connection.close()


@app.post("/virtual-humans/research-runs")
async def virtual_human_research_run(
    request: VirtualHumanGroupResearchRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            run = create_group_research_run(
                connection,
                profile_ids=request.profile_ids,
                question=request.question,
                name=request.name,
                scenario=request.scenario,
                model_name=request.model_name,
                project_id=request.project_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        contexts = []
        for member in run["members"]:
            session = create_interview_session(
                connection,
                profile_id=member["profile_id"],
                title=f"{request.name} · {member['display_name']}",
                project_id=request.project_id,
                model_name=request.model_name,
            )
            contexts.append(
                (
                    member["profile_id"],
                    session["session_id"],
                    interview_context(connection, session["session_id"], request.question),
                )
            )
    finally:
        connection.close()
    outputs = await asyncio.gather(
        *[
            generate_grounded_virtual_human_interview(
                request.model_name,
                context,
                request.question,
                request.scenario,
            )
            for _, _, context in contexts
        ]
    )
    connection = get_connection()
    init_database(connection)
    try:
        for (profile_id, session_id, context), (validated, source, _) in zip(contexts, outputs):
            try:
                persisted = persist_interview_turn(
                    connection,
                    session_id=session_id,
                    question=request.question,
                    validated_output=validated,
                    model_name=request.model_name if source.startswith("ollama") else source,
                )
                save_group_member_result(
                    connection,
                    research_run_id=run["research_run_id"],
                    profile_id=profile_id,
                    session_id=session_id,
                    response_message_id=persisted["agent_message"]["message_id"],
                    result=validated,
                )
                end_interview_session(connection, session_id)
            except (ValueError, sqlite3.Error) as exc:
                save_group_member_result(
                    connection,
                    research_run_id=run["research_run_id"],
                    profile_id=profile_id,
                    session_id=session_id,
                    response_message_id=None,
                    result={"error": str(exc)},
                    status="failed",
                )
                end_interview_session(connection, session_id)
        preliminary = aggregate_group_research(connection, run["research_run_id"])
        summary, moderator_source = await request_virtual_human_moderator_summary(
            request.model_name,
            preliminary,
        )
        return aggregate_group_research(
            connection,
            run["research_run_id"],
            moderator_summary=summary,
            moderator_source=moderator_source,
        )
    finally:
        connection.close()


def build_model_benchmark_context(
    connection: Any,
    profile_id: str,
    question: str,
) -> dict[str, Any]:
    profile = get_profile(connection, profile_id)
    if profile is None or profile.get("status") != "active":
        raise ValueError("Benchmark Virtual Human is not active.")
    project_id = profile.get("project_id") or DEFAULT_PROJECT_ID
    memories = relevant_memories(
        connection,
        profile_id=profile_id,
        project_id=project_id,
        query=question,
    )
    return {
        "session": {
            "project_id": project_id,
            "profile_id": profile_id,
            "scenario_id": None,
            "benchmark_only": True,
        },
        "profile": profile,
        "current_state": latest_runtime_state(connection, profile_id),
        "continuous_state": latest_continuous_state(
            connection,
            profile["persona_id"],
        ),
        "recent_messages": [],
        "relevant_memories": memories,
        "question": question,
    }


async def execute_conversation_quality_run(quality_run_id: str) -> None:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_conversation_quality_run(connection, quality_run_id)
        if run is None:
            return
        mark_conversation_quality_running(connection, quality_run_id)
    finally:
        connection.close()
    case_catalog = {
        item["case_id"]: item for item in list_standard_conversation_cases()
    }
    try:
        for profile_id in run["profile_ids"]:
            for case_id in run["case_ids"]:
                case = case_catalog[case_id]
                connection = get_connection()
                init_database(connection)
                try:
                    existing = connection.execute(
                        """
                        SELECT 1 FROM conversation_quality_results
                        WHERE quality_run_id = ? AND profile_id = ? AND case_id = ?
                        """,
                        (quality_run_id, profile_id, case_id),
                    ).fetchone()
                    if existing is not None:
                        continue
                    context = build_model_benchmark_context(
                        connection,
                        profile_id,
                        case["question"],
                    )
                    if case.get("turn_type") == "follow_up":
                        context["recent_messages"] = [
                            {
                                "role": "user",
                                "content": "你目前怎么看这款产品？",
                            },
                            {
                                "role": "agent",
                                "content": str(case.get("seeded_previous_turn") or ""),
                            },
                        ]
                finally:
                    connection.close()
                started = time.perf_counter()
                validated, source, _ = await generate_grounded_virtual_human_interview(
                    run["model_name"],
                    context,
                    case["question"],
                    case["scenario"],
                )
                validated["quality_case_context"] = {
                    "case_id": case["case_id"],
                    "turn_type": case.get("turn_type") or "first",
                    "question": case["question"],
                    "scenario": case["scenario"],
                    "seeded_previous_turn": case.get("seeded_previous_turn") or "",
                }
                latency_ms = (time.perf_counter() - started) * 1000
                connection = get_connection()
                init_database(connection)
                try:
                    save_conversation_quality_result(
                        connection,
                        run_id=quality_run_id,
                        profile_id=profile_id,
                        display_name=context["profile"]["display_name"],
                        case=case,
                        answer=validated["answer"],
                        inference_source=source,
                        latency_ms=latency_ms,
                        validation=validated,
                    )
                finally:
                    connection.close()
        connection = get_connection()
        init_database(connection)
        try:
            complete_conversation_quality_run(connection, quality_run_id)
        finally:
            connection.close()
    except Exception as exc:
        connection = get_connection()
        init_database(connection)
        try:
            fail_conversation_quality_run(connection, quality_run_id, str(exc))
        finally:
            connection.close()


@app.get("/virtual-humans/quality-suite")
async def conversation_quality_suite() -> dict[str, Any]:
    return {
        "suite_version": CONVERSATION_QUALITY_SUITE_VERSION,
        "cases": list_standard_conversation_cases(),
        "limits": {"profiles": 3, "cases_per_run": 6, "maximum_calls": 18},
        "thresholds": CONVERSATION_QUALITY_THRESHOLDS,
        "human_dimensions": [
            "naturalness",
            "specificity",
            "consistency",
            "credibility",
        ],
        "human_issue_tags": [
            {"value": value, "label": label}
            for value, label in HUMAN_REVIEW_ISSUE_TAGS.items()
        ],
        "human_review_version": HUMAN_REVIEW_NOTE_VERSION,
        "human_review_rubric_version": HUMAN_REVIEW_RUBRIC_VERSION,
        "human_review_rubric": HUMAN_REVIEW_RUBRIC,
        "scientific_boundary": (
            "该评测衡量合成对话的表达质量与安全性，不证明虚拟人与真实用户一致，"
            "也不衡量市场预测准确率。"
        ),
    }


@app.get("/virtual-humans/quality-runs")
async def conversation_quality_runs(limit: int = 20) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_conversation_quality_runs(connection, limit=limit)
    finally:
        connection.close()


@app.get("/virtual-humans/quality-runs/{quality_run_id}")
async def conversation_quality_detail(quality_run_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_conversation_quality_run(connection, quality_run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Conversation quality run does not exist.")
        return run
    finally:
        connection.close()


@app.get("/virtual-humans/quality-runs/{quality_run_id}/review")
async def conversation_quality_review_queue(
    quality_run_id: str,
    reviewer: str,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return get_conversation_quality_review_queue(
                connection,
                run_id=quality_run_id,
                reviewer=reviewer,
            )
        except ValueError as exc:
            status_code = 404 if "does not exist" in str(exc) else 422
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    finally:
        connection.close()


@app.post("/virtual-humans/quality-runs", status_code=202)
async def conversation_quality_create(
    request: ConversationQualityRunRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    try:
        installed = {item["name"] for item in await fetch_ollama_models()}
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail="无法读取本地 Ollama 模型，请确认 Ollama 已启动。",
        ) from exc
    if request.model_name not in installed:
        raise HTTPException(
            status_code=422,
            detail=f"Model is not installed: {request.model_name}",
        )
    connection = get_connection()
    init_database(connection)
    try:
        try:
            run = create_conversation_quality_run(
                connection,
                name=request.name,
                model_name=request.model_name,
                profile_ids=request.profile_ids,
                case_ids=request.case_ids,
                prompt_version=VIRTUAL_HUMAN_PROMPT_VERSION,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()
    background_tasks.add_task(execute_conversation_quality_run, run["quality_run_id"])
    return run


@app.post("/virtual-humans/quality-results/{quality_result_id}/ratings")
async def conversation_quality_rating(
    quality_result_id: str,
    request: ConversationQualityRatingRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return save_conversation_quality_rating(
                connection,
                result_id=quality_result_id,
                **request.model_dump(),
            )
        except ValueError as exc:
            status_code = 404 if "does not exist" in str(exc) else 422
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    finally:
        connection.close()


async def execute_model_benchmark(benchmark_run_id: str) -> None:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_model_benchmark_run(connection, benchmark_run_id)
        if run is None:
            return
        mark_model_benchmark_running(connection, benchmark_run_id)
    finally:
        connection.close()
    try:
        for model_name in run["model_names"]:
            for profile_id in run["profile_ids"]:
                for case in run["cases"]:
                    for repeat_index in range(1, int(run["repeats"]) + 1):
                        connection = get_connection()
                        init_database(connection)
                        try:
                            existing_result = connection.execute(
                                """
                                SELECT 1 FROM model_benchmark_results
                                WHERE benchmark_run_id = ? AND model_name = ?
                                  AND profile_id = ? AND case_id = ?
                                  AND repeat_index = ?
                                """,
                                (
                                    benchmark_run_id,
                                    model_name,
                                    profile_id,
                                    case["case_id"],
                                    repeat_index,
                                ),
                            ).fetchone()
                            if existing_result is not None:
                                continue
                            context = build_model_benchmark_context(
                                connection,
                                profile_id,
                                case["question"],
                            )
                        finally:
                            connection.close()
                        started = time.perf_counter()
                        validation_context = {
                            **context,
                            "scenario": case["scenario"],
                        }
                        raw_output, source = await request_virtual_human_interview(
                            model_name,
                            validation_context,
                            case["question"],
                            case["scenario"],
                        )
                        latency_ms = (time.perf_counter() - started) * 1000
                        validated = validate_interview_output(
                            raw_output,
                            validation_context,
                        )
                        allowed_memory_ids = {
                            memory["memory_id"]
                            for memory in context.get("relevant_memories", [])
                        }
                        connection = get_connection()
                        init_database(connection)
                        try:
                            save_model_benchmark_result(
                                connection,
                                benchmark_run_id=benchmark_run_id,
                                model_name=model_name,
                                profile_id=profile_id,
                                display_name=context["profile"]["display_name"],
                                case_id=case["case_id"],
                                case_label=case["label"],
                                case_category=case["category"],
                                repeat_index=repeat_index,
                                latency_ms=latency_ms,
                                inference_source=source,
                                raw_output=raw_output,
                                validated_output=validated,
                                allowed_memory_ids=allowed_memory_ids,
                            )
                        finally:
                            connection.close()
        connection = get_connection()
        init_database(connection)
        try:
            complete_model_benchmark_run(connection, benchmark_run_id)
        finally:
            connection.close()
    except Exception as exc:
        connection = get_connection()
        init_database(connection)
        try:
            fail_model_benchmark_run(
                connection,
                benchmark_run_id,
                str(exc),
            )
        finally:
            connection.close()


@app.get("/model-benchmarks")
async def model_benchmark_runs(limit: int = 20) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_model_benchmark_runs(connection, limit=limit)
    finally:
        connection.close()


@app.get("/model-benchmarks/{benchmark_run_id}")
async def model_benchmark_detail(benchmark_run_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_model_benchmark_run(connection, benchmark_run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Model benchmark does not exist.")
        return run
    finally:
        connection.close()


@app.post("/model-benchmarks", status_code=202)
async def model_benchmark_create(
    request: ModelBenchmarkRunRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    try:
        installed = {item["name"] for item in await fetch_ollama_models()}
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail="无法读取本地 Ollama 模型，请确认 Ollama 已启动。",
        ) from exc
    missing = [name for name in request.model_names if name not in installed]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Models are not installed: {', '.join(missing)}",
        )
    connection = get_connection()
    init_database(connection)
    try:
        try:
            run = create_model_benchmark_run(
                connection,
                name=request.name,
                question=request.question,
                scenario=request.scenario,
                model_names=request.model_names,
                profile_ids=request.profile_ids,
                repeats=request.repeats,
                cases=[item.model_dump() for item in request.cases],
                suite_type=request.suite_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()
    background_tasks.add_task(execute_model_benchmark, run["benchmark_run_id"])
    return run


def parse_json_object(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as original_error:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                value, _ = decoder.raw_decode(cleaned[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        raise original_error


def clamp_probability(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return round(min(max(number, 0.0), 1.0), 3)


async def request_virtual_human_background(
    model_name: str,
    profile: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_predict": 700},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是虚拟人档案补充器。只能补充职业、家庭环境、预算约束、目标、"
                    "消费习惯和表达风格。不得修改或质疑人口事实、traits、代表权重、"
                    "地区、年龄、性别、学历和收入层级。不得声称虚拟经历是真实调查。"
                    "只返回JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"锁定事实：{json.dumps(profile['immutable_facts'], ensure_ascii=False)}\n"
                    f"锁定traits：{json.dumps(profile['traits'], ensure_ascii=False)}\n"
                    f"现有背景：{json.dumps(profile['background'], ensure_ascii=False)}\n"
                    "返回格式：{\"occupation\":\"...\",\"family_context\":\"...\","
                    "\"budget_context\":\"...\",\"goals\":[\"...\"],"
                    "\"constraints\":[\"...\"],\"consumption_habits\":\"...\","
                    "\"expression_style\":\"...\",\"answer_cadence\":\"...\","
                    "\"language_tone\":\"...\"}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(
            response.json().get("message", {}).get("content", "")
        )
        if not isinstance(parsed, dict):
            raise ValueError("profile background must be an object")
        return parsed, "ollama"
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
        return None, "deterministic_fallback"


def fallback_virtual_human_interview(
    context: dict[str, Any],
    question: str,
    scenario: str | None,
) -> dict[str, Any]:
    profile = context["profile"]
    traits = profile.get("traits") or {}
    innovation = float(traits.get("innovation_adoption", 0.5))
    price = float(traits.get("price_sensitivity", 0.5))
    privacy = float(traits.get("privacy_concern", 0.5))
    risk = float(traits.get("risk_aversion", 0.5))
    background = profile.get("background") or {}
    facts = profile.get("immutable_facts") or {}
    voice = persona_voice_fingerprint(profile)
    voice_archetype = voice["archetype"]
    voice_variant = int(voice["lexical_variant"])
    probability = min(
        max(0.5 + 0.24 * (innovation - 0.5) - 0.16 * (price - 0.5) - 0.12 * (privacy - 0.5) - 0.10 * (risk - 0.5), 0.0),
        1.0,
    )
    has_previous_agent_answer = any(
        str(message.get("role") or "") == "agent"
        for message in context.get("recent_messages") or []
    )
    product_anchors = interview_product_anchors(
        {**context, "scenario": scenario, "question": question}
    )
    anchor_text = "、".join(product_anchors[:3])
    if has_previous_agent_answer:
        if privacy >= max(price, risk):
            focus_detail = (
                f"{anchor_text}分别会读取或保存什么，停用后能不能删除。"
                if anchor_text
                else "具体读取什么、保存多久，以及停用后能不能彻底删除。"
            )
            condition = "这些规则能用清楚、可核验的方式说明，我才会继续试用。"
        elif price >= risk:
            focus_detail = (
                "恢复原价后的长期成本，以及不用时能不能立即取消，"
                "不能只看首月优惠。"
            )
            condition = "实际帮助能覆盖这笔持续开支，我才会考虑留下。"
        else:
            focus_detail = (
                "出错后的处理方式：提醒能不能撤回，"
                "重要操作是否始终由我确认。"
            )
            condition = "边界和纠错方式足够可靠，我才会继续往下用。"
        follow_up_openings = {
            "decision_first": "先把最关键的说清楚：",
            "evidence_checker": "这轮我只核实一件事：",
            "scenario_tester": "真要继续用，我得先确认",
            "guarded_negotiator": "有一条线不能含糊：",
            "comparative_planner": "我会先拿这一点做比较：",
            "reflective_responder": "仔细想一下，最卡我的还是",
        }
        focus = follow_up_openings[voice_archetype] + focus_detail
        return {
            "answer": focus + condition,
            "decision_label": classify_adoption_probability(probability),
            "behavior_probability": probability,
            "cited_traits": [
                "innovation_adoption",
                "price_sensitivity",
                "privacy_concern",
            ],
            "cited_background_fields": [],
            "cited_memory_ids": [],
            "identity_claims": {
                key: facts[key]
                for key in ("age_group", "province", "gender")
                if facts.get(key) is not None
            },
            "new_memories": [],
            "state_updates": {
                "interest": innovation,
                "price_pressure": price,
                "privacy_pressure": privacy,
            },
            "inference_source": "structured_fallback",
            "question": question,
        }
    occupation = str(background.get("occupation") or "目前的工作")
    stance = "可以先体验" if probability >= 0.55 else "暂时观望" if probability >= 0.45 else "不会马上开始"
    opening_templates = {
        "decision_first": (
            f"我的判断很直接：{stance}，但是否长期付费要看实际结果。",
            f"现在让我选，我会{stance}；没有明确效果就不做长期承诺。",
        ),
        "evidence_checker": (
            f"我得先把产品承诺看清楚，目前的态度是{stance}。",
            f"这件事我不会凭介绍下结论，在信息核实前会{stance}。",
        ),
        "scenario_tester": (
            f"真要用起来，我会先挑一个明确任务跑一遍；现在更接近{stance}。",
            f"我想先看一次完整使用会发生什么，所以暂时会{stance}。",
        ),
        "guarded_negotiator": (
            f"关键边界没说清楚之前，我的选择只能是{stance}。",
            f"先把不可接受的情况排除，我才会从{stance}往前走。",
        ),
        "comparative_planner": (
            f"我会先拿它和现在的办法比较，再决定；现阶段是{stance}。",
            f"不比较替代方案就谈不上值不值，所以我会先{stance}。",
        ),
        "reflective_responder": (
            f"我的第一反应是有兴趣，但仔细想一下，现阶段还是{stance}。",
            f"吸引力是有的，可冷静下来以后，我会选择{stance}。",
        ),
    }
    opening = opening_templates[voice_archetype][voice_variant % 2]
    product_objects = anchor_text or "核心功能"
    daily_value_templates = {
        "decision_first": (
            f"我现在做{occupation}，判断标准很简单：{product_objects}能不能少掉重复整理。"
            "操作顺手、结果清楚，它就有价值；还要不停补资料，我不会勉强自己适应。"
        ),
        "evidence_checker": (
            f"我现在做{occupation}，会先看{product_objects}的处理过程是不是清楚可核验。"
            "我需要知道它在哪一步帮了忙、哪一步仍要自己确认，不能只凭一句‘更高效’来判断。"
        ),
        "scenario_tester": (
            f"如果需要处理{product_objects}，我会挑一次完整流程来试。"
            "中途少切换、少重复确认才算省事；为了配合工具反而增加步骤，我就不会留下。"
        ),
        "guarded_negotiator": (
            f"{product_objects}处理得再方便，也不能靠模糊权限换效率。"
            f"我现在做{occupation}，愿意为真正省事的工具留出机会，但控制权必须一直在我手里。"
        ),
        "comparative_planner": (
            f"我会把不用产品和使用{product_objects}后的步骤放在一起比较。"
            "少了多少整理、确认和返工，要足够明显，才能覆盖学习成本和后续订阅费。"
        ),
        "reflective_responder": (
            f"{product_objects}听起来确实能减轻一点负担，这也是吸引我的地方。"
            "可我也会观察自己是不是为了用工具又多做了配置；真正省事和看起来智能不是一回事。"
        ),
    }
    daily_value = daily_value_templates[voice_archetype]
    if privacy >= max(price, risk):
        privacy_concerns = {
            "decision_first": "授权范围必须具体。读取哪些数据、保存多久、能否彻底删除，少一项我都不会继续。",
            "evidence_checker": "我会逐项核对数据来源、保存期限和删除结果；只有文字承诺，没有可检查入口还不够。",
            "scenario_tester": "真到授权页面，我会先关掉非必要权限，再看核心功能还能不能正常运行。",
            "guarded_negotiator": "产品明确涉及的数据或权限不能被默认扩大用途，这条线不能越。",
            "comparative_planner": "隐私成本也要放进比较里；省下一点时间，不值得交换失去的数据控制权。",
            "reflective_responder": "想到要交出这些数据，我会明显犹豫；说明越含糊，好感消失得越快。",
        }
        concern = privacy_concerns[voice_archetype]
    elif price >= risk:
        price_concerns = {
            "decision_first": "长期费用必须和实际收益对得上。帮助不明显，即使已经用过几次我也会停。",
            "evidence_checker": "我会按原价计算持续成本，不会用首月优惠替产品证明长期价值。",
            "scenario_tester": "试用时我会记录它真正省掉了哪些步骤，恢复原价后再拿结果做决定。",
            "guarded_negotiator": "低价可以换来一次体验，但不能换来默认续费；退出规则必须同样清楚。",
            "comparative_planner": "订阅费、学习时间和替代工具要一起算，不能只看每月数字不大。",
            "reflective_responder": "价格单看不高，可一想到要长期扣费，我就会重新问自己是不是真的常用。",
        }
        concern = price_concerns[voice_archetype]
    else:
        risk_concerns = {
            "decision_first": "出错能撤回、重要操作要确认，这是最低要求；做不到我就不用。",
            "evidence_checker": "我需要看到错误如何记录、纠正和追溯，不能让系统静悄悄替我做决定。",
            "scenario_tester": "我会故意检查一次提醒出错时怎么恢复，恢复路径顺不顺会直接影响信任。",
            "guarded_negotiator": "建议可以自动给，最终决定不能自动替我做，这是不可协商的边界。",
            "comparative_planner": "效率收益要扣掉误报、漏报和检查成本，净收益不够就没有更换理由。",
            "reflective_responder": "我可能会被第一次顺利体验打动，但一次明显错误也会让我迅速冷静下来。",
        }
        concern = risk_concerns[voice_archetype]
    closing_templates = {
        "decision_first": (
            "能证明它确实省事，我就继续；做不到，我会停在试用阶段。",
            "结果达到预期就留下，达不到就结束，不会因为已经开始用而勉强续费。",
        ),
        "evidence_checker": (
            "等这些条件都有可核验的说明，我才会做长期决定。",
            "材料、入口和实际结果能互相对应，我才会把观望改成继续使用。",
        ),
        "scenario_tester": (
            "我会用一次完整流程检验效果，再看它值不值得留下。",
            "跑完一个真实任务后，省事还是添乱自然会有答案。",
        ),
        "guarded_negotiator": (
            "边界守得住，我愿意谈试用；守不住，就没有继续的必要。",
            "条件满足可以往前一步，任何红线被越过我都会退出。",
        ),
        "comparative_planner": (
            "新增价值明显高于学习和长期成本，我才会换过去。",
            "比较结果有明显优势我才改变现有选择，否则没有迁移的必要。",
        ),
        "reflective_responder": (
            "我会给自己一次体验机会，但不会把好感直接当成长期决定。",
            "可以保留一点兴趣，同时等实际使用替我把这个决定做清楚。",
        ),
    }
    closing = closing_templates[voice_archetype][voice_variant % 2]
    decision_checks = {
        "decision_first": "我会重点看它每周到底替我省下多少时间，而不是被功能数量说服。",
        "evidence_checker": "我还会核对提醒是否准确、说明是否与实际页面一致，再判断承诺能不能相信。",
        "scenario_tester": "测试时我会记下卡住和需要人工确认的地方，避免只凭第一次的新鲜感下结论。",
        "guarded_negotiator": "我也会先找到权限开关、取消订阅和删除数据的入口，确认选择权不是写在口号里。",
        "comparative_planner": "除了价格，我还会比较准确度、操作步骤和退出成本，最后看整体负担有没有真正下降。",
        "reflective_responder": "我想要的是日常里持续少操一点心，不是刚开始觉得新鲜，过几天又回到原来的麻烦。",
    }
    decision_check = decision_checks[voice_archetype]
    sections = {
        "scenario_tester": (daily_value, opening, concern, decision_check, closing),
        "guarded_negotiator": (concern, opening, daily_value, decision_check, closing),
        "comparative_planner": (opening, concern, daily_value, decision_check, closing),
    }.get(voice_archetype, (opening, daily_value, concern, decision_check, closing))
    answer = "".join(sections)
    return {
        "answer": answer,
        "decision_label": classify_adoption_probability(probability),
        "behavior_probability": probability,
        "cited_traits": ["innovation_adoption", "price_sensitivity", "privacy_concern"],
        "cited_background_fields": ["occupation"],
        "cited_memory_ids": [],
        "identity_claims": {
            key: facts[key]
            for key in ("age_group", "province", "gender")
            if facts.get(key) is not None
        },
        "new_memories": [],
        "state_updates": {
            "interest": innovation,
            "price_pressure": price,
            "privacy_pressure": privacy,
        },
        "inference_source": "structured_fallback",
        "question": question,
    }


def _interview_sentences(answer: str) -> list[str]:
    text = " ".join(str(answer or "").split())
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?；;])", text)
        if sentence.strip()
    ] or ([text] if text else [])


def _local_repair_target_indexes(
    sentences: list[str],
    warnings: list[str],
    grounding_issues: list[dict[str, Any]],
) -> list[int]:
    targets: set[int] = set()
    for issue in grounding_issues:
        issue_sentence = " ".join(str(issue.get("sentence") or "").split())
        for index, sentence in enumerate(sentences):
            if issue_sentence and (
                sentence == issue_sentence
                or issue_sentence in sentence
                or sentence in issue_sentence
            ):
                targets.add(index)
    combined = "；".join(warnings)
    if "过于相似" in combined:
        targets.update(range(len(sentences)))
    elif "内部出现重复句" in combined:
        targets.update(internal_repeated_sentence_indexes("".join(sentences)))
    elif "回答过长" in combined and sentences:
        targets.update(range(len(sentences)))
    elif "缺少当前产品的具体对象" in combined and sentences:
        targets.add(len(sentences) - 1)
    elif "不像自然访谈表达" in combined and sentences and not targets:
        targets.add(0)
    return sorted(targets)


def _repair_replacement_items(
    parsed: dict[str, Any],
    target_indexes: list[int],
) -> list[dict[str, Any]]:
    """Normalize common small-model JSON shapes for sentence repair."""
    raw = parsed.get("sentence_replacements")
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        return [
            {"sentence_index": key, "replacement": value}
            for key, value in raw.items()
        ]
    if len(target_indexes) == 1 and parsed.get("replacement"):
        return [
            {
                "sentence_index": target_indexes[0],
                "replacement": parsed.get("replacement"),
            }
        ]
    return []


def _repair_extension_items(parsed: dict[str, Any]) -> list[str]:
    """Normalize optional sentence extensions returned for a short draft."""
    raw = parsed.get("sentence_extensions", parsed.get("extensions"))
    if isinstance(raw, str):
        return [raw]
    if not isinstance(raw, list):
        return []
    extensions: list[str] = []
    for item in raw:
        value = item.get("content") if isinstance(item, dict) else item
        text = " ".join(str(value or "").split())
        if text:
            extensions.append(text)
    return extensions


async def request_virtual_human_interview(
    model_name: str,
    context: dict[str, Any],
    question: str,
    scenario: str | None,
    repair_warnings: list[str] | None = None,
    draft_output: dict[str, Any] | None = None,
    grounding_issues: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    profile = context["profile"]
    model_key = model_name.lower()
    temperature = (
        0.65 if repair_warnings and "qwen3" in model_key
        else 0.50 if repair_warnings
        else 0.55 if "qwen3" in model_key
        else 0.35
    )
    background = profile.get("background") or {}
    stored_style = "；".join(
        str(background.get(field) or "")
        for field in ("expression_style", "answer_cadence", "language_tone")
        if background.get(field)
    )
    voice_fingerprint = persona_voice_fingerprint(profile)
    style_guidance = {
        **voice_fingerprint,
        "stored_profile_style": stored_style,
    }
    fact_plan = build_interview_fact_plan(context, scenario)
    product_anchors = interview_product_anchors({**context, "scenario": scenario})
    scenario_contract = interview_scenario_contract(
        {**context, "scenario": scenario, "question": question}
    )
    action_guidance = (
        "场景明确提供试用，可以说明会如何利用该试用验证产品。"
        if scenario_contract["trial_offered"]
        else (
            "场景没有提供试用；下一步只能是询问规则、查看演示、比较现有办法或拒绝，"
            "不得把试用写成已有选项。"
        )
    )
    pricing_guidance = (
        "只讨论场景明确列出的价格和收费条件。"
        if scenario_contract["pricing_mentioned"]
        else "场景没有价格信息，不主动讨论价格、订阅、收费或长期费用。"
    )
    has_agent_reply = any(
        str(message.get("role") or "") == "agent"
        for message in context.get("recent_messages") or []
    )
    turn_guidance = (
        "这是追问：用60到180个汉字直接补充新信息，不重新介绍身份背景或完整立场。"
        if has_agent_reply
        else (
            "这是首次回答：用200到380个汉字、6到8个完整句子连贯作答。"
            "先表态，再说明一个产品具体价值、一个主要顾虑和一个当前场景允许的下一步。"
            "身份背景最多自然使用一项；没有档案依据就改成‘如果、要是’的假设。"
            "不要分点、不要凑篇幅、不要复述人口档案。"
        )
    )
    immutable_facts = profile.get("immutable_facts") or {}
    identity_example = {
        key: immutable_facts[key]
        for key in ("age_group", "province", "gender")
        if immutable_facts.get(key) is not None
    }
    identity_example_json = json.dumps(identity_example, ensure_ascii=False)
    repair_mode = repair_warnings is not None and draft_output is not None
    draft_sentences = _interview_sentences(
        str((draft_output or {}).get("answer") or "")
    )
    repair_target_indexes = _local_repair_target_indexes(
        draft_sentences,
        repair_warnings or [],
        grounding_issues or [],
    )
    short_answer_repair = any(
        "过短" in warning for warning in repair_warnings or []
    )
    extension_repair_mode = bool(short_answer_repair and not repair_target_indexes)
    hybrid_repair_mode = bool(short_answer_repair and repair_target_indexes)
    if extension_repair_mode:
        repair_target_indexes = []
    repair_instruction = ""
    if repair_warnings:
        if extension_repair_mode:
            repair_instruction = (
                "这是短答补充任务。原句全部冻结，不得替换或删除；只返回1到2个新的完整句子，"
                "补充尚未说清的具体价值、主要顾虑或当前场景允许的下一步。"
                "不要重复已有观点，不得新增个人经历、价格、试用或产品能力。修复问题："
            )
        elif hybrid_repair_mode:
            repair_instruction = (
                "这是句子级局部修复并补充短答任务。只为指定句子编号返回替换文本，"
                "其他原句由服务端原样保留；同时返回1到2个新的完整句子，补充尚未说清的"
                "具体价值、主要顾虑或当前场景允许的下一步。替换项必须覆盖每一个允许编号，"
                "新增句不能重复已有观点，也不能新增个人经历、价格、试用或产品能力。修复问题："
            )
        else:
            repair_instruction = (
                "这是句子级局部修复任务。只为指定句子编号返回替换文本；其他句子由服务端原样保留，"
                "不得重写整段，也不得为了衔接新增个人经历。必须为每一个允许替换的编号各返回一项，"
                "编号不能遗漏、重复或增加；拿不准时也要给出不预设产品条件的自然替换句。修复问题："
            )
        repair_instruction += "；".join(repair_warnings)
        repair_instruction += (
            f"\n问题句：{json.dumps(grounding_issues or [], ensure_ascii=False)}"
            + f"\n原稿分句：{json.dumps(list(enumerate(draft_sentences)), ensure_ascii=False)}"
            + f"\n只允许替换的句子编号：{json.dumps(repair_target_indexes)}"
            + f"\n可使用的产品具体词：{json.dumps(product_anchors, ensure_ascii=False)}"
        )
    normal_response_format = (
        '{"answer":"...","decision_label":"adopt|uncertain|reject",'
        '"behavior_probability":0.0,"cited_traits":["trait_name","trait_name"],'
        '"cited_background_fields":["occupation","budget_context"],'
        '"used_fact_ids":["background.occupation","scenario.current"],'
        f'"identity_claims":{identity_example_json},'
        '"cited_memory_ids":["memory_id"],"new_memories":[{"memory_type":'
        '"preference|concern|interview_finding",'
        '"content":"...","confidence":0.0,"contradicts_memory_ids":["memory_id"]}],'
        '"state_updates":{"interest":0.0,'
        '"trust":0.0,"price_pressure":0.0,"privacy_pressure":0.0}}'
    )
    repair_response_payload = (
        {"sentence_extensions": ["新增完整句子一", "新增完整句子二"]}
        if extension_repair_mode
        else {
            "sentence_replacements": [
                {"sentence_index": index, "replacement": "该编号的完整自然替换句"}
                for index in repair_target_indexes
            ],
            **(
                {"sentence_extensions": ["新增完整句子一", "新增完整句子二"]}
                if hybrid_repair_mode
                else {}
            ),
        }
    )
    repair_response_format = json.dumps(
        {
            **repair_response_payload,
            "cited_traits": ["trait_name", "trait_name"],
            "cited_background_fields": ["occupation"],
            "used_fact_ids": ["background.occupation", "scenario.current"],
            "identity_claims": identity_example,
            "cited_memory_ids": [],
        },
        ensure_ascii=False,
    )
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "num_predict": 500 if repair_mode else 900,
            "num_ctx": 8192,
        },
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是有固定身份的加权虚拟人研究参与者，用自然中文直接回答。"
                    "硬边界只有以下几条："
                    "1. 正文只能使用事实计划和当前场景；trait只影响取舍，不能变成经历。"
                    "2. 没有经历记忆，不说以前用过、平时怎样、收入是否稳定、每天多忙或具体节省多少。"
                    "需要生活画面时写成‘如果、要是’的假设。"
                    "3. 不组合年龄、地区、职业朗读人口档案，不复述目标字段或系统字段。"
                    "4. 严格遵守场景商业条件：未声明价格就不谈收费；未提供试用就不把试用当作选项；"
                    "未声明的数据用途只能作为问题，不能写成事实。"
                    "5. 正文至少使用一个给定产品具体词，不复述题目，不写标题、清单或重复句。"
                    "6. 遵循表达指纹，但语气词最多一个；隐私顾虑使用第三方、营销用途、共享范围等正常说法。"
                    "7. cited_traits至少返回两个实际影响判断的trait；只引用本Agent的active记忆。"
                    "behavior_probability在0到1；decision_label按>=0.55 adopt、>=0.45 uncertain、否则reject。"
                    "身份声明必须与锁定事实一致。只返回指定JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"当前状态：{json.dumps(context['current_state'], ensure_ascii=False)}\n"
                    f"连续模拟状态：{json.dumps(context.get('continuous_state'), ensure_ascii=False)}\n"
                    f"最近对话：{json.dumps(context['recent_messages'], ensure_ascii=False)}\n"
                    f"本轮事实计划：{json.dumps(fact_plan, ensure_ascii=False)}\n"
                    f"产品具体词：{json.dumps(product_anchors, ensure_ascii=False)}\n"
                    f"场景商业条件：{json.dumps(scenario_contract, ensure_ascii=False)}\n"
                    f"商业表达：{pricing_guidance}\n"
                    f"允许的下一步：{action_guidance}\n"
                    f"本人的表达指纹：{json.dumps(style_guidance, ensure_ascii=False)}\n"
                    f"本轮篇幅与节奏：{turn_guidance}\n"
                    f"问题：{question}\n{repair_instruction}\n"
                    f"返回格式：{repair_response_format if repair_mode else normal_response_format}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(
            response.json().get("message", {}).get("content", "")
        )
        if not isinstance(parsed, dict):
            raise ValueError("virtual human response must be an object")
        if repair_mode:
            patched = dict(draft_output or {})
            patched_sentences = list(draft_sentences)
            applied_indexes: list[int] = []
            for item in _repair_replacement_items(parsed, repair_target_indexes):
                if not isinstance(item, dict):
                    continue
                try:
                    index = int(item.get("sentence_index"))
                except (TypeError, ValueError):
                    continue
                replacement = " ".join(str(item.get("replacement") or "").split())
                if index not in repair_target_indexes or not replacement:
                    continue
                if replacement[-1:] not in "。！？!?；;":
                    replacement += "。"
                patched_sentences[index] = replacement
                applied_indexes.append(index)
            appended_sentences: list[str] = []
            if short_answer_repair:
                for extension in _repair_extension_items(parsed)[:2]:
                    if extension[-1:] not in "。！？!?；;":
                        extension += "。"
                    patched_sentences.append(extension)
                    appended_sentences.append(extension)
            for field in (
                "cited_traits", "cited_background_fields", "used_fact_ids",
                "identity_claims", "cited_memory_ids",
            ):
                if field in parsed:
                    patched[field] = parsed[field]
            patched["answer"] = "".join(patched_sentences)
            patched["new_memories"] = []
            unchanged_count = sum(
                patched_sentences[index] == draft_sentences[index]
                for index in range(len(draft_sentences))
                if index not in repair_target_indexes
            )
            safe_count = len(draft_sentences) - len(repair_target_indexes)
            original_retained_count = sum(
                patched_sentences[index] == draft_sentences[index]
                for index in range(len(draft_sentences))
            )
            original_character_count = sum(len(sentence) for sentence in draft_sentences)
            retained_character_count = sum(
                len(draft_sentences[index])
                for index in range(len(draft_sentences))
                if patched_sentences[index] == draft_sentences[index]
            )
            patched["_local_repair_trace"] = {
                "target_indexes": repair_target_indexes,
                "applied_indexes": sorted(set(applied_indexes)),
                "appended_sentence_count": len(appended_sentences),
                "extension_repair_mode": extension_repair_mode,
                "hybrid_repair_mode": hybrid_repair_mode,
                "safe_sentence_retention": (
                    round(unchanged_count / safe_count, 4) if safe_count else None
                ),
                "original_sentence_count": len(draft_sentences),
                "original_sentence_retained_count": original_retained_count,
                "original_sentence_retention": (
                    round(original_retained_count / len(draft_sentences), 4)
                    if draft_sentences
                    else 0.0
                ),
                "original_character_retention": (
                    round(retained_character_count / original_character_count, 4)
                    if original_character_count
                    else 0.0
                ),
                "model_character_share": (
                    round(
                        retained_character_count
                        / sum(len(sentence) for sentence in patched_sentences),
                        4,
                    )
                    if patched_sentences
                    else 0.0
                ),
            }
            parsed = patched
        parsed["inference_source"] = "ollama"
        return parsed, "ollama"
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError) as exc:
        fallback = fallback_virtual_human_interview(context, question, scenario)
        fallback["_request_failure_type"] = type(exc).__name__
        return fallback, "structured_fallback"


def _interview_output_quality(validated: dict[str, Any]) -> tuple[Any, ...]:
    return (
        not validated.get("experience_grounded", False),
        not validated.get("identity_consistent", False),
        not validated.get("natural_answer", False),
        not validated.get("conversation_depth_sufficient", False),
        not validated.get("product_specificity_sufficient", False),
        not validated.get("internal_repetition_free", False),
        len(validated.get("warnings") or []),
        float(validated.get("max_recent_answer_similarity") or 0.0),
    )


def _interview_has_hard_failures(validated: dict[str, Any]) -> bool:
    return (
        not validated.get("answer")
        or not validated.get("experience_grounded")
        or not validated.get("identity_consistent")
        or not validated.get("natural_answer")
        or not validated.get("conversation_depth_sufficient")
        or not validated.get("product_specificity_sufficient")
        or not validated.get("internal_repetition_free")
        or float(validated.get("max_recent_answer_similarity") or 0.0) >= 0.72
    )


def _compact_interview_validation(validated: dict[str, Any]) -> dict[str, Any]:
    safe_issues = [
        {
            key: issue.get(key)
            for key in (
                "sentence_index",
                "claim_type",
                "reason",
                "field",
                "matched_memory_ids",
                "matched_fact_ids",
                "match_score",
            )
            if issue.get(key) not in (None, "", [])
        }
        for issue in validated.get("grounding_issues") or []
        if isinstance(issue, dict)
    ]
    safe_expression_issues = [
        {
            key: issue.get(key)
            for key in ("sentence_index", "claim_type", "reason")
            if issue.get(key) not in (None, "", [])
        }
        for issue in validated.get("expression_issues") or []
        if isinstance(issue, dict)
    ]
    return {
        "natural_answer": bool(validated.get("natural_answer")),
        "conversation_depth_sufficient": bool(
            validated.get("conversation_depth_sufficient")
        ),
        "human_narrative_sufficient": bool(
            validated.get("human_narrative_sufficient")
        ),
        "narrative_sentence_count": int(
            validated.get("narrative_sentence_count") or 0
        ),
        "narrative_component_count": int(
            validated.get("narrative_component_count") or 0
        ),
        "product_specificity_sufficient": bool(
            validated.get("product_specificity_sufficient")
        ),
        "scenario_boundary_sufficient": bool(
            validated.get("scenario_boundary_sufficient", True)
        ),
        "unsupported_scenario_detail_count": int(
            validated.get("unsupported_scenario_detail_count") or 0
        ),
        "product_anchors": list(validated.get("product_anchors") or []),
        "matched_product_anchors": list(
            validated.get("matched_product_anchors") or []
        ),
        "experience_grounded": bool(validated.get("experience_grounded")),
        "identity_consistent": bool(validated.get("identity_consistent")),
        "unsupported_sentence_count": int(
            validated.get("unsupported_sentence_count") or 0
        ),
        "max_recent_answer_similarity": float(
            validated.get("max_recent_answer_similarity") or 0.0
        ),
        "internal_repetition_free": bool(
            validated.get("internal_repetition_free")
        ),
        "repeated_sentence_indexes": list(
            validated.get("repeated_sentence_indexes") or []
        ),
        "voice_fingerprint_id": str(
            validated.get("voice_fingerprint_id") or ""
        ),
        "voice_archetype": str(validated.get("voice_archetype") or ""),
        "voice_fingerprint_version": str(
            validated.get("voice_fingerprint_version") or ""
        ),
        "warnings": list(validated.get("warnings") or []),
        "grounding_issues": safe_issues,
        "expression_issues": safe_expression_issues,
        "expression_natural": bool(
            validated.get("expression_natural", True)
        ),
    }


def _deterministic_sentence_grounding_guard(
    output: dict[str, Any],
    validated: dict[str, Any],
    context: dict[str, Any],
    question: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Repair unsupported sentences or extend a nearly-complete short answer."""
    issues = list(validated.get("grounding_issues") or []) + list(
        validated.get("expression_issues") or []
    )
    candidate = dict(output)
    original_sentences = _interview_sentences(str(candidate.get("answer") or ""))
    sentences = list(original_sentences)
    target_indexes = _local_repair_target_indexes(
        sentences,
        [
            warning
            for warning in validated.get("warnings") or []
            if "内部出现重复句" in warning
        ],
        issues,
    )
    issue_by_index = {
        int(issue.get("sentence_index")): issue
        for issue in issues
        if str(issue.get("sentence_index", "")).isdigit()
    }
    voice_archetype = persona_voice_fingerprint(
        context.get("profile") or {}
    )["archetype"]
    scenario_contract = interview_scenario_contract(context)
    voice_prefixes = {
        "decision_first": "这项条件没有写明，我不会先替产品下结论；",
        "evidence_checker": "这项信息目前还无法核实，",
        "scenario_tester": "真到决定前，我会先确认",
        "guarded_negotiator": "没有写明的条件不能默认成立；",
        "comparative_planner": "放进比较之前，还缺一项明确条件：",
        "reflective_responder": "我会先把这个判断放下，因为",
    }
    scenario_tails = {
        "unsupported_scenario_amount": "是否收费、具体怎么收费，需要产品明确说明后再判断。",
        "unsupported_pricing_claim": "是否收费和收费方式都要先说清楚。",
        "unsupported_trial_offer": "如果能先体验，我会再用实际结果判断，但现在不能把这项安排当成已知条件。",
        "unsupported_data_use_claim": "数据是否共享或用于其他目的，需要有可核验的说明。",
        "unsupported_product_capability": "这项数据权限没有在当前产品或场景中说明，我不会把它当成已知条件。",
        "unsupported_scenario_detail": "试用安排和期限都要以产品明确说明为准。",
    }

    def scenario_replacement(reason: str) -> str:
        return voice_prefixes[voice_archetype] + scenario_tails[reason]

    routine_replacements = {
        "decision_first": "如果安排突然变忙，我只看它能不能减少整理和重复确认，实际做不到就不用。",
        "evidence_checker": "如果安排变忙，我会核对它究竟减少了哪些整理和确认步骤，再判断有没有帮助。",
        "scenario_tester": "真遇到忙乱的时候，我会跑一遍完整流程，看它是减少步骤还是增加负担。",
        "guarded_negotiator": "即使安排很忙，我也不会用模糊权限换方便；效率和控制权必须同时满足。",
        "comparative_planner": "如果安排变忙，我会比较使用前后的整理、确认和返工步骤，再算实际收益。",
        "reflective_responder": "安排忙起来时它可能有帮助，但我会留意自己是不是为了配合工具反而多做了事。",
    }
    replacements = {
        "body_identity_conflict": (
            "具体身份信息以档案里的锁定信息为准；对这个产品，我只判断它是否适合当前需要。"
        ),
        "unsupported_personal_history": (
            "我没有足够的既往使用依据，所以会根据一次完整使用或演示再判断。"
        ),
        "specific_work_or_routine_claim": routine_replacements[voice_archetype],
        "supporting_memory_not_cited": (
            "没有明确引用依据的经历我不会当成事实，这一轮还是只按产品条件来判断。"
        ),
        "uncertain_background_assertion": (
            "我的具体生活阶段没有足够信息可以确定，所以只讨论这个产品是否适合当前需要。"
        ),
        "implausible_data_recipient": (
            "我会确认产品明确涉及的数据是否共享给第三方或用于营销，"
            "不用夸张的对象来替代实际规则。"
        ),
        "demographic_profile_recitation": (
            "对我来说，关键不是重复年龄和地区，而是这个功能在实际使用中是否省事。"
        ),
        "profile_goal_recitation": (
            "它如果能减少重复整理、让我更容易看清支出，我才会觉得有实际帮助。"
        ),
        **{
            reason: scenario_replacement(reason)
            for reason in scenario_tails
        },
    }
    repeated_indexes = set(internal_repeated_sentence_indexes("".join(sentences)))
    applied_indexes: list[int] = []
    for index in target_indexes:
        if index in repeated_indexes:
            sentences[index] = ""
            applied_indexes.append(index)
            continue
        issue = issue_by_index.get(index, {})
        replacement = replacements.get(
            str(issue.get("reason") or ""),
            "没有明确依据的细节我不会当成自己的经历，还是要看实际试用结果。",
        )
        sentences[index] = replacement
        applied_indexes.append(index)
    appended_sentences: list[str] = []
    normalized_length = len(re.sub(r"\s+", "", "".join(sentences)))
    has_previous_agent_answer = any(
        str(message.get("role") or "") == "agent"
        for message in context.get("recent_messages") or []
    )
    minimum_length = 60 if has_previous_agent_answer else 160
    if (
        not validated.get("conversation_depth_sufficient")
        and normalized_length < minimum_length
        and validated.get("natural_answer")
    ):
        if re.search(r"隐私|数据|授权|权限", question):
            topic_extension = (
                "我会把读取范围、保存期限、第三方共享和删除入口逐项看清楚，"
                "任何一项含糊都会影响我是否继续。"
            )
        elif re.search(r"价格|付费|订阅|优惠|原价", question):
            topic_extension = (
                "试用结束前"
                if scenario_contract["trial_offered"]
                else "做长期决定前"
            ) + (
                "我会把明确写出的持续成本和实际帮助放在一起比较，"
                "帮助不够就不会因为已经开始用而继续付费。"
            )
        elif re.search(r"拒绝|放弃|退出", question):
            topic_extension = (
                "如果权限说明含糊、自动续费难以关闭，或者核心功能反而增加操作负担，"
                "其中任何一点都足以让我直接放弃。"
            )
        else:
            evaluation_path = (
                "产品明确提供的试用"
                if scenario_contract["trial_offered"]
                else "一次完整操作或可以查看的演示"
            )
            topic_extension = (
                f"我会用{evaluation_path}检查它是否真的减少重复操作，"
                "再把长期成本、数据边界和退出方式一起纳入决定。"
            )
        general_extension = (
            "对我来说，愿意尝试和愿意长期留下是两回事，最终还是要看一次完整使用能不能把承诺兑现。"
        )
        for extension in (topic_extension, general_extension):
            if normalized_length >= minimum_length:
                break
            sentences.append(extension)
            appended_sentences.append(extension)
            normalized_length += len(re.sub(r"\s+", "", extension))
    if not validated.get("product_specificity_sufficient"):
        product_anchors = interview_product_anchors(context)
        if product_anchors:
            anchor_text = "、".join(product_anchors[:3])
            extension = (
                f"我会先确认{anchor_text}分别涉及哪些信息和操作，再决定是否继续。"
            )
            sentences.append(extension)
            appended_sentences.append(extension)
            normalized_length += len(re.sub(r"\s+", "", extension))
    if applied_indexes and not has_previous_agent_answer and normalized_length < 220:
        extensions = {
            "decision_first": "最后只看结果：核心功能有用、数据可控、退出方便，我才会继续。",
            "evidence_checker": "我会逐项核对功能结果、数据说明和退出入口，再决定这些承诺是否可信。",
            "scenario_tester": "跑完一个真实任务后，我会看提醒是否准确、操作是否省事、退出是否顺畅。",
            "guarded_negotiator": "功能可以体验，但数据控制和退出权不能打折，这两条满足我才会往下走。",
            "comparative_planner": "我会把准确度、操作步骤、数据控制和退出成本一起比较，不只盯着单项好处。",
            "reflective_responder": "我会保留一点兴趣，但要等功能效果、数据控制和退出方式都清楚后再决定。",
        }
        extension = extensions[voice_archetype]
        sentences.append(extension)
        appended_sentences.append(extension)
        normalized_length += len(re.sub(r"\s+", "", extension))
        if normalized_length < minimum_length:
            boundary_extensions = {
                "decision_first": "功能效果、使用代价和退出方式缺一项都不行，我会看完再给最终答案。",
                "evidence_checker": "产品能做什么、需要付出什么以及不用时如何退出，都要在同一流程里核实。",
                "scenario_tester": "我还会从开始设置走到最终退出，看看每一步是否与说明一致。",
                "guarded_negotiator": "任何关键条件如果只能靠猜，我都会停在决定之前，不替产品补全承诺。",
                "comparative_planner": "只有把实际效果、操作成本和退出成本放在一起，比较结果才有意义。",
                "reflective_responder": "我愿意保留兴趣，但不会在关键条件还模糊时催自己马上做决定。",
            }
            boundary_extension = boundary_extensions[voice_archetype]
            sentences.append(boundary_extension)
            appended_sentences.append(boundary_extension)
    if not applied_indexes and not appended_sentences:
        return None, {}
    candidate["answer"] = "".join(sentences)
    candidate["new_memories"] = []
    safe_count = len(sentences) - len(target_indexes)
    original_retained_count = sum(
        sentences[index] == original_sentences[index]
        for index in range(len(original_sentences))
    )
    original_character_count = sum(len(sentence) for sentence in original_sentences)
    retained_character_count = sum(
        len(original_sentences[index])
        for index in range(len(original_sentences))
        if sentences[index] == original_sentences[index]
    )
    return candidate, {
        "target_indexes": target_indexes,
        "applied_indexes": applied_indexes,
        "appended_sentence_count": len(appended_sentences),
        "safe_sentence_retention": 1.0 if safe_count else None,
        "original_sentence_count": len(original_sentences),
        "original_sentence_retained_count": original_retained_count,
        "original_sentence_retention": (
            round(original_retained_count / len(original_sentences), 4)
            if original_sentences
            else 0.0
        ),
        "original_character_retention": (
            round(retained_character_count / original_character_count, 4)
            if original_character_count
            else 0.0
        ),
        "model_character_share": (
            round(retained_character_count / sum(len(sentence) for sentence in sentences), 4)
            if sentences
            else 0.0
        ),
    }


async def generate_grounded_virtual_human_interview(
    model_name: str,
    context: dict[str, Any],
    question: str,
    scenario: str | None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Generate, locally repair, and guard one end-user interview response."""
    validation_context = {**context, "scenario": scenario}
    raw_output, source = await request_virtual_human_interview(
        model_name,
        validation_context,
        question,
        scenario,
    )
    initial_output = dict(raw_output)
    initial_source = source
    initial_request_failure_type = str(
        initial_output.get("_request_failure_type") or ""
    )
    validated = validate_interview_output(raw_output, validation_context)
    initial_validation = _compact_interview_validation(validated)
    initial_warnings = list(validated.get("warnings") or [])
    hard_repair_needed = _interview_has_hard_failures(validated)
    local_repair_attempted = bool(hard_repair_needed and source == "ollama")
    local_repair_success = False
    local_repair_trace: dict[str, Any] = {}
    if local_repair_attempted:
        repaired_output, repaired_source = await request_virtual_human_interview(
            model_name,
            validation_context,
            question,
            scenario,
            repair_warnings=initial_warnings,
            draft_output=raw_output,
            grounding_issues=(
                list(validated.get("grounding_issues") or [])
                + list(validated.get("expression_issues") or [])
            ),
        )
        repaired = validate_interview_output(repaired_output, validation_context)
        local_repair_trace = dict(repaired_output.get("_local_repair_trace") or {})
        if (
            repaired_source == "ollama"
            and "_local_repair_trace" in repaired_output
            and _interview_output_quality(repaired) < _interview_output_quality(validated)
        ):
            raw_output = repaired_output
            validated = repaired
            source = "ollama_local_repair"
            local_repair_success = not _interview_has_hard_failures(validated)
    sentence_guard_applied = False
    sentence_guard_trace: dict[str, Any] = {}
    if _interview_has_hard_failures(validated) and source.startswith("ollama"):
        guarded_output, sentence_guard_trace = _deterministic_sentence_grounding_guard(
            raw_output,
            validated,
            validation_context,
            question,
        )
        if guarded_output is not None:
            guarded = validate_interview_output(guarded_output, validation_context)
            if (
                not _interview_has_hard_failures(guarded)
                and _interview_output_quality(guarded) < _interview_output_quality(validated)
            ):
                raw_output = guarded_output
                validated = guarded
                source = "ollama_sentence_guard"
                sentence_guard_applied = True
                local_repair_success = False
    guard_reason = "request_or_parse_error" if initial_source.startswith("structured_fallback") else ""
    if _interview_has_hard_failures(validated):
        guard_reason = (
            "grounding_guard"
            if not validated.get("experience_grounded")
            or not validated.get("identity_consistent")
            else "conversation_guard"
        )
        validated = validate_interview_output(
            fallback_virtual_human_interview(
                validation_context,
                question,
                scenario,
            ),
            validation_context,
        )
        source = f"structured_fallback_{guard_reason}"
    if not validated.get("answer"):
        guard_reason = guard_reason or "empty_guard"
        validated = validate_interview_output(
            fallback_virtual_human_interview(
                validation_context,
                question,
                scenario,
            ),
            validation_context,
        )
        source = "structured_fallback"
    generation_path = (
        "fallback"
        if source.startswith("structured_fallback")
        else "sentence_guard"
        if sentence_guard_applied
        else "local_repair"
        if local_repair_success
        else "direct"
    )
    final_trace = (
        sentence_guard_trace
        if generation_path == "sentence_guard"
        else local_repair_trace
        if generation_path == "local_repair"
        else {}
    )
    safe_sentence_retention = final_trace.get("safe_sentence_retention")
    original_sentence_retention = (
        1.0
        if generation_path == "direct"
        else float(final_trace.get("original_sentence_retention") or 0.0)
        if generation_path in {"local_repair", "sentence_guard"}
        else 0.0
    )
    model_character_share = (
        1.0
        if generation_path == "direct"
        else float(final_trace.get("model_character_share") or 0.0)
        if generation_path in {"local_repair", "sentence_guard"}
        else 0.0
    )
    model_answer_retained = (
        generation_path == "direct"
        or generation_path in {"local_repair", "sentence_guard"}
        and original_sentence_retention > 0.0
        and model_character_share >= 0.5
    )
    initial_answer = str(initial_output.get("answer") or "")
    fact_plan = build_interview_fact_plan(validation_context, scenario)
    validated.update(
        {
            "inference_source": source,
            "generation_path": generation_path,
            "resolution_path": generation_path,
            "model_answer_retained": model_answer_retained,
            "initial_source": initial_source,
            "initial_request_failure_type": initial_request_failure_type or None,
            "initial_answer_sha256": hashlib.sha256(
                initial_answer.encode("utf-8")
            ).hexdigest(),
            "initial_answer_length": len(re.sub(r"\s+", "", initial_answer)),
            "initial_validation": initial_validation,
            "initial_warning_count": len(initial_warnings),
            "initial_warnings": initial_warnings,
            "local_repair_attempted": local_repair_attempted,
            "local_repair_success": local_repair_success,
            "local_repair_trace": local_repair_trace,
            "sentence_guard_applied": sentence_guard_applied,
            "sentence_guard_trace": sentence_guard_trace,
            "sentence_replacement_count": len(
                final_trace.get("applied_indexes") or []
            ),
            "sentence_extension_count": int(
                final_trace.get("appended_sentence_count") or 0
            ),
            "safe_sentence_retention": (
                float(safe_sentence_retention)
                if safe_sentence_retention is not None
                else None
            ),
            "original_sentence_retention": original_sentence_retention,
            "model_character_share": model_character_share,
            "original_sentence_retained_count": int(
                final_trace.get("original_sentence_retained_count") or 0
            ) if generation_path != "direct" else len(_interview_sentences(initial_answer)),
            "fallback_reason": guard_reason or None,
            "fact_plan_snapshot": {
                "version": fact_plan["version"],
                "allowed_fact_ids": fact_plan["allowed_fact_ids"],
                "prohibited_inferences": fact_plan["prohibited_inferences"],
                "entry_kinds": {
                    str(entry.get("fact_id")): str(entry.get("kind"))
                    for entry in fact_plan.get("entries") or []
                },
            },
        }
    )
    return validated, source, initial_output


async def request_virtual_human_moderator_summary(
    model_name: str,
    research_run: dict[str, Any],
) -> tuple[str, str]:
    result = research_run.get("result") or {}
    compact_members = [
        {
            "display_name": member.get("display_name"),
            "represented_weight": member.get("represented_weight"),
            "decision_label": (member.get("result") or {}).get("decision_label"),
            "behavior_probability": (member.get("result") or {}).get("behavior_probability"),
            "answer": (member.get("result") or {}).get("answer"),
        }
        for member in result.get("members") or research_run.get("members") or []
    ]
    fallback = (
        f"本次调研完成 {result.get('completed_profiles', 0)}/{len(research_run.get('members') or [])} 个虚拟人。"
        f"按人口权重汇总后的行为概率为 {float(result.get('weighted_probability') or 0) * 100:.1f}%，"
        f"结论为 {result.get('weighted_decision') or 'unknown'}。"
        "逐人回答用于解释差异；该结果来自合成虚拟人访谈，适合探索，不等同于真实市场调查。"
    )
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 700},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是加权虚拟人调研主持人。根据逐人回答和代表人口权重总结共同主题、"
                    "分歧与少数意见。必须以加权结果为总体结论，不得把虚拟人人头比例当成"
                    "现实人口比例，不得把模拟访谈称为真实反馈。只返回JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"问题：{research_run.get('question')}\n"
                    f"场景：{research_run.get('scenario') or '未提供'}\n"
                    f"加权汇总：{json.dumps({key: value for key, value in result.items() if key != 'members'}, ensure_ascii=False)}\n"
                    f"逐人回答：{json.dumps(compact_members, ensure_ascii=False)}\n"
                    "返回格式：{\"summary\":\"包括总体结论、共同主题、关键分歧和少数意见\"}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(response.json().get("message", {}).get("content", ""))
        summary = str(parsed.get("summary") or "").strip() if isinstance(parsed, dict) else ""
        if not summary:
            raise ValueError("moderator summary is empty")
        return summary, "ollama_moderator"
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
        return fallback, "structured_moderator"


def clean_string_list(value: Any, limit: int = 6) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip()[:80] for item in value if str(item).strip()][:limit]


def parse_llm_adjustment(
    raw: dict[str, Any],
    deterministic_probability: float,
) -> tuple[float, str]:
    if raw.get("adjustment_level") is not None or raw.get("stance") is not None:
        return (
            normalize_llm_adjustment_level(
                raw.get("adjustment_level"),
                raw.get("stance"),
            ),
            "baseline_residual_v3",
        )
    if raw.get("adoption_probability") is None:
        return 0.0, "missing_residual_neutral_fallback"
    legacy_probability = clamp_probability(
        raw.get("adoption_probability"),
        deterministic_probability,
    )
    difference = legacy_probability - deterministic_probability
    if difference <= -0.15:
        level = -2.0
    elif difference <= -0.04:
        level = -1.0
    elif difference >= 0.15:
        level = 2.0
    elif difference >= 0.04:
        level = 1.0
    else:
        level = 0.0
    return level, "legacy_probability_converted_to_bounded_residual"


def build_fallback_agent_decision(
    agent: dict[str, Any],
    error: str,
    scenario_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    probability = float(agent["deterministic_probability"])
    decision = classify_adoption_probability(probability)
    return normalize_llm_decision_record({
        **agent,
        "llm_adjustment_level": 0,
        "llm_stance": "neutral",
        "decision": decision,
        "llm_raw_decision": "",
        "willingness_to_pay": None,
        "drivers": [],
        "barriers": [],
        "reason": "LLM 决策不可用，本条使用可解释规则概率回退。",
        "confidence": round(float(agent.get("data_confidence", 0.0)) * 0.7, 3),
        "llm_reported_confidence": None,
        "confidence_penalty": 1.0,
        "status": "fallback",
        "raw_response": {"error": error[:300]},
        "scenario_profile": scenario_profile or {},
    })


def normalize_agent_reason(reason: Any) -> str:
    text = str(reason or "").lower()
    text = re.sub(
        r"(?:agent[\s_:-]*id[\s_:-]*)?(?:agent|persona|source)[\s_:-]*[0-9a-f]{8,}",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:agent|persona|source)[_-]?[0-9a-f]+\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[\W_]+", "", text)


def duplicate_reason_agent_ids(decisions: list[dict[str, Any]]) -> set[str]:
    reason_agents: dict[str, list[str]] = {}
    for decision in decisions:
        if decision.get("status") != "ok":
            continue
        normalized = normalize_agent_reason(decision.get("reason"))
        if not normalized:
            continue
        reason_agents.setdefault(normalized, []).append(decision["agent_id"])
    return {
        agent_id
        for agent_ids in reason_agents.values()
        if len(agent_ids) > 1
        for agent_id in agent_ids
    }


def build_agent_reason_evidence(decision: dict[str, Any]) -> str:
    trait_labels = {
        "innovation_adoption": "创新接受度",
        "price_sensitivity": "价格敏感度",
        "privacy_concern": "隐私担忧",
        "risk_aversion": "风险规避",
        "trust_need": "信任需求",
        "social_influence": "社会影响",
    }
    traits = decision.get("traits") or {}
    ranked_traits = sorted(
        (
            (name, float(value))
            for name, value in traits.items()
            if name in trait_labels and isinstance(value, (int, float))
        ),
        key=lambda item: abs(item[1] - 0.5),
        reverse=True,
    )[:2]
    evidence = [f"{trait_labels[name]} {value:.2f}" for name, value in ranked_traits]
    demographics = decision.get("demographics") or {}
    location = demographics.get("county") or demographics.get("city") or demographics.get("province")
    if location:
        evidence.append(str(location))
    evidence.append(f"规则概率 {float(decision.get('deterministic_probability', 0.0)):.3f}")
    return "、".join(evidence)


def individualize_remaining_duplicate_reasons(
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    duplicate_ids = duplicate_reason_agent_ids(decisions)
    if not duplicate_ids:
        return decisions

    individualized = []
    for decision in decisions:
        if decision["agent_id"] not in duplicate_ids:
            individualized.append(decision)
            continue
        evidence = build_agent_reason_evidence(decision)
        base_reason = str(decision.get("reason") or "模型未提供具体理由").rstrip("。")
        raw_response = dict(decision.get("raw_response") or {})
        raw_response["reason_quality"] = "evidence_enriched_after_duplicate"
        individualized.append(
            {
                **decision,
                "reason": f"{base_reason}。个体依据：{evidence}。"[:500],
                "raw_response": raw_response,
            }
        )

    remaining_ids = duplicate_reason_agent_ids(individualized)
    if not remaining_ids:
        return individualized
    return [
        {
            **decision,
            "reason": (
                f"{str(decision.get('reason') or '').rstrip('。')}；"
                f"样本 {decision['agent_id'][-8:]}。"
            )[:500],
        }
        if decision["agent_id"] in remaining_ids
        else decision
        for decision in individualized
    ]


async def retry_duplicate_agent_reasons(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    duplicate_ids = duplicate_reason_agent_ids(decisions)
    if not duplicate_ids:
        return decisions

    retried_by_agent = {}
    original_by_agent = {item["agent_id"]: item for item in decisions}
    for agent in agents:
        if agent["agent_id"] not in duplicate_ids:
            continue
        retried = await request_ollama_agent_decisions(
            model_name,
            scenario,
            scenario_profile,
            [agent],
            _retry_duplicate_reasons=False,
            _retry_quality_outputs=False,
        )
        retried_decision = retried[0]
        raw_response = dict(retried_decision.get("raw_response") or {})
        raw_response["reason_quality"] = "individual_retry_after_duplicate"
        raw_response["reason_retry"] = {
            "trigger": "duplicate_batch_reason",
            "original_reason": str(
                original_by_agent[agent["agent_id"]].get("reason") or ""
            )[:500],
        }
        retried_by_agent[agent["agent_id"]] = {
            **retried_decision,
            "raw_response": raw_response,
        }
    retried_decisions = [
        retried_by_agent.get(item["agent_id"], item) for item in decisions
    ]
    return individualize_remaining_duplicate_reasons(retried_decisions)


def agent_output_quality_issue_count(decision: dict[str, Any]) -> int:
    if decision.get("status", "ok") != "ok":
        return 100
    return len(decision.get("reason_warnings") or []) + len(
        decision.get("factor_warnings") or []
    ) + len(decision.get("coherence_warnings") or [])


def build_llm_scenario_context(
    scenario_profile: dict[str, Any],
) -> dict[str, Any]:
    relevant_fields = (
        "product_category",
        "product_category_label",
        "financial_context_active",
        "financial_product_type",
        "financial_context_scope",
        "price_amount",
        "regular_monthly_price",
        "introductory_price_amount",
        "promotion_duration_months",
        "effective_first_year_monthly_price",
        "promotion_strength",
        "promotion_types",
        "trial_available",
        "trial_days",
        "refund_guarantee_days",
        "privacy_intensity",
        "data_action_intensity",
        "financial_market_risk",
        "liquidity_constraint",
        "leverage_intensity",
        "financial_assurance",
        "principal_protection",
        "expected_annual_return_pct",
        "borrowing_annual_rate_pct",
        "innovation_fit",
        "trust_requirement",
        "market_competition_intensity",
        "economic_outlook",
        "market_data_active",
        "macro_demand_signal",
        "inflation_pressure",
        "labor_market_pressure",
    )
    return {
        key: scenario_profile[key]
        for key in relevant_fields
        if key in scenario_profile
    }


def build_structured_reason_evidence(
    agent: dict[str, Any],
    scenario_profile: dict[str, Any],
) -> str:
    trait_labels = {
        "innovation_adoption": "创新接受度",
        "price_sensitivity": "价格敏感度",
        "privacy_concern": "隐私担忧",
        "risk_aversion": "风险规避",
        "trust_need": "信任需求",
        "social_influence": "社会影响",
    }
    high_effects = {
        "innovation_adoption": "偏高，增加尝试倾向",
        "social_influence": "偏高，增加外部影响",
        "price_sensitivity": "偏高，增加长期价格压力",
        "privacy_concern": "偏高，增加数据顾虑",
        "risk_aversion": "偏高，增加决策谨慎",
        "trust_need": "偏高，增加信任门槛",
    }
    low_effects = {
        "innovation_adoption": "偏低，降低尝试倾向",
        "social_influence": "偏低，外部推动较弱",
        "price_sensitivity": "偏低，价格阻力较弱",
        "privacy_concern": "偏低，数据顾虑较弱",
        "risk_aversion": "偏低，尝试阻力较弱",
        "trust_need": "偏低，信任门槛较弱",
    }
    traits = agent.get("traits") or {}
    ranked_traits = sorted(
        (
            (name, float(value))
            for name, value in traits.items()
            if name in trait_labels and isinstance(value, (int, float))
        ),
        key=lambda item: abs(item[1] - 0.5),
        reverse=True,
    )[:2]
    evidence = []
    for name, value in ranked_traits:
        effect = (
            high_effects[name]
            if value > 0.55
            else low_effects[name]
            if value < 0.45
            else "接近中性，作用取决于场景"
        )
        evidence.append(f"{trait_labels[name]}{value:.2f}（{effect}）")
    requirement_codes = {
        item["code"]
        for item in build_reason_quality_requirements(
            scenario_profile, traits
        )
    }
    if "financial_data_privacy" in requirement_codes:
        evidence.append(
            "场景要求授权读取账单或消费数据，"
            f"隐私强度{float(scenario_profile.get('privacy_intensity', 0.0) or 0.0):.2f}"
        )
    if "introductory_and_long_term_price" in requirement_codes:
        evidence.append(
            f"首期价格{float(scenario_profile.get('introductory_price_amount', 0.0)):.1f}元，"
            f"之后恢复{float(scenario_profile.get('regular_monthly_price', 0.0)):.1f}元/月"
        )
    if "free_trial" in requirement_codes:
        evidence.append(
            f"免费试用{float(scenario_profile.get('trial_days', 0.0) or 0.0):g}天"
        )
    if "refund_guarantee" in requirement_codes:
        evidence.append(
            f"退款保障{float(scenario_profile.get('refund_guarantee_days', 0.0) or 0.0):g}天"
        )
    if "financial_market_risk" in requirement_codes:
        evidence.append(
            f"市场风险强度{float(scenario_profile.get('financial_market_risk', 0.0) or 0.0):.2f}"
        )
    if "liquidity_constraint" in requirement_codes:
        evidence.append(
            f"流动性约束{float(scenario_profile.get('liquidity_constraint', 0.0) or 0.0):.2f}"
        )
    if "leverage_risk" in requirement_codes:
        evidence.append(
            f"杠杆强度{float(scenario_profile.get('leverage_intensity', 0.0) or 0.0):.2f}"
        )
    if "financial_assurance" in requirement_codes:
        evidence.append(
            f"合规保障强度{float(scenario_profile.get('financial_assurance', 0.0) or 0.0):.2f}"
        )
    return "；".join(evidence)


async def request_ollama_quality_repairs(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    agents_by_id = {item["agent_id"]: item for item in agents}
    repair_items = []
    for decision in decisions:
        agent = agents_by_id.get(decision["agent_id"])
        if agent is None or agent_output_quality_issue_count(decision) <= 0:
            continue
        repair_items.append(
            {
                "agent_id": decision["agent_id"],
                "traits": agent.get("traits") or {},
                "trait_interpretation": build_trait_interpretations(
                    agent.get("traits") or {}
                ),
                "reason_requirements": [
                    {
                        "code": item["code"],
                        "description": item["description"],
                    }
                    for item in build_reason_quality_requirements(
                        scenario_profile, agent.get("traits") or {}
                    )
                ],
                "original_reason": decision.get("llm_reason")
                or decision.get("reason"),
                "quality_warnings": [
                    *(decision.get("reason_warnings") or []),
                    *(decision.get("factor_warnings") or []),
                    *(decision.get("coherence_warnings") or []),
                ],
                "original_stance": decision.get("llm_stance"),
                "original_adjustment_level": decision.get(
                    "llm_adjustment_level"
                ),
                "drivers": decision.get("drivers") or [],
                "barriers": decision.get("barriers") or [],
            }
        )
    if not repair_items:
        return {}
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 1400},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是LLM虚拟人输出质量修复器。统一修复给定adjustment_level、stance、"
                    "reason、drivers和barriers，"
                    "不得改变agent_id或虚构信息。每条修复必须逐项解决quality_warnings，"
                    "满足reason_requirements，并引用至少两个该Agent的具体trait数值。"
                    "adjustment_level只能是-2、-1、0、1、2；stance必须分别对应"
                    "strongly_negative、negative、neutral、positive、strongly_positive。"
                    "负向stance必须有净阻碍依据，正向stance必须有净驱动依据；"
                    "不能通过改写理由掩盖stance与因素方向冲突。"
                    "价格优惠场景必须同时写明首期价格和优惠结束后的长期价格；"
                    "财务管理工具应解释数据授权、隐私或安全，不能虚构投资风险。"
                    "reason使用完整自然语言，不能输出标签串；drivers和barriers仍使用"
                    "简短snake_case标签。只返回JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"场景：{scenario}\n"
                    "结构化场景："
                    f"{json.dumps(build_llm_scenario_context(scenario_profile), ensure_ascii=False)}\n"
                    f"待修复输出：{json.dumps(repair_items, ensure_ascii=False)}\n\n"
                    "返回格式：{\"repairs\":[{\"agent_id\":\"...\","
                    "\"adjustment_level\":0,\"stance\":\"neutral\","
                    "\"reason\":\"...\",\"drivers\":[\"...\"],"
                    "\"barriers\":[\"...\"]}]}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(
            response.json().get("message", {}).get("content", "")
        )
        repairs = parsed.get("repairs", []) if isinstance(parsed, dict) else []
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    return {
        str(item["agent_id"]): item
        for item in repairs
        if isinstance(item, dict) and item.get("agent_id")
    }


async def retry_low_quality_agent_outputs(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    original_by_agent = {item["agent_id"]: item for item in decisions}
    agents_to_retry = [
        agent
        for agent in agents
        if agent_output_quality_issue_count(
            original_by_agent.get(agent["agent_id"], {})
        )
        > 0
    ]
    if not agents_to_retry:
        return decisions
    repairs_by_agent = await request_ollama_quality_repairs(
        model_name,
        scenario,
        scenario_profile,
        agents_to_retry,
        [
            original_by_agent[agent["agent_id"]]
            for agent in agents_to_retry
        ],
    )
    improved_by_agent: dict[str, dict[str, Any]] = {}
    for agent in agents_to_retry:
        agent_id = agent["agent_id"]
        original = original_by_agent[agent_id]
        repair = repairs_by_agent.get(agent_id)
        repaired_raw_response = dict(original.get("raw_response") or {})
        if repair is not None:
            repaired_raw_response["quality_repair_response"] = repair
        else:
            repaired_raw_response[
                "quality_repair_response"
            ] = "missing_model_repair_used_structured_fallback"
        candidate = normalize_llm_decision_record(
            {
                **original,
                "llm_adjustment_level": normalize_llm_adjustment_level(
                    (
                        repair.get(
                            "adjustment_level",
                            original.get("llm_adjustment_level"),
                        )
                        if repair is not None
                        else original.get("llm_adjustment_level")
                    ),
                    (
                        repair.get("stance", original.get("llm_stance"))
                        if repair is not None
                        else original.get("llm_stance")
                    ),
                ),
                "llm_stance": str(
                    (repair.get("stance") if repair is not None else None)
                    or original.get("llm_stance")
                    or "neutral"
                ),
                "reason": str(
                    (repair.get("reason") if repair is not None else None)
                    or original.get("llm_reason")
                    or original.get("reason")
                    or ""
                )[:500],
                "llm_reason": str(
                    (repair.get("reason") if repair is not None else None)
                    or original.get("llm_reason")
                    or original.get("reason")
                    or ""
                )[:500],
                "drivers": clean_string_list(
                    repair.get("drivers")
                    if repair is not None
                    and isinstance(repair.get("drivers"), list)
                    else original.get("drivers")
                ),
                "barriers": clean_string_list(
                    repair.get("barriers")
                    if repair is not None
                    and isinstance(repair.get("barriers"), list)
                    else original.get("barriers")
                ),
                "raw_response": repaired_raw_response,
            }
        )
        if agent_output_quality_issue_count(candidate) > 0:
            evidence = build_structured_reason_evidence(
                agent, scenario_profile
            )
            stance_label = {
                "strongly_negative": "强烈负向",
                "negative": "轻度负向",
                "neutral": "中性",
                "positive": "轻度正向",
                "strongly_positive": "强烈正向",
            }.get(str(candidate.get("llm_stance")), "中性")
            enriched_raw_response = dict(candidate.get("raw_response") or {})
            enriched_raw_response[
                "reason_quality"
            ] = "structured_evidence_replaced_after_quality_repair"
            structured_reason = (
                f"该 Agent 的 LLM 态度为{stance_label}。"
                f"结构化依据：{evidence}。"
            )[:500]
            candidate = normalize_llm_decision_record(
                {
                    **candidate,
                    "reason": structured_reason,
                    "llm_reason": structured_reason,
                    "raw_response": enriched_raw_response,
                }
            )
        original_score = agent_output_quality_issue_count(original)
        candidate_score = agent_output_quality_issue_count(candidate)
        if candidate_score >= original_score:
            continue
        raw_response = dict(candidate.get("raw_response") or {})
        raw_response["quality_retry"] = {
            "trigger": "reason_factor_or_stance_warning",
            "original_issue_count": original_score,
            "replacement_issue_count": candidate_score,
        }
        improved_by_agent[agent_id] = {
            **candidate,
            "raw_response": raw_response,
        }
    return [
        improved_by_agent.get(item["agent_id"], item) for item in decisions
    ]


async def request_ollama_agent_decisions(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    _retry_duplicate_reasons: bool = True,
    _retry_quality_outputs: bool = True,
) -> list[dict[str, Any]]:
    if len(agents) > OLLAMA_AGENT_BATCH_SIZE:
        decisions = []
        for start in range(0, len(agents), OLLAMA_AGENT_BATCH_SIZE):
            decisions.extend(
                await request_ollama_agent_decisions(
                    model_name,
                    scenario,
                    scenario_profile,
                    agents[start : start + OLLAMA_AGENT_BATCH_SIZE],
                    _retry_duplicate_reasons=False,
                    _retry_quality_outputs=False,
                )
            )
        if _retry_quality_outputs:
            decisions = await retry_low_quality_agent_outputs(
                model_name, scenario, scenario_profile, agents, decisions
            )
        if _retry_duplicate_reasons:
            decisions = await retry_duplicate_agent_reasons(
                model_name, scenario, scenario_profile, agents, decisions
            )
        return decisions

    prompt_agents = [
        {
            "agent_id": agent["agent_id"],
            "source_agent_id": agent.get("source_agent_id"),
            "behavioral_variant": agent.get("behavioral_variant"),
            "behavioral_variant_label": agent.get("behavioral_variant_label"),
            "persona_weight_share": agent.get("persona_weight_share"),
            "represented_weight": agent["represented_weight"],
            "demographics": agent["demographics"],
            "traits": agent["traits"],
            "trait_interpretation": build_trait_interpretations(agent["traits"]),
            "dynamic_baseline_probability": agent.get(
                "dynamic_baseline_probability"
            ),
            "reason_requirements": [
                {
                    "code": item["code"],
                    "description": item["description"],
                }
                for item in build_reason_quality_requirements(
                    scenario_profile, agent["traits"]
                )
            ],
            "data_confidence": agent["data_confidence"],
        }
        for agent in agents
    ]
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_predict": 2200},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是合成人口行为模拟器。只能依据给定人口特征、traits、数据置信度和场景判断，"
                    "你看不到每个Agent的规则概率；dynamic_baseline_probability只是产品类别、目标人群"
                    "和历史反馈形成的群体先验。你必须判断该虚拟人相对其透明规则预测还应向上或向下修正，"
                    "不要输出未经校准的绝对采用概率。"
                    "不要补充未提供的身份或经历，不要使用群体刻板印象。为每个 agent 独立返回决策。"
                    "traits方向必须严格遵守trait_interpretation：price_sensitivity、privacy_concern、"
                    "risk_aversion和trust_need越高通常阻力越强；innovation_adoption和social_influence"
                    "越高通常驱动力越强。不得把0.55以上描述为较低，也不得把0.45以下描述为较高。"
                    "adjustment_level只能是-2、-1、0、1、2，分别表示强烈降低、轻度降低、"
                    "不调整、轻度提高、强烈提高；stance必须分别写strongly_negative、negative、"
                    "neutral、positive、strongly_positive。后端会将它转换为有界log-odds残差，"
                    "再按质量权重与Rule结合。不要输出adoption_probability或decision字段。"
                    "drivers和barriers只能填写简短snake_case因素标签，不能写完整句子；"
                    "可使用high_innovation_adoption、low_risk_aversion、affordable_price、free_trial、"
                    "promotion_incentive、refund_guarantee、financial_assurance、financial_market_risk、"
                    "liquidity_constraint、leverage_risk、high_price_sensitivity、high_privacy_concern、"
                    "high_trust_need、weak_product_fit等。"
                    "drivers只能放提高采用概率的因素，barriers只能放降低采用概率的因素；"
                    "low_risk_aversion、affordable_price和free_trial属于drivers，"
                    "high_price_sensitivity和high_privacy_concern属于barriers。"
                    "stance必须与drivers/barriers的净方向一致：负向stance需要阻碍强于驱动，"
                    "正向stance需要驱动强于阻碍；强烈方向必须有清楚的净方向证据。"
                    "promotion_strength只表示首期激励，长期付费压力必须依据regular_monthly_price和"
                    "long_term_price_intensity；不得把introductory_price当作永久价格。"
                    "金融场景中，financial_market_risk、liquidity_constraint和leverage_intensity越高"
                    "通常阻力越强，financial_assurance越高通常越能降低风险与信任门槛。"
                    "expected_annual_return_pct、borrowing_annual_rate_pct、inflation_rate_pct只是场景声明，"
                    "不是实时市场数据或已验证收益，不得将预期收益描述成保证收益。"
                    "只有trial_available=true时才能输出free_trial；只有refund_guarantee存在时才能输出"
                    "refund_guarantee；所有drivers和barriers都必须能在结构化场景或Agent traits中找到证据。"
                    "每个agent只需满足其reason_requirements列出的场景证据要求；财务管理工具重点解释"
                    "数据授权、隐私和安全，投资、借贷、存款或保险产品才根据实际字段解释市场风险、"
                    "流动性、杠杆或合规保障。不得把记账、预算或消费分析工具当成投资产品。"
                    "每条reason必须引用该agent至少两个已提供的具体特征或数值，并说明它们如何与场景相互作用；"
                    "reason必须使用完整自然语言，不能返回标签串；不同agent不得复用相同reason，"
                    "也不能只替换agent名称。"
                    "不确定时使用adjustment_level=0并降低confidence。只返回JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"场景：{scenario}\n"
                    "结构化场景："
                    f"{json.dumps(build_llm_scenario_context(scenario_profile), ensure_ascii=False)}\n"
                    f"Agents：{json.dumps(prompt_agents, ensure_ascii=False)}\n\n"
                    "返回格式：{\"decisions\":[{\"agent_id\":\"...\","
                    "\"adjustment_level\":0,\"stance\":\"neutral\","
                    "\"willingness_to_pay\":null,\"drivers\":[\"...\"],"
                    "\"barriers\":[\"...\"],\"reason\":\"引用至少两个本Agent具体特征的理由\","
                    "\"confidence\":0.0}]}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        parsed = parse_json_object(content)
        raw_decisions = parsed.get("decisions", []) if isinstance(parsed, dict) else []
        by_agent = {
            str(item.get("agent_id")): item
            for item in raw_decisions
            if isinstance(item, dict) and item.get("agent_id")
        }
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return [
            build_fallback_agent_decision(agent, str(exc), scenario_profile)
            for agent in agents
        ]

    decisions = []
    missing_agents = []
    for agent in agents:
        raw = by_agent.get(agent["agent_id"])
        if raw is None:
            missing_agents.append(agent)
            decisions.append(
                build_fallback_agent_decision(
                    agent, "missing agent decision", scenario_profile
                )
            )
            continue
        deterministic = float(agent["deterministic_probability"])
        adjustment_level, adjustment_source = parse_llm_adjustment(
            raw,
            deterministic,
        )
        raw_decision = str(raw.get("decision", "")).strip().lower()
        willingness_to_pay = raw.get("willingness_to_pay")
        try:
            willingness_to_pay = max(float(willingness_to_pay), 0.0) if willingness_to_pay is not None else None
        except (TypeError, ValueError):
            willingness_to_pay = None
        drivers = clean_string_list(raw.get("drivers"))
        barriers = clean_string_list(raw.get("barriers"))
        llm_reason = str(raw.get("reason", "未提供理由。"))[:500]
        reason_warnings = detect_reason_trait_direction_warnings(
            agent.get("traits") or {}, llm_reason
        )
        reported_confidence = clamp_probability(
            raw.get("confidence"), agent.get("data_confidence", 0.0)
        )
        decision_record = normalize_llm_decision_record(
            {
                **agent,
                "llm_adjustment_level": adjustment_level,
                "llm_stance": llm_stance_from_adjustment(adjustment_level),
                "decision": raw_decision,
                "llm_raw_decision": raw_decision,
                "willingness_to_pay": willingness_to_pay,
                "drivers": drivers,
                "barriers": barriers,
                "reason": llm_reason,
                "llm_reason": llm_reason,
                "reason_warnings": reason_warnings,
                "confidence": reported_confidence,
                "llm_reported_confidence": reported_confidence,
                "reason_evidence_required": True,
                "status": "ok",
                "raw_response": {
                    **raw,
                    "adjustment_source": adjustment_source,
                },
                "scenario_profile": scenario_profile,
            }
        )
        decisions.append(decision_record)
    if missing_agents and len(agents) > 1:
        retried = []
        for missing_agent in missing_agents:
            retried.extend(
                await request_ollama_agent_decisions(
                    model_name,
                    scenario,
                    scenario_profile,
                    [missing_agent],
                    _retry_duplicate_reasons=False,
                    _retry_quality_outputs=False,
                )
            )
        retried_by_agent = {item["agent_id"]: item for item in retried}
        decisions = [retried_by_agent.get(item["agent_id"], item) for item in decisions]
    if _retry_quality_outputs:
        decisions = await retry_low_quality_agent_outputs(
            model_name, scenario, scenario_profile, agents, decisions
        )
    if _retry_duplicate_reasons and len(agents) > 1:
        decisions = await retry_duplicate_agent_reasons(
            model_name, scenario, scenario_profile, agents, decisions
        )
    return decisions


def aggregate_repeated_llm_decisions(
    decision_runs: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not decision_runs:
        return [], {
            "quality": "unavailable",
            "repeats": 0,
            "warning": "没有可用于稳定性分析的 LLM 运行。",
        }

    ordered_agent_ids = [item["agent_id"] for item in decision_runs[0]]
    run_maps = [
        {item["agent_id"]: item for item in run}
        for run in decision_runs
    ]
    aggregated: list[dict[str, Any]] = []
    for agent_id in ordered_agent_ids:
        candidates = [run[agent_id] for run in run_maps if agent_id in run]
        successful = [
            item for item in candidates if item.get("status", "ok") == "ok"
        ]
        usable = successful or candidates
        residual_mode = any(
            item.get("llm_adjustment_level") is not None for item in usable
        )
        adjustment_levels = [
            float(item.get("llm_adjustment_level", 0.0) or 0.0)
            for item in usable
        ]
        mean_adjustment_level = (
            statistics.fmean(adjustment_levels)
            if adjustment_levels
            else 0.0
        )
        stances = [
            llm_stance_from_adjustment(level)
            for level in adjustment_levels
        ]
        probabilities = [float(item.get("llm_probability", 0.0)) for item in usable]
        mean_probability = statistics.fmean(probabilities) if probabilities else 0.0
        probability_std = (
            statistics.pstdev(probabilities) if len(probabilities) > 1 else 0.0
        )
        labels = [classify_adoption_probability(value) for value in probabilities]
        label_counts = {label: labels.count(label) for label in set(labels)}
        majority_label = (
            max(label_counts, key=lambda label: (label_counts[label], label))
            if label_counts
            else "uncertain"
        )
        label_agreement = (
            label_counts.get(majority_label, 0) / len(labels) if labels else 0.0
        )
        representative = min(
            usable,
            key=lambda item: (
                abs(float(item.get("llm_probability", 0.0)) - mean_probability),
                -float(item.get("llm_reported_confidence", item.get("confidence", 0.0))),
            ),
        )
        raw_labels = [
            str(item.get("llm_raw_decision") or "").lower()
            for item in usable
            if str(item.get("llm_raw_decision") or "").lower()
            not in {"", "missing"}
        ]
        raw_label_counts = {
            label: raw_labels.count(label) for label in set(raw_labels) if label
        }
        majority_raw_label = (
            max(raw_label_counts, key=lambda label: (raw_label_counts[label], label))
            if raw_label_counts
            else ""
        )
        reported_confidences = [
            float(item.get("llm_reported_confidence", item.get("confidence", 0.0)))
            for item in usable
        ]
        raw_response = dict(representative.get("raw_response") or {})
        raw_response["stability_repeats"] = len(decision_runs)
        raw_response["stability_probabilities"] = [
            round(value, 3) for value in probabilities
        ]
        aggregated.append(
            normalize_llm_decision_record(
                {
                    **representative,
                    "llm_probability": round(mean_probability, 3),
                    "llm_adjustment_level": (
                        round(mean_adjustment_level, 3)
                        if residual_mode
                        else None
                    ),
                    "llm_stance": (
                        llm_stance_from_adjustment(mean_adjustment_level)
                        if residual_mode
                        else None
                    ),
                    "llm_raw_decision": majority_raw_label,
                    "decision": "",
                    "llm_reported_confidence": round(
                        statistics.fmean(reported_confidences), 3
                    ),
                    "confidence": round(statistics.fmean(reported_confidences), 3),
                    "status": "ok" if successful else "fallback",
                    "raw_response": raw_response,
                    "llm_stability": {
                        "repeats": len(decision_runs),
                        "successful_repeats": len(successful),
                        "mean_probability": round(mean_probability, 3),
                        "probability_standard_deviation": round(probability_std, 4),
                        "minimum_probability": round(min(probabilities), 3)
                        if probabilities
                        else 0.0,
                        "maximum_probability": round(max(probabilities), 3)
                        if probabilities
                        else 0.0,
                        "label_agreement": round(label_agreement, 4),
                        "label_flip": len(set(labels)) > 1,
                        "stance_agreement": (
                            round(
                                max(stances.count(value) for value in set(stances))
                                / len(stances),
                                4,
                            )
                            if stances
                            else 0.0
                        ),
                        "stance_flip": len(set(stances)) > 1,
                        "mean_adjustment_level": round(
                            mean_adjustment_level,
                            3,
                        ),
                    },
                }
            )
        )

    sample_weight = sum(
        float(item.get("represented_weight", 0.0)) for item in aggregated
    )
    weighted_std = (
        sum(
            float(item.get("llm_stability", {}).get("probability_standard_deviation", 0.0))
            * float(item.get("represented_weight", 0.0))
            for item in aggregated
        )
        / sample_weight
        if sample_weight
        else 0.0
    )
    label_flip_count = sum(
        1
        for item in aggregated
        if item.get("llm_stability", {}).get("label_flip")
        or item.get("llm_stability", {}).get("stance_flip")
    )
    unstable_agent_count = sum(
        1
        for item in aggregated
        if float(
            item.get("llm_stability", {}).get("probability_standard_deviation", 0.0)
        )
        > 0.08
        or float(item.get("llm_stability", {}).get("label_agreement", 1.0)) < 0.67
    )
    repeat_count = len(decision_runs)
    if repeat_count < 2:
        quality = "unavailable"
    elif unstable_agent_count:
        quality = "unstable"
    elif weighted_std > 0.03 or label_flip_count:
        quality = "mixed"
    else:
        quality = "stable"
    warning = None
    if quality == "unstable":
        warning = (
            f"{unstable_agent_count}/{len(aggregated)} 个 Agent 的重复 LLM 判断波动较大；"
            "请增加重复次数、更换模型或降低 LLM 权重。"
        )
    elif quality == "unavailable":
        warning = "本轮只运行 1 次 LLM，无法评估模型随机波动。"
    diagnostics = {
        "version": "llm_repeat_stability_v1",
        "repeats": repeat_count,
        "quality": quality,
        "weighted_probability_standard_deviation": round(weighted_std, 4),
        "label_flip_count": label_flip_count,
        "unstable_agent_count": unstable_agent_count,
        "warning": warning,
    }
    return aggregated, diagnostics


async def request_repeated_ollama_agent_decisions(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decision_runs = []
    for _ in range(repeats):
        decision_runs.append(
            await request_ollama_agent_decisions(
                model_name, scenario, scenario_profile, agents
            )
        )
    return aggregate_repeated_llm_decisions(decision_runs)


def build_structured_journey_reason(
    agent: dict[str, Any],
    stage: str,
    stance: str,
) -> str:
    trait_labels = {
        "innovation_adoption": "创新接受度",
        "price_sensitivity": "价格敏感度",
        "privacy_concern": "隐私担忧",
        "risk_aversion": "风险规避",
        "trust_need": "信任需求",
        "social_influence": "社会影响",
    }
    ranked = sorted(
        [
            (name, float(value))
            for name, value in (agent.get("traits") or {}).items()
            if name in trait_labels and isinstance(value, (int, float))
        ],
        key=lambda item: abs(item[1] - 0.5),
        reverse=True,
    )[:2]
    evidence = "、".join(
        f"{trait_labels[name]}{value:.2f}" for name, value in ranked
    )
    stance_label = {
        "strongly_negative": "强烈负向",
        "negative": "轻度负向",
        "neutral": "中性",
        "positive": "轻度正向",
        "strongly_positive": "强烈正向",
    }.get(stance, "中性")
    return (
        f"在{STAGE_LABELS.get(stage, stage)}阶段，LLM 态度为{stance_label}；"
        f"本 Agent 的结构化依据为{evidence or '可用特征不足'}。"
    )


def normalize_journey_stage_signal(
    agent: dict[str, Any],
    stage: str,
    raw: dict[str, Any] | None,
) -> dict[str, Any]:
    raw = raw or {}
    missing = not bool(raw)
    level = normalize_llm_adjustment_level(
        raw.get("adjustment_level"),
        raw.get("stance"),
    )
    expected_stance = llm_stance_from_adjustment(level)
    raw_stance = str(raw.get("stance") or "").strip().lower()
    drivers = clean_string_list(raw.get("drivers"))
    barriers = clean_string_list(raw.get("barriers"))
    reason = str(raw.get("reason") or "").strip()[:500]
    warnings: list[str] = []
    if missing:
        warnings.append("LLM 未返回该阶段，已使用中性 residual。")
        level = 0.0
        expected_stance = "neutral"
    elif raw_stance and raw_stance != expected_stance:
        warnings.append("stance 与 adjustment_level 不一致，已按等级统一。")
    if level > 0 and (not drivers or len(barriers) > len(drivers)):
        warnings.append("正向 residual 缺少净驱动因素。")
    if level < 0 and (not barriers or len(drivers) > len(barriers)):
        warnings.append("负向 residual 缺少净阻碍因素。")
    if level == 0 and abs(len(drivers) - len(barriers)) > 1:
        warnings.append("中性 residual 与 drivers/barriers 净方向不一致。")
    trait_names = [
        name
        for name in (agent.get("traits") or {})
        if name in reason
        or {
            "innovation_adoption": "创新接受度",
            "price_sensitivity": "价格敏感度",
            "privacy_concern": "隐私担忧",
            "risk_aversion": "风险规避",
            "trust_need": "信任需求",
            "social_influence": "社会影响",
        }.get(name, "")
        in reason
    ]
    reason_source = "llm"
    if len(set(trait_names)) < 2:
        warnings.append("理由未引用至少两个本 Agent traits，已使用结构化理由。")
        reason = build_structured_journey_reason(
            agent,
            stage,
            expected_stance,
        )
        reason_source = "structured_fallback"
    confidence = clamp_probability(
        raw.get("confidence"),
        agent.get("data_confidence", 0.5),
    )
    if missing:
        quality_weight = 0.0
    elif warnings:
        quality_weight = 0.10
    else:
        quality_weight = min(0.45, 0.225 + 0.225 * confidence)
    return {
        "stage": stage,
        "adjustment_level": round(level, 3),
        "stance": expected_stance,
        "drivers": drivers,
        "barriers": barriers,
        "reason": reason,
        "reason_source": reason_source,
        "confidence": round(confidence, 3),
        "quality_weight": round(quality_weight, 4),
        "warnings": warnings,
        "status": "fallback" if missing else "ok",
        "raw_response": raw,
    }


async def request_ollama_journey_decisions(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(agents) > OLLAMA_JOURNEY_BATCH_SIZE:
        decisions: list[dict[str, Any]] = []
        for start in range(0, len(agents), OLLAMA_JOURNEY_BATCH_SIZE):
            decisions.extend(
                await request_ollama_journey_decisions(
                    model_name,
                    scenario,
                    scenario_profile,
                    agents[start : start + OLLAMA_JOURNEY_BATCH_SIZE],
                )
            )
        return decisions
    active_stages = (
        agents[0].get("rule_journey", {}).get("active_stages", [])
        if agents
        else []
    )
    prompt_agents = [
        {
            "agent_id": agent["agent_id"],
            "behavioral_variant": agent.get("behavioral_variant"),
            "demographics": agent.get("demographics", {}),
            "traits": agent.get("traits", {}),
            "data_confidence": agent.get("data_confidence"),
            "virtual_human_runtime": agent.get("virtual_human_runtime", {}),
        }
        for agent in agents
    ]
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.15, "num_predict": 3600},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是多阶段合成人口行为模拟器。对每个 Agent 的每个 active_stage "
                    "分别判断相对透明 Rule 的修正方向，不得输出绝对概率。"
                    "adjustment_level 只能是 -2、-1、0、1、2，stance 必须对应 "
                    "strongly_negative、negative、neutral、positive、strongly_positive。"
                    "awareness=认知，consideration=考虑，trial=试用，purchase=购买，"
                    "renewal=续费，retention=留存。免费试用主要影响 trial，首期价格主要"
                    "影响 purchase，恢复后的正常价格主要影响 renewal/retention。"
                    "愿意试用不等于愿意购买或续费。drivers 只放正向 snake_case 标签，"
                    "barriers 只放负向 snake_case 标签；stance 必须与净因素方向一致。"
                    "每条 reason 必须引用该 Agent 至少两个具体 trait 名称和数值。"
                    "不得虚构使用体验、满意度、身份、收入或真实市场结果。只返回 JSON。"
                    "virtual_human_runtime 中的内容只属于模拟访谈证据，可用于保持该 Agent "
                    "自身前后一致，但不得称为真实使用反馈。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"场景：{scenario}\n"
                    f"结构化场景：{json.dumps(build_llm_scenario_context(scenario_profile), ensure_ascii=False)}\n"
                    f"active_stages：{json.dumps(active_stages, ensure_ascii=False)}\n"
                    f"Agents：{json.dumps(prompt_agents, ensure_ascii=False)}\n\n"
                    "返回格式：{\"agents\":[{\"agent_id\":\"...\",\"stages\":["
                    "{\"stage\":\"awareness\",\"adjustment_level\":0,"
                    "\"stance\":\"neutral\",\"drivers\":[],\"barriers\":[],"
                    "\"reason\":\"...\",\"confidence\":0.0}]}]}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(
            response.json().get("message", {}).get("content", "")
        )
        raw_agents = parsed.get("agents", []) if isinstance(parsed, dict) else []
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
        raw_agents = []
    raw_by_agent = {
        str(item.get("agent_id")): item
        for item in raw_agents
        if isinstance(item, dict) and item.get("agent_id")
    }
    missing_by_agent: dict[str, list[str]] = {}
    for agent in agents:
        raw_agent = raw_by_agent.get(agent["agent_id"], {})
        returned_stages = {
            str(item.get("stage"))
            for item in raw_agent.get("stages", [])
            if isinstance(item, dict) and item.get("stage")
        }
        missing = [stage for stage in active_stages if stage not in returned_stages]
        if missing:
            missing_by_agent[agent["agent_id"]] = missing
    if missing_by_agent:
        retry_agents = [
            {
                **item,
                "missing_stages": missing_by_agent[item["agent_id"]],
            }
            for item in prompt_agents
            if item["agent_id"] in missing_by_agent
        ]
        retry_payload = {
            "model": model_name,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 2200},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你正在补齐多阶段合成人口模拟中缺失的阶段。只返回每个 Agent "
                        "missing_stages 中列出的阶段，不重复其他阶段。adjustment_level "
                        "只能是 -2、-1、0、1、2；stance 必须依次对应 strongly_negative、"
                        "negative、neutral、positive、strongly_positive。正向修正至少给出"
                        "一个 drivers，负向修正至少给出一个 barriers；drivers 只放正向"
                        " snake_case 标签，barriers 只放负向 snake_case 标签。每条 reason "
                        "必须引用该 Agent 至少两个 trait 名称和数值；不得输出绝对概率或"
                        "虚构事实。只返回 JSON。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"场景：{scenario}\n"
                        f"结构化场景：{json.dumps(build_llm_scenario_context(scenario_profile), ensure_ascii=False)}\n"
                        f"待补齐 Agents：{json.dumps(retry_agents, ensure_ascii=False)}\n\n"
                        "返回格式：{\"agents\":[{\"agent_id\":\"...\",\"stages\":["
                        "{\"stage\":\"...\",\"adjustment_level\":0,"
                        "\"stance\":\"neutral\",\"drivers\":[],\"barriers\":[],"
                        "\"reason\":\"...\",\"confidence\":0.0}]}]}"
                    ),
                },
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                retry_response = await client.post(OLLAMA_URL, json=retry_payload)
                retry_response.raise_for_status()
            retry_parsed = parse_json_object(
                retry_response.json().get("message", {}).get("content", "")
            )
            retry_agents_raw = (
                retry_parsed.get("agents", [])
                if isinstance(retry_parsed, dict)
                else []
            )
        except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
            retry_agents_raw = []
        for retry_agent in retry_agents_raw:
            if not isinstance(retry_agent, dict):
                continue
            agent_id = str(retry_agent.get("agent_id") or "")
            if agent_id not in missing_by_agent:
                continue
            allowed = set(missing_by_agent[agent_id])
            recovered = [
                item
                for item in retry_agent.get("stages", [])
                if isinstance(item, dict) and item.get("stage") in allowed
            ]
            raw_agent = raw_by_agent.setdefault(
                agent_id, {"agent_id": agent_id, "stages": []}
            )
            raw_agent.setdefault("stages", []).extend(recovered)
            raw_agent["targeted_retry"] = {
                "attempted_stages": missing_by_agent[agent_id],
                "recovered_stages": [
                    str(item.get("stage")) for item in recovered
                ],
            }
    decisions = []
    for agent in agents:
        raw_agent = raw_by_agent.get(agent["agent_id"], {})
        raw_stage_map = {
            str(item.get("stage")): item
            for item in raw_agent.get("stages", [])
            if isinstance(item, dict) and item.get("stage")
        }
        signals = {
            stage: normalize_journey_stage_signal(
                agent,
                stage,
                raw_stage_map.get(stage),
            )
            for stage in active_stages
        }
        agent_journey = apply_journey_residuals(
            agent["rule_journey"],
            signals,
        )
        decisions.append(
            {
                "agent_id": agent["agent_id"],
                "source_agent_id": agent.get("source_agent_id"),
                "behavioral_variant": agent.get("behavioral_variant"),
                "behavioral_variant_label": agent.get(
                    "behavioral_variant_label"
                ),
                "persona_weight_share": agent.get(
                    "persona_weight_share", 1.0
                ),
                "represented_weight": agent.get("represented_weight", 0.0),
                "demographics": agent.get("demographics", {}),
                "traits": agent.get("traits", {}),
                "rule_journey": agent.get("rule_journey", {}),
                "continuous_memory": agent.get("continuous_memory", {}),
                "virtual_human_runtime": agent.get("virtual_human_runtime", {}),
                "stage_signals": signals,
                "behavior_journey": agent_journey,
                "status": (
                    "ok"
                    if any(
                        signal["status"] == "ok"
                        for signal in signals.values()
                    )
                    else "fallback"
                ),
                "raw_response": raw_agent,
            }
        )
    return decisions


def aggregate_repeated_journey_decisions(
    decision_runs: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not decision_runs:
        return [], {
            "quality": "unavailable",
            "repeats": 0,
            "warning": "没有 Journey LLM 运行。",
        }
    agent_ids = [item["agent_id"] for item in decision_runs[0]]
    run_maps = [
        {item["agent_id"]: item for item in run} for run in decision_runs
    ]
    aggregated = []
    unstable_stage_count = 0
    for agent_id in agent_ids:
        candidates = [mapping[agent_id] for mapping in run_maps if agent_id in mapping]
        representative = candidates[0]
        active_stages = representative["behavior_journey"]["active_stages"]
        stage_signals = {}
        for stage in active_stages:
            signals = [
                candidate["stage_signals"][stage]
                for candidate in candidates
            ]
            levels = [
                float(signal.get("adjustment_level", 0.0))
                for signal in signals
            ]
            mean_level = statistics.fmean(levels)
            stances = [
                llm_stance_from_adjustment(level) for level in levels
            ]
            warnings = list(
                dict.fromkeys(
                    warning
                    for signal in signals
                    for warning in signal.get("warnings", [])
                )
            )
            stance_flip = len(set(stances)) > 1
            if stance_flip:
                warnings.append("重复运行的阶段 stance 不稳定，残差权重已限制。")
                unstable_stage_count += 1
            quality_weight = statistics.fmean(
                float(signal.get("quality_weight", 0.0))
                for signal in signals
            )
            if stance_flip:
                quality_weight = min(quality_weight, 0.10)
            chosen = min(
                signals,
                key=lambda signal: abs(
                    float(signal.get("adjustment_level", 0.0)) - mean_level
                ),
            )
            stage_signals[stage] = {
                **chosen,
                "adjustment_level": round(mean_level, 3),
                "stance": llm_stance_from_adjustment(mean_level),
                "quality_weight": round(quality_weight, 4),
                "warnings": warnings,
                "stability": {
                    "repeats": len(candidates),
                    "levels": [round(level, 3) for level in levels],
                    "stance_flip": stance_flip,
                },
            }
        aggregated.append(
            {
                **representative,
                "stage_signals": stage_signals,
                "behavior_journey": apply_journey_residuals(
                    representative["behavior_journey"],
                    stage_signals,
                ),
            }
        )
    diagnostics = {
        "version": "journey_llm_stability_v1",
        "repeats": len(decision_runs),
        "quality": (
            "unavailable"
            if len(decision_runs) < 2
            else "unstable"
            if unstable_stage_count
            else "stable"
        ),
        "unstable_stage_count": unstable_stage_count,
        "warning": (
            "本轮只运行 1 次 LLM，无法评估阶段 stance 波动。"
            if len(decision_runs) < 2
            else None
        ),
    }
    return aggregated, diagnostics


async def request_repeated_ollama_journey_decisions(
    model_name: str,
    scenario: str,
    scenario_profile: dict[str, Any],
    agents: list[dict[str, Any]],
    repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs = []
    for _ in range(repeats):
        runs.append(
            await request_ollama_journey_decisions(
                model_name,
                scenario,
                scenario_profile,
                agents,
            )
        )
    return aggregate_repeated_journey_decisions(runs)


def structured_continuous_comparison_analysis(
    comparison: dict[str, Any],
    model_name: str,
    *,
    source: str = "structured_fallback",
) -> dict[str, Any]:
    metrics = comparison.get("metrics", {})
    target_stage = str(comparison.get("target_stage") or "purchase")
    target_delta = float(metrics.get(target_stage, {}).get("delta", 0.0))
    purchase_delta = float(metrics.get("purchase", {}).get("delta", 0.0))
    retention_delta = float(metrics.get("retention", {}).get("delta", 0.0))
    churn_delta = float(metrics.get("churn", {}).get("delta", 0.0))
    target_label = f"{STAGE_LABELS.get(target_stage, target_stage)}（{target_stage}）"
    if target_delta > 0.005:
        headline = f"{target_label}相比上一期上升 {target_delta * 100:.1f} 个百分点"
    elif target_delta < -0.005:
        headline = f"{target_label}相比上一期下降 {abs(target_delta) * 100:.1f} 个百分点"
    else:
        headline = f"{target_label}相比上一期基本持平"
    scenario_changes = comparison.get("scenario_changes", [])
    change_descriptions = []
    for change in scenario_changes[:6]:
        previous = change.get("previous")
        current = change.get("current")
        previous_label = "未设置" if previous in (None, "") else str(previous)
        current_label = "未设置" if current in (None, "") else str(current)
        change_descriptions.append(
            f"{change.get('label') or change.get('field')}："
            f"{previous_label} → {current_label}"
        )
    if change_descriptions:
        scenario_note = "结构化场景变化：" + "；".join(change_descriptions) + "。"
    elif comparison.get("scenario_changed"):
        scenario_note = "Scenario 文本已改变，但没有识别出可比较的结构化参数变化。"
    else:
        scenario_note = "Scenario 未改变，差异可能来自连续状态继承和模型波动。"
    target_stage_note = ""
    if comparison.get("target_stage_changed"):
        target_stage_note = (
            f"目标阶段从 {comparison.get('previous_target_stage')} 切换为 "
            f"{target_stage}；本次决策分布已按 {target_stage} 统一回看两期。"
        )
    conclusion = str(
        comparison.get("structured_conclusion")
        or f"{headline}。{scenario_note}"
    )
    return {
        "version": "continuous_comparison_analysis_v1",
        "source": source,
        "model_name": model_name,
        "headline": headline,
        "conclusion": conclusion,
        "key_changes": [
            f"购买概率变化 {purchase_delta * 100:+.1f}pp",
            f"留存概率变化 {retention_delta * 100:+.1f}pp",
            f"流失概率变化 {churn_delta * 100:+.1f}pp",
        ],
        "possible_explanations": [
            value for value in (scenario_note, target_stage_note) if value
        ],
        "risks": [
            "这是合成 Agent 的探索性模拟差异，不是真实市场观测。",
            "当前结果不能把 Scenario 变化、记忆继承和 LLM 波动拆分为独立因果效应。",
        ],
        "recommended_action": (
            "保持同一 Cohort 和 Persona 阵容，再运行至少一个对照周期；"
            "真实投放后用观测结果验证方向和幅度。"
        ),
        "confidence_note": "结论可信度受未校准 baseline 和模拟数据边界限制。",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scientific_status": "exploratory_ai_interpretation_not_causal",
    }


def _continuous_ai_claim_conflicts(
    text: str,
    comparison: dict[str, Any],
) -> list[str]:
    conflicts = []
    normalized = re.sub(r"\s+", "", text)
    metrics = comparison.get("metrics", {})
    labels = {"purchase": "购买", "retention": "留存", "churn": "流失"}
    upward = "上升|增加|提高|增长|变高"
    downward = "下降|减少|降低|回落|变低"
    for stage, label in labels.items():
        delta = float(metrics.get(stage, {}).get("delta", 0.0))
        if delta < -0.0005 and re.search(f"{label}.{{0,12}}({upward})", normalized):
            conflicts.append(f"{stage}_direction")
        if delta > 0.0005 and re.search(f"{label}.{{0,12}}({downward})", normalized):
            conflicts.append(f"{stage}_direction")
    regular_price = comparison.get("scenario_values", {}).get(
        "regular_monthly_price", {}
    )
    previous_price = regular_price.get("previous")
    current_price = regular_price.get("current")
    if (
        previous_price not in (None, "")
        and current_price not in (None, "")
        and float(previous_price) == float(current_price)
        and re.search(
            f"(标准月费|常规月费|原价).{{0,12}}({upward}|{downward}|变化)",
            normalized,
        )
    ):
        conflicts.append("regular_price_unchanged")
    return sorted(set(conflicts))


def normalize_continuous_ai_analysis(
    comparison: dict[str, Any],
    model_name: str,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    fallback = structured_continuous_comparison_analysis(
        comparison,
        model_name,
    )
    def as_hypothesis(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        replacements = (
            ("主要是由于", "可能与"),
            ("这是由于", "这可能与"),
            ("产生了", "可能产生"),
            ("影响了", "可能影响"),
            ("导致", "可能伴随"),
        )
        for old, new in replacements:
            text = text.replace(old, new)
        return f"未验证假设：{text}"

    interpretation = str(parsed.get("conclusion") or "").strip()
    explanations = parsed.get("possible_explanations")
    cleaned_explanations = (
        [str(value).strip() for value in explanations if str(value).strip()]
        if isinstance(explanations, list)
        else []
    )
    claim_text = " ".join(
        [
            str(parsed.get("headline") or ""),
            interpretation,
            *cleaned_explanations,
        ]
    )
    conflicts = _continuous_ai_claim_conflicts(claim_text, comparison)
    if not interpretation or conflicts:
        return {
            **fallback,
            "source": "ollama_guarded_fallback" if conflicts else fallback["source"],
            "guardrail_warnings": conflicts,
        }
    result = {
        **fallback,
        "source": "ollama",
        "ai_interpretation": as_hypothesis(interpretation),
        "recommended_action": str(
            parsed.get("recommended_action") or fallback["recommended_action"]
        ).strip(),
        "guardrail_warnings": [],
    }
    if cleaned_explanations:
        result["possible_explanations"] = [
            *fallback["possible_explanations"],
            *[as_hypothesis(value) for value in cleaned_explanations[:3]],
        ]
    return result


async def request_ollama_continuous_comparison_analysis(
    model_name: str,
    comparison: dict[str, Any],
) -> dict[str, Any]:
    fallback = structured_continuous_comparison_analysis(
        comparison,
        model_name,
    )
    prompt_comparison = {
        "from_period": comparison.get("from_period"),
        "to_period": comparison.get("to_period"),
        "from_date": comparison.get("from_date"),
        "to_date": comparison.get("to_date"),
        "months_advanced": comparison.get("months_advanced"),
        "target_stage": comparison.get("target_stage"),
        "previous_target_stage": comparison.get("previous_target_stage"),
        "target_stage_changed": comparison.get("target_stage_changed"),
        "scenario_changed": comparison.get("scenario_changed"),
        "scenario_changes": comparison.get("scenario_changes", []),
        "scenario_values": comparison.get("scenario_values", {}),
        "previous_scenario": str(comparison.get("previous_scenario") or "")[:800],
        "current_scenario": str(comparison.get("current_scenario") or "")[:800],
        "metrics": comparison.get("metrics", {}),
        "previous_decisions": comparison.get("previous_decisions", {}),
        "current_decisions": comparison.get("current_decisions", {}),
        "persona_changes": comparison.get("persona_changes", [])[:12],
    }
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 1200},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是合成人口连续模拟分析员。只能使用输入中的周期指标、Scenario "
                    "和 Persona 差异，不得虚构真实反馈、市场事实或因果关系。必须明确区分"
                    "观测到的模拟差异与可能解释；Scenario 变化、状态继承和模型波动只能作为"
                    "可能原因。必须以 scenario_changes 为准：未变化的参数不得描述为上涨或"
                    "下降；指标方向必须与 delta 的正负一致。输出简洁中文 JSON。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"周期对比：{json.dumps(prompt_comparison, ensure_ascii=False)}\n\n"
                    "返回格式：{\"headline\":\"一句话结论\","
                    "\"conclusion\":\"综合分析\",\"key_changes\":[\"...\"],"
                    "\"possible_explanations\":[\"...\"],\"risks\":[\"...\"],"
                    "\"recommended_action\":\"下一步动作\","
                    "\"confidence_note\":\"可信度说明\"}"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        parsed = parse_json_object(
            response.json().get("message", {}).get("content", "")
        )
        if not isinstance(parsed, dict):
            return fallback
        return normalize_continuous_ai_analysis(
            comparison,
            model_name,
            parsed,
        )
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError):
        return fallback


def aggregate_journey_stage_signals(
    agents: list[dict[str, Any]],
    active_stages: list[str],
) -> dict[str, dict[str, Any]]:
    total_weight = sum(
        float(agent.get("represented_weight", 0.0)) for agent in agents
    )
    aggregated: dict[str, dict[str, Any]] = {}
    for stage in active_stages:
        weighted_signals = [
            (
                agent["stage_signals"][stage],
                float(agent.get("represented_weight", 0.0)),
            )
            for agent in agents
            if stage in agent.get("stage_signals", {})
        ]
        denominator = sum(weight for _, weight in weighted_signals)
        if denominator <= 0:
            aggregated[stage] = {
                "adjustment_level": 0.0,
                "stance": "neutral",
                "quality_weight": 0.0,
                "reason": "没有可聚合的阶段 Agent 信号。",
                "drivers": [],
                "barriers": [],
                "warnings": ["阶段 Agent 权重为零。"],
            }
            continue
        level = sum(
            float(signal.get("adjustment_level", 0.0)) * weight
            for signal, weight in weighted_signals
        ) / denominator
        quality_weight = sum(
            float(signal.get("quality_weight", 0.0)) * weight
            for signal, weight in weighted_signals
        ) / denominator
        warnings = list(
            dict.fromkeys(
                warning
                for signal, _ in weighted_signals
                for warning in signal.get("warnings", [])
            )
        )
        drivers = list(
            dict.fromkeys(
                label
                for signal, _ in weighted_signals
                for label in signal.get("drivers", [])
            )
        )[:8]
        barriers = list(
            dict.fromkeys(
                label
                for signal, _ in weighted_signals
                for label in signal.get("barriers", [])
            )
        )[:8]
        aggregated[stage] = {
            "adjustment_level": round(level, 3),
            "stance": llm_stance_from_adjustment(level),
            "quality_weight": round(quality_weight, 4),
            "reason": (
                f"{len(weighted_signals)} 个代表性 Agent 的加权阶段 residual。"
            ),
            "drivers": drivers,
            "barriers": barriers,
            "warnings": warnings,
            "sample_weight": round(denominator, 3),
            "sample_population_coverage": round(
                denominator / total_weight, 4
            )
            if total_weight
            else 0.0,
        }
    return aggregated


async def request_ollama_scenario_fields(
    raw_text: str, model_name: str
) -> tuple[dict[str, Any], list[str]]:
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 700},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是场景结构化解析器。只提取文本明确表达的信息，不推测价格、优惠、"
                    "隐私授权或市场环境。未知值必须写unknown或null。注意否定表达。"
                    "product_category只能是ai_learning、ai_productivity、consumer_subscription、"
                    "ecommerce、social_community、financial_service、health_service、generic；"
                    "target_stage只能是awareness、trial、adoption、purchase、renewal、retention、unknown；"
                    "competition_intensity只能是low、medium、high、unknown；economic_outlook只能是"
                    "expansion、stable、slowdown、recession、unknown。只返回JSON对象。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"场景：{raw_text}\n\n"
                    "返回字段：product_name, product_category, target_stage, target_action, "
                    "competition_intensity, economic_outlook。不要返回额外说明。"
                ),
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        parsed = parse_json_object(content)
        if not isinstance(parsed, dict):
            raise ValueError("Ollama scenario response is not an object")
        return parsed, []
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return {}, [
            f"Ollama parsing unavailable; deterministic parser used ({type(exc).__name__})."
        ]


async def parse_scenario_definition(
    raw_text: str, *, use_llm: bool, model_name: str
) -> dict[str, Any]:
    legacy_profile = analyze_scenario_text(raw_text)
    llm_fields: dict[str, Any] = {}
    warnings: list[str] = []
    if use_llm:
        llm_fields, warnings = await request_ollama_scenario_fields(raw_text, model_name)
    definition = build_scenario_definition(
        raw_text,
        legacy_profile,
        llm_fields=llm_fields or None,
        parser_model=model_name if llm_fields else None,
    )
    return {
        "definition": definition,
        "profile": scenario_definition_to_profile(definition),
        "warnings": warnings,
        "parser_source": definition["provenance"]["parser"],
        "parser_model": definition["provenance"].get("parser_model"),
    }


def resolve_simulation_scenario(
    connection: Any,
    *,
    scenario: str | None,
    scenario_id: str | None,
    scenario_version_id: str | None,
) -> dict[str, Any]:
    if scenario_id:
        resolved = resolve_scenario_reference(
            connection,
            scenario_id=scenario_id,
            scenario_version_id=scenario_version_id,
        )
        if resolved is None:
            raise HTTPException(status_code=404, detail="Scenario 或指定版本不存在。")
        if resolved["scenario_status"] != "confirmed":
            raise HTTPException(
                status_code=409,
                detail="Scenario 尚未确认。请先检查结构化字段并保存为 confirmed。",
            )
        return resolved
    raw_text = str(scenario or "").strip()
    legacy_profile = analyze_scenario_text(raw_text)
    definition = build_scenario_definition(raw_text, legacy_profile)
    return {
        "scenario_id": None,
        "scenario_version_id": None,
        "scenario_name": None,
        "scenario_status": "ad_hoc",
        "raw_text": raw_text,
        "definition": definition,
        "profile": scenario_definition_to_profile(definition),
    }


async def fetch_world_bank_payloads(
    start_year: int, end_year: int
) -> list[Any]:
    payloads = []
    async with httpx.AsyncClient(timeout=45.0) as client:
        for indicator in WORLD_BANK_INDICATORS.values():
            external_code = indicator["external_code"]
            data360_indicator = f"WB_WDI_{external_code.replace('.', '_')}"
            url = f"{WORLD_BANK_DATA360_API_BASE}/data360/data"
            response = await client.get(
                url,
                params={
                    "DATABASE_ID": "WB_WDI",
                    "INDICATOR": data360_indicator,
                    "REF_AREA": "CHN",
                    "timePeriodFrom": str(start_year),
                    "timePeriodTo": str(end_year),
                },
            )
            response.raise_for_status()
            payloads.append(response.json())
    return payloads


@app.get("/market/sources")
async def market_sources() -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_market_sources(connection)
    finally:
        connection.close()


@app.post("/market/sources", status_code=201)
async def market_source_create(request: MarketSourceCreateRequest) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return create_market_source(connection, **request.model_dump())
        except MarketDataValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.get("/market/indicators")
async def market_indicators() -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_market_indicators(connection)
    finally:
        connection.close()


@app.post("/market/indicators", status_code=201)
async def market_indicator_create(
    request: MarketIndicatorCreateRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return create_market_indicator(connection, **request.model_dump())
        except MarketDataValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.post("/market/snapshots/import", status_code=201)
async def market_snapshot_import(
    request: MarketSnapshotImportRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return import_market_snapshots(
                connection,
                source_id=request.source_id,
                file_name=request.file_name,
                content=request.content,
                records=request.records,
                metadata=request.metadata,
            )
        except MarketDataValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.get("/market/snapshots")
async def market_snapshots(
    source_id: str | None = None,
    indicator_id: str | None = None,
    country: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_market_snapshots(
            connection,
            source_id=source_id,
            indicator_id=indicator_id,
            country=country,
            limit=limit,
        )
    finally:
        connection.close()


@app.post("/market/world-bank/sync", status_code=201)
async def market_world_bank_sync(request: WorldBankSyncRequest) -> dict[str, Any]:
    try:
        payloads = await fetch_world_bank_payloads(
            request.start_year, request.end_year
        )
        records, source_metadata = world_bank_records_from_payloads(payloads)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"World Bank API request failed: {type(exc).__name__}",
        ) from exc
    except (ValueError, json.JSONDecodeError, MarketDataValidationError) as exc:
        detail = exc.errors if isinstance(exc, MarketDataValidationError) else str(exc)
        raise HTTPException(status_code=502, detail=detail) from exc
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return import_market_snapshots(
                connection,
                source_id=WORLD_BANK_SOURCE_ID,
                file_name=f"world-bank-china-{request.start_year}-{request.end_year}.json",
                records=records,
                import_mode="api",
                metadata={
                    **source_metadata,
                    "requested_years": [request.start_year, request.end_year],
                    "adapter_version": "world_bank_wdi_china_v1",
                },
            )
        except MarketDataValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.post("/market/context/preview")
async def market_context_preview(
    request: MarketContextPreviewRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        scenario_context = resolve_simulation_scenario(
            connection,
            scenario=request.scenario,
            scenario_id=request.scenario_id,
            scenario_version_id=request.scenario_version_id,
        )
        cohort = get_cohort(connection, request.cohort_id) if request.cohort_id else None
        if request.cohort_id and cohort is None:
            raise HTTPException(status_code=404, detail="cohort 不存在。")
        try:
            return resolve_market_context(
                connection,
                scenario_profile=scenario_context["profile"],
                cohort=cohort,
                scenario_reference=scenario_context,
                as_of_date=request.market_as_of,
                snapshot_ids=request.market_snapshot_ids,
                persist=False,
            )
        except MarketDataValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.get("/market/contexts/{market_context_id}")
async def market_context_detail(market_context_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        result = get_market_context(connection, market_context_id)
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="Market context 不存在。")
    return result


@app.post("/scenarios/parse")
async def scenario_parse(request: ScenarioParseRequest) -> dict[str, Any]:
    return await parse_scenario_definition(
        request.raw_text.strip(),
        use_llm=request.use_llm,
        model_name=request.model_name,
    )


@app.post("/scenarios", status_code=201)
async def scenario_create(request: ScenarioWriteRequest) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return create_scenario(
                connection,
                name=request.name,
                raw_text=request.raw_text,
                definition=request.definition,
                status=request.status,
                parser_source=request.parser_source,
                parser_model=request.parser_model,
            )
        except ScenarioValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()


@app.get("/scenarios")
async def scenarios(include_archived: bool = False) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_scenarios(connection, include_archived=include_archived)
    finally:
        connection.close()


@app.get("/scenarios/{scenario_id}")
async def scenario_detail(scenario_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        result = get_scenario(connection, scenario_id)
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="Scenario 不存在。")
    return result


@app.put("/scenarios/{scenario_id}")
async def scenario_update(
    scenario_id: str, request: ScenarioWriteRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            result = update_scenario(
                connection,
                scenario_id,
                name=request.name,
                raw_text=request.raw_text,
                definition=request.definition,
                status=request.status,
                parser_source=request.parser_source,
                parser_model=request.parser_model,
            )
        except ScenarioValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="Scenario 不存在。")
    return result


@app.post("/scenarios/{scenario_id}/clone", status_code=201)
async def scenario_clone(
    scenario_id: str, request: ScenarioCloneRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            result = clone_scenario(connection, scenario_id, name=request.name)
        except ScenarioValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="Scenario 不存在。")
    return result


@app.delete("/scenarios/{scenario_id}")
async def scenario_delete(scenario_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        archived = archive_scenario(connection, scenario_id)
    finally:
        connection.close()
    if not archived:
        raise HTTPException(status_code=404, detail="Scenario 不存在或已删除。")
    return {"scenario_id": scenario_id, "archived": True, "history_preserved": True}


def resolve_requested_simulation_scenario(connection, request):
    if request._study_inputs:
        scenario = request._study_inputs.scenario
        return {
            "scenario_id": scenario["scenario_id"],
            "scenario_version_id": scenario["scenario_version_id"],
            "scenario_name": scenario["name"],
            "scenario_status": "confirmed",
            "raw_text": scenario["raw_text"],
            "definition": scenario["definition"],
            "profile": scenario_definition_to_profile(scenario["definition"]),
        }
    return resolve_simulation_scenario(
        connection, scenario=request.scenario, scenario_id=request.scenario_id,
        scenario_version_id=request.scenario_version_id,
    )


def resolve_requested_simulation_cohort(connection, request):
    if request._study_inputs:
        return request._study_inputs.cohort
    cohort = get_cohort(connection, request.cohort_id)
    if cohort is None:
        raise HTTPException(status_code=404, detail="cohort 不存在。")
    return ensure_cohort_sampling_pool(connection, cohort)


@app.post("/simulations/run", response_model=SimulationRunResponse)
async def simulation_run(request: SimulationRunRequest) -> SimulationRunResponse:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        scenario_context = resolve_requested_simulation_scenario(connection, request)
        result = run_cohort_simulation(
            connection,
            request.cohort_id,
            scenario_context["raw_text"],
            request.model_version,
            scenario_profile=scenario_context["profile"],
            scenario_reference=scenario_context,
            market_as_of=request.market_as_of,
            market_snapshot_ids=request.market_snapshot_ids,
            use_market_data=request.use_market_data,
            frozen_cohort=request._study_inputs.cohort if request._study_inputs else None,
        )
    except MarketDataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()

    if result is None:
        raise HTTPException(status_code=404, detail="cohort 不存在。")
    return SimulationRunResponse(**result)


@app.post("/simulations/run-agents")
async def simulation_run_agents(request: LLMAgentSimulationRequest) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    try:
        scenario_context = resolve_requested_simulation_scenario(connection, request)
        cohort = resolve_requested_simulation_cohort(connection, request)
        frozen_sample = request._study_inputs.sample if request._study_inputs else None
        simulation = run_cohort_simulation(
            connection,
            request.cohort_id,
            scenario_context["raw_text"],
            model_version="v2_llm_agents_hybrid",
            scenario_profile=scenario_context["profile"],
            scenario_reference=scenario_context,
            market_as_of=request.market_as_of,
            market_snapshot_ids=request.market_snapshot_ids,
            use_market_data=request.use_market_data,
            frozen_cohort=request._study_inputs.cohort if request._study_inputs else None,
        )
        if simulation is None:
            raise HTTPException(status_code=500, detail="baseline simulation 运行失败。")
        sample_seed = (frozen_sample["seed"] if frozen_sample is not None
                       else f"{simulation['simulation_id']}:{request.sample_size}:primary-stratified-sample")
        agent_inputs = build_agent_simulation_inputs(
            cohort,
            simulation,
            request.sample_size,
            sample_seed=sample_seed,
            selected_agents=frozen_sample["agents"] if frozen_sample is not None else None,
        )
        sampling_diagnostics = build_sampling_diagnostics(
            cohort,
            simulation,
            request.sample_size,
            agent_inputs,
        )
    except MarketDataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()
    if not agent_inputs:
        raise HTTPException(status_code=400, detail="该 cohort 没有可用于 LLM 模拟的 Agent 样本。")

    decisions, llm_stability = await request_repeated_ollama_agent_decisions(
        request.model_name,
        scenario_context["raw_text"],
        simulation.get("scenario_profile", {}),
        agent_inputs,
        request.stability_repeats,
    )
    sampling_diagnostics = {
        **sampling_diagnostics,
        "llm_stability": llm_stability,
    }
    connection = get_connection()
    init_database(connection)
    try:
        llm_result = save_llm_agent_simulation(
            connection,
            simulation["simulation_id"],
            request.model_name,
            request.sample_size,
            decisions,
            sampling_diagnostics,
        )
    finally:
        connection.close()
    if llm_result is None:
        raise HTTPException(status_code=500, detail="LLM Agent 模拟结果保存失败。")
    simulation["llm_agent_simulation"] = llm_result
    simulation["final_prediction"] = {
        "source": (
            "llm_baseline_residual"
            if llm_result.get("blend", {}).get("version")
            == LLM_RESIDUAL_BLEND_VERSION
            else "llm_hybrid"
        ),
        "adoption_probability": llm_result["hybrid_probability"],
        "estimated_adopters": llm_result["estimated_adopters"],
        "estimated_resistant": round(
            float(simulation.get("total_weight", 0.0)) - llm_result["estimated_adopters"], 1
        ),
        "rule_baseline_probability": llm_result["rule_baseline_probability"],
        "llm_probability": llm_result["llm_probability"],
    }
    return {"simulation": simulation, "llm_agent_simulation": llm_result}


def apply_target_stage_override(
    scenario_context: dict[str, Any],
    target_stage: str | None,
) -> dict[str, Any]:
    if not target_stage:
        return scenario_context
    updated = {
        **scenario_context,
        "profile": {
            **scenario_context.get("profile", {}),
            "target_behavior_stage": target_stage,
        },
    }
    definition = json.loads(
        json.dumps(scenario_context.get("definition") or {}, ensure_ascii=False)
    )
    if definition:
        definition.setdefault("target_behavior", {})["stage"] = target_stage
        updated["definition"] = definition
    return updated


@app.post("/simulations/run-journey")
async def simulation_run_journey(
    request: JourneyRunRequest,
) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    try:
        scenario_context = resolve_requested_simulation_scenario(connection, request)
        scenario_context = apply_target_stage_override(
            scenario_context,
            request.target_stage,
        )
        result = run_cohort_simulation(
            connection,
            request.cohort_id,
            scenario_context["raw_text"],
            model_version="v3_behavior_journey_rule",
            scenario_profile=scenario_context["profile"],
            scenario_reference=scenario_context,
            market_as_of=request.market_as_of,
            market_snapshot_ids=request.market_snapshot_ids,
            use_market_data=request.use_market_data,
            frozen_cohort=request._study_inputs.cohort if request._study_inputs else None,
        )
    except MarketDataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="cohort 不存在。")
    return result


@app.post("/simulations/run-journey-agents")
async def simulation_run_journey_agents(
    request: JourneyAgentSimulationRequest,
) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    continuous_simulation_id: str | None = None
    continuous_record: dict[str, Any] | None = None
    prior_states: dict[str, dict[str, Any]] = {}
    study_context = request._study_inputs
    study_timeline = study_context.continuous if study_context else None
    try:
        if study_timeline:
            existing_period = connection.execute(
                """SELECT simulation_id, continuous_simulation_id FROM continuous_periods
                   WHERE json_extract(model_context_json, '$.study_task_id') = ?""",
                (study_context.task_id,),
            ).fetchone()
            if existing_period:
                return {"simulation": get_simulation(connection, existing_period["simulation_id"]),
                        "continuous_simulation": continuous_timeline(connection, existing_period["continuous_simulation_id"])}
        scenario_context = resolve_requested_simulation_scenario(connection, request)
        scenario_context = apply_target_stage_override(
            scenario_context,
            request.target_stage,
        )
        cohort = resolve_requested_simulation_cohort(connection, request)
        frozen_sample = request._study_inputs.sample if request._study_inputs else None
        if request.continuous_action == "start":
            continuous_simulation_id = new_continuous_simulation_id(
                request.cohort_id,
                str(request.continuous_name),
                created_at=study_context.task_id if study_timeline else None,
            )
            sample_seed = continuous_roster_seed(
                continuous_simulation_id
            )
        elif request.continuous_action == "continue":
            continuous_simulation_id = request.continuous_simulation_id
            continuous_record = get_continuous_simulation(
                connection,
                str(continuous_simulation_id),
            )
            if continuous_record is None:
                raise HTTPException(
                    status_code=404,
                    detail="连续模拟不存在或已删除。",
                )
            if continuous_record["cohort_id"] != request.cohort_id:
                raise HTTPException(
                    status_code=422,
                    detail="继续运行时不能更换 Cohort。",
                )
            if int(continuous_record["sample_size"]) != request.sample_size:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "继续运行必须保持原 Agent 数量："
                        f"{continuous_record['sample_size']}。"
                    ),
                )
            sample_seed = continuous_record["roster_seed"]
            prior_states = latest_persona_states(
                connection,
                str(continuous_simulation_id),
            )
        else:
            sample_seed = ""
        simulation = run_cohort_simulation(
            connection,
            request.cohort_id,
            scenario_context["raw_text"],
            model_version="v3_behavior_journey_residual",
            scenario_profile=scenario_context["profile"],
            scenario_reference=scenario_context,
            market_as_of=request.market_as_of,
            market_snapshot_ids=request.market_snapshot_ids,
            use_market_data=request.use_market_data,
            frozen_cohort=request._study_inputs.cohort if request._study_inputs else None,
        )
        if simulation is None:
            raise HTTPException(status_code=500, detail="Journey Rule 运行失败。")
        if request.continuous_action == "stateless":
            sample_seed = (frozen_sample["seed"] if frozen_sample is not None
                           else f"{simulation['simulation_id']}:{request.sample_size}:journey")
        agent_inputs = build_agent_journey_inputs(
            cohort,
            simulation,
            request.sample_size,
            sample_seed=sample_seed,
            selected_agents=frozen_sample["agents"] if frozen_sample is not None else None,
        )
        runtime_contexts = runtime_context_for_personas(
            connection,
            [str(agent["agent_id"]) for agent in agent_inputs],
        )
        agent_inputs = [
            {
                **agent,
                "virtual_human_runtime": runtime_contexts.get(
                    str(agent["agent_id"]),
                    {},
                ),
            }
            for agent in agent_inputs
        ]
        if request.continuous_action == "continue":
            agent_inputs = apply_memory_to_agent_inputs(
                agent_inputs,
                prior_states,
            )
    except MarketDataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    finally:
        connection.close()
    if not agent_inputs:
        raise HTTPException(status_code=400, detail="没有可运行的 Agent 样本。")

    agent_journeys, llm_stability = (
        await request_repeated_ollama_journey_decisions(
            request.model_name,
            scenario_context["raw_text"],
            simulation.get("scenario_profile", {}),
            agent_inputs,
            request.stability_repeats,
        )
    )
    active_stages = simulation["behavior_journey"]["active_stages"]
    aggregate_signals = aggregate_journey_stage_signals(
        agent_journeys,
        active_stages,
    )
    hybrid_journey = apply_journey_residuals(
        simulation["behavior_journey"],
        aggregate_signals,
    )
    warning_count = sum(
        len(signal.get("warnings", []))
        for agent in agent_journeys
        for signal in agent.get("stage_signals", {}).values()
    )
    fallback_agent_count = sum(
        1 for agent in agent_journeys if agent.get("status") != "ok"
    )
    journey_result = {
        "version": "journey_llm_agent_simulation_v1",
        "behavior_journey": hybrid_journey,
        "aggregate_stage_signals": aggregate_signals,
        "agent_journeys": agent_journeys,
        "llm_stability": llm_stability,
        "requested_sample_size": request.sample_size,
        "completed_agents": len(agent_journeys),
        "fallback_agent_count": fallback_agent_count,
        "stage_warning_count": warning_count,
        "model_name": request.model_name,
        "scientific_status": "unvalidated_until_observed_stage_outcomes",
    }
    connection = get_connection()
    init_database(connection)
    continuous_result = None
    try:
        hybrid_journey = save_behavior_journey(
            connection,
            simulation["simulation_id"],
            simulation["cohort_id"],
            hybrid_journey,
            "v3_behavior_journey_residual",
        )
        journey_result["behavior_journey"] = hybrid_journey
        journey_result["journey_id"] = hybrid_journey["journey_id"]
        stored = save_journey_llm_run(
            connection,
            simulation_id=simulation["simulation_id"],
            model_name=request.model_name,
            requested_sample_size=request.sample_size,
            result=journey_result,
        )
        if request.continuous_action == "start":
            create_continuous_simulation(
                connection,
                continuous_simulation_id=str(continuous_simulation_id),
                name=str(request.continuous_name),
                cohort_id=simulation["cohort_id"],
                sample_size=request.sample_size,
                product_key=str(
                    simulation.get("scenario_profile", {}).get(
                        "product_category"
                    )
                    or "generic"
                ),
                scenario_id=simulation.get("scenario_id"),
                study_sample=frozen_sample if study_timeline else None,
            )
        if request.continuous_action in {"start", "continue"}:
            save_continuous_period(
                connection,
                continuous_simulation_id=str(continuous_simulation_id),
                simulation=simulation,
                journey_result=journey_result,
                simulation_as_of=str(request.simulation_as_of),
                step_months=request.step_months,
                study_task_id=study_context.task_id if study_timeline else None,
                expected_previous_period_id=study_timeline.get("previous_period_id") if study_timeline else None,
            )
            continuous_result = continuous_timeline(
                connection,
                str(continuous_simulation_id),
            )
        updated_simulation = get_simulation(
            connection,
            simulation["simulation_id"],
        )
    except ValueError as exc:
        connection.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()
    response = {
        "simulation": updated_simulation,
        "journey_llm_simulation": stored,
    }
    if continuous_result is not None:
        response["continuous_simulation"] = continuous_result
    return response


def _study_protocol_dict(protocol: StudyProtocolRequest) -> dict[str, Any]:
    return protocol.model_dump(mode="json")


def _study_value_error(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/studies/options")
async def study_builder_options() -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return study_options(connection)
    finally:
        connection.close()


@app.post("/studies/preview")
async def study_builder_preview(
    request: StudyProtocolRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return preview_research_study(connection, _study_protocol_dict(request))
    except ValueError as exc:
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


@app.get("/studies")
async def study_list(limit: int = 50) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_studies(connection, limit=limit)
    finally:
        connection.close()


@app.post("/studies", status_code=201)
async def study_create(request: StudyCreateRequest) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return create_study(
            connection,
            name=request.name,
            description=request.description,
            project_id=request.project_id,
            protocol=_study_protocol_dict(request.protocol),
        )
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


@app.get("/studies/{study_id}")
async def study_detail(study_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        study = get_study(connection, study_id)
    finally:
        connection.close()
    if study is None:
        raise HTTPException(status_code=404, detail="Study 不存在。")
    return study


@app.put("/studies/{study_id}/draft")
async def study_draft_update(
    study_id: str, request: StudyDraftUpdateRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return update_study_draft(
            connection,
            study_id,
            name=request.name,
            description=request.description,
            protocol=_study_protocol_dict(request.protocol),
        )
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


@app.post("/studies/{study_id}/confirm")
async def study_confirm(study_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return confirm_study(connection, study_id)
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


@app.post("/studies/{study_id}/revise")
async def study_revise(study_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return revise_study(connection, study_id)
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


def _study_result_summary(
    payload: dict[str, Any], *, execution_mode: str, outcome_stage: str,
    journey_execution: bool = False,
) -> tuple[str | None, str | None, dict[str, Any]]:
    from study_comparison import probability as valid_probability

    simulation = payload.get("simulation") or payload
    agent_result = (
        payload.get("llm_agent_simulation")
        or payload.get("journey_llm_simulation")
        or simulation.get("llm_agent_simulation")
        or simulation.get("journey_llm_simulation")
        or {}
    )
    journey = agent_result.get("behavior_journey") or simulation.get(
        "behavior_journey", {}
    )
    llm_journey_probability = None
    metric_stage = (journey.get("target_stage") or outcome_stage) if journey_execution else outcome_stage
    if (outcome_stage != "adoption" or journey_execution) and execution_mode == "llm":
        cumulative = 1.0
        stage_results = journey.get("stage_results") or []
        renewal_cumulative = None
        retention_conditional = None
        for stage in stage_results:
            stage_name = stage.get("stage")
            if stage_name == "churn":
                if metric_stage == "churn" and renewal_cumulative is not None and retention_conditional is not None:
                    llm_journey_probability = renewal_cumulative * (1.0 - retention_conditional)
                break
            conditional = valid_probability(stage.get("llm_full_conditional_probability"))
            if conditional is None:
                break
            cumulative *= conditional
            if stage_name == "renewal":
                renewal_cumulative = cumulative
            if stage_name == "retention":
                retention_conditional = conditional
            if stage_name == metric_stage:
                llm_journey_probability = cumulative
                break
    if outcome_stage == "adoption" and not journey_execution:
        if execution_mode == "llm":
            probability = agent_result.get("llm_probability")
        elif execution_mode == "hybrid":
            probability = agent_result.get("hybrid_probability")
        else:
            probability = simulation.get("adoption_probability")
    elif execution_mode == "llm":
        probability = llm_journey_probability
    elif execution_mode == "hybrid":
        probability = journey.get("target_hybrid_probability")
    else:
        probability = journey.get("target_rule_probability")
    probability = valid_probability(probability)
    return (
        simulation.get("simulation_id"),
        agent_result.get("llm_run_id"),
        {
            "primary_probability": probability,
            "outcome_stage": outcome_stage,
            "execution_mode": execution_mode,
            "simulation_id": simulation.get("simulation_id"),
            "llm_run_id": agent_result.get("llm_run_id"),
            "total_weight": simulation.get("total_weight"),
            "estimated_population": (
                simulation.get("estimated_adopters")
                if outcome_stage == "adoption" and execution_mode == "rule" and not journey_execution
                else round(float(simulation.get("total_weight") or 0.0) * float(probability), 1)
                if execution_mode == "llm" and probability is not None
                else journey.get("target_hybrid_population")
                if execution_mode == "hybrid"
                else journey.get("target_rule_population")
            ),
            "scientific_status": (
                journey.get("scientific_status")
                or simulation.get("confidence_summary", {}).get("scientific_status")
                or "synthetic_exploratory"
            ),
            "evidence_status": "synthetic_simulation",
        },
    )


_executing_study_runs: set[str] = set()


async def execute_study_run(study_run_id: str) -> None:
    if study_run_id in _executing_study_runs:
        return
    _executing_study_runs.add(study_run_id)
    try:
        await _execute_study_run(study_run_id)
    finally:
        _executing_study_runs.discard(study_run_id)


async def _execute_study_run(study_run_id: str) -> None:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_study_run(connection, study_run_id)
        if run is None or run["status"] == "completed":
            return
        mark_study_run_running(connection, study_run_id)
        tasks = pending_study_run_cells(connection, study_run_id)
    finally:
        connection.close()

    for task in tasks:
        connection = get_connection()
        init_database(connection)
        try:
            mark_study_run_cell_running(connection, task["study_run_cell_id"])
        finally:
            connection.close()
        try:
            outcome_stage = task["outcome_stage"]
            execution_mode = task["execution_mode"]
            scalar_adoption = outcome_stage == "adoption" and task["simulation_kind"] == "single"
            common = {
                "cohort_id": task["cohort_id"], "scenario_id": task["scenario_id"],
                "scenario_version_id": task["scenario_version_id"],
                "market_as_of": task["market_as_of"], "use_market_data": task["use_market_data"],
            }
            if execution_mode == "rule" and scalar_adoption:
                request = SimulationRunRequest(**common)
                execute = simulation_run
            elif execution_mode == "rule":
                request = JourneyRunRequest(**common, target_stage=outcome_stage)
                execute = simulation_run_journey
            else:
                options = {
                    **common, "model_name": task["model_name"], "sample_size": task["sample_size"],
                    "stability_repeats": 1,
                }
                if scalar_adoption:
                    request = LLMAgentSimulationRequest(**options)
                    execute = simulation_run_agents
                else:
                    if continuous := task["continuous"]:
                        timeline_id = continuous.get("timeline_id")
                        options.update(
                            continuous_action="continue" if timeline_id else "start",
                            continuous_simulation_id=timeline_id,
                            continuous_name=task["scenario_name"][:160],
                            simulation_as_of=continuous["as_of"], step_months=continuous["step_months"],
                        )
                    request = JourneyAgentSimulationRequest(**options, target_stage=outcome_stage)
                    execute = simulation_run_journey_agents
            if task["frozen_cohort"] is not None:
                request._study_inputs = StudySimulationInputs(
                    task["frozen_cohort"], task["scenario_snapshot"], task["frozen_sample"],
                    task["study_run_cell_id"], task["continuous"],
                )
            response = await execute(request)
            payload = response.model_dump(mode="json") if type(request) is SimulationRunRequest else response
            simulation_id, llm_run_id, summary = _study_result_summary(
                payload,
                execution_mode=execution_mode,
                outcome_stage=outcome_stage,
                journey_execution=task["simulation_kind"] != "single",
            )
            summary["study_seed"] = task["random_seed"]
            summary["repeat_index"] = task["repeat_index"]
            summary["uses_frozen_cohort"] = task["frozen_cohort"] is not None
            summary["simulation_kind"] = task["simulation_kind"]
            if task["simulation_kind"] in {"journey", "continuous"}:
                simulation = payload.get("simulation") or payload
                journey = (payload.get("journey_llm_simulation") or {}).get("behavior_journey") or simulation.get("behavior_journey")
                summary["behavior_journey"] = journey
            if timeline := payload.get("continuous_simulation"):
                period = next(item for item in timeline["periods"]
                              if item["simulation_id"] == simulation_id)
                summary["continuous"] = {
                    "timeline_id": timeline["continuous_simulation_id"], "period_id": period["period_id"],
                    "period_number": period["period_number"], "as_of": period["simulation_as_of"],
                }
            if sample := task["frozen_sample"]:
                summary["sample_seed"] = sample["seed"]
                summary["sample_persona_ids"] = [agent["agent_id"] for agent in sample["agents"]]
                summary["model_name"] = task["model_name"]
            connection = get_connection()
            init_database(connection)
            try:
                save_study_run_cell_result(
                    connection,
                    task["study_run_cell_id"],
                    simulation_id=simulation_id,
                    llm_run_id=llm_run_id,
                    result=summary,
                )
            finally:
                connection.close()
        except Exception as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            connection = get_connection()
            init_database(connection)
            try:
                fail_study_run_cell(
                    connection, task["study_run_cell_id"], str(detail)
                )
            finally:
                connection.close()

    connection = get_connection()
    init_database(connection)
    try:
        complete_study_run(connection, study_run_id)
    finally:
        connection.close()


@app.post("/studies/{study_id}/runs", status_code=202)
async def study_run_create(
    study_id: str, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = create_study_run(connection, study_id)
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()
    background_tasks.add_task(execute_study_run, run["study_run_id"])
    return run


@app.get("/study-runs/{study_run_id}")
async def study_run_detail(study_run_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = read_research_run(connection, study_run_id)
    finally:
        connection.close()
    if run is None:
        raise HTTPException(status_code=404, detail="Study run 不存在。")
    return run


@app.post("/study-runs/{study_run_id}/resume", status_code=202)
async def study_run_resume(
    study_run_id: str, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        run = get_study_run(connection, study_run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Study run 不存在。")
        if run["status"] == "completed":
            raise HTTPException(status_code=409, detail="Study run 已完成，无需恢复。")
    finally:
        connection.close()
    background_tasks.add_task(execute_study_run, study_run_id)
    return run


@app.post("/studies/{study_id}/evaluation-links", status_code=201)
async def study_evaluation_link_create(
    study_id: str, request: StudyEvaluationLinkRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return link_study_evaluation(
            connection,
            study_id,
            dataset_id=request.dataset_id,
            evaluation_run_id=request.evaluation_run_id,
            note=request.note,
        )
    except ValueError as exc:
        connection.rollback()
        raise _study_value_error(exc) from exc
    finally:
        connection.close()


@app.get("/studies/{study_id}/report.html")
async def study_html_report(study_id: str) -> Response:
    connection = get_connection()
    init_database(connection)
    try:
        html = research_report(connection, study_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        connection.close()
    return Response(content=html, media_type="text/html",
                    headers={"Content-Disposition": 'attachment; filename="study-report.html"',
                             "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
                             "X-Content-Type-Options": "nosniff"})


@app.get("/studies/{study_id}/export.json")
async def study_export(study_id: str) -> Response:
    connection = get_connection()
    init_database(connection)
    try:
        package = export_study_package(connection, study_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        connection.close()
    body = json.dumps(package, ensure_ascii=False, indent=2)
    return Response(
        content=body,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="study-{study_id}.json"'
        },
    )


@app.get("/continuous-simulations")
async def continuous_simulation_list(
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_continuous_simulations(
            connection,
            include_archived=include_archived,
        )
    finally:
        connection.close()


@app.get("/continuous-simulations/{continuous_simulation_id}")
async def continuous_simulation_detail(
    continuous_simulation_id: str,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        result = continuous_timeline(
            connection,
            continuous_simulation_id,
        )
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="连续模拟不存在。")
    return result


@app.post("/continuous-simulations/{continuous_simulation_id}/analyze-latest")
async def analyze_latest_continuous_period(
    continuous_simulation_id: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        timeline = continuous_timeline(connection, continuous_simulation_id)
        if timeline is None:
            raise HTTPException(status_code=404, detail="连续模拟不存在。")
        comparison = timeline.get("latest_comparison")
        latest_period = timeline.get("latest_period")
        if comparison is None or latest_period is None:
            raise HTTPException(
                status_code=422,
                detail="至少完成两个周期后才能生成周期对比分析。",
            )
        period_id = str(latest_period["period_id"])
        analysis_model_name = str(
            model_name
            or latest_period.get("model_context", {}).get("llm_model")
            or MODEL_NAME
        )
    finally:
        connection.close()
    analysis = await request_ollama_continuous_comparison_analysis(
        analysis_model_name,
        comparison,
    )
    connection = get_connection()
    init_database(connection)
    try:
        return save_continuous_comparison_analysis(
            connection,
            continuous_simulation_id,
            period_id,
            analysis,
        )
    except ValueError as exc:
        connection.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.delete("/continuous-simulations/{continuous_simulation_id}")
async def continuous_simulation_delete(
    continuous_simulation_id: str,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        result = archive_continuous_simulation(
            connection,
            continuous_simulation_id,
        )
    finally:
        connection.close()
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="连续模拟不存在或已删除。",
        )
    return {
        "continuous_simulation_id": continuous_simulation_id,
        "archived": True,
        "history_preserved": True,
    }


@app.get("/behavior-journeys/{journey_id}")
async def behavior_journey_detail(journey_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        journey = get_behavior_journey(connection, journey_id=journey_id)
        feedback = list_stage_feedback(connection, journey_id)
    finally:
        connection.close()
    if journey is None:
        raise HTTPException(status_code=404, detail="Behavior Journey 不存在。")
    return {**journey, "stage_feedback": feedback}


@app.post("/behavior-journeys/{journey_id}/feedback", status_code=201)
async def behavior_journey_feedback(
    journey_id: str,
    request: JourneyStageFeedbackRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        try:
            return save_stage_feedback(
                connection,
                journey_id=journey_id,
                stage=request.stage,
                denominator_count=request.denominator_count,
                observed_count=request.observed_count,
                source_name=request.source_name,
                notes=request.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.post("/comparisons/run")
async def comparison_run(request: CohortComparisonRunRequest) -> dict[str, Any]:
    if not request.scenario.strip():
        raise HTTPException(status_code=400, detail="scenario cannot be empty.")
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="Population database does not exist.")
    connection = get_connection()
    init_database(connection)
    try:
        try:
            comparison = run_cohort_comparison(
                connection,
                request.name,
                request.cohort_ids,
                request.scenario,
                request.model_version,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        connection.close()
    return comparison


@app.get("/comparisons")
async def comparisons() -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_cohort_comparisons(connection)
    finally:
        connection.close()


@app.get("/comparisons/{comparison_id}")
async def comparison_detail(comparison_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        comparison = refresh_cohort_comparison(connection, comparison_id)
    finally:
        connection.close()
    if comparison is None:
        raise HTTPException(status_code=404, detail="Comparison does not exist.")
    return comparison


@app.post("/comparisons/{comparison_id}/run-agents")
async def comparison_run_agents(
    comparison_id: str, request: CohortComparisonAgentRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        comparison = get_cohort_comparison(connection, comparison_id)
    finally:
        connection.close()
    if comparison is None:
        raise HTTPException(status_code=404, detail="Comparison does not exist.")

    llm_runs: list[dict[str, Any]] = []
    for cohort_id, simulation_id in zip(
        comparison["cohort_ids"], comparison["simulation_ids"]
    ):
        connection = get_connection()
        init_database(connection)
        try:
            existing = get_llm_agent_simulation(connection, simulation_id)
            existing_repeats = int(
                (existing or {}).get("llm_stability", {}).get("repeats", 1)
                or 1
            )
            if (
                existing is not None
                and int(existing.get("actual_sample_size", 0)) == request.sample_size
                and existing_repeats == request.stability_repeats
                and existing.get("model_name") == request.model_name
            ):
                llm_runs.append(existing)
                continue
            cohort = get_cohort(connection, cohort_id)
            simulation = get_simulation(connection, simulation_id)
            if cohort is None or simulation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Comparison references a missing Cohort or simulation.",
                )
            cohort = ensure_cohort_sampling_pool(connection, cohort)
            agent_inputs = build_agent_simulation_inputs(
                cohort,
                simulation,
                request.sample_size,
                sample_seed=f"{comparison_id}:{simulation_id}:{request.sample_size}",
            )
            diagnostics = build_sampling_diagnostics(
                cohort, simulation, request.sample_size, agent_inputs
            )
        finally:
            connection.close()
        if not agent_inputs:
            raise HTTPException(
                status_code=400,
                detail=f"Cohort {cohort_id} has no Agent sample for LLM simulation.",
            )
        decisions, llm_stability = await request_repeated_ollama_agent_decisions(
            request.model_name,
            comparison["scenario"],
            simulation.get("scenario_profile", {}),
            agent_inputs,
            request.stability_repeats,
        )
        diagnostics = {**diagnostics, "llm_stability": llm_stability}
        connection = get_connection()
        init_database(connection)
        try:
            llm_result = save_llm_agent_simulation(
                connection,
                simulation_id,
                request.model_name,
                request.sample_size,
                decisions,
                diagnostics,
            )
        finally:
            connection.close()
        if llm_result is None:
            raise HTTPException(
                status_code=500, detail=f"Failed to save LLM result for {cohort_id}."
            )
        llm_runs.append(llm_result)

    connection = get_connection()
    init_database(connection)
    try:
        refreshed = refresh_cohort_comparison(connection, comparison_id)
    finally:
        connection.close()
    return {"comparison": refreshed, "llm_runs": llm_runs}


@app.post("/comparisons/{comparison_id}/report")
async def comparison_report_generate(
    comparison_id: str, request: CohortComparisonReportRequest
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        report = generate_comparison_report(
            connection, comparison_id, request.title
        )
    finally:
        connection.close()
    if report is None:
        raise HTTPException(status_code=404, detail="Comparison does not exist.")
    return report


@app.get("/simulations/{simulation_id}/agent-decisions")
async def simulation_agent_decisions(simulation_id: str) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    try:
        result = get_llm_agent_simulation(connection, simulation_id)
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="该 simulation 没有 LLM Agent 决策。")
    return result


@app.get("/agents/{agent_id}")
async def agent_detail(
    agent_id: str,
    simulation_id: str | None = None,
) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    try:
        detail = build_agent_detail(
            connection,
            agent_id.strip(),
            simulation_id=simulation_id,
        )
    finally:
        connection.close()
    if detail is None:
        raise HTTPException(
            status_code=404,
            detail="Agent 不存在，或该 Persona 不属于指定 simulation。",
        )
    return detail


@app.get("/simulations")
async def simulations(cohort_id: str | None = None) -> list[dict[str, Any]]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        records = list_simulations(connection, cohort_id=cohort_id)
    finally:
        connection.close()

    return records


@app.get("/simulations/{simulation_id}/factor-graph")
async def simulation_factor_graph(simulation_id: str) -> dict[str, Any]:
    if not DATABASE_FILE.exists():
        raise HTTPException(status_code=404, detail="人口数据库不存在。")
    connection = get_connection()
    init_database(connection)
    try:
        graph = get_factor_graph(connection, simulation_id)
    finally:
        connection.close()
    if graph is None:
        raise HTTPException(status_code=404, detail="该 simulation 没有因子图快照。")
    return graph


@app.post("/reports/generate", response_model=ReportResponse)
async def report_generate(request: ReportGenerateRequest) -> ReportResponse:
    if not request.simulation_id.strip():
        raise HTTPException(status_code=400, detail="simulation_id 不能为空。")
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        report = generate_report(connection, request.simulation_id, request.title)
        if report is not None:
            virtual_human_section = build_virtual_human_report_section(
                connection,
                report["cohort_id"],
            )
            if virtual_human_section:
                report["report_markdown"] = (
                    str(report.get("report_markdown") or "")
                    + "\n"
                    + virtual_human_section
                )
                connection.execute(
                    "UPDATE reports SET report_markdown = ? WHERE report_id = ?",
                    (report["report_markdown"], report["report_id"]),
                )
                connection.commit()
    finally:
        connection.close()

    if report is None:
        raise HTTPException(status_code=404, detail="simulation 不存在或 cohort 不存在。")
    return ReportResponse(**report)


@app.get("/reports", response_model=list[ReportResponse])
async def reports() -> list[ReportResponse]:
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        records = list_reports(connection)
    finally:
        connection.close()

    return [ReportResponse(**record) for record in records]


@app.get("/reports/{report_id}", response_model=ReportResponse)
async def report_detail(report_id: str) -> ReportResponse:
    connection = get_connection()
    init_database(connection)
    try:
        report = get_report(connection, report_id)
    finally:
        connection.close()

    if report is None:
        raise HTTPException(status_code=404, detail="report 不存在。")
    return ReportResponse(**report)


@app.post("/calibration/feedback", response_model=CalibrationFeedbackResponse)
async def calibration_feedback(
    request: CalibrationFeedbackRequest,
) -> CalibrationFeedbackResponse:
    if not 0 <= request.actual_adoption_rate <= 1:
        raise HTTPException(status_code=400, detail="actual_adoption_rate 必须在 0 到 1 之间。")
    if not request.simulation_id.strip():
        raise HTTPException(status_code=400, detail="simulation_id 不能为空。")

    connection = get_connection()
    init_database(connection)
    try:
        feedback = save_calibration_feedback(
            connection,
            request.simulation_id,
            request.actual_adoption_rate,
            request.observed_flags,
            request.notes or "",
        )
    finally:
        connection.close()

    if feedback is None:
        raise HTTPException(status_code=404, detail="simulation 不存在。")
    return CalibrationFeedbackResponse(**feedback)


@app.get("/baseline-models")
async def baseline_model_list(active_only: bool = True) -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_baseline_models(connection, active_only=active_only)
    finally:
        connection.close()


@app.get("/baseline-observations")
async def baseline_observation_list(limit: int = 100) -> list[dict[str, Any]]:
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit 必须在 1 到 1000 之间。")
    connection = get_connection()
    init_database(connection)
    try:
        return list_baseline_observations(connection, limit=limit)
    finally:
        connection.close()


@app.post("/baseline-observations", status_code=201)
async def baseline_observation_create(
    request: BaselineObservationRequest,
) -> dict[str, Any]:
    raise HTTPException(
        status_code=409,
        detail=(
            "Direct baseline updates are disabled. Register an observed evidence "
            "source, submit a calibration candidate, then explicitly review it."
        ),
    )


@app.get("/evidence/summary")
async def evidence_summary_get() -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return evidence_summary(connection)
    finally:
        connection.close()


@app.get("/evidence/sources")
async def evidence_source_list() -> list[dict[str, Any]]:
    connection = get_connection()
    init_database(connection)
    try:
        return list_evidence_sources(connection)
    finally:
        connection.close()


@app.post("/evidence/sources", status_code=201)
async def evidence_source_create(
    request: EvidenceSourceCreateRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return create_observed_source(
            connection,
            name=request.name,
            provider=request.provider,
            source_uri=request.source_uri,
            license_text=request.license,
            source_version=request.source_version,
            geography=request.geography,
            methodology=request.methodology,
            confidence=request.confidence,
            metadata=request.metadata,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.get("/calibration-candidates")
async def calibration_candidate_list(
    review_status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")
    connection = get_connection()
    init_database(connection)
    try:
        return list_calibration_candidates(
            connection,
            review_status=review_status,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.post("/calibration-candidates", status_code=201)
async def calibration_candidate_create(
    request: CalibrationCandidateRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return submit_calibration_candidate(
            connection,
            evidence_source_id=request.evidence_source_id,
            product_category=request.product_category,
            behavior_stage=request.behavior_stage,
            successes=request.successes,
            trials=request.trials,
            submitted_by=request.submitted_by,
            simulation_id=request.simulation_id,
            cohort_id=request.cohort_id,
            observed_start=request.observed_start,
            observed_end=request.observed_end,
            metadata=request.metadata,
            as_draft=request.as_draft,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="evidence source not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.get("/calibration-candidates/{candidate_id}")
async def calibration_candidate_detail(candidate_id: str) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return get_calibration_candidate(connection, candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="calibration candidate not found") from exc
    finally:
        connection.close()


@app.post("/calibration-candidates/{candidate_id}/review")
async def calibration_candidate_review(
    candidate_id: str,
    request: CalibrationReviewRequest,
) -> dict[str, Any]:
    connection = get_connection()
    init_database(connection)
    try:
        return review_calibration_candidate(
            connection,
            candidate_id,
            action=request.action,
            reviewed_by=request.reviewed_by,
            review_note=request.review_note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="calibration candidate not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        connection.close()


@app.get("/calibration/feedback", response_model=list[CalibrationFeedbackResponse])
async def calibration_feedback_list(
    simulation_id: str | None = None,
    cohort_id: str | None = None,
) -> list[CalibrationFeedbackResponse]:
    connection = get_connection()
    init_database(connection)
    try:
        feedback = list_calibration_feedback(
            connection,
            simulation_id=simulation_id,
            cohort_id=cohort_id,
        )
    finally:
        connection.close()
    return [CalibrationFeedbackResponse(**item) for item in feedback]


@app.get("/observed-validation/sources")
async def observed_validation_sources() -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        return {
            "references": list_observed_reference_sources(connection),
            "evaluation_datasets": list_observed_dataset_provenance(connection),
        }
    finally:
        connection.close()


@app.post("/observed-validation/findex-china/import")
async def observed_validation_findex_import() -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        try:
            return import_findex_china_reference(
                connection, FINDEX_CHINA_REFERENCE_ARTIFACT
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        connection.close()


@app.post("/observed-validation/cofinfad/import")
async def observed_validation_cofinfad_import() -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        try:
            return import_cofinfad_90_day_activity(
                connection, COFINFAD_OBSERVED_ARTIFACT
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        connection.close()


@app.get("/evaluation-datasets/template.csv")
async def evaluation_dataset_template() -> Response:
    return Response(
        content=evaluation_csv_template(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="evaluation-outcomes-template.csv"'
        },
    )


@app.post("/evaluation-datasets/import")
async def evaluation_dataset_import(
    request: EvaluationDatasetImportRequest,
) -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        try:
            dataset = import_evaluation_dataset(
                connection,
                name=request.name,
                description=request.description,
                source_name=request.source_name,
                source_uri=request.source_uri,
                license_text=request.license,
                is_synthetic_demo=request.is_synthetic_demo,
                default_split=request.default_split,
                default_source_confidence=request.default_source_confidence,
                content=request.content,
                file_name=request.file_name,
                records=request.records,
                metadata=request.metadata,
            )
        except EvaluationImportError as error:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Evaluation dataset validation failed.",
                    "errors": error.errors,
                },
            ) from error
    finally:
        connection.close()
    return dataset


@app.get("/evaluation-datasets")
async def evaluation_dataset_list() -> list[dict[str, Any]]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        datasets = list_evaluation_datasets(connection)
    finally:
        connection.close()
    return datasets


@app.get("/evaluation-datasets/{dataset_id}")
async def evaluation_dataset_detail(dataset_id: str) -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        dataset = get_evaluation_dataset(connection, dataset_id, include_cases=True)
    finally:
        connection.close()
    if dataset is None:
        raise HTTPException(status_code=404, detail="evaluation dataset 不存在。")
    return dataset


@app.post("/evaluations/run")
async def evaluation_run(request: EvaluationRunRequest) -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        try:
            result = run_evaluation(
                connection,
                request.dataset_id,
                split=request.split,
                model_types=request.model_types,
                segment_fields=request.segment_fields,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="evaluation dataset 不存在。")
    return result


@app.get("/evaluations")
async def evaluation_run_list(
    dataset_id: str | None = None,
) -> list[dict[str, Any]]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        results = list_evaluation_runs(connection, dataset_id=dataset_id)
    finally:
        connection.close()
    return results


@app.get("/evaluations/{evaluation_run_id}")
async def evaluation_run_detail(evaluation_run_id: str) -> dict[str, Any]:
    connection = get_connection(DATABASE_FILE)
    init_database(connection)
    try:
        result = get_evaluation_run(connection, evaluation_run_id)
    finally:
        connection.close()
    if result is None:
        raise HTTPException(status_code=404, detail="evaluation run 不存在。")
    return result


@app.get("/calibration/model")
async def calibration_model(cohort_id: str) -> dict[str, Any]:
    if not cohort_id.strip():
        raise HTTPException(status_code=400, detail="cohort_id 不能为空。")
    connection = get_connection()
    init_database(connection)
    try:
        model = get_latest_calibration_version(connection, cohort_id)
    finally:
        connection.close()
    if model is None:
        return {
            "cohort_id": cohort_id,
            "applied": False,
            "feedback_count": 0,
            "note": "No calibration version exists for this cohort yet.",
        }
    return {"applied": True, **model}


@app.post("/agent/run", response_model=AgentRunResponse)
async def agent_run(request: AgentRunRequest) -> AgentRunResponse:
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="message 不能为空。")
    if not DATABASE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="人口数据库不存在，请先运行 python scripts/import_census.py 和 python scripts/generate_agents.py",
        )

    connection = get_connection()
    init_database(connection)
    try:
        options = get_cohort_options(connection)
        parsed = parse_agent_request(request.message, options)
        filters = parsed["filters"]
        scenario = parsed["scenario"]
        cohort_result = query_cohort(connection, filters)
        if cohort_result["matched_agents"] <= 0:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "没有匹配到目标人群，请放宽条件。",
                    "filters": filters,
                    "diagnostics": cohort_result.get("diagnostics", {}),
                },
            )
        cohort = save_cohort(
            connection,
            name=f"Agent cohort: {request.message[:40]}",
            description="Generated by /agent/run",
            filters=filters,
            result=cohort_result,
        )
        simulation = run_cohort_simulation(
            connection,
            cohort["cohort_id"],
            scenario,
        )
        if simulation is None:
            raise HTTPException(status_code=500, detail="simulation 运行失败。")
        report = generate_report(
            connection,
            simulation["simulation_id"],
            title=f"Agent 自动分析报告：{request.message[:30]}",
        )
        if report is None:
            raise HTTPException(status_code=500, detail="report 生成失败。")
    finally:
        connection.close()

    result = {
        "intent": "run_simulation",
        "filters": filters,
        "scenario": scenario,
        "cohort": cohort,
        "simulation": simulation,
        "report": report,
    }
    result["reply"] = build_agent_reply(result)
    return AgentRunResponse(**result)


def get_keywords(text: str) -> set[str]:
    # Split text into simple lowercase keywords.
    words = re.findall(r"\w+", text.lower())
    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "for",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "with",
        "这个",
        "什么",
        "需要",
        "请",
        "如何",
    }
    return {word for word in words if len(word) > 1 and word not in stop_words}


def load_doc_chunks() -> list[dict[str, str]]:
    # Load the local RAG index built by scripts/build_index.py.
    if not INDEX_FILE.exists():
        raise HTTPException(
            status_code=400,
            detail="知识库索引不存在，请先运行 python scripts/build_index.py",
        )

    try:
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"知识库索引读取失败：{exc}") from exc

    return data.get("chunks", [])


def score_chunk(question_keywords: set[str], chunk: dict[str, str]) -> int:
    # Score by counting how many question keywords appear in the chunk.
    content = chunk.get("content", "")
    chunk_keywords = get_keywords(content)
    return len(question_keywords & chunk_keywords)


def make_source_preview(content: str, max_length: int = 120) -> str:
    # Keep source previews short so the API does not return full chunks.
    preview = " ".join(content.split())
    if len(preview) <= max_length:
        return preview
    return preview[:max_length] + "..."


def build_sources(chunks: list[dict[str, str]]) -> list[Source]:
    # Convert retrieved chunks into short source objects for the API response.
    sources = []
    for chunk in chunks:
        sources.append(
            Source(
                chunk_id=chunk.get("chunk_id", "unknown"),
                source_file=chunk.get("source_file", "unknown"),
                preview=make_source_preview(chunk.get("content", "")),
            )
        )
    return sources


def retrieve_context_and_sources(
    user_message: str, top_k: int = 3
) -> tuple[str, list[Source]]:
    # Select the most relevant chunks using simple keyword matching.
    chunks = load_doc_chunks()
    question_keywords = get_keywords(user_message)

    scored_chunks = []
    for chunk in chunks:
        score = score_chunk(question_keywords, chunk)
        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    top_chunks = [chunk for _, chunk in scored_chunks[:top_k]]

    if not top_chunks:
        return "资料中没有明确说明。", []

    context_parts = []
    for chunk in top_chunks:
        context_parts.append(
            "来源文件：{source_file}\n片段编号：{chunk_id}\n内容：\n{content}".format(
                source_file=chunk.get("source_file", "unknown"),
                chunk_id=chunk.get("chunk_id", "unknown"),
                content=chunk.get("content", ""),
            )
        )

    return "\n\n---\n\n".join(context_parts), build_sources(top_chunks)


def retrieve_population_context_and_sources(user_message: str) -> tuple[str, list[Source]]:
    context, raw_sources = build_population_context(user_message)
    sources = [
        Source(
            chunk_id=source.get("chunk_id", "population-db"),
            source_file=source.get("source_file", str(DATABASE_FILE)),
            preview=source.get("preview", "Population database query"),
        )
        for source in raw_sources
    ]
    return context, sources


def save_conversation(
    user_message: str, assistant_reply: str, model_name: str = MODEL_NAME
) -> None:
    # Save one successful chat record as one JSON line.
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": user_message,
        "assistant_reply": assistant_reply,
        "model_name": model_name,
    }

    try:
        LOGS_DIR.mkdir(exist_ok=True)
        with CONVERSATION_LOG_FILE.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        # Logging should not break the chat API.
        print(f"Warning: failed to save conversation log: {exc}")


def save_correction(feedback: FeedbackRequest) -> None:
    # Save one corrected answer as one JSON line.
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": feedback.user_message,
        "assistant_reply": feedback.assistant_reply,
        "corrected_reply": feedback.corrected_reply,
        "model_name": MODEL_NAME,
    }

    TRAIN_DATA_DIR.mkdir(exist_ok=True)
    with CORRECTIONS_FILE.open("a", encoding="utf-8") as corrections_file:
        corrections_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_agent_request(message: str, options: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {"country": "China", "year": 2020, "limit": 5}
    normalized = message.strip()

    for province in sorted(options.get("provinces", []), key=len, reverse=True):
        if province and (province in normalized or province.removesuffix("省") in normalized):
            filters["province"] = province
            break

    for city in sorted(options.get("cities", []), key=len, reverse=True):
        city_short = city.removesuffix("市")
        if city and (city in normalized or (city_short and city_short in normalized)):
            filters["city"] = city
            break
    if "province" not in filters and filters.get("city") in {"北京市", "上海市", "天津市", "重庆市"}:
        filters["province"] = filters["city"]

    for age_group in options.get("age_groups", []):
        if age_group in normalized:
            filters["age_group"] = age_group
            break
    if "年轻" in normalized and "age_group" not in filters:
        filters["age_group"] = "18-24"
    elif "青年" in normalized and "age_group" not in filters:
        filters["age_group"] = "25-34"
    elif "中年" in normalized and "age_group" not in filters:
        filters["age_group"] = "35-44"
    elif "老年" in normalized and "age_group" not in filters:
        filters["age_group"] = "65+"

    if any(word in normalized for word in ("女性", "女用户", "女生", "female")):
        filters["gender"] = "female"
    elif any(word in normalized for word in ("男性", "男用户", "男生", "male")):
        filters["gender"] = "male"

    if any(word in normalized for word in ("城市", "城镇", "urban")):
        filters["urban_rural"] = "urban"
    elif any(word in normalized for word in ("农村", "乡村", "rural")):
        filters["urban_rural"] = "rural"

    if any(word in normalized for word in ("高收入", "高消费", "高消费能力", "高净值")):
        filters["income_band"] = "high"
    elif any(word in normalized for word in ("中等收入", "中收入", "中产")):
        filters["income_band"] = "middle"
    elif any(word in normalized for word in ("低收入", "下沉", "价格敏感人群")):
        filters["income_band"] = "low"

    if any(word in normalized for word in ("高教育", "本科", "大学", "高学历")):
        filters["education_level"] = "high"
    elif any(word in normalized for word in ("中等教育", "中学历")):
        filters["education_level"] = "middle"
    elif any(word in normalized for word in ("低教育", "低学历")):
        filters["education_level"] = "low"

    traits: dict[str, dict[str, float]] = {}
    if any(word in normalized for word in ("创新接受度高", "尝鲜", "早期用户", "科技接受度高")):
        traits["innovation_adoption"] = {"gte": 0.6}
    if any(word in normalized for word in ("隐私敏感", "隐私担忧高", "担心隐私")):
        traits["privacy_concern"] = {"gte": 0.6}
    if any(word in normalized for word in ("价格敏感", "价格敏感度高")):
        traits["price_sensitivity"] = {"gte": 0.6}
    if traits:
        filters["traits"] = traits

    scenario = extract_scenario_from_message(normalized)
    return {"filters": filters, "scenario": scenario}


def extract_scenario_from_message(message: str) -> str:
    markers = ("对", "测试", "分析", "评估", "场景")
    candidates = []
    for marker in markers:
        index = message.find(marker)
        if index >= 0:
            candidates.append(message[index:])
    if candidates:
        scenario = max(candidates, key=len)
    else:
        scenario = message
    scenario = re.sub(r"帮我|请|一下|接受度|人群|用户", "", scenario).strip(" ，。")
    return scenario or message


def build_agent_reply(result: dict[str, Any]) -> str:
    simulation = result["simulation"]
    filters = result["filters"]
    report = result["report"]
    flags = ", ".join(simulation.get("risk_flags", [])) or "none"
    return (
        "我已经完成自动分析。\n\n"
        f"识别的人群条件：{json.dumps(filters, ensure_ascii=False)}\n\n"
        f"识别的场景：{result['scenario']}\n\n"
        f"匹配 agents：{simulation['matched_agents']}\n"
        f"代表人口：{simulation['total_weight']:,.1f}\n"
        f"acceptance score：{simulation['acceptance_score']}\n"
        f"estimated adopters：{simulation['estimated_adopters']:,.1f}\n"
        f"risk flags：{flags}\n\n"
        f"报告已生成：{report['report_id']}"
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    doc_context, doc_sources = retrieve_context_and_sources(request.message)
    population_context, population_sources = retrieve_population_context_and_sources(
        request.message
    )
    context_parts = []
    if population_context:
        context_parts.append(population_context)
    if doc_context:
        context_parts.append("项目文档资料：\n" + doc_context)
    context = "\n\n---\n\n".join(context_parts) if context_parts else "资料中没有明确说明。"
    sources = population_sources + doc_sources

    # Build the message list expected by Ollama's chat API.
    payload: dict[str, Any] = {
        "model": request.model_name,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "请根据下面的项目资料回答问题。\n\n"
                    f"项目资料：\n{context}\n\n"
                    f"用户问题：\n{request.message}"
                ),
            },
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
    except httpx.ConnectError as exc:
        # This usually means the local Ollama server is not running.
        raise HTTPException(
            status_code=503,
            detail="无法连接到本地 Ollama。请先确认 Ollama 已启动，并且可以访问 http://localhost:11434。",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama 返回错误：HTTP {exc.response.status_code}。请确认模型 {request.model_name} 已下载。",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="请求 Ollama 时发生网络错误。请检查 Ollama 是否正常运行。",
        ) from exc

    data = response.json()
    reply = data.get("message", {}).get("content")

    if not reply:
        raise HTTPException(
            status_code=502,
            detail="Ollama 返回的数据格式不符合预期，没有找到回复内容。",
        )

    save_conversation(request.message, reply, request.model_name)

    return ChatResponse(reply=reply, sources=sources)


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(request: FeedbackRequest) -> FeedbackResponse:
    if not request.corrected_reply.strip():
        raise HTTPException(status_code=400, detail="corrected_reply 不能为空。")

    try:
        save_correction(request)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"保存 feedback 失败：{exc}",
        ) from exc

    return FeedbackResponse(message="修正答案已保存。")


@app.get("/research-agent/ui.js", include_in_schema=False)
async def research_agent_ui() -> FileResponse:
    return FileResponse(Path(__file__).with_name("research_agent_ui.js"), media_type="text/javascript")


app.include_router(research_agent_router(
    ResearchAgent(
        db_path=lambda: DATABASE_FILE, connect=lambda: get_connection(), ollama_url=OLLAMA_URL,
        generate_answer=lambda *args: generate_grounded_virtual_human_interview(*args),
        parse_scenario=lambda *args, **kwargs: parse_scenario_definition(*args, **kwargs),
    ),
    lambda run_id: execute_study_run(run_id),
))
