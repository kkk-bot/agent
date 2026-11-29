# Synthetic Population Agent - Handoff

Last updated: 2026-10-07

## Current Stable Development Node

Interview reliability fixes on `codex/stage16-study-usability` after `f79b54b`
(working-tree changes): delayed replies are scoped to their originating session,
preserve newly edited question drafts, and cannot overwrite a different/newly
loading session. Per-session pending controls block duplicate sends and local end
actions; request sequencing also rejects stale session-load responses. Ended
sessions show an explicit read-only explanation rather than a generic restored
message. The API rejects ended sessions with 409 before generation, missing sessions
with 404, and repeats those checks when persisting after generation.

`persist_interview_turn` now owns a short SQLite transaction (no lock across model
generation). Message, memory/duplicate updates, contradiction links, state and Critic
writes share one commit or roll back together; helper calls outside a turn retain
their prior auto-commit behavior. No schema migration or existing-record repair.
Regression tests inject failures after each persistence stage and verify exact
rollback, test end/delete during mock generation, and execute actual homepage
JavaScript against deferred fetch/DOM doubles. All 274 automated tests, full homepage
JavaScript syntax and diff checks pass. Tests use temporary/in-memory databases and
mock generation, not production writes, new models or long benchmarks. The unrelated
untracked `database/.idea/` files were left untouched.

Study usability fixes after mainline `3fc1062`, branch `codex/stage16-study-usability`:
Entering Studies now refreshes choices via `/studies/options` without reloading the
study detail or overwriting form fields, selections or baseline. Manual Refresh uses
the same non-destructive choice refresh. An explicit baseline selector lists selected
scenarios; saving orders the chosen baseline first in existing frozen scenario_refs,
so no schema migration is required. Loading historical studies restores their existing
first scenario as baseline. Confirmed baseline is disabled; revisions can change it.
Removing a selected baseline clears it when multiple alternatives remain, requiring
an explicit choice instead of silently picking another multi-scenario baseline.
Browser checks on isolated 8012 DB passed: older baseline chosen, draft question
preserved on refresh, confirmation/reload retained baseline, newly added cohort and
scenario appeared automatically on returning to Studies. 37 focused tests passed;
browser console had zero errors/warnings. Screenshot: `output/playwright/study-usability-fix.png`.
Temporary browser/server were closed and 8011 restarted. No production data edits.

Stage 16 end-to-end browser acceptance after `e11cff2`:
Used an isolated generated population (PopulationBasis fixture, no copied production
records) and temporary 8012 service. All business objects were created through UI:
query and save male/female cohorts -> rule-parse and confirm two physical-product
scenarios -> refresh Study choices -> select 2 x 2 Rule matrix -> preview -> save
draft -> confirm -> run -> reload/reselect -> download JSON and HTML via buttons.
Run `studyrun_709e34c735541791` completed 4/4 with zero failures. Four probabilities
were 0.2078, 0.2078, 0.2019, 0.2019; report scenario versions and formatted rates
matched downloaded JSON. Browser console: zero errors/warnings. Pre-query save was
correctly rejected with "Run a cohort query before saving." Evidence files:
`output/playwright/stage16-e2e.json`, `.html`, `.png`.

Acceptance findings (not fixed by this verification-only step):
1. Newly saved cohorts/scenarios do not appear on switching to Studies until the
   user clicks Refresh. They load correctly after refreshing.
2. Baseline is the first selected entry in DOM/list order (newest scenario first),
   not the scenario named "baseline". Here E2E收纳架实验 was correctly reported as the
   algorithmic baseline, but UI lacks an explicit baseline selector. This is a
   usability/intent risk; add explicit baseline selection before mainline merge.
No production research mutation or mainline merge. Next: address these two narrow
UI issues, repeat the relevant browser steps, then request merge confirmation.

Stage 16 PDF acceptance completed after `f90908f`: Chromium printed the isolated
HTML report to a real 5-page A4 landscape PDF at
`output/pdf/stage16-study-report.pdf`. Poppler rendered all five pages for visual
inspection. Chinese text, all four matrix rows, repeating table headers and report
limitations are intact. Fixed a definition-title/value page split with print break
rules and added page/total-page counters. All five final pages were re-inspected;
8 focused report/API/integration tests and diff checks passed. This certifies the
sample under Chromium, not every browser/printer or arbitrary-length input.
No production study records changed; no mainline merge performed in this step.

Stage 16.3 HTML reports implemented on `codex/stage-16-3-html-report` after
`49f39ca`. `study_report.py` renders deterministic, escaped, standalone HTML with
inline CSS and no scripts/external resources. The Study UI download button calls
`GET /studies/{study_id}/report.html` with attachment/CSP/nosniff headers.
Reports include summary, question, metric definitions, frozen cohorts/scenarios,
comparison rows, evidence-linked per-scenario recommendations and limitations.
Only the current version's latest run is used; no-run revisions cannot borrow older
results. Input barriers/factors are distinguished from simulated findings; missing
attribution is explicitly unknown rather than invented. All reports remain synthetic.
No migrations, model calls or production research writes.

QA: report tests cover sections, escape attacks, evidence anchors, no mutation,
missing/current-version isolation and non-causal recommendations. Three categories
pass the actual Rule-run -> report-download API flow. Desktop 1280x900, mobile
390x844 and print-media layouts were inspected, with screenshots and an isolated
example in `output/playwright/stage163-report*`. The browser tool blocks file URLs,
so standalone HTML was checked on a plain static server, not the project app.
The sole console error was static-server favicon 404. Print-media testing is not
physical printer or PDF pagination certification. All 41 focused tests and diff
checks passed. Temporary browser/static server were closed; 8011 was restarted and
its health check passed. Report structure separates evidence from inputs following
the report skill; the implementation is native to the project, not plugin-dependent.

Stage 16.2 implemented on `codex/stage-16-2-study-comparison` after `50f5c51`.
`study_comparison.py` derives read-only `study_comparison_v1` rows from frozen cells
and run tasks. Run detail API, JSON export and Study UI include per-cohort/scenario/
execution/model results, first-frozen-scenario baseline, percentage-point differences,
relative changes, repeat coverage, frozen cohort weight and failure details.
Each Study retains one selected outcome stage; different outcomes are not pooled.
Incomplete/invalid results remain unknown; zero baseline has unknown relative change.
All rows remain synthetic exploratory, including when evaluation links exist.
LLM stage summaries no longer substitute Rule values or zeros for missing LLM stages.
No schema migration, model download, calibration or production research writes.

Verification includes isolated 2-cohort x 2-scenario Rule runs for subscription,
physical and service products; each protocol is executed twice with matching results
and JSON matrix export checked. Comparison unit tests cover missing/failed/invalid
probabilities, zero baseline, incomplete repeats and applicability. Browser QA uses
one temporary Chromium window on port 8012; 1280x900 and 390x844 screenshots are in
`output/playwright/stage162-matrix-*.png`. Mobile columns were widened after visual
inspection; the table scrolls locally, without page-level overflow. This is viewport
testing, not physical mobile-device testing. All 60 focused tests passed, browser
console had zero errors/warnings, and diff checks passed. The temporary browser and
8012 service were closed; the managed 8011 service was restarted to load the feature.
Stage 16.3 HTML reports are next.

Stage 16.1 consumer-product description is implemented on
`codex/stage-16-1-consumer-product`, based on `089ecca`.
`consumer_product.py` defines the additive `consumer_product_v1` extension within
ScenarioDefinitionV2: seven product types, six descriptive text fields, eight
optional factors and eight behavior-applicability entries. Explicit Chinese labels
can be extracted by the rule parser; absent terms remain unknown. The scenario
editor supports reviewing these fields. Pricing and target behavior retain their
existing canonical fields. Factors are descriptive only, with no new score weights
and no replacement of legacy pricing/permission simulation controls.

Old definitions without the extension remain without it on normalization; editing
creates new versions rather than rewriting stored history. No schema migration.
An explicitly inapplicable scenario target is rejected, and Study preview/confirmation
rejects explicitly inapplicable outcomes and warns on unknown applicability.
Stage 16.2 generic result matrices and Stage 16.3 reports are NOT implemented here;
adding applicability labels does not add new behavioral prediction models.

Verification: 54 focused consumer-product, Scenario, Study, API, UI-label and
financial-scope tests passed. Inline page JavaScript compilation and git diff checks
passed. New data tests use isolated databases, not production research records.
The detached 8011 service was restarted successfully and passed its health check.
Desktop/mobile acceptance completed on 2026-09-06 using one temporary Playwright
window and an isolated SQLite database served on port 8012. Physical goods,
subscription and life-service scenarios passed rule parse, field editing, confirmed
save and reload/reopen with persisted values. Desktop 1280x900 and mobile 390x844
screenshots were inspected: no page-level horizontal overflow or overlapping new
controls. Mobile save correctly rejected a not-applicable renewal target with 422;
the only browser console error was this deliberate negative test. The rejected save
created no version. A legacy scenario without the extension loaded with unknown
factor defaults; 29 focused regression tests also passed. No production research
records were changed. Screenshots are in `output/playwright/stage16-*.png`.
This was viewport-based Chromium testing, not a physical iOS/Android device test.
Next: implement Stage 16.2 with explicit metric
semantics, unknown-result handling and cross-category isolated acceptance cases.

Stage 15.4 Local Service Lifecycle is complete on branch
`codex/stage-15-4-local-service-lifecycle`, based on Stage 15.3 commit `59f6809`.
Repeated `ERR_CONNECTION_REFUSED` failures were traced to two local runtime problems:
Uvicorn was attached to the short-lived Codex exec/PTY session, and `.venv` still
pointed to a Homebrew Python 3.14.5 path removed by the 3.14.7 upgrade. The ignored
virtual environment was repaired in place without downloading a model or rebuilding
project data. `scripts/server_8011.sh` now provides guarded
`start|status|restart|stop|logs` commands and launches Uvicorn in a detached macOS
`screen` session. It checks the interpreter imports, Stage 13 database and health
endpoint before reporting success; it refuses to stop an unrelated process on port
8011. Runtime logs are stored in ignored `logs/uvicorn-8011.log`. The detached service
survives Codex command completion and display sleep, but must be started again after a
macOS logout or reboot.

The lifecycle test covered a real start, status check from a separate command, graceful
stop, restart, detached-session inspection, `/health` and root-page HTTP responses.
`launchctl submit` was also tested first, but the user launchd job could not read this
project under the macOS-protected Desktop directory (`can't open input file`); the
failed job was removed immediately. Keep using the checked-in `screen` manager unless
the repository is moved or launchd is explicitly granted suitable file access.

Stage 15.3 Financial Data Scope Guard is complete on parent branch
`codex/stage-15-3-financial-data-scope-guard`. It added the following behavior:
The deterministic scenario-boundary check now rejects answers that introduce
undeclared `账单`, `消费记录` / `交易记录`, or `银行卡` capabilities. These terms
remain allowed when the current scenario or question explicitly introduces the same
capability; concern, negative, hypothetical and question wording does not otherwise
bypass the check. The sentence guard and deterministic fallback no longer inject a
hard-coded `交易记录` term into unrelated scenarios. This deliberately narrow first
step does not yet cover location, contacts, health data or other capability families.
The current service uses `database/population-stage13.db` with SQLite schema 14; no
migration, population mutation, Ollama generation batch or Stage 11 long benchmark
was added.

Stage 15.2 changed the conversation-quality UI to call the percentage an automatic
rule-check pass rate, show a prominent warning while human coverage is incomplete or
the human gate has not passed, and state that automatic success does not establish
human realism or credibility. Individual result rows likewise say `自动规则分` instead
of `自动分`.

Completed quality runs now expose a stable per-reviewer blind queue. During review the
UI hides profile identity, model name, automatic scores and repair path, and shows only
an anonymous sample label, scenario, question and answer. Reviewers score naturalness,
specificity, consistency and credibility from 1 to 5, may select one or more of eight
issue tags, add a note, skip samples and resume their own progress. Stage 15.1 adds a
versioned rubric with explicit 1/3/5 anchors for every dimension, labels all five score
options and requires at least one issue tag whenever any dimension receives 1 or 2.
The existing rating
table remains backward compatible: tags are encoded as versioned structured content in
the existing `note` column and legacy plain-text notes continue to load normally.

Run summaries now report submitted reviews, distinct reviewers, issue-tag counts and a
human-review gate that requires full sample coverage plus all four average scores at or
above the configured threshold. Quality suite is `conversation_realism_zh_v9`; human
review note format is `conversation_human_review_v1`; rubric format is
`conversation_human_review_rubric_v1`. Stage 15.1 passed all 243 automated tests;
Stage 15.2 reran 26 focused conversation-quality and UI tests. Stage 15.3 added one
financial-scope regression test and passed 46 focused runtime, generation and API
tests. Browser QA for Stage 15.2 reused the
existing Codex in-app project tab, verified the new warning at 0% human coverage and
the removal of the old `Automatic pass` label, and created no extra browser tab or
saved rating. Schema remains 14 and reviewer `stage15-1-browser-qa` has zero stored
ratings.

The newest completed run is `vhquality_a99bcf2512244515`: one profile x three value
cases, automatic rule-check pass 100%, sentence guard 100%, direct-or-local repair 0%, maximum
within-run similarity 13.03% and no full fallback. Manual inspection found scenario-
external transaction-record language despite automatic scenario-boundary pass. Stage
15.3 now detects that specific financial-data leak deterministically, but the saved run
was not regenerated or rewritten, so its historical automatic 100% must still not be
treated as human validity. Human-review coverage remains 0%; no rating was fabricated.
The next task is for a real reviewer to score these three anonymous samples with the
Stage 15.1 rubric, then use the issue labels to choose the next checker or
generation-quality change. Do not download an 8B model or run another model batch
before reviewing those labels and obtaining explicit approval for the multi-GB
download.

## Project Goal

This project is building a Synthetic Population Agent system.

The core idea is not a normal chatbot and not pure RAG. The target system is:

```text
public real-world data
-> cleaning and standardization
-> population cells
-> demographic features
-> psychological and behavioral latent traits
-> weighted synthetic agents
-> tags and indexes
-> factor graph / explainable relationships
-> client-specific cohort selection
-> scenario simulation
-> report / explanation / environment output
-> real feedback
-> update weights, traits, confidence, and behavior parameters
```

The project should simulate group-level responses, not predict one real person.

## Current Local Setup

Workspace:

```text
/Users/chenzehong/Desktop/agent
```

Main app URL:

```text
http://127.0.0.1:8010/
```

Stage 10 isolated preview (branch `codex/stage-10-evidence-calibration`):

```text
http://127.0.0.1:8011/#workspace=data
```

The Stage 10 preview uses `/private/tmp/agent-stage10/database/population.db`
(schema 9). Stable production remains schema 7 until Stage 9 and Stage 10 are
explicitly reviewed, merged and migrated.

Stage 9 isolated preview (branch `codex/stage-9-virtual-human-runtime`):

```text
http://127.0.0.1:8011/#workspace=virtual-humans
```

The Stage 9 preview uses `/private/tmp/agent-stage9/database/population.db`
(schema 8). The stable 8010 app and production schema 7 database remain unchanged
until the branch is explicitly merged and migrated.

Stable production may use `8010`; the current Stage 15 development service uses
`8011`. Port `8000` was used earlier and may be stale or occupied.

Start the current persistent development service:

```bash
scripts/server_8011.sh start
scripts/server_8011.sh status
```

Manage or inspect it with:

```bash
scripts/server_8011.sh restart
scripts/server_8011.sh logs
scripts/server_8011.sh stop
```

Use another isolated database for a development branch:

```bash
SYNTHETIC_POPULATION_DB=database/population-stage13.db \
  scripts/server_8011.sh start
```

`SYNTHETIC_POPULATION_DB` changes only the selected runtime database. When it
is absent from the service script, the current Stage 13 development database is used.
Direct application startup without the script still defaults to `database/population.db`.

Health check:

```bash
curl -L --max-time 10 http://127.0.0.1:8011/health
```

## Database Backup And Retention Policy

Every database-changing Stage must use this order:

```text
1. inspect the current production database, free space and existing backups
2. create one named pre-migration backup of the current stable schema
3. test the migration on a database copy
4. migrate production and complete database, API, automated and browser QA
5. commit the completed Stage to Git
6. only after the Stage is complete, inspect which older backups are obsolete
7. delete obsolete backups and verify production counts, represented weight,
   schema version, disk space and Git status again
```

Deletion rules:

```text
never delete the current production database
never delete the immediate pre-migration rollback backup during development
never delete a backup before the new Stage passes all required QA
keep the newest useful rollback backup from the previous schema
remove older backups only when a newer verified backup covers the same recovery need
remove zero-byte or accidental database files after confirming they are not active
record the retained and deleted files in the Stage handoff notes
```

The cleanup step is therefore a post-Stage operation, not a pre-migration shortcut.

Ollama is installed locally and `/chat` uses:

```text
http://localhost:11434/api/chat
```

`Run Simulation` uses the deterministic rule baseline. `Run AI Agents` uses local Ollama
to evaluate representative weighted synthetic agents, then blends rule and LLM probabilities.
The older `Run Agent` chat button still uses deterministic request orchestration.

## Important Files

```text
main.py                         FastAPI app and inline HTML/JS UI
population_db.py                SQLite schema, import/generation, cohort, simulation, report, calibration logic
evaluation_harness.py           Stage 1 evaluation schema, import validation, metrics, segments, readiness
scenario_builder.py             Stage 2 scenario schema, parsing, validation, versioning, and profile bridge
market_data.py                  Stage 3 source registry, import validation, snapshots, and market contexts
virtual_human_runtime.py        Stage 9 profiles, sessions, messages, scoped memory, state, Critic, and group research
continuous_simulation.py        Stage 8 timeline plus Stage 9 virtual-human context bridge
database/population.db          Local SQLite database
data/census_city_2010-2020_v1.csv
data/census_county_2010-2020_v1.csv
scripts/import_census.py        Import public census CSVs
scripts/generate_agents.py      Generate weighted synthetic agents
scripts/build_index.py          Build simple RAG index
README.md                       User-facing documentation
HANDOFF.md                      This handoff file
```

## Data Source Status

The project imported public census-style data from the `leiii/census` dataset into SQLite.

Current public data is useful for:

```text
population base
province / city / county
age
gender
urban-rural
education proxy
income proxy
population weights
```

It is not directly SFT training data. It is structured population data for the agent database and simulation layer.

## Database Tables

Main tables:

```text
population_cells
synthetic_agents
agent_tags
cohorts
simulation_runs
llm_agent_runs
llm_agent_decisions
reports
calibration_feedback
calibration_versions
cohort_comparisons
comparison_reports
trait_sources
trait_source_catalog
trait_measurements
trait_calibration_models
population_base_versions
region_adjustments
city_tier_adjustments
schema_migrations
evaluation_datasets
evaluation_cases
evaluation_predictions
evaluation_runs
```

Conceptual roles:

```text
population_cells        Weighted demographic cells from public data
synthetic_agents        Weighted representative agents
agent_tags              Tag index for search/filtering
cohorts                 Saved target groups
simulation_runs         Scenario simulation results
reports                 Markdown reports generated from simulations
calibration_feedback    Real feedback and prediction errors
calibration_versions    Versioned cohort-level calibration overlays from feedback
cohort_comparisons      Persisted 2-6 Cohort runs under one scenario and model
comparison_reports      Unified comparison reports with overlap and method warnings
trait_sources           Latent trait source and confidence metadata
trait_source_catalog    Candidate survey sources, licensing, scope, and activation status
trait_measurements      Normalized public aggregate anchors and measurement provenance
trait_calibration_models Versioned source-backed trait deltas and confidence
population_base_versions Versioned canonical geography and Agent weight rules
region_adjustments      Province-level trait adjustment rules
city_tier_adjustments   City-tier trait adjustment rules
schema_migrations       Idempotent database migration history
evaluation_datasets    Outcome dataset source, license, demo flag, and quality summary
evaluation_cases       Frozen cohort/scenario/outcome/version records split into train/calibration/test
evaluation_predictions Frozen Rule/LLM/Hybrid probability and model-version snapshots
evaluation_runs        Metrics, segment errors, readiness, and reproducibility metadata
active_agent_profiles  Activated, stable virtual-human identities scoped to a project
agent_profile_versions Immutable facts/traits plus versioned bounded background enrichment
agent_interview_sessions Persistent single-agent and group-research interview sessions
agent_messages         Ordered user, Agent, and Critic messages with model/prompt provenance
agent_memories         Scoped simulated memories with evidence status and contradiction state
agent_memory_links     Duplicate/support/contradiction/supersession relationships
agent_runtime_state_snapshots Allowed dynamic state updates without changing the Profile
group_research_runs    Persisted weighted multi-Agent research runs and moderator summaries
group_research_members Traceable per-Agent answers, messages, status, and represented weight
```

## Implemented API

Population and cohort:

```text
GET  /population/summary
GET  /cohorts/options
POST /cohorts/query
POST /cohorts/save
GET  /cohorts
```

Trait and adjustment inspection:

```text
GET /traits/sources
GET /traits/calibration
GET /regions/adjustments
GET /cities/adjustments
```

Simulation:

```text
POST /simulations/run
GET  /simulations
```

Cohort comparison:

```text
POST /comparisons/run
GET  /comparisons
GET  /comparisons/{comparison_id}
POST /comparisons/{comparison_id}/run-agents
POST /comparisons/{comparison_id}/report
```

Reports:

```text
POST /reports/generate
GET  /reports
GET  /reports/{report_id}
```

Feedback calibration:

```text
POST /calibration/feedback
GET  /calibration/feedback
GET  /calibration/model
```

Validation and evaluation:

```text
GET  /evaluation-datasets/template.csv
POST /evaluation-datasets/import
GET  /evaluation-datasets
GET  /evaluation-datasets/{dataset_id}
POST /evaluations/run
GET  /evaluations
GET  /evaluations/{evaluation_run_id}
```

Agent orchestration:

```text
POST /agent/run
```

Legacy chat / RAG / feedback:

```text
POST /chat
POST /feedback
```

Virtual Human Runtime (Stage 9 branch):

```text
GET    /virtual-humans/profiles
POST   /virtual-humans/activate
GET    /virtual-humans/profiles/{profile_id}
POST   /virtual-humans/profiles/{profile_id}/regenerate
DELETE /virtual-humans/profiles/{profile_id}
GET    /virtual-humans/sessions
POST   /virtual-humans/sessions
GET    /virtual-humans/sessions/{session_id}
POST   /virtual-humans/sessions/{session_id}/messages
DELETE /virtual-humans/sessions/{session_id}
GET    /virtual-humans/research-runs
POST   /virtual-humans/research-runs
GET    /virtual-humans/research-runs/{research_run_id}
```

## Current UI

The homepage contains:

```text
Cohort Builder
Scenario Simulation
Cohort Comparison
Feedback Calibration
Trait Data Calibration
Model Evaluation
Agent Inspector
Report Generation
Virtual Human roster and profile inspector
Single Virtual Human interview with persistent sessions
Weighted multi-Virtual-Human research
Virtual Human memory and research history
Chat
Run Agent
```

Important buttons:

```text
Run Cohort Query
Save Cohort
Run Simulation
Run Comparison
Run Comparison AI Agents
Generate Comparison Report
Submit Feedback
Import Evaluation Data
Download CSV Template
Run Evaluation
Generate Report
Send
Run Agent
Save Feedback
```

`Send` is normal Ollama/RAG chat.

`Run Agent` is the project-relevant workflow. It parses a natural language client request and runs:

```text
parse target group
build cohort filters
query synthetic agents
save cohort
parse scenario
run simulation
generate report
return summary and report
```

## Implemented Modeling Behavior

Synthetic agents:

```text
unique agent_id
demographic fields
weight
latent traits
trait confidence
lineage metadata
tags
```

Supported age groups:

```text
0-14
15-17
18-24
25-34
35-44
45-59
60-64
65+
```

Core latent traits currently include:

```text
privacy_concern
innovation_adoption
price_sensitivity
risk_preference
trust_need
social_influence
brand_sensitivity
convenience_preference
quality_preference
```

Region and city-tier adjustment layers are implemented:

```text
region_adjustments       province-level rules
city_tier_adjustments    city-tier rules
combined adjustment      stored in lineage
```

Simulation scenario parser currently detects:

```text
price amount
free / paid
privacy pressure
innovation appeal
trust requirement
social influence
convenience / efficiency terms
```

Price intensity example:

```text
free / 0 yuan      -> 0.0
1-19 yuan/month    -> 0.2
20-49 yuan/month   -> 0.45
50-99 yuan/month   -> 0.7
100+ yuan/month    -> 0.9
```

## Feedback Calibration

Implemented as the first real feedback loop.

After a simulation, user can submit:

```text
actual_adoption_rate    0-1, e.g. 0.18 for 18%
observed_flags          comma-separated labels
notes                   real-world observation text
```

The system saves:

```text
predicted_adoption_rate
actual_adoption_rate
prediction_error
observed_flags
recommendation
calibration_version
```

Formula:

```text
prediction_error = actual_adoption_rate - predicted_adoption_rate
```

Feedback saves now generate a `calibration_versions` row for the cohort.
Future simulations for that cohort automatically apply the latest calibration version as a bounded overlay.

Generated reports include:

```text
校准应用    whether prior cohort calibration was applied, plus baseline vs calibrated output
校准反馈    observed real feedback for this simulation
```

This is not full model retraining. It is an MVP overlay:

```text
saved feedback
-> calibration_versions
-> bounded trait deltas
-> bounded scenario deltas
-> cohort behavior bias
-> baseline vs calibrated simulation output
```

## QA Rule

The user explicitly requested:

```text
Every code change must include QA testing.
```

Always run at least:

```bash
.venv/bin/python -m py_compile main.py population_db.py
```

For feature changes, also run a FastAPI TestClient flow. Recent example:

```python
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

filters = {
    "country": "China",
    "year": 2020,
    "province": "广东",
    "city": "广州市",
    "age_group": "18-24",
    "gender": "female",
    "urban_rural": "urban",
    "income_band": "high",
    "limit": 3,
}

cohort = client.post("/cohorts/save", json={
    "name": "QA cohort",
    "filters": filters,
}).json()

simulation = client.post("/simulations/run", json={
    "cohort_id": cohort["cohort_id"],
    "scenario": "测试一个月费99元AI会员产品，需要上传个人数据",
}).json()

feedback = client.post("/calibration/feedback", json={
    "simulation_id": simulation["simulation_id"],
    "actual_adoption_rate": 0.18,
    "observed_flags": ["price_resistance", "privacy_hesitation"],
    "notes": "价格阻力强，隐私顾虑次之。",
}).json()

report = client.post("/reports/generate", json={
    "simulation_id": simulation["simulation_id"],
}).json()

assert "校准反馈" in report["report_markdown"]
assert "prediction error" in report["report_markdown"]
```

Also check the running server:

```bash
curl -L --max-time 10 http://127.0.0.1:8010/health
```

## Recent Completed Work

Most recent isolated branch work:

```text
Stage 9: Virtual Human Runtime v1
Branch: codex/stage-9-virtual-human-runtime
Status: completed in isolated preview; not merged into the stable 8010 branch
```

Completed on 2026-08-02:

```text
Created schema 8 without changing the 7,432 population cells, 140,266 base Agents,
or represented weight of 2,803,978,001.0.
Added stable, versioned virtual-human profiles while locking population facts,
traits, Agent identity and represented weight.
Added 1-12 Agent activation from a saved Cohort, profile detail, bounded background
regeneration, archive-with-history, and a four-tab Virtual Human workspace.
Added persistent single-Agent interviews, ordered messages, refresh recovery,
structured decisions, 0-1 probabilities, state snapshots, and one-retry Critic validation.
Added project/profile/session/scenario-scoped memory retrieval, duplicate merging,
source-message provenance, explicit simulated evidence labels, and contradiction links.
Added 2-12 Agent group research with independent answers, per-Agent traceability,
population-weighted probability/distribution, AI Moderator summary, partial-failure handling,
and automatic closure of internal research sessions.
Connected interview memory to later journey/continuous LLM context without modifying
the transparent Rule model. Connected the latest continuous state back into interviews.
All cross-system memory remains labeled simulated_interview or synthetic_simulation.
Generated reports now append activated virtual-human identities, direct represented
weight, the latest weighted group result, moderator conclusion, and traceable viewpoints.
```

Stage 9 safety and QA on 2026-08-02:

```text
Pre-migration backup: database/backups/stage-9-virtual-human-runtime-20260802.db
Backup SHA-256: 111d3b7dec47a969d2bf34bfadf9b4e513b98f2854ea5183fefb8e6e633b017a
Backup integrity_check: ok; schema 7; counts and represented weight verified.
Migration was executed only on /private/tmp/agent-stage9/database/population.db.
Final automated suite: 167/167 passed.
Focused Runtime/API/continuous/UI suites passed, including identity stability,
memory isolation, contradiction filtering, decision/probability consistency,
weighted aggregation, internal-session closure, report integration, and schema idempotence.
Real database browser QA activated three Xiamen virtual humans with distinct identities.
Local qwen2.5:3b interview completed and persisted an uncertain 50.0% decision.
Three-person group research completed 3/3 with 17,189.6 represented people.
Desktop and 390x844 mobile layouts had no page-level horizontal overflow.
Browser console contained zero errors and zero warnings.
Stable production database and 8010 server were not modified.
Post-Stage backup review removed the obsolete schema 6
stage-8-continuous-simulation-20260730.db (about 1.4 GB).
The verified schema 7 Stage 9 pre-migration backup is retained as the current rollback point.
```

Most recent completed step:

```text
Stage 6: Cohort Comparison
```

Completed on 2026-07-15:

```text
Added persistent cohort_comparisons and comparison_reports tables.
One comparison accepts 2-6 unique saved Cohorts and runs the exact same scenario and model for each.
Comparison compatibility requires a common active population-base version and trait-calibration version.
Each row exposes represented population, statistical scope, dynamic baseline, Rule, LLM, Hybrid/final, confidence, risks, and factor contributions.
Pairwise output includes final-probability, baseline, confidence, population, trait, and factor-contribution deltas.
Rankings cover adoption, confidence, and an explicitly labeled pilot-priority planning heuristic.
Filter-aware overlap checks prevent users from treating potentially overlapping Cohorts as additive population.
The optional LLM workflow runs 1-12 representative Agents per Cohort and refreshes Final results from Rule to persisted Hybrid values.
The unified Markdown report includes version compatibility, all Cohorts, Rule/LLM/Final, pairwise differences, recommendations, overlap warnings, and limitations.
The UI loads saved Cohorts into a bounded scroll selector, supports 2-6 checkboxes, and keeps wide result tables inside local horizontal scrollers.
Comparison now uses an explicit empty-by-default pool instead of listing every historical Cohort.
Save Cohort Only preserves the single-Cohort workflow; Add to Comparison reuses the same saved Cohort ID and never creates a second record.
Pool entries can be removed with a soft delete that preserves Cohorts, simulations, decisions, and reports.
```

Stage 6 QA on 2026-07-15:

```text
21 total unit tests passed, including 6 new comparison tests for validation, persistence, deltas, overlap, Hybrid refresh, and reports.
Production comparison used Siming District and a Guangdong target Cohort under the same monthly-29-yuan AI scenario.
Rule results differed at 60.8% versus 68.0%; two Ollama Agents per Cohort completed 4/4 decisions with zero fallback.
Persisted Hybrid results differed at 40.73% versus 56.75% and automatically replaced Rule as Final.
The production unified report contained both Cohorts, common versions, Rule/LLM/Hybrid values, and the non-additivity warning.
Browser comparison selection, rule run, result rendering, and report generation passed end to end.
At 390px, the selector is one column, the page has no horizontal overflow, and result tables scroll locally.
At desktop width, the selector is two columns with a 360px internal vertical scroller for 25 saved Cohorts.
Browser console returned zero errors or warnings; py_compile and git diff checks passed.
```

Stage 6 Comparison Pool follow-up QA on 2026-07-15:

```text
Added cohorts.in_comparison_pool and cohorts.comparison_added_at with an idempotent migration.
GET /comparison-cohorts returns only explicit pool entries; DELETE /comparison-cohorts/{cohort_id} removes one entry without deleting history.
The production pool migrated empty even though older historical Cohorts remain in /cohorts.
API add -> list -> remove -> empty passed, and the removed Cohort remained queryable with history_preserved=true.
Browser Builder -> Add to Comparison -> auto-check -> remove -> empty flow passed.
22 unit tests passed; 390px mobile layout had no page overflow and the browser console had no errors.
```

LLM Agent Reason differentiation follow-up on 2026-07-15:

```text
The prompt now requires every Reason to cite at least two supplied Agent features or values and connect them to the scenario.
Exact duplicate Reasons are normalized and detected across the full requested sample, including samples larger than one Ollama batch.
Every Agent in a duplicate group is retried individually; the retry trigger and original repeated Reason are retained in raw_response_json.
If the local model still repeats after individual retries, the system appends factual Agent-specific trait, location, and rule-probability evidence.
The final safeguard adds an Agent sample suffix only when otherwise identical evidence still leaves duplicate text.
24 unit tests passed, including successful individual retry and stubborn-model evidence-enrichment cases.
Production QA ran 6 representative Agents with qwen2.5:3b: 6/6 LLM successes and 6 unique Reasons (previous run: 6 decisions and 1 unique Reason).
The production endpoint returned HTTP 200 and persisted llmrun_9609f86e41b0e1d9.
The updated server runs at http://127.0.0.1:8010/ with automatic reload enabled.
```

Bilingual UI terminology follow-up on 2026-07-15:

```text
Core English headings, form labels, buttons, metric labels, table headers, and select values now display an English term followed by a Chinese note.
The translation registry is applied to both initial HTML and asynchronously rendered Cohort, Simulation, Agent, Calibration, and Comparison results.
Population basis is displayed as Population basis（人口基础）, and its internal statistical fields also include Chinese notes.
Data values, Agent IDs, model outputs, and source names remain unchanged to preserve analytical meaning and traceability.
A no-content favicon endpoint prevents the browser's automatic favicon request from creating a console 404.
26 unit tests passed, including bilingual registry coverage and favicon QA.
Playwright verified the initial page and a nationwide Cohort query at 1440px desktop and 390px mobile widths.
Dynamic Population basis, metrics, distributions, diagnostics, and Agent sample tables rendered bilingual labels successfully.
Final browser console: 0 errors and 0 warnings; desktop and mobile screenshots showed no text overlap or horizontal overflow.
```

LLM driver/barrier Agent attribution follow-up on 2026-07-16:

```text
AI-identified drivers and barriers now retain the contributing runtime Agent IDs, source Agent IDs, Persona labels, represented weights, and sample-weight shares.
Each aggregate factor shows how many selected Agents contributed and the combined weighted share.
Every source is displayed as a clickable Agent 1 / Agent 2 ... label plus its full Persona ID and behavioral type.
The Individual Agent decisions table uses the same Agent numbering, so aggregated factors can be traced directly to reasons and probabilities.
Previously saved simulations remain compatible: the UI reconstructs factor attribution from each stored decision's drivers and barriers when the old aggregate has no agents field.
Generated reports now name the Agent IDs behind each top driver and barrier.
28 unit tests passed, including duplicate-label weight protection, source-Agent attribution, report attribution, and UI markers.
Playwright rendered the latest persisted 6-Agent run without rerunning Ollama: 16 factor rows, 19 clickable source links, and Agent 1 through Agent 6 decision labels.
The observed innovation_adoption:0.704 factor correctly resolved to Agent 4 and Agent 5 with a 40.0% combined weighted share.
Final browser console: 0 errors and 0 warnings; factor cards had no text overlap.
```

Cohort save versus Comparison follow-up on 2026-07-16:

```text
The Builder now presents Save Cohort Only and Add to Comparison as separate commands.
Save Cohort Only creates at most one record for the current queried page state and returns the existing savedCohortId on repeated clicks.
Add to Comparison saves once only when needed, then calls POST /comparison-cohorts/{cohort_id} with the same Cohort ID.
The new add_cohort_to_comparison() operation is idempotent and preserves the original comparison_added_at when the Cohort is already in the pool.
The DELETE endpoint and history-preserving removal behavior are unchanged.
29 unit tests passed, including add-existing-twice without increasing the cohorts table count.
Production API QA called Add twice for cohort_9193739015830da1: Cohort count remained 66, pool count remained 2, and comparison_added_at was unchanged.
Playwright verified the bilingual button labels, Added same Cohort ID status, Already saved status, and 0 browser console errors or warnings.
```

Recommended next implementation stage:

```text
Stage 7: Client Request Parser v2
Use local Ollama to propose target filters, comparison groups, and scenario fields from natural language.
Keep deterministic schema validation, location hierarchy validation, 0-1 trait bounds, and a user-visible parsed-request preview before execution.
```

Previous completed step:

```text
Stage 5: Population weight integrity and canonical geography
```

Completed on 2026-07-15:

```text
Added population_base_versions and synthetic_agents.population_base_version_id.
Every Cohort now selects one canonical population universe instead of mixing city and county Agents.
Nationwide and province queries default to county total; explicit urban/rural uses the matching city component.
City queries use a complete urban+rural pair, with city-total fallback when the split is incomplete.
County queries use county total; incompatible county urban/rural requests are normalized to total with a warning.
Direct-admin municipalities use the same rules with same-name province/city aliases.
Agent generation retains at least 12 representatives per source cell and normalizes retained weights to exact cell population.
Missing county demographics fall back to parent city, province weighted city, then national weighted city profiles with lineage provenance.
Old Cohorts automatically refresh when their stored population-base version is stale.
Cohort API, UI, Agent lineage, database summary, and reports expose population version, scope, reference population, canonical source population, Agent universe, coverage, error, and warnings.
Added scripts/rebuild_population_base.py and four population-basis regression tests.
```

Stage 5 production migration and QA on 2026-07-15:

```text
Production Agent pool rebuilt from 124,709 to 140,266 Agents while preserving the existing v1_rule_based Agent ID version.
County canonical Agent weight reconciles exactly to 1,389,938,499 across all 2,670 county cells.
City canonical layer reconciles separately; raw city+county storage is never reported as one population total.
Nationwide query matched 86,024 county Agents, Agent generation coverage 100%, geography coverage 98.30% versus city-total census reference.
Guangdong province: 126,017,003; Xiamen city: 5,163,970; Siming county: 1,073,315, all with 100% Agent-weight reconciliation.
Beijing city: 21,893,095 and Beijing Chaoyang county: 3,452,460, both with correct non-overlapping scopes.
15 total unit tests passed, including four new scope, fallback, balancing, and municipality tests.
Full query -> save -> simulation -> report flow passed; report includes 人口统计口径 and 100% generation coverage.
390px and 1280px browser QA passed with local table scrolling and no page-level overflow.
Browser console, inline JavaScript, py_compile, API health, and git diff checks passed.
```

Previous completed step:

```text
Stage 4: Source-backed trait calibration
```

Completed on 2026-07-14:

```text
Added a source registry with sample size, year, geography, methodology, license, commercial-use status, and activation decision.
Built three conservative China-wide proxy measurements from public WVS China 2018 category frequencies.
innovation_adoption uses Q158/Q159/reverse-Q162/Q163; privacy_concern uses Q196-Q198; trust_need uses Q57 caution share.
Mapping weight is limited to 0.20 so survey anchors shift model means without erasing demographic, province, and city variation.
CFPS and Global Preferences Survey are explicitly excluded from commercial calibration because of their data-use restrictions.
OpenPsych remains benchmark-only; the CC BY price-sensitivity dataset remains inactive because its geography and product context do not match China.
Added trait_source_catalog, trait_measurements, trait_calibration_models, and synthetic_agents.trait_calibration_version_id.
Added scripts/calibrate_traits.py and changed new Agent generation to v2_source_calibrated.
Migrated all 124,709 existing Agents exactly once while preserving total represented population weight.
Old saved Cohorts automatically refresh and persist their result when their trait-calibration version is stale.
GET /traits/calibration and the Trait Data Calibration panel expose provenance, deltas, confidence, licensing, coverage, and pending traits.
Agent Inspector and reports show source-calibration deltas separately from region/city, Persona, and feedback adjustments.
```

Stage 4 QA on 2026-07-14:

```text
124,709 / 124,709 Agents migrated; a second migration updated zero Agents.
Weighted innovation mean changed 0.543699 -> 0.603141; privacy 0.572984 -> 0.537984; trust need 0.541177 -> 0.502177.
Weighted price sensitivity remained unchanged at 0.617050 and total represented population weight remained 2,137,671,792.2.
Four trait-calibration tests passed, including exact deltas, licensing exclusions, idempotency, and stale-Cohort refresh.
Full TestClient query -> save -> simulation -> report flow passed and the report included Trait 数据校准 provenance.
Live Fujian -> Xiamen -> Siming query matched 77 base Agents representing 922,275.1 people.
Live Agent Inspector showed source deltas +0.059 innovation, -0.035 privacy, and -0.039 trust need.
1280px and 390px browser QA passed with no page-level overflow; wide source tables scroll locally on mobile.
Inline JavaScript syntax, py_compile, API health, and browser console QA passed.
```

Previous completed step:

```text
Stage 3: Agent detail and inspection
```

Completed on 2026-07-14:

```text
GET /agents/{agent_id} returns a unified detail payload for base Agents and simulation Personas.
Persona lookup can be constrained by simulation_id and resolves source_agent_id from the saved LLM run.
The response includes demographics, weights, tags, population cell, public sources, lineage, version, and confidence.
Every trait exposes demographic estimate, region/city delta, base value, Persona delta, calibration delta, and effective value.
The calculation order is explicit and documents that stored base traits already contain region/city adjustments.
Decision context includes rule, LLM, Hybrid, decision, reason, barriers, drivers, model, scenario, and confidence.
Base-Agent decision history resolves the exact Persona decision through the persisted decision id.
The Agent Inspector supports manual IDs and clickable IDs from Cohort samples, Persona decisions, and history.
Persona details link back to their source base Agent.
Wide trace/history tables scroll locally without creating page-level horizontal overflow.
```

Stage 3 QA on 2026-07-14:

```text
3 persistent Agent-detail tests and 4 representative-sampling regression tests passed
real base Agent returned six traits, 23,356.8 represented people, Guangdong lineage, and public census source
real cautious Persona resolved its source Agent, 25% share, simulation, decision, and innovation delta -0.14
base and Persona API returned 200; unknown IDs and wrong simulation context returned 404
manual base lookup, manual Persona lookup, Persona-to-base navigation, Cohort-row click, and history click passed
390px QA: document width 390px; 980px trace table remained inside a 328px local scroll container
1280px QA: document width 1280px with no page-level overflow
mobile and desktop visual inspection passed; browser console returned no errors
```

Previous completed step:

```text
Stage 2: Representative sampling and convergence
```

Completed on 2026-07-14:

```text
Each cohort retains up to 240 weighted stratified base-Agent candidates in addition to the 20-row UI preview.
Strata combine geography, age, gender, urban/rural, income, privacy, innovation, and price-sensitivity bands.
AI Agent runs select strata and base Agents without replacement before reusing another Persona from one parent.
Requested sample sizes from 1 through 12 are not limited to three Agent types.
Older saved cohorts automatically rebuild and persist their sampling candidate pool on first reuse.
Every AI Agent run computes 30 repeated deterministic stratified estimates before the one Ollama inference run.
Convergence records mean, standard deviation, range, 95% interval, interval width, full-cohort delta, quality, and warning.
The UI and generated reports expose candidate-pool, selected-strata, coverage, and convergence evidence.
```

Stage 2 QA on 2026-07-14:

```text
4 persistent representative-sampling unit tests passed
same-seed repeatability, different-seed variation, uniqueness, and 1-parent/3-Persona boundary passed
Guangdong API query retained 240 candidates and 720 available Personas from 9,950 matched base Agents
isolated query -> save -> 12-Agent simulation -> convergence -> report flow passed without touching production data
isolated 12-Agent run used 12 source Agents and 12 selected strata; 30-run interval width was 0.57%
nationwide 2020 query retained 240 candidates from 124,709 matched Agents in about 10.7 seconds
live browser Guangdong female/urban/high-income cohort matched 359 base Agents and exposed 720 Personas
live qwen2.5:3b run completed requested 12 / actual 12 / LLM success 12 from 12 selected strata
live 30-run rule interval was 65.7%-66.6%, full-cohort delta -0.22%, and convergence quality high
live report included the 240-candidate pool, 30 repeated estimates, interval, and convergence status
browser console error QA passed
py_compile, inline JavaScript syntax, git diff validation, and prior regression tests passed
```

Previous completed step:

```text
Stage 1: Trait Filter v2
```

Completed on 2026-07-14:

```text
Privacy concern, innovation adoption, and price sensitivity now support minimum and maximum bounds.
Each trait exposes Any, Low, Typical, High, and Custom range controls.
Low/Typical/High use the current 2020 Agent pool weighted P25/P75 standards.
The UI displays weighted P25, median, P75, source direction tooltip, and trait confidence.
Trait bounds are validated to 0-1 and minimum cannot exceed maximum.
All six minimum/maximum inputs reject values outside the inclusive 0-1 range immediately.
Reports format trait filters as <=, >=, or a closed range instead of a raw nested dictionary.
Trait range filters are executed inside SQLite and use year+trait expression indexes.
Successful queries use a compact final-match diagnostic; zero-match queries retain step diagnostics.
Trait, region, and city metadata are loaded in one SQLite call.
Mobile action rows wrap and no longer create horizontal overflow.
```

Stage 1 QA on 2026-07-14:

```text
backend low/typical/high range tests passed
invalid and out-of-range bounds returned validation errors
backend accepted exact boundaries 0 and 1; -0.1 and 1.1 returned HTTP 422
browser QA covered all six trait bound inputs: -0.1 and 1.1 were rejected, while 0 and 1 remained valid
price_sensitivity <= 0.573 matched 34,879 nationwide base Agents
indexed nationwide query completed in about 1.4-1.6 seconds in direct performance QA
browser low-price preset produced Maximum=0.573 and no minimum
browser innovation High produced Minimum=0.607
browser privacy Typical produced 0.550-0.600
browser invalid 0.8-0.2 range showed a clear error without submitting
browser Clear reset all three traits to Any with empty bounds
390px mobile QA passed with no horizontal overflow
full query -> save -> simulation -> report flow passed for 3,351 Guangdong base Agents
generated report contained price_sensitivity <= 0.573 and innovation_adoption >= 0.607
```

Previous completed step:

```text
Dynamic baseline v1
```

Completed on 2026-07-13:

```text
The fixed 0.48 rule intercept was replaced by baseline_profile.
Dynamic baseline = product category prior + target population adjustment + bounded
historical feedback adjustment.
Product categories: ai_learning, ai_productivity, consumer_subscription, ecommerce,
social_community, financial_service, health_service, and generic.
Target adjustment uses weighted age, education, paid-scenario income, and urban/rural
distributions. Historical behavior bias is applied inside baseline and is no longer added
again after scoring.
Rule simulation, runtime Persona deterministic probabilities, factor graph, UI, and reports
all read the same baseline value.
Factor graph decomposes baseline into global prior, product category, target population,
and historical feedback contribution edges.
UI and reports expose baseline value, product category, version, source, component
contribution, confidence, and feedback count.
```

Dynamic baseline QA on 2026-07-13:

```text
py_compile and inline JavaScript syntax passed
AI + learning classification regression passed
AI + productivity classification regression passed
Siming 18-24 middle-income AI-learning baseline: 0.43, confidence 0.378
one lower-than-predicted feedback record changed baseline to 0.3955
historical feedback contribution appeared exactly once in factor graph
baseline component contribution sum equaled baseline value
three Persona rule probabilities used the same dynamic baseline
generated report contained baseline source and confidence
live browser UI displayed the 0.43 baseline and all component sources/confidences
live browser report displayed the dynamic baseline section, interpretation, and provenance
```

Agent sample-size robustness QA on 2026-07-13:

```text
structural selection matrix passed for every requested size from 1 through 12
all selected Persona IDs were unique and represented weights stayed positive
an exact one-parent cohort safely returned 3 available Personas when 12 were requested
real Ollama passed 1/1, 3/3, and 6/6 decisions with zero fallback
the original 12-Agent run returned 11/12 because qwen2.5:3b omitted one JSON decision
LLM requests are now processed in sequential batches of 6
an Agent omitted from a multi-Agent response is retried once in a smaller request
post-fix real Ollama passed 12/12 decisions with zero fallback
post-fix exact-cohort boundary passed 3/3 with an explicit diversity warning
```

Previous completed step:

```text
Priority-one simulation correctness improvements
```

Completed on 2026-07-13:

```text
Scenario parsing now recognizes upload/store/access actions on files, learning materials,
records, photos, location, and personal data as privacy and trust pressure.
Free trials are parsed into trial_available, trial_days, and trial_strength and contribute
an explicit positive factor without turning a paid product into a free product.
Each retained base population Agent now creates three deterministic runtime behavioral
Personas: explorer (35%), pragmatist (40%), and cautious (25%). Their weights sum to the
parent Agent weight, so population is not double-counted and the database is not tripled.
The Xiamen/Siming exact cohort can therefore match one base Agent but run three distinct
LLM Persona decisions when sample size is 3.
Coverage is split into requested/actual sample, population-weight coverage,
base-Agent count coverage, and Persona-type coverage. Low base-Agent diversity produces
an explicit warning.
Hybrid is the canonical final prediction after a successful LLM Agent run. UI and reports
use Hybrid probability and Hybrid estimated adopters, while Rule remains labeled baseline.
Known resistance traits returned by the LLM as drivers are normalized into barriers when
the Persona trait value is elevated; positive free-trial effects no longer appear as risks.
```

Priority-one QA on 2026-07-13:

```text
py_compile passed
inline JavaScript syntax passed
scenario regression: upload learning material -> privacy 0.55 / trust 0.413
scenario regression: 7-day free trial -> trial strength 0.5
score regression: free trial raised the same scenario from 54.5% to 58.4%
Persona unit QA: one 16,310.1-weight base Agent produced three unique Personas whose
weights summed to 16,310.1
in-memory SQLite LLM result persistence and all four coverage metrics passed
full TestClient flow passed: exact Siming cohort matched 1 base Agent, exposed 3 Personas,
ran requested 3 / actual 3 decisions, and generated a Hybrid-canonical report
real qwen2.5:3b browser flow passed: requested 3 / actual 3 / success 3, Rule 58.4%,
LLM 50.0%, Hybrid 54.6%, and report estimated adopters 8,908.6 from Hybrid
driver/barrier normalization regression passed
```

Previous completed step:

```text
LLM virtual-agent simulation engine v1
```

LLM Agent simulation behavior:

```text
Run AI Agents creates a normal deterministic baseline simulation first.
It selects 1-12 high-weight representative agents from the saved cohort sample.
One local Ollama JSON request evaluates every selected agent independently.
Each decision stores rule probability, LLM probability, hybrid probability,
decision, willingness to pay, drivers, barriers, reason, confidence, status, and raw JSON.
Hybrid probability = 55% deterministic + 45% LLM when LLM succeeds.
Missing/invalid/Ollama-failed decisions explicitly fall back to deterministic probability.
Results are aggregated using represented population weight, not simple Agent counts.
The LLM result is attached to simulation_runs and included in generated reports.
```

New endpoints and UI:

```text
POST /simulations/run-agents
GET /simulations/{simulation_id}/agent-decisions
Run AI Agents button
AI Agent sample size input (1-12, default 6)
rule vs LLM vs hybrid metrics
weighted drivers / barriers
individual Agent decision table
```

LLM Agent QA on 2026-07-13:

```text
py_compile passed
inline JavaScript syntax passed
SQLite migration created llm_agent_runs and llm_agent_decisions
controlled TestClient run-agents -> decisions -> report flow passed
real qwen2.5:3b single-Agent structured JSON decision passed
live POST /simulations/run-agents returned in about 10-13 seconds for one Agent
live result: 1 LLM success, 0 fallback
live report contained LLM section, Agent reason, and price fields
paid product + free trial regression fixed: monthly 49 remains price 49 / medium / 0.45
Actual adoption feedback uses hybrid_probability after an LLM Agent run
rule-only feedback still uses the calibrated rule probability
UI labels feedback prediction_source as llm_hybrid or rule_calibrated
```

Previous completed step:

```text
Fast cohort option initialization
```

Option loading behavior:

```text
/cohorts/options reads geographic dictionaries from indexed population_cells.
Synthetic agent years use idx_agents_year.
Fixed region level and urban/rural enums avoid repeated full-table DISTINCT scans.
City and county still load through scoped province/city requests.
Run Agent keeps the nationwide city/county dictionaries for deterministic parsing.
```

Option performance QA on 2026-07-11:

```text
previous /cohorts/options response exceeded 10 seconds and timed out
direct endpoint QA: first response about 0.05s, subsequent responses about 0.01s
live concurrent HTTP QA: options and location requests completed under 2 seconds
returned 2020, 33 provinces, 359 cities, 2646 counties
returned urban / rural / total and all age groups
Yunnan -> Lincang returned Linxiang District
running /health returned all checks ok
```

Previous completed step:

```text
Automatic region level inference
```

Region level behavior:

```text
The manual Region level control was removed from Cohort Builder.
County selected -> region_level=county.
City selected without county -> region_level=city.
Province only / nationwide -> region_level remains unrestricted.
Frontend payload and backend query_cohort() both enforce the inference.
Conflicting legacy requests such as county + region_level=city are corrected to county.
```

Region inference QA on 2026-07-11:

```text
Shenzhen city-only query inferred city and matched 142 agents
Nanshan query inferred county and matched 94 agents
legacy conflicting Nanshan + city-level request was corrected to county
Beijing municipality city-only query inferred city and matched 245 agents
Guangdong province-only query remained unrestricted and matched both levels
running homepage no longer contains Region level control
running /health returned all checks ok
```

Previous completed step:

```text
Direct-admin municipality location mapping
```

Municipality behavior:

```text
北京市 / 上海市 / 天津市 / 重庆市 are explicit direct-admin municipalities.
Selecting one automatically sets City to the same municipality name.
County options load immediately; City no longer remains Any/null.
Backend cohort queries accept both same-name city rows and future NULL/empty city imports.
Location and diagnostic filters now use exact matching instead of wildcard matching.
Diagnostic counts use SQL COUNT(*) when no trait filter is active.
```

Municipality QA on 2026-07-11:

```text
Beijing: 16 counties, automatic city 北京市
Shanghai: 15 counties, automatic city 上海市
Tianjin: 16 counties, automatic city 天津市
Chongqing: 38 counties, automatic city 重庆市
All four municipality county cohort queries matched agents
Guangdong retained normal province -> manual city behavior
invalid municipality/cross-province city returned HTTP 400
running /health and all four live location endpoints passed
```

Previous completed step:

```text
Province -> city -> county cascading filters
```

Location filter behavior:

```text
Province is a strict select populated from the database.
City is disabled until a province is selected and then contains only cities in that province.
County is disabled until a city is selected and then contains only counties in that province/city.
Changing an upstream selection clears downstream values.
GET /cohorts/location-options?province=...&city=... provides scoped options.
Invalid cross-province city combinations return HTTP 400.
```

Location cascade QA on 2026-07-11:

```text
Guangdong returned 21 cities including Guangzhou and Shenzhen
Guangdong did not return Hangzhou
Shenzhen returned 9 counties including Nanshan
API option arrays exactly matched scoped SQLite DISTINCT queries
homepage contains strict select controls and cascade handlers
running /health returned all checks ok
```

Previous completed step:

```text
Persistent factor graph v1
```

Factor graph v1 adds:

```text
factor_graph_snapshots table
factor_graph_nodes table
factor_graph_edges table
build_factor_graph()
save_factor_graph()
get_factor_graph()
GET /simulations/{simulation_id}/factor-graph
factor_graph embedded in every new simulation result
factor contribution section in generated reports
factor contribution table in the simulation UI
```

Each new simulation stores an immutable graph snapshot. Contributions map directly
to the current scoring formula: positive values increase predicted adoption and
negative values reduce it. Region and city adjustments are linked as evidence with
zero direct contribution because they are already included in the cohort traits;
this prevents double counting.

Factor graph v1 QA on 2026-07-11:

```text
py_compile passed
SQLite migration created all three factor graph tables
TestClient simulation -> factor graph API -> report flow passed
QA graph: 12 nodes, 11 edges, 4 positive edges, 5 negative edges
running /health returned all checks ok
running factor graph endpoint returned the persisted snapshot
running homepage contained factor graph table and contribution bar styles
browser visual automation was blocked by localhost URL policy; manual visual check remains
```

Previous completed step:

```text
Calibration application layer
```

What was added:

```text
calibration_versions table
refresh_calibration_version()
get_latest_calibration_version()
build_calibration_model()
run_cohort_simulation() applies latest cohort calibration version
simulation result calibration.baseline and calibration.calibrated snapshots
report section: 校准应用
GET /calibration/model
homepage Calibration application / Calibration version UI
README/HANDOFF updates
```

QA passed:

```text
py_compile passed
cohort save passed
simulation run passed
feedback submit passed
bad actual_adoption_rate=1.2 returns 400
report includes 校准应用, 校准反馈, and prediction error
future simulation after feedback applies calibration.is_applied=true
homepage includes Submit Feedback, Calibration version, and Calibration application markers
/health returns ok
```

Current server process was restarted on:

```text
http://127.0.0.1:8010/
```

## Individual Agent Decision Consistency Fix

The Individual Agent decisions section now treats Rule, LLM, and Hybrid as
separate signals.

Implemented:

```text
Rule probability is no longer included in the Ollama prompt
LLM probability is independently estimated from demographics, traits, and scenario
Rule, LLM, and Hybrid decisions share the same probability thresholds
final decision is always derived from Hybrid probability
raw LLM decision labels are retained for audit
probability/label mismatches are flagged and confidence-penalized
near-identical Rule/LLM probabilities across a run trigger an independence warning
drivers and barriers are normalized into the correct semantic side
suffix-style factor aliases such as innovation_adoption_high are canonicalized
factor labels whose claimed high/low level conflicts with the actual trait are removed
invalid LLM factors are replaced with traceable structured-trait factors
trait-direction wording is checked locally around each trait mention
old stored runs are normalized when they are read
the UI displays Rule, LLM, Hybrid, raw label, final decision, delta, and warnings
decision probability/label warnings live in the Consistency column, not Reason
Reason is reserved for Agent-specific structured rationale and trait/factor warnings
```

Real Ollama QA:

```text
model: qwen2.5:3b
simulation: sim_e49671033c73a802
LLM run: llmrun_81d194ecb0c56d76
sample: 6/6 successful Agent decisions
Rule = LLM exact probability count: 0/6 (previous defective run: 6/6)
LLM signal quality: independent_or_mixed
Rule weighted probability: 49.5%
LLM weighted probability: 36.2%
Hybrid weighted probability: 43.5%
```

QA passed:

```text
37/37 automated tests
py_compile
git diff --check
historical six-Agent result replay
local API verification
Playwright browser snapshot and visual table inspection
```

Latest Agent 6 regression QA:

```text
simulation: sim_185bbdfb65bcad70
raw LLM output: 42% with adopt and innovation_adoption_high
validated LLM label: reject
Hybrid/final: 42.4% reject
invalid innovation driver removed because innovation_adoption=0.496 is neutral
validated barriers: high_price_sensitivity, low_social_influence, high_privacy_concern
effective confidence reduced from 0.80 to 0.35
old persisted result is corrected at read time without rerunning Ollama
```

## Known Limitations

The system is still MVP-level.

Important limitations:

```text
innovation, privacy, and trust use conservative WVS national proxy calibration, not direct product-behavior scales
price sensitivity, risk aversion, social influence, region rules, city-tier rules, and runtime Persona distributions remain heuristic
the active WVS mapping uses public unweighted category-frequency aggregates; production commercial use still needs a formal data-license review
county-detail canonical coverage is 98.30% of the nationwide city-total census reference; reports must retain this coverage warning
county-level urban/rural is unavailable in the source and is normalized to county total
scenario parser uses deterministic rules plus optional local Ollama field completion; confirmation is still required
LLM Agent simulation expands retained base Agents into three runtime behavioral Personas; it still does not sample every matched base Agent
default 6-Agent Ollama inference can take noticeably longer than deterministic simulation
LLM decisions can still contain weak causal wording; always inspect confidence, source traits, and fallback count
factor graph v1 is explicit and persistent, but remains a deterministic contribution graph rather than a probabilistic inference engine
comparison priority is a disclosed planning heuristic, not a validated statistical or causal ranking
comparison overlap detection is filter-based; it warns about possible overlap but does not compute exact weighted Agent set intersections yet
feedback is applied as a conservative cohort-level overlay, not full retraining
Run Agent parser is deterministic, not LLM tool/function calling
UI is functional but still dense and not production-polished
README has some older repeated section numbering after the new sections
```

## Recommended Next Steps

Stage 1, Validation and Evaluation Harness, and Stage 2, Structured Scenario Builder, are complete.

Next implementation stage:

1. Stage 3: Real Market Data Interface

Add a source catalog, immutable market snapshots, official public China data adapters, and
CSV/JSON import. Missing or stale values must be visible and must not silently become Rule factors.

2. Stage 4: Joint Trait Distributions

Add versioned Big Five/HEXACO-capable trait models only when suitable source data and licensing
exist. Preserve marginals, correlation provenance, fixed seeds, Agent weights, and old versions.

The remaining roadmap then adds multi-stage behavior journeys, a computable probabilistic factor
graph, LLM benchmark gates, and production job/audit/export capabilities.

## Product Direction Reminder

Do not turn this into only a chatbot.

The core product should remain:

```text
weighted synthetic population database
+ latent trait layer
+ indexing
+ factor graph explanation
+ scenario simulation
+ LLM weighted Agent decisions
+ feedback calibration
```

RAG can help explain documents.
LLM can help parse client needs and write reports.
But the agent value comes from the structured synthetic population and calibrated simulation loop.

## Individual Agent Decision Audit (2026-07-17)

The Rule / LLM / Hybrid decision chain was reviewed against the latest persisted six-Agent
financial-service run (`llmrun_b302e33e88002d1c`).

Implemented safeguards:

```text
LLM output quality is now separate from Rule-copy/independence quality
fallback decisions are excluded from exact Rule-versus-LLM comparisons
label, reason-direction, and factor warnings contribute to a run-level quality status
runs with issues on at least half of successful LLM decisions are marked review_required
the report and UI show the output-quality status and warning
duplicate-reason normalization now removes agent_id_persona_<hash> prefixes correctly
Rule = LLM UI/report denominators use only successful LLM decisions
```

Latest replay result:

```text
Rule weighted probability: 49.46%
LLM weighted probability: 42.35%
Hybrid probability: 46.26%
probability/label mismatches: 5 / 6
LLM output quality: review_required (5 / 6 affected)
Rule = LLM exact probability matches: 0 / 6
```

The Rule and LLM are computationally separated because the LLM prompt does not receive the Rule
probability or formula. They are not statistically independent because both use the same traits and
scenario.

## Reliability Stage Without Market Outcomes (2026-07-17)

Implemented:

```text
quality_gated_blend_v1 calculates an LLM weight for every Agent
clean output keeps the maximum 45% LLM weight
label conflicts, invalid labels, reason warnings and factor warnings reduce that weight
fallback decisions use 0% LLM weight
run-level Rule / LLM blend is the represented-weight average of Agent-specific weights
historical LLM runs are normalized through the same quality gate when read
LLM stability repeats can be configured from 1 to 5 for normal and comparison runs
repeat diagnostics include probability standard deviation, label flips and unstable Agent count
unstable repeat output is capped at 20% LLM weight
every Rule simulation runs eleven counterfactual direction checks
counterfactual results are included in the UI, API and generated report
financial data actions now recognize transaction records, accounts, bank cards, bills and statements
comparison LLM results are reused only when model, sample size and repeat count match; otherwise the simulation's current LLM result is atomically replaced
```

Latest historical six-Agent replay after quality gating:

```text
Rule weighted probability: 49.46%
LLM weighted probability: 42.35%
quality-gated Hybrid probability: 48.47%
effective represented-weight LLM weight: 17.56%
LLM output quality: review_required
```

The counterfactual benchmark is an internal regression and directionality check only. Until observed
market outcomes are available, it must not be described as predictive-accuracy validation.

## Promotion And Financial-Market Scenario Stage (2026-07-18)

Implemented:

```text
promotion parsing covers free trials, introductory prices, percentage discounts, coupons,
instant discounts, cashback, bonus periods, refund guarantees, annual discounts and limited-time offers
introductory price, promotion duration, regular price and first-year effective monthly price are stored separately
price_intensity remains the long-term pressure from the regular monthly price
promotion_strength contributes only a bounded first-entry incentive
financial scenarios classify loan, investment, savings, insurance and payment products
explicit expected return, borrowing rate and inflation claims are parsed as context only
market risk, liquidity constraints, leverage, principal protection and regulatory assurance are normalized to bounded factors
financial risk, liquidity and leverage interact with risk_aversion in Rule scoring
regulatory assurance interacts with risk_aversion and trust_need as a positive factor
factor graph, LLM prompt, scenario explanations and generated reports use the same structured fields
the LLM is explicitly told that expected returns are scenario claims, not verified or real-time market data
```

Important behavior:

```text
"首月9.9元，之后每月29元" -> initial price 9.9 / regular monthly price 29.0
                                      first-year effective monthly price 27.41
                                      long-term price intensity 0.45
"前三个月五折，之后每月60元" -> introductory monthly price 30.0
                                      first-year effective monthly price 52.5
```

QA:

```text
py_compile passed
55 unit tests passed
10 focused promotion, financial-context and counterfactual tests passed
FastAPI TestClient simulation -> factor graph -> report flow passed
factor graph contained promotion_incentive and financial_market_risk edges
counterfactual_direction_benchmark_v2 passed all 11 directional checks
real qwen2.5:3b passed 3/3 decisions with zero fallback
scenario validation removed unsupported free_trial and privacy factors
all three LLM reasons cited high financial volatility; missing promotion-price evidence was
flagged and the effective LLM weights were reduced to 12.8%-25.5%
Rule 40.7% / LLM 44.17% / quality-gated Hybrid 42.45%; output remained review_required
```

Current limitation:

```text
promotion and financial-factor coefficients are explainable heuristics, not market-calibrated effects
the system does not fetch live interest rates, inflation, asset prices or volatility
expected-return claims never raise Rule probability by themselves
future observed product outcomes should calibrate the new coefficients by financial product subtype
```

## Stage 1 Validation And Evaluation Harness (2026-07-19)

Branch and baseline:

```text
branch: codex/stage-1-evaluation
stable base commit: 032e48e feat: model promotions and financial market context
```

Database safety:

```text
backup: database/backups/stage-1-evaluation-20260719-122436.db
backup size: 840 MiB (du: 848 MiB)
SHA-256: dbbb9d3c10380230e9fe148577c85ee77ef99c7a3e43deaee6092a763fd197af
backup integrity_check: ok
backup counts: 7,432 population cells / 140,266 synthetic Agents / 71 Cohorts
migration id: stage_1_evaluation_v1
SQLite user_version: 0 -> 1
```

The migration was first applied to `/tmp/stage-1-evaluation-migration-qa.db`. Before and after
counts were identical for population cells, synthetic Agents, Cohorts, simulations, reports, and
calibration feedback. Full `integrity_check` passed. The same idempotent migration was then applied
to the main database and `quick_check` passed.

Implemented:

```text
evaluation_harness.py keeps Stage 1 logic outside the existing large database module
schema_migrations records idempotent migration provenance
evaluation_datasets stores source, license, demo flag, split and quality summary
evaluation_cases freezes cohort, scenario, outcome, sample size, segments and database versions
evaluation_predictions freezes Rule, LLM and Hybrid probabilities with model versions
evaluation_runs stores metrics, segment errors, readiness and reproducibility configuration
CSV and JSON use structured parsers with row-level errors and atomic all-or-nothing writes
simulation_id resolves existing Rule/LLM/Hybrid snapshots automatically
explicit probability columns support external historical predictions
imports are limited to 10MB and 10,000 records
```

Metric engine:

```text
sample-size weighted MAE
sample-size weighted RMSE / Brier score
soft-label Log Loss for aggregate adoption rates
signed Bias, where positive means overprediction
five-bin expected calibration error
weighted share within 5pp and 10pp
model coverage and common-case ranking
province/city/age/gender/income/education/urban-rural/product-category segment errors
largest case-error ranking
```

Readiness policy:

```text
synthetic/demo datasets are always unvalidated
only held-out test splits can receive validated status
prototype gate requires at least 30 test cases and 500 observed respondents/events
every case must include sample_size and mean source confidence must be at least 0.60
every case must include an observation period plus scenario and Cohort context
dataset-level source URI and license/permission metadata are required
MAE <= 0.10, absolute Bias <= 0.05, and calibration error <= 0.10
validated means prototype-gate pass, not external scientific certification
```

UI and APIs:

```text
Model Evaluation starts empty and Run Evaluation is disabled
downloadable CSV template
CSV/JSON browser import with source, license, confidence and demo controls
Rule/LLM/Hybrid model selection and train/calibration/test/all split selection
data-quality summary, model table, error bars, segment errors, case errors and replay metadata
GET  /evaluation-datasets/template.csv
POST /evaluation-datasets/import
GET  /evaluation-datasets
GET  /evaluation-datasets/{dataset_id}
POST /evaluations/run
GET  /evaluations
GET  /evaluations/{evaluation_run_id}
```

QA:

```text
66/66 automated tests passed (55 previous + 11 Stage 1)
9 direct harness tests cover migration, CSV, snapshots, atomicity, dates, metrics, quality gates and rank
2 TestClient tests cover template/import/list/detail/run/history and row-level errors
all Python files passed py_compile
inline browser JavaScript passed node --check
git diff --check passed
health endpoint: app/docs/index/population/logs/train-data/Ollama/model all ok
desktop 1440x900: no page overflow or overflowing Evaluation controls
mobile 390x844: no page overflow; wide metric tables scroll locally
browser import -> evaluation -> result rendering passed with 6 synthetic cases and 18 predictions
browser console errors/warnings: 0
QA dataset and file were removed; delivery database has 0 Evaluation rows
final browser state: No imported datasets, Run Evaluation disabled, result area empty
```

Scientific status:

```text
Engineering complete
Prediction validity unvalidated until genuine observed market outcomes are imported
The six existing calibration_feedback rows are not automatically treated as verified market data
No demo record may be used to claim real predictive accuracy
```

## Stage 2 Structured Scenario Builder (2026-07-19)

Branch and stable base:

```text
branch: codex/stage-2-scenario-builder
stable base commit: 2a3604f
```

Database safety:

```text
backup: database/backups/stage-2-scenario-builder-20260719-135127.db
backup size: 840 MiB (du: 850 MiB)
SHA-256: f798092296bbbc54bb40d52fd2109e276dc93245a763cd9389fd09585f391535
backup integrity_check: ok
backup counts: 7,432 population cells / 140,266 synthetic Agents
migration id: stage_2_scenario_definition_v2
SQLite user_version: 1 -> 2
```

The migration was first applied to `/tmp/stage-2-scenario-migration-qa.db`. Core population and
Agent counts were unchanged, both new tables and simulation reference columns were present, and
`quick_check` passed. The same idempotent migration was then applied to the main database.

Implemented:

```text
ScenarioDefinitionV2 with raw text, product, target behavior, pricing, promotions, trial,
privacy/data access, finance, market conditions, behavioral signals, evidence, provenance,
confidence summary, and explicit unknown fields
deterministic rule parser plus optional local qwen2.5:3b completion for unresolved fields
explicit negation handling for no trial and no personal-data access
0-1 bounds and numeric validation; invalid input is rejected instead of silently stored
separate introductory-price attraction, regular-price pressure, and first-year effective monthly price
market competition and economic outlook enter Rule contributions, explanations, and risk flags
draft, confirmed, archived lifecycle with immutable scenario_versions
confirmed scenarios run by frozen scenario_id/scenario_version_id; draft references return HTTP 409
raw-text simulation remains backward compatible through an ad hoc V2 definition
Rule and LLM Agent routes resolve the same scenario profile and persist the same version reference
clone and soft-delete preserve version and simulation history
```

UI and APIs:

```text
parse -> structured preview -> edit -> save draft or confirm -> run
saved-scenario selector, New, Clone, Delete, confidence, coverage, unknowns, field provenance
scenario version trace in Rule and LLM Agent results
POST /scenarios/parse
POST /scenarios
GET  /scenarios
GET  /scenarios/{scenario_id}
PUT  /scenarios/{scenario_id}
POST /scenarios/{scenario_id}/clone
DELETE /scenarios/{scenario_id}
```

QA:

```text
77/77 automated tests passed after Stage 2 additions
11 Stage 2 tests cover migration, negation, unknowns, validation, CRUD/version history,
API lifecycle, draft blocking, frozen simulation references, and market-factor directionality
all Python files passed py_compile
inline browser JavaScript passed node --check
git diff --check passed
browser rules parse correctly classified "不提供免费试用" as trial=no and target behavior=unknown
browser save and update produced confirmed immutable versions v1 and v2
Rule result stored and rendered the selected scenario ID/version and market/economic factors
local Ollama AI Agent run completed 2/2 samples and rendered per-Agent Rule/LLM/Hybrid evidence
optional Ollama scenario parse returned rules_v2+ollama
mobile 390x844 uses local table scrolling with zero page-level horizontal overflow
browser console errors: 0
```

Scientific status:

```text
scenario engineering and reproducibility are complete
market competition, economic conditions, price, and promotion effects remain explainable MVP coefficients
prediction validity remains unvalidated until genuine observed market outcomes are imported through Stage 1
Stage 3 should add source-licensed immutable market snapshots; stale or missing values must remain visible
```

## Stage 3 Real Market Data Context (2026-07-20)

Branch and stable base:

```text
branch: codex/stage-3-market-data
stable base commit: 538c64e
```

Database safety:

```text
backup: database/backups/stage-3-market-data-20260720.db
backup size: 841 MiB
SHA-256: b0c461cbcf2cc44ee059a33ec14a0d503939a6f31b6160a35c05654a0ccb36b9
backup integrity_check: ok
backup counts: 7,432 population cells / 140,266 synthetic Agents
migration id: stage_3_market_data_v1
SQLite user_version: 2 -> 3
```

Migration QA first ran on `/tmp/stage-3-market-migration-qa.db`. Population, Agent, Cohort,
simulation, report and calibration counts were unchanged; the five market tables, simulation
reference column and migration record were present; `quick_check` passed. The main database then
received the same idempotent migration.

Official data source and current delivery data:

```text
provider: World Bank Data360 / World Development Indicators
API: https://data360api.worldbank.org/data360/data
API documentation: https://data360.worldbank.org/en/api
default license: CC BY 4.0; indicator-level third-party exceptions must still be reviewed
authentication: none
geography: China country level
periods: 2018-2025
snapshots: 31
latest GDP/inflation/unemployment: 2025
latest household consumption growth: 2024
```

The legacy World Bank Indicators endpoint returned an upstream Cloudflare 502 during live QA.
The adapter was therefore upgraded to the official Data360 API, while the legacy response parser
remains compatible. Data360 does not expose a source-update date in observations, so the system
records retrieval time separately and flags the missing source-update date instead of inventing one.

Implemented:

```text
market_data_sources registry with URI, license, attribution, geography, status and commercial-use state
market_indicators catalog with bounds, unit, freshness limit and simulation activation
atomic CSV/JSON/API imports with 10MB/10,000-record limits and row-level validation
immutable stable-ID market snapshots and exact deduplication across retrieval times
as-of-date resolution with country/province/city/product matching and country fallback
fresh/stale age, effective confidence discount, coverage, missing indicators and explicit warnings
persisted market_contexts containing only the frozen snapshot IDs used by a simulation
bounded demand, inflation and labor-market contributions in Rule scoring and factor graph
explicit Scenario economic outlook wins; market data fills only unknown outlook
Rule and LLM Agent routes consume and persist the same market context
report section includes values, periods, sources, license, freshness, confidence and limitations
```

UI and API:

```text
Scenario controls: enable/disable market data, as-of date, frozen-context preview
Market Data workspace: source/license registry, Data360 sync, CSV/JSON import, latest snapshots
simulation result: Context ID, coverage, freshness, confidence, signals and source links
GET/POST /market/sources
GET/POST /market/indicators
POST     /market/snapshots/import
GET      /market/snapshots
POST     /market/world-bank/sync
POST     /market/context/preview
GET      /market/contexts/{market_context_id}
```

QA:

```text
88/88 automated tests passed
10 Stage 3 tests cover migration, Data360 and legacy mapping, atomic validation, immutable/deduped
snapshots, geography fallback, stale confidence, score direction, frozen references and APIs
all Python files passed py_compile; inline JavaScript passed node --check
live Data360 sync inserted 31 records; identical second sync inserted 0 and deduped all 31
live context preview resolved 4/4 indicators, coverage 100%, confidence 0.82, freshness fresh
main database quick_check: ok; 7,432 population cells and 140,266 Agents unchanged
automated in-app browser interaction was blocked by localhost URL policy; no alternate browser bypass used
```

Scientific status:

```text
market provenance and frozen-context engineering complete
WDI provides annual national macro context, not city-level real-time product conversion data
macro effects remain bounded explainable priors until genuine product outcomes calibrate them
prediction validity remains unvalidated until held-out real market outcomes pass Stage 1 evaluation
```

## Stage 3.1 LLM Reason Quality (2026-07-23)

Completed:

```text
financial context now distinguishes financial_management_tool, payment_service and financial_product
personal budgeting/account-analysis tools no longer inherit investment-risk reason requirements
reason requirements are generated per Agent from traits and material scenario fields
introductory and long-term prices require separate, explicit evidence
new LLM outputs require at least two named trait values in each reason
label-only reasons are rejected
one bounded quality-repair request runs for reason/factor warnings
structured evidence enrichment is audit-marked and never changes LLM probability
run-level quality now separates reason, factor and stability Agent counts
the UI and report show stability as not evaluated when repeats=1
```

QA:

```text
104/104 automated tests passed
Python compile, inline JavaScript parse and git diff checks passed
live qwen2.5:3b two-Agent financial-management replay passed clean
reason issue Agents 0/2; factor issue Agents 0/2
```

Scientific boundary:

```text
clean means the explanation passed current structural and direction checks
it does not validate the predicted adoption probability
real held-out outcomes are still required through Stage 1 evaluation
```

## Stage 4 Joint Trait Distributions (2026-07-23)

Database safety:

```text
backup: database/backups/stage-4-joint-traits-20260723.db
backup size: 841 MiB
SHA-256: ed5c9e7555ead9aafad6d17fead571685cee9892a7caa9b7bc188cf6278fe1ef
integrity_check: ok
backup counts: 7,432 population cells / 140,266 synthetic Agents
migration id: stage_4_joint_trait_distribution_v1
SQLite user_version: 3 -> 4
```

Implemented:

```text
versioned positive-definite six-trait structural correlation model
fixed deterministic seed and reproducible per-Agent correlated residuals
one-way weighted mean balancing for age, gender, urban/rural, education and income
0-1 bounded values with unchanged Agent IDs, demographics and population weights
Agent-level pre_joint_traits, joint_delta, model version and provenance lineage
frozen whole-population and within-demographic residual correlation snapshots
separate residual-target, achieved-residual and whole-population UI columns
joint model compatibility checks for saved Cohort comparisons
automatic stale-Cohort refresh when the active joint model changes
Agent Inspector trace and report sections for the joint distribution layer
version indexes for trait calibration, joint model and population base
```

Production migration QA:

```text
140,266 / 140,266 Agents migrated; second migration updated 0
total represented weight remained 2,803,978,001.0
all six national weighted means remained unchanged to six decimals
maximum one-way demographic mean drift: 4.115232010715175e-08
out-of-range trait rows: 0
database quick_check: ok
schema version: 4
residual risk_aversion|innovation_adoption: -0.351973 (prior -0.360)
residual risk_aversion|trust_need: 0.316856 (prior 0.320)
residual innovation_adoption|social_influence: 0.437584 (prior 0.390)
```

Application and performance QA:

```text
107/107 automated tests passed
Python compile, inline JavaScript parse and git diff checks passed
Trait calibration API reduced from timeout to 0.16 seconds using frozen statistics
Fujian -> Xiamen -> Siming browser query matched 77 Agents and 1,073,315 people
same direct Cohort query reduced from about 28 seconds to 0.24 seconds
Agent Inspector rendered Before joint, Joint delta and Base value for all six traits
390px viewport had document width 390px; wide tables used local scrolling
browser console warnings/errors: 0
```

Scientific boundary:

```text
joint_traits_structural_prior_v1 is a transparent low-confidence structural prior
it is not a fitted China joint microdata distribution
WVS aggregates anchor selected national means but do not identify correlations
licensed joint microdata and held-out real outcomes are still required for predictive claims
```

Recommended next stage:

```text
Stage 6 Multi-stage Behavior Journeys
model awareness -> consideration -> trial -> conversion -> retention -> churn
keep Rule, LLM and Hybrid probabilities traceable at every transition
calibrate transitions separately when genuine observed funnel data becomes available
```

## Stage 5 Quality-gated LLM Baseline Residual (2026-07-24)

Branch and database:

```text
branch: codex/stage-5-baseline-residual
stable base commit: dea8e2c
blend version: quality_gated_baseline_residual_v3
database migration: none
SQLite user_version: 4 unchanged
database backup: not required; no schema or population mutation
```

Implemented:

```text
LLM no longer receives or emits an uncalibrated absolute adoption probability
the prompt receives dynamic_baseline_probability only as a group prior
LLM returns a five-level adjustment and matching stance
levels map to a bounded maximum +/-0.8 log-odds residual
the residual is applied to each Agent Rule probability after quality weighting
normal residual quality weight is capped at 45%
stance versus driver/barrier incoherence caps the residual weight at 10%
legacy absolute-probability responses are converted to a bounded residual
legacy stored records remain on quality_gated_blend_v2_probability_source
reason, factor, stance coherence and stability diagnostics remain separate
missing Ollama batch repairs receive deterministic structured evidence fallback
raw model and repair responses remain audit-visible
UI, Agent Inspector, Cohort Comparison and reports identify candidate and effective residuals
Factor graph, explanation tree and calibration tables now use local horizontal scrolling
```

Live six-Agent QA:

```text
simulation: sim_438556aeb9d13167
LLM run: llmrun_5bbaa2aaddb4e60b
scenario: scenario_fffafa7032f11f00 / scenario_version_695a9383b97c05e8
model: qwen2.5:3b
Rule sample probability: 46.64%
full LLM residual candidate: 44.11%
Hybrid probability: 46.38%
effective residual: -0.26 percentage points
decisions: 65.11% uncertain / 34.89% reject by represented weight
reason issue Agents: 0/6
factor issue Agents: 0/6
stance coherence issue Agents: 2/6
both incoherent negative stances were limited to 10% residual weight
```

Final QA:

```text
113/113 automated tests passed
all primary Python files and scripts passed py_compile
inline browser JavaScript syntax passed
git diff --check passed
browser rendered LLM stance/residual, effective residual and v3 strategy
Fujian -> Xiamen -> Siming -> age 25-34 cascade worked
390x844 viewport: document width 390px, no page-level horizontal overflow
wide result tables used local scrolling
browser console errors/warnings: 0
health endpoint: app, database, Ollama and qwen2.5:3b all ok
```

Scientific boundary:

```text
bounded residual blending prevents small-model absolute probabilities from dominating Rule
quality gates improve internal coherence but do not prove predictive validity
current Rule and Hybrid outputs remain explainable priors without held-out product outcomes
real conversion, retention and churn observations should enter Stage 1 evaluation
```

Recommended next stage:

```text
Stage 6 Multi-stage Behavior Journeys
model awareness -> consideration -> trial -> conversion -> retention -> churn
store separate Rule, LLM residual and Hybrid values for every transition
calibrate each transition only when genuine funnel outcomes become available
```

## Stage 6 Multi-stage Behavior Journeys (2026-07-25)

Branch and database safety:

```text
branch: codex/stage-6-behavior-journey
stable base commit: a11c4fa
backup: database/backups/stage-6-behavior-journey-20260725.db
backup SHA-256: c96964a74f24b9b8e023343c8bb53e8fd757afb5da766443c349a291a3039d73
backup quick_check: ok
backup schema: 4
production schema: 5
migration id: stage_6_behavior_journey_v1
population counts preserved: 7,432 cells / 140,266 synthetic Agents
```

Implemented:

```text
awareness -> consideration -> optional trial -> purchase -> renewal -> retention funnel
churn is calculated as the conditional complement of retention
conditional and cumulative probabilities are stored separately at every stage
represented entrants, reached population and drop-off population are stored per stage
free trial affects trial but does not directly inflate renewal
introductory and regular price pressure are separated for purchase and renewal
Rule stage priors, factors, confidence and scientific status remain audit-visible
LLM returns bounded -2..2 stage residuals rather than absolute probabilities
missing, contradictory or weak LLM stage output receives fallback or reduced weight
repeated LLM stance changes cap the affected stage residual weight at 10%
Agent-specific stage reasons identify the Agent and stage
new Rule and AI Journey APIs persist results under one stable journey ID
stage feedback records explicit eligible denominator, observed count and source
reports include the full journey table and observed stage feedback
Cohort Comparison includes target-stage reach and target-stage deltas
the UI provides Single outcome / Behavior journey modes and a stage feedback form
legacy single adoption simulation and feedback remain available
```

Key APIs:

```text
POST /simulations/run-journey
POST /simulations/run-journey-agents
GET  /behavior-journeys/{journey_id}
POST /behavior-journeys/{journey_id}/feedback
```

Final QA:

```text
130/130 automated tests passed
14 focused Rule/LLM journey tests passed
temporary-database API QA covered Rule journey, AI residual persistence, feedback and report
schema migration was tested on a full database copy and then run idempotently in production
production database quick_check: ok
browser Rule journey: sim_ffa31e1234df068b
browser QA population: 86,024 base Agents / 1,389,938,499 represented people
target purchase reach: 25.3% / 351,932,427.9 represented people
all seven displayed rows were monotonic and retention/churn were complementary
34 province options and 2 saved scenarios loaded
1440px and 390x844 responsive checks passed
390px page-level horizontal overflow: false
browser console errors/warnings: 0
```

Scientific boundary:

```text
all stage priors and coefficients remain transparent MVP assumptions
stage quality gates improve internal consistency but do not validate probability accuracy
renewal and retention cannot use invented product experience before real usage exists
no fake stage feedback was submitted during production browser QA
each stage needs genuine outcomes with a clear time window and eligible denominator
until then, reports must label the journey unvalidated and use it for exploration
```

Recommended next stage:

```text
Stage 7 was reprioritized to Validated Baseline and Model Calibration after
the product discussion identified fixed priors as the more immediate risk.
Stateful Agent Memory and Longitudinal Events moves to Stage 8.
```

## Stage 7 Validated Baseline and Model Calibration (2026-07-28)

Branch and database safety:

```text
branch: codex/stage-7-validated-baseline
stable Stage 6 base commit: 16f96f2
pre-migration backup: database/backups/stage-7-validated-baseline-20260728.db
(removed after Stage 8 completion; superseded by the newer schema-6 backup)
backup SHA-256: ea682d49f9746f9e7e3111353d6b0d97968715b9dfc292f86ff81e500ca57d5d
backup schema: 5
backup quick_check: ok
production schema: 6
migration id: stage_7_validated_baseline_v1
population counts preserved: 7,432 cells / 140,266 synthetic Agents
```

Implemented:

```text
new immutable baseline_models and baseline_observations tables
versioned hierarchical beta baseline model with explicit source and evidence state
adoption hierarchy: product category -> global adoption prior
journey hierarchy: product-and-stage posterior -> global stage prior
MVP global, eight product-category and six journey-stage priors are seeded
all seeded priors are explicitly source_type=mvp_prior and unvalidated
dynamic baseline v2 exposes model ID, model version, source type, confidence,
observed trials, effective sample size, evidence count and hierarchy fallback
only observations with both successes and trials can update a posterior
legacy actual-rate feedback without a denominator remains a bounded Cohort overlay
journey stage feedback automatically creates a new baseline model version
churn observations are converted to the complementary retention outcome
sample protection: fewer than 30 trials remains unvalidated
30 or more trials is provisional
validated requires at least 200 trials and two distinct named sources
factor graph and reports freeze baseline provenance and validation status
journey rows expose each stage baseline model ID and scientific status
GET /baseline-models lists model versions
GET /baseline-observations lists accepted evidence
POST /baseline-observations accepts future source-backed outcome counts
LLM stability repeats now default to 2 for single-Cohort and comparison runs
missing Agent journey stages receive one focused, deterministic retry
retry output is merged only for the requested Agent and missing stages
unrecovered stages retain neutral zero-weight fallback
retry prompts require stance/factor direction and two Agent trait values
```

Production and browser QA:

```text
production database quick_check: ok
schema migration is idempotent
active baseline models: 15
production baseline observations: 0
no fake market or stage feedback was inserted
142/142 automated tests passed
24 focused baseline, journey, API and LLM tests passed
Fujian -> Xiamen -> Siming browser cascade loaded correctly
Stage 7 Rule simulation: sim_37f5cf49bc4a154d
AI productivity baseline: 40.5%, model baseline_6411f912d8807dc1
baseline evidence status: unvalidated, observed trials: 0
Stage 7 Rule journey: sim_9b86a30a9a36242f
all journey rows displayed model ID and unvalidated status
live Ollama journey simulation: sim_3d806c325d11befd
live Ollama run: llmrun_afbba46067400b31
2/2 Agents completed, stability repeats=2, stability=stable, fallback Agents=0
both first-pass incomplete outputs recovered all five missing stages
quality gates still flagged weak 3B-model reasons/factors and used structured fallback
390x844 viewport: no page-level horizontal overflow
browser console errors: 0
health endpoint: app, database, Ollama and qwen2.5:3b all ok
```

Known pre-existing database warning:

```text
PRAGMA foreign_key_check reports 26 historical llm_agent_decisions rows whose
Persona IDs point to synthetic_agents. The same 26 rows exist in the schema-5
pre-migration backup, so Stage 7 introduced no new foreign-key violation.
This should be repaired in a future schema cleanup by separating Persona identity
from the base synthetic-agent foreign key.
```

Scientific boundary:

```text
the new baseline machinery is statistically updateable, but its current values
remain transparent MVP assumptions because production has zero accepted observations
effective sample size includes prior pseudo-counts and is not a real respondent count
provisional/validated labels describe evidence sufficiency, not causal identification
Rule, LLM and Hybrid predictions remain exploratory until held-out real outcomes pass
the existing evaluation harness
```

Recommended next stage:

```text
Stage 8 Versioned Agent Episodes and Longitudinal State
```

## Revised Stage 8 Plan (2026-07-29)

The original Stage 8 note proposed generic persistent Agent memory. That plan is
obsolete after the Stage 4-7 upgrades. The current system already has:

```text
immutable base traits plus joint-trait versions
deterministic behavioral Persona IDs derived from base Agent + variant
versioned Scenario definitions and frozen market contexts
Rule, LLM residual and Hybrid probabilities for every journey stage
versioned hierarchical baselines that accept explicit successes / trials only
stage feedback that can rebuild a product-and-stage baseline
```

Current production audit:

```text
schema version: 6
population cells: 7,432
base synthetic Agents: 140,266
simulation runs: 188
LLM runs / decisions: 50 / 216
behavior journeys / stage rows: 26 / 182
observed stage feedback: 0
accepted baseline observations: 0
active baseline models: 15, all still unvalidated MVP priors
evaluation cases / runs: 0 / 0
historical foreign-key warnings: 26 legacy decision rows
```

The 26 historical warnings are stale base-Agent references created before later
population rebuilds. They are not current Persona IDs and must not be silently
remapped to an unrelated current Agent.

### Updated Stage 8 objective

Stage 8 must create versioned experimental episodes, not one global memory that
silently contaminates every future simulation:

```text
base Agent (immutable population representative)
-> behavioral Persona identity (base Agent + variant + variant version)
-> Episode / branch (one product or Scenario lineage over time)
-> immutable longitudinal event ledger
-> derived probability-state snapshots
-> continuation, fork, reset and deterministic replay
```

### Stage 8.0 - Identity and evidence safety

```text
add a persistent Persona identity registry without inserting Personas into
synthetic_agents
store both persona_id and source_agent_id on new longitudinal records
preserve unresolved legacy decision identities as archived history
do not invent replacements for the 26 stale base-Agent references
classify every event origin as simulated_prediction, simulated_realization or observed
prevent simulated events from entering baseline_observations
require source, observation time and explicit evidence status for observed events
```

### Stage 8.1 - Episode and branch model

```text
an Episode belongs to a Cohort and one product / Scenario lineage
freeze Scenario version, market context, baseline model, Rule version and LLM model
default existing Run actions to stateless mode for backward-compatible comparisons
allow users to explicitly create, continue, fork, close or reset an Episode
continue an Episode with the same Persona roster instead of silently resampling
do not share purchase or trust state across unrelated products
```

### Stage 8.2 - Distributional Agent state

Each Persona still represents a weighted population. Stage 8 must therefore store
probability mass rather than declaring that the whole represented population made
one binary choice:

```text
stage probability mass: unaware / aware / considering / trial / purchased /
renewed / retained / churned
represented weight attached to the Persona identity
experience signals such as prior exposure, trial recency and renewal count
state confidence and provenance
```

Base demographics, source-backed traits and calibration lineage remain immutable.
LLM text cannot directly rewrite traits. Any future learned behavioral parameter
must be separately versioned, bounded and backed by accepted observed evidence.

### Stage 8.3 - Time, continuation and replay

```text
use explicit simulation_as_of and event occurred_at values
apply journey transitions from the previous Episode snapshot
store predicted transition probabilities separately from realized or observed outcomes
support deterministic replay with the same seed and frozen model context
support counterfactual forks without changing the parent Episode
never rewrite historical events or historical model snapshots
```

### Stage 8.4 - API and UI

```text
Episode Builder: Stateless / New Episode / Continue / Fork
Agent Timeline: identity, source Agent, Persona variant, represented weight
event timeline with origin and evidence badges
before / after probability-state comparison
Episode list, close/reset controls and replay action
clear warning that simulated memory is exploratory and does not calibrate baseline
```

### Stage 8 QA gates

```text
create one schema-6 production backup before migration
run the migration on a database copy first and verify idempotency
preserve 7,432 population cells, 140,266 base Agents and total represented weight
introduce no new foreign-key violations
verify simulated events never change baseline model or observation counts
verify observed and simulated events cannot share the same evidence status
verify Episode continuation keeps the Persona roster stable
verify reset and fork do not mutate the parent Episode
verify deterministic replay reproduces the same state snapshot
run full automated, API, desktop and 390px mobile QA
```

Scientific boundary:

```text
Stage 8 adds temporal consistency and auditability; it does not make the prediction
empirically accurate by itself. Until genuine observed outcomes pass the evaluation
harness, Episode state remains a versioned exploratory simulation.
```

## Stage 8 Continuous Agent Simulation - Completed (2026-07-30)

The earlier Episode / fork / reset plan above is retained as design history, but it
was intentionally simplified before implementation. The shipped Stage 8 user flow is:

```text
Stateless simulation
or
Continuous Agents -> Start -> Continue -> Delete from active list
```

Implemented:

```text
schema version: 7
migration: stage_8_continuous_agent_simulation_v1
persistent Persona registry linked to a real source synthetic Agent
continuous simulation sessions with one fixed deterministic Persona roster
immutable period records with explicit simulation date and months advanced
per-Persona probability state snapshots for every journey stage
exclusive state mass for unaware, aware, considering, trial, purchased,
renewed, retained and churned
longitudinal simulated event ledger with previous/current probability and delta
simulated_prediction origin and exploratory_not_observed evidence status
bounded prior-state blending that can raise or lower the current Scenario result
duplicate same-date/same-Scenario periods are rejected
time cannot move backwards and Cohort/Persona roster/sample size cannot change
archiving removes a session from the active list while preserving its history
ordinary Rule and AI simulations remain stateless by default
GET /continuous-simulations
GET /continuous-simulations/{continuous_simulation_id}
DELETE /continuous-simulations/{continuous_simulation_id}
POST /simulations/run-journey-agents supports stateless, start and continue
```

Database safety:

```text
branch: codex/stage-8-continuous-simulation
pre-migration backup:
  database/backups/stage-8-continuous-simulation-20260730.db
backup SHA-256:
  516fd2193a887df9cf4d7d9829cc871b90dd352e28ea222458282749c1391412
backup schema: 6
copy-first migration: passed
production schema: 7
integrity_check: ok
population cells preserved: 7,432
base synthetic Agents preserved: 140,266
represented weight preserved: 2,803,978,001.0
baseline observations preserved: 0
foreign-key warnings: 26 before / 26 after, all pre-existing legacy rows
post-stage retained backup:
  database/backups/stage-8-continuous-simulation-20260730.db
post-stage removed obsolete backup:
  database/backups/stage-7-validated-baseline-20260728.db
```

QA:

```text
150/150 automated tests passed
focused continuous database and API tests passed
start, continue, duplicate rejection and archive flows passed
fixed Persona roster and previous-period state inheritance passed
simulated events did not change baseline_observations
schema migration is idempotent
desktop 1440x1000: no page-level horizontal overflow
mobile 390x844: no page-level horizontal overflow
continuous controls and buttons remain within the mobile viewport
province options loaded: 34
browser console errors/warnings: 0
Uvicorn URL: http://127.0.0.1:8010/
```

Scientific boundary:

```text
Stage 8 state is a versioned exploratory prediction, not observed human memory
Persona state is stored as probability mass because one Persona represents many people
LLM output cannot rewrite immutable demographics or latent traits
simulated events never update baseline_observations
only separately submitted real outcomes may calibrate a baseline
continuous state improves temporal consistency, not empirical accuracy by itself
```

## Province / City / County Cascade Fix (2026-08-01)

Implemented:

```text
Province remains disabled until Cohort options finish loading
City and County show a bilingual loading state during dependent requests
only the latest location request may update the selects
stale responses cannot replace options after a rapid Province switch
ordinary provinces enable City after Province selection
County enables after City selection when County data exists
direct-admin municipalities auto-select their matching City and enable County
failed requests reset dependent selects to a safe disabled state
```

QA:

```text
152/152 automated tests passed
Guangdong -> Guangzhou -> County passed (21 cities, 11 districts)
Fujian -> Xiamen -> Siming District passed
Beijing -> auto-selected Beijing -> County passed
rapid Guangdong -> Fujian switching retained only Fujian cities
browser console errors: 0
Uvicorn URL: http://127.0.0.1:8010/
```

## Continuous Period Comparison And AI Conclusion (2026-08-01)

Implemented:

```text
every period now exposes a represented-weighted stage summary
each period after the first compares purchase, retention, churn and all journey stages
comparison decisions are recalculated against the latest target stage for both periods
target-stage changes are explicitly reported instead of comparing different definitions
structured Scenario profiles identify the exact parameter changes between periods
standard price, introductory price, promotion duration and promotion strength are separate
every Persona shows previous/current decision and stage-probability deltas
the timeline shows period-level deltas and the latest multi-period conclusion
POST /continuous-simulations/{id}/analyze-latest requests an Ollama interpretation
official headline, metrics, risks and confidence wording remain deterministic
LLM interpretation is labeled as an unverified hypothesis, not a causal conclusion
direction and unchanged-price guardrails reject contradictory LLM claims
AI analysis is persisted in the existing continuous period result_json
no schema migration and no new database backup were required
```

Production QA example:

```text
continuous simulation: continuous_d36a224ec400d913
name: 厦门 AI 理财工具连续测试
periods: 2
fixed Personas: 6
standard monthly price: 29.0 -> 29.0 (unchanged)
introductory price: 9.9 -> unset
promotion duration: 1 month -> unset
purchase: -2.2pp
retention: -0.2pp
churn: -0.1pp
latest target stage: purchase
current decisions: adopt 0 / uncertain 0 / reject 6
saved AI source: Ollama, with deterministic factual conclusion
scientific status: exploratory comparison, not observed causal evidence
```

QA:

```text
25/25 focused continuous simulation, API and UI tests passed
155/155 full automated tests passed
real Ollama request with qwen2.5:3b passed and persisted
contradictory price/direction fixture was rejected by the guardrail
desktop browser comparison and AI sections rendered correctly
390x844 mobile viewport had no page-level horizontal overflow
wide tables remained inside dedicated horizontal scroll containers
browser console errors/warnings: 0
Uvicorn URL: http://127.0.0.1:8010/
```

## Research Workspace UI Upgrade (2026-08-02)

This is a presentation and workflow-navigation Stage completed before Stage 9.
It does not change the production database or simulation model.

Implemented:

```text
branch: codex/ui-workspace-navigation
persistent desktop sidebar and responsive tablet/mobile navigation
seven workspaces: Overview, Population, Virtual Humans, Simulation, Results,
  Data and Models, and System Assistant
existing Cohort, comparison, inspector, Scenario, simulation, report, market,
  evaluation, trait calibration and assistant controls were reorganized in place
current Cohort name, Scenario, mode and Ollama model remain visible in the top bar
switching workspaces preserves unsaved filter and Scenario state
successful Rule, AI Agent, continuous, comparison and report runs open Results
clicking a result Agent opens Population and scrolls to the Agent inspector
Chinese is the primary UI language; supporting English appears as secondary text
clean white research surface, restrained dark navigation, compact controls and
  local table scrolling replace the previous single long-page layout
Virtual Humans is a clearly separated Stage 9 placeholder only; no premature
  Profile, Session, Message, Memory or State tables were created
URL hash stores the active workspace, for example #workspace=simulation
no database migration and no database backup were required
```

QA:

```text
16/16 focused bilingual and workspace UI tests passed
157/157 full automated tests passed
py_compile and git diff whitespace checks passed
health endpoint: app, database, Ollama and qwen2.5:3b all ok
desktop 1440x900: fixed 232px sidebar and no page-level horizontal overflow
mobile 390x844: horizontal workspace navigation and no page-level overflow
mobile sidebar, top context and main content do not overlap
Guangdong -> Guangzhou -> County cascade passed in the upgraded UI
workspace switching preserved Province, City, Cohort name and Scenario text
all seven workspaces expose only their intended panels
browser console errors/warnings: 0
Uvicorn URL: http://127.0.0.1:8010/
```

Next product branch:

```text
Stage 9 Virtual Human Runtime must be developed separately from this stable UI branch.
It can use the Virtual Humans workspace as its entry point, then be reviewed before merge.
```

## Stage 10 Evidence And Calibration Foundation - Completed (2026-08-14)

Stage 10 is based on the completed Stage 9 branch and remains isolated from the
stable schema-7 production app.

Implemented:

```text
schema version 9 and migration stage_10_evidence_calibration_v1
evidence_sources registry with observed, public_aggregate, derived, imputed,
  rule, llm and simulated classes
evidence_claims link governed fields to source, class, confidence and lineage
field-level evidence summary for population, demographic proxies, latent traits,
  Rule outputs, LLM outputs and simulated runtime state
calibration_candidates with draft, pending_review, accepted and rejected states
explicit source, submitter, reviewer, review note and audit timestamps
pending or rejected evidence never changes baseline_observations
only an accepted candidate linked to an observed source creates a versioned
  baseline observation and rebuilds the relevant product-stage baseline
LLM output, virtual-human memory and continuous simulation are explicitly blocked
  from calibration submission
Journey stage feedback now enters pending review instead of silently updating baseline
direct POST /baseline-observations writes are disabled to prevent evidence bypass
Data & Models includes a compact Evidence & Calibration UI for source registration,
  candidate submission, review, evidence coverage and model-readiness status
```

API:

```text
GET  /evidence/summary
GET  /evidence/sources
POST /evidence/sources
GET  /calibration-candidates
POST /calibration-candidates
GET  /calibration-candidates/{candidate_id}
POST /calibration-candidates/{candidate_id}/review
```

Database safety:

```text
branch: codex/stage-10-evidence-calibration
worktree: /private/tmp/agent-stage10
pre-migration backup:
  database/backups/stage-10-evidence-calibration-schema8-20260814.db
backup SHA-256:
  e3a1c60b0290ba09e022a4c4670de98dfc37709f85fcde3d84ee9ca7ab5638ba
backup schema: 8; quick_check: ok
development schema: 9
population cells preserved: 7,432
base synthetic Agents preserved: 140,266
represented weight preserved: 2,803,978,001.0
stable production schema remains 7 with the same counts and represented weight
backup review retained both the schema-7 Stage 9 rollback and schema-8 Stage 10
  pre-migration backup; neither is obsolete while both branches remain unmerged
free disk space after completion: about 46 GiB
```

QA:

```text
25/25 focused evidence, baseline and behavior feedback tests passed
172/172 full automated tests passed
schema migration is idempotent and domain counts remain unchanged
API source -> pending candidate -> accept/reject workflow passed
direct baseline-write bypass returns HTTP 409
browser source registration, candidate submission and rejection passed
desktop 1440x900 and mobile 390x844 have no page-level horizontal overflow
mobile evidence controls remain inside the viewport
new browser console errors/warnings: 0
health endpoint: app, database, Ollama and qwen2.5:3b all ok
preview URL: http://127.0.0.1:8011/#workspace=data
```

Scientific boundary:

```text
the evidence workflow prevents provenance mixing but does not validate predictions
production still has zero accepted baseline observations and zero evaluation cases
public aggregate and proxy traits remain distinct from direct behavioral observations
accepted means reviewed for model use, not causal identification
Rule, LLM and Hybrid remain exploratory until held-out observed outcomes pass evaluation
```

## Virtual Human History Deletion (2026-08-17)

Implemented on the isolated Stage 10 branch without a schema migration:

```text
Memory & History now shows a separate delete action for interview sessions and
  group research runs
every delete requires explicit browser confirmation
deleting a standalone interview removes its messages, simulated memories,
  memory links and runtime state snapshots
group-member interviews cannot be deleted independently; deleting the parent
  group research removes its member records and generated interview sessions
base synthetic Agents, population cells, Cohorts, active virtual-human profiles,
  immutable facts, traits and represented weights are always preserved
the history view displays success and error status after deletion
no database migration or new full database backup was required
```

QA:

```text
28/28 focused virtual-human runtime, API and UI tests passed
174/174 full automated tests passed
standalone deletion removed messages, memories and state snapshots
group deletion removed all generated member sessions
attempting to delete a group-member session directly returns HTTP 409
profile and base-Agent counts remained unchanged in deletion tests
browser desktop history view rendered separate View and Delete controls
preview URL: http://127.0.0.1:8011/#workspace=virtual-humans
```

## Runtime Ollama Model Selector (2026-08-17)

Implemented on the isolated Stage 10 branch without a schema migration:

```text
the top-bar model context is now an interactive native select control
GET /ollama/models reads the installed model list from Ollama /api/tags
the browser remembers the selected installed model and falls back safely to
  qwen2.5:3b when Ollama is unavailable or the previous model is no longer installed
new Scenario parsing, AI Agent simulations, continuous-period AI analysis,
  Cohort AI comparisons, virtual-human profile generation/interviews/group research,
  and System Assistant requests explicitly carry the selected model name
stored runs, interview messages and conversation logs retain the model actually used
Rule-only simulation remains model-independent
no database migration or full database backup was required
```

QA:

```text
28/28 focused model, UI, virtual-human and journey API tests passed
177/177 full automated tests passed
live GET /ollama/models returned qwen2.5:3b with size and family metadata
health endpoint: app, database, Ollama and default model all ok
desktop 1440x900 selector: 161x30, no page horizontal overflow
mobile 390x844 selector: 159x28, no page horizontal overflow
desktop and mobile browser console errors/warnings: 0
visual comparison evidence: artifacts/model-selector-comparison-final.png
preview URL: http://127.0.0.1:8011/#workspace=virtual-humans
```

## Stage 11.0 Durable Branch And Database Isolation - Completed (2026-08-19)

Implemented:

```text
created branch codex/stage-11-validation-study from the completed Stage 10 branch
retained codex/ui-workspace-navigation as the unchanged stable branch
created durable database/population-stage11.db from the verified schema-9 preview
added SYNTHETIC_POPULATION_DB and SYNTHETIC_POPULATION_DATA_DIR runtime overrides
kept database/population.db as the unchanged schema-7 stable database
```

Safety and QA:

```text
source Stage 10 database quick_check: ok
Stage 11 population cells: 7,432
Stage 11 base Agents: 140,266
Stage 11 represented weight: 2,803,978,001.0
stable database has no Stage 9 or Stage 10 migration rows
Stage 11 database has both Stage 9 and Stage 10 migration rows
environment-selected database connection QA passed
py_compile passed
177/177 automated tests passed against population-stage11.db
no production database migration was performed
```

## Stage 11.1 Local Model Structural Benchmark - Completed (2026-08-19)

Implemented:

```text
schema version 10 and migration stage_11_model_benchmark_v1
model_benchmark_runs stores the fixed models, profiles, question, scenario,
  repeat count, prompt version, status and aggregate summary
model_benchmark_results stores every model/profile/repeat sample with latency,
  inference source, probability, decision, answer, traits, memories and warnings
benchmark selection is restricted to 2-3 installed models, 1-3 active Virtual
  Humans and 1-3 repeats to bound local runtime and memory use
models execute sequentially in a background task so the browser can poll progress
metrics separately expose JSON success, fallback, decision consistency, trait
  grounding, memory safety, latency, probability stability, answer repeat
  similarity and Persona differentiation
the UI explicitly states that structural quality is not market prediction accuracy
historical benchmark runs and all individual samples remain inspectable
```

API:

```text
GET  /model-benchmarks
POST /model-benchmarks
GET  /model-benchmarks/{benchmark_run_id}
```

Database safety and QA:

```text
pre-migration backup:
  database/backups/stage-11-model-benchmark-schema9-20260819.db
backup SHA-256:
  08f64d33a19dbc778ae20a97ebbbe873708e0f327007890806387289c5f963d0
backup quick_check: ok
post-migration quick_check: ok
population cells preserved: 7,432
base Agents preserved: 140,266
represented weight preserved: 2,803,978,001.0
183/183 automated tests passed
real smoke benchmark completed both qwen2.5:3b and qwen3:4b-instruct with
  100% JSON success, decision consistency, trait grounding and memory safety
observed cold/model-load latency: qwen2.5 14.1s; qwen3 22.0s
desktop 1440x900 and mobile 390x844 had no page-level overflow
wide result tables scroll only inside their local table container
browser console errors/warnings: 0
```

## Stage 11.2 Validation Suite And Natural Response - Completed (2026-08-21)

Implemented:

```text
schema version 11 and migration stage_11_validation_suite_v2
Quick Suite fixes three product cases: concept/value, price/promotion/renewal,
  and privacy/trust/data boundaries
Quick Suite requires 6-12 active Virtual Humans, 2-3 installed models and
  exactly 3 repeats; Custom Case remains available for 1-12 profiles
every stored sample now includes case identity, cited background fields,
  identity claims, natural-answer status and the previous structural evidence
answers are kept human-readable while structured probability, trait, background,
  identity and memory audit fields remain separately inspectable
aggregate metrics now include background grounding, identity consistency,
  natural-answer quality, decision-repeat stability and cross-model agreement
Virtual Humans display a stable short ID alongside the generated display name
interrupted benchmark execution skips every already-persisted model/profile/case/
  repeat key, allowing exact resume without repeating completed Ollama calls
```

Database safety and QA:

```text
pre-migration backup:
  database/backups/stage-11-validation-schema10-20260821.db
backup SHA-256:
  435162746ee749cd3fc22e4bff5fdfecf549b1b21d568a5b6f9d7f075dde183a
backup schema: 10; backup quick_check: ok
post-migration schema: 11; post-migration quick_check: ok
population cells preserved: 7,432
base Agents preserved: 140,266
represented weight preserved: 2,803,978,001.0
stable database remained schema 7 and was not migrated
187/187 automated tests passed, including interrupted-run resume protection
```

Real Quick Suite:

```text
run: modelbench_7ebc4d34c31048c8
samples: 108 = 2 models x 6 Virtual Humans x 3 cases x 3 repeats
qwen2.5:3b: JSON 100%, decision consistency 57.41%, natural answer 100%,
  decision-repeat stability 92.59%, Persona differentiation 81.78%,
  average latency 12.49s, structural status needs_review
qwen3:4b-instruct: JSON 88.89% (6 structured fallbacks), decision consistency
  100%, natural answer 100%, decision-repeat stability 96.30%, Persona
  differentiation 87.79%, average latency 23.89s, structural status usable
cross-model decision agreement: 90.74%
mean cross-model probability gap: 1.06 percentage points
these results measure output structure and Persona behavior, not market accuracy
desktop 1440x900 and mobile 390x844 had no page-level horizontal overflow
Quick Suite rendered three stacked mobile cases and six default profiles
wide result tables scrolled only inside their local table containers
browser console errors/warnings: 0
QA screenshots:
  output/playwright/stage11-validation-desktop.png
  output/playwright/stage11-validation-mobile.png
preview URL: http://127.0.0.1:8011/#workspace=data
```

## Stage 12 Versioned Study Builder - Completed (2026-08-22)

Current durable node:

```text
branch: codex/stage-12-study-builder
parent stable commit: 838dcad
runtime database: database/population-stage12.db
SQLite user_version: 12
migration: stage_12_study_builder_v1
preview: http://127.0.0.1:8011/#workspace=studies
```

Implemented:

```text
research_studies and study_versions store editable drafts, immutable confirmed
  protocols and append-only revisions
study_cells freeze Cohort snapshots, confirmed Scenario versions, execution mode,
  model, sample size, repeats, seed and synthetic/observed evidence status
study_runs and study_run_cells provide a resumable task ledger; completed cells
  are skipped when a partial or interrupted run resumes
protocol previews reject empty Cohorts, draft Scenarios, incompatible data versions,
  duplicate selections and matrices above 24 tasks
Rule, LLM-only and Hybrid are separate comparison cells
observed validation protocols freeze an observation plan and cannot execute
  synthetic predictions
study_evaluation_links creates only an explicit link to an existing Evaluation
  dataset or run; Study execution never imports observed evidence or updates baseline
JSON export includes every protocol version, frozen cell, run result and evidence link
Studies UI supports preview, draft save/update, confirm, revision, run polling,
  export and explicit Evaluation linkage
```

Database safety:

```text
pre-migration backup:
  database/backups/stage-12-study-builder-schema11-20260822.db
backup SHA-256:
  f49b56968e82b4b72757fc8f60fccf05ff2bb9586494f3843baca50c1a89ed6a
post-migration quick_check: ok
population cells preserved: 7,432
base Agents preserved: 140,266
represented weight preserved: 2,803,978,001.0
Cohorts preserved: 95
Scenarios preserved: 2
Stage 11 benchmark runs preserved: 2
Stage 11 database and schema-7 stable database were not migrated
```

QA:

```text
197/197 automated tests passed
focused Study protocol/API tests: 9/9 passed
browser QA Study: study_88448d0a109f1644
browser QA run: studyrun_43141dd29594725f
bounded execution: 1 Cohort x 1 Scenario x Rule x 1 repeat; completed 1/1
primary exploratory adoption probability: 0.445; failed tasks: 0
no LLM call and no Stage 11 benchmark rerun were performed
desktop and 390x844 mobile Studies views rendered correctly
browser console errors/warnings: 0
screenshots:
  output/playwright/stage-12-study-builder.png
  output/playwright/stage-12-study-builder-mobile.png
```

Scientific boundary:

```text
Study Builder improves experimental design, versioning and reproducibility; it does
not make synthetic predictions empirically valid. Market accuracy still requires
licensed, source-backed observed outcomes imported through Evaluation Harness and
evaluated on a held-out split. Cohort overlap is warned about and represented
population must never be summed across overlapping Cohorts.
```

## Stage 12 Virtual Human Experience And Naturalness Follow-up - Completed (2026-08-23)

Current durable node:

```text
branch: codex/stage-12-virtual-human-naturalness
parent commit: dafcc02
runtime database: database/population-stage12.db
SQLite user_version: 12 (unchanged)
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

Implemented:

```text
Virtual Humans fetches up to 500 Cohorts and refreshes Cohorts/profiles whenever
  the workspace is entered; local search covers name, description, Cohort ID and filters
activation UI shows active/12 and remaining slots, constrains requested count and
  explains that archiving is required when the project reaches 12 active profiles
qwen3 interview prompt v3 answers only the new question, uses at most one relevant
  background detail and applies stable per-profile speaking guidance
qwen3 temperature is 0.45 initially and 0.60 for a Critic rewrite
the validator compares against the latest three Agent answers at a 72% threshold
unsupported first-person past experience is warned, retried and finally blocked by
  a grounding fallback when no supporting product/history/life-event memory exists
new audit fields: max_recent_answer_similarity and experience_grounded
fallback answers vary by question/profile and cite only the background field used
no database migration, population mutation or Stage 11 benchmark rerun
```

QA:

```text
201/201 automated tests passed
bounded qwen3 sample: 3 profiles x 3 questions x 2 repeats = 18 initial generations
  (16 Ollama JSON responses, 2 structured parse fallbacks, 18/18 natural answers)
targeted Critic QA: three 100%-similar repeats were rewritten to 17.35%, 30.61%
  and 24.72%; final naturalness 3/3, experience grounding 3/3, warnings 0/3
96/96 saved Cohorts loaded; search `中山` returned 1/96
workspace switch network trace confirmed Cohort and profile refresh requests
desktop and 390x844 mobile views rendered correctly; mobile page width 390px
browser console errors/warnings: 0
screenshots:
  output/playwright/stage12-vh-naturalness-desktop.png
  output/playwright/stage12-vh-naturalness-mobile.png
database quick_check: ok; schema remains 12; no QA records were persisted
```

Next recommended Stage:

```text
Stage 13 observed-validation loop: import licensed real outcomes, freeze held-out
evaluation cases, compare Rule/LLM/Hybrid calibration and only then consider evidence-
gated updates. Do not rerun the Stage 11 long structural benchmark by default.
```

## Stage 14 Virtual Human Conversation Realism - Completed (2026-08-23)

Current durable node:

```text
branch: codex/stage-14-conversation-realism
parent commit: dbde04b
runtime database: database/population-stage13.db
SQLite user_version: 13 (unchanged)
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

Implemented:

```text
interview prompt upgraded to virtual_human_interview_v4
first substantive answer targets a natural 180-360 Chinese-character response with
  stance, grounded daily context, practical value, concern and action condition
follow-ups target 80-220 characters and add only new information
report-style/meta phrasing and quoted scenario repetition are rejected
conversation_depth_sufficient distinguishes a real conversational arc from a short
  generic answer; short or unnatural output is repaired and then safely replaced
the structured fallback now speaks in first person without repeating the scenario or
  claiming previous statements and passes naturalness, depth and grounding checks
occupation remains a broad profile fact and cannot imply a specific employer, workplace,
  volunteer history, customer routine, missed bill or prior product experience
single and group interview paths distinguish conversation_guard from grounding_guard
no database migration, population mutation or Stage 11 benchmark rerun
```

QA:

```text
207/207 automated tests passed
focused virtual-human/model/UI tests: 42/42 passed
read-only qwen3 smoke response passed natural_answer,
  conversation_depth_sufficient and experience_grounded with zero warnings
service health: app, database, Ollama and model all ok on port 8011
```

Next recommended work:

```text
manually compare several activated profiles in the Virtual Humans workspace and tune
persona-specific cadence only if their voices still converge; keep factual grounding
and the Stage 13 evidence boundary intact.
```

## Stage 14.1 Conversation Quality Suite - Completed (2026-08-23)

Current durable node:

```text
branch: codex/stage-14-conversation-realism
parent commit: 6cffe1b
runtime database: database/population-stage13.db
SQLite user_version: 14
suite: conversation_realism_zh_v1
prompt: virtual_human_interview_v5
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

Implemented:

```text
Virtual Humans now has a Conversation Quality tab with 24 standard Chinese cases
  across value, pricing, privacy, trust, trial, rejection and follow-up categories
each bounded run accepts 1-3 active profiles and 1-6 cases (18 calls maximum)
runs persist model, prompt version, suite version, thresholds and per-answer results
automatic checks separately track naturalness, depth, experience grounding, identity
  consistency, maximum cross-case answer similarity (<60%) and fallback rate
human review persists 1-5 scores for naturalness, specificity, consistency and
  credibility; repeat scoring by the same reviewer updates instead of duplicating
quality results are explicitly synthetic-dialogue QA, not human validity or market accuracy
v5 grounding guard also blocks inferred work reports, temporary spending routines,
  time-bound location/occupation claims and invented quantified time savings
```

Database safety:

```text
pre-migration backup:
  database/backups/stage-14-1-conversation-quality-schema13-20260823.db
backup SHA-256:
  b857cb5ece5e1a04119ebf7e676fd917d11beff90424a7d74b224b1e1efec53f
post-migration quick_check: ok
population cells preserved: 7,432
base Agents preserved: 140,266
Cohorts preserved: 96
active Virtual Humans preserved: 5
new quality tables: 3
```

QA:

```text
211/211 automated tests passed
bounded v4 discovery run: 1 profile x 2 cases; exposed two unsupported work-detail claims
bounded v5 confirmation run: 1 profile x 1 case; unsafe detail was not shown and the
  grounded conversational guard passed naturalness, depth, identity and grounding checks
browser QA confirmed 24 cases, saved run history, metric table and human-rating action
browser console errors/warnings: 0
screenshot: output/playwright/stage-14-1-conversation-quality.png
no Stage 11 benchmark rerun was performed
```

Next recommended work:

```text
Stage 14.2 persona differentiation: use this suite to compare 3-5 diverse profiles,
then tune stable cadence and decision style only where cross-profile voices converge.
Do not interpret automatic pass rate as evidence of real-user validity.
```

## Stage 14.2 Grounded Virtual Human Generation - Completed (2026-08-24)

Current durable node:

```text
branch: codex/stage-14-2-grounded-generation
parent commit: 1cbbbc5
runtime database: database/population-stage13.db
SQLite user_version: 14 (unchanged)
prompt: virtual_human_interview_v6
fact plan: virtual_human_fact_plan_v1
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

Implemented:

```text
single interview, group research and quality evaluation share one grounded pipeline
fact plan separates locked identity, usable profile facts, influence-only uncertain
  background, active/contradicted memories, recent Agent turns and scenario input
sentence-level checks require active, type-correct, semantically matching and explicitly
  cited memory before personal product, work or life experience can be stated
body-text identity checks cover age, province and gender conflicts
local repair can replace only flagged sentence indexes and freezes the decision,
  probability, state and safe sentences; deterministic guard is the next boundary
generated product_experience, life_event and historical_decision memories are rejected
audit stores hashes and compact evidence metadata instead of unsafe draft text/fact values
quality summary distinguishes direct/local repair/sentence guard/full fallback and uses
  explicit model-text retention rather than treating all non-fallback paths as direct
first answers require 180-360 Chinese characters and at least five complete sentences;
  follow-ups stay concise and use seeded prior-turn context
no migration, population mutation or Stage 11 benchmark rerun
```

QA and retained state:

```text
225/225 automated tests passed
final run: vhquality_3d0592e5ed4b6c44 (1 profile x 5 cases)
direct 60%; local repair 40% (2/2); sentence guard 0%; full fallback 0%
model answer retained 80%; naturalness/depth/grounding/identity/similarity pass 100%
stage_14_2_target_met: true
database quick_check: ok; schema 14
population cells 7,432; base Agents 140,266; Cohorts 96; active profiles 14
six development diagnostic runs deleted; final acceptance run retained
service health endpoint returned HTTP 200 on port 8011
```

Next recommended work:

```text
Stage 14.3 should focus on persona differentiation across several diverse profiles and
human scoring of naturalness/specificity/consistency/credibility. Keep the same factual
grounding gate and do not interpret synthetic quality scores as observed market validity.
```

## Stage 14.3 Product-Specific Dialogue - Completed (2026-08-24)

```text
branch: codex/stage-14-3-product-specific-dialogue
parent commit: 3b2e51b
prompt: virtual_human_interview_v7
quality suite: conversation_realism_zh_v3
database: database/population-stage13.db; schema 14 unchanged
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

The validator now derives a bounded list of product-specific nouns from the question and
scenario. When those anchors exist, an answer must naturally use at least one. Generic
privacy phrasing is a hard quality failure; local repair targets only the last relevant
sentence and receives the allowed anchor list. If the scenario does not promise a feature,
the prompt requires question/condition wording instead of presenting it as available.

Quality results expose `product_specificity_sufficient`, `product_anchors`,
`matched_product_anchors` and `product_specificity_rate`. Historical v2 runs remain
readable; v3 adds `stage_14_3_target_met` and requires 100% product specificity.

```text
227/227 automated tests passed
focused virtual-human/quality/API tests: 40/40
read-only qwen3 smoke: direct; matched 招聘信息/简历/面试记录/语音
smoke grounding and product specificity: passed
no database migration, population mutation, persistent QA run or Stage 11 benchmark
```

Next recommended work is cross-profile voice differentiation plus human scoring. Keep
product specificity and factual grounding as independent hard gates.

## Stage 14.4 Human Narrative Dialogue - Completed (2026-08-24)

```text
branch: codex/stage-14-4-human-narrative-dialogue
parent commit: 3292c30
prompt: virtual_human_interview_v8
quality suite: conversation_realism_zh_v4
database: database/population-stage13.db; schema 14 unchanged
preview: http://127.0.0.1:8011/#workspace=virtual-humans
```

First-turn generation now targets a 260-500 Chinese-character, 7-10 sentence narrative:
initial inclination, grounded identity or hypothetical context, concrete value, genuine
price/privacy tension and an actionable next step. Follow-ups remain 60-220 characters.
The validator records `human_narrative_sufficient`, sentence count and component count;
these are audit signals rather than a new whole-answer fallback trigger.

Internal duplicate sentences are now hard failures. Local repair targets the later copy;
the deterministic guard deletes it instead of inserting meta safety language. Indirect
hallucination forms such as “as someone who just graduated and works in X”, habitual
month-end money routines and “I clearly remember previously…” are covered. A trial duration
is also rejected when the scenario offers a trial but does not specify its duration.

```text
230/230 automated tests passed
focused virtual-human/quality/API tests: 43/43
final read-only qwen3 smoke: narrative/product-specific/repetition-free/grounded passed
no database migration, population mutation, persistent QA run or Stage 11 benchmark
```
