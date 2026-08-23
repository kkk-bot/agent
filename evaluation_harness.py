import csv
import hashlib
import io
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any


EVALUATION_MIGRATION_ID = "stage_1_evaluation_v1"
EVALUATION_METRIC_VERSION = "adoption_evaluation_v1"
VALID_SPLITS = {"train", "calibration", "test"}
VALID_EVALUATION_SPLITS = VALID_SPLITS | {"all"}
VALID_MODEL_TYPES = ("rule", "llm", "hybrid")
DEFAULT_SEGMENT_FIELDS = (
    "country",
    "province",
    "city",
    "age_group",
    "gender",
    "income_band",
    "education_level",
    "urban_rural",
    "product_category",
    "validation_domain",
)


class EvaluationImportError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, *values: Any) -> str:
    raw = "|".join(str(value) for value in values)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_load(value: Any, default: Any, field_name: str) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be JSON")
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(f"{field_name} is not valid JSON: {error.msg}") from error


def _optional_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a number") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite")
    return parsed


def _probability(value: Any, field_name: str, required: bool = False) -> float | None:
    parsed = _optional_float(value, field_name)
    if parsed is None:
        if required:
            raise ValueError(f"{field_name} is required")
        return None
    if not 0 <= parsed <= 1:
        raise ValueError(f"{field_name} must be between 0 and 1")
    return parsed


def _optional_positive_int(value: Any, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    try:
        parsed_float = float(value)
        parsed = int(parsed_float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a positive integer") from error
    if parsed_float != parsed or parsed <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return parsed


def _optional_iso_datetime(
    value: Any, field_name: str
) -> tuple[str | None, datetime | None]:
    if value is None or value == "":
        return None, None
    text = str(value).strip()
    if not text:
        return None, None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"{field_name} must be an ISO date or datetime"
        ) from error
    return text, parsed


def init_evaluation_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            migration_id TEXT PRIMARY KEY,
            stage_name TEXT NOT NULL,
            details_json TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS evaluation_datasets (
            dataset_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            source_name TEXT NOT NULL,
            source_uri TEXT,
            license_text TEXT,
            is_synthetic_demo INTEGER NOT NULL DEFAULT 0,
            default_split TEXT NOT NULL,
            record_count INTEGER NOT NULL,
            import_format TEXT NOT NULL,
            quality_status TEXT NOT NULL,
            quality_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK (default_split IN ('train', 'calibration', 'test'))
        );

        CREATE TABLE IF NOT EXISTS evaluation_cases (
            case_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            external_case_id TEXT NOT NULL,
            simulation_id TEXT,
            cohort_id TEXT,
            cohort_name TEXT,
            cohort_filters_json TEXT NOT NULL,
            scenario TEXT NOT NULL,
            scenario_profile_json TEXT NOT NULL,
            actual_adoption_rate REAL NOT NULL,
            sample_size INTEGER,
            observed_start TEXT,
            observed_end TEXT,
            split TEXT NOT NULL,
            source_confidence REAL NOT NULL,
            segments_json TEXT NOT NULL,
            notes TEXT,
            database_version_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (dataset_id, external_case_id),
            FOREIGN KEY (dataset_id) REFERENCES evaluation_datasets(dataset_id),
            CHECK (actual_adoption_rate >= 0 AND actual_adoption_rate <= 1),
            CHECK (sample_size IS NULL OR sample_size > 0),
            CHECK (split IN ('train', 'calibration', 'test')),
            CHECK (source_confidence >= 0 AND source_confidence <= 1)
        );

        CREATE TABLE IF NOT EXISTS evaluation_predictions (
            prediction_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            model_type TEXT NOT NULL,
            predicted_probability REAL NOT NULL,
            model_version TEXT NOT NULL,
            source_simulation_id TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (case_id, model_type),
            FOREIGN KEY (case_id) REFERENCES evaluation_cases(case_id),
            CHECK (model_type IN ('rule', 'llm', 'hybrid')),
            CHECK (predicted_probability >= 0 AND predicted_probability <= 1)
        );

        CREATE TABLE IF NOT EXISTS evaluation_runs (
            evaluation_run_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            split TEXT NOT NULL,
            requested_models_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            segment_metrics_json TEXT NOT NULL,
            readiness_json TEXT NOT NULL,
            case_count INTEGER NOT NULL,
            prediction_count INTEGER NOT NULL,
            config_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (dataset_id) REFERENCES evaluation_datasets(dataset_id),
            CHECK (split IN ('train', 'calibration', 'test', 'all'))
        );

        CREATE INDEX IF NOT EXISTS idx_evaluation_cases_dataset_split
            ON evaluation_cases(dataset_id, split, created_at);
        CREATE INDEX IF NOT EXISTS idx_evaluation_cases_simulation
            ON evaluation_cases(simulation_id);
        CREATE INDEX IF NOT EXISTS idx_evaluation_predictions_case_model
            ON evaluation_predictions(case_id, model_type);
        CREATE INDEX IF NOT EXISTS idx_evaluation_runs_dataset
            ON evaluation_runs(dataset_id, created_at);
        """
    )
    applied_at = _utc_now()
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            EVALUATION_MIGRATION_ID,
            "Stage 1 Validation and Evaluation Harness",
            _json_dump(
                {
                    "tables": [
                        "evaluation_datasets",
                        "evaluation_cases",
                        "evaluation_predictions",
                        "evaluation_runs",
                    ],
                    "metric_version": EVALUATION_METRIC_VERSION,
                }
            ),
            applied_at,
        ),
    )
    current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if current_version < 1:
        connection.execute("PRAGMA user_version = 1")
    connection.commit()


def parse_evaluation_content(
    content: str | None,
    file_name: str,
    records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if records is not None:
        if not isinstance(records, list) or not all(
            isinstance(item, dict) for item in records
        ):
            raise EvaluationImportError(["records must be a list of objects"])
        if not records:
            raise EvaluationImportError(["records cannot be empty"])
        return records, "json_records"

    if content is None or not content.strip():
        raise EvaluationImportError(["file content cannot be empty"])
    lowered = file_name.lower()
    looks_json = lowered.endswith(".json") or content.lstrip().startswith(("[", "{"))
    if looks_json:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as error:
            raise EvaluationImportError(
                [f"JSON parse error at line {error.lineno}: {error.msg}"]
            ) from error
        if isinstance(payload, dict):
            payload = payload.get("records", payload.get("cases"))
        if not isinstance(payload, list) or not all(
            isinstance(item, dict) for item in payload
        ):
            raise EvaluationImportError(
                ["JSON must be an array of objects or contain records/cases"]
            )
        if not payload:
            raise EvaluationImportError(["JSON contains no records"])
        return payload, "json"

    try:
        reader = csv.DictReader(io.StringIO(content))
        rows = [dict(row) for row in reader]
    except csv.Error as error:
        raise EvaluationImportError([f"CSV parse error: {error}"]) from error
    if not reader.fieldnames:
        raise EvaluationImportError(["CSV header is missing"])
    if not rows:
        raise EvaluationImportError(["CSV contains no records"])
    return rows, "csv"


def _load_simulation_snapshot(
    connection: sqlite3.Connection, simulation_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT simulation_id, cohort_id, scenario, model_version, result_json, created_at
        FROM simulation_runs
        WHERE simulation_id = ?
        """,
        (simulation_id,),
    ).fetchone()
    if row is None:
        return None
    result = json.loads(row["result_json"])
    cohort_row = connection.execute(
        "SELECT name, filters_json, result_json FROM cohorts WHERE cohort_id = ?",
        (row["cohort_id"],),
    ).fetchone()
    cohort_filters: dict[str, Any] = {}
    cohort_result: dict[str, Any] = {}
    cohort_name = result.get("cohort_name", "")
    if cohort_row is not None:
        cohort_name = cohort_row["name"]
        cohort_filters = json.loads(cohort_row["filters_json"])
        cohort_result = json.loads(cohort_row["result_json"])

    llm_row = connection.execute(
        """
        SELECT model_name, result_json, created_at
        FROM llm_agent_runs
        WHERE simulation_id = ?
        """,
        (simulation_id,),
    ).fetchone()
    llm_result = json.loads(llm_row["result_json"]) if llm_row else {}
    predictions: dict[str, dict[str, Any]] = {}
    rule_probability = result.get("adoption_probability")
    if rule_probability is not None:
        predictions["rule"] = {
            "probability": float(rule_probability),
            "model_version": row["model_version"],
            "metadata": {"source": "simulation_runs.result_json"},
        }
    if llm_result.get("llm_probability") is not None:
        predictions["llm"] = {
            "probability": float(llm_result["llm_probability"]),
            "model_version": llm_row["model_name"],
            "metadata": {
                "source": "llm_agent_runs.result_json",
                "llm_run_created_at": llm_row["created_at"],
                "llm_output_quality": llm_result.get("llm_output_quality"),
                "fallback_count": llm_result.get("fallback_count"),
            },
        }
    if llm_result.get("hybrid_probability") is not None:
        predictions["hybrid"] = {
            "probability": float(llm_result["hybrid_probability"]),
            "model_version": (
                f"{row['model_version']}+{llm_row['model_name']}"
                if llm_row
                else row["model_version"]
            ),
            "metadata": {
                "source": "llm_agent_runs.result_json",
                "blend": llm_result.get("blend", {}),
            },
        }

    population_basis = cohort_result.get("population_basis", {})
    trait_calibration = cohort_result.get("trait_calibration", {})
    return {
        "simulation_id": row["simulation_id"],
        "cohort_id": row["cohort_id"],
        "cohort_name": cohort_name,
        "cohort_filters": cohort_filters,
        "scenario": row["scenario"],
        "scenario_profile": result.get("scenario_profile", {}),
        "predictions": predictions,
        "database_version": {
            "schema_user_version": int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            ),
            "evaluation_migration": EVALUATION_MIGRATION_ID,
            "population_base_version_id": population_basis.get(
                "population_base_version_id"
            ),
            "trait_calibration_version_id": trait_calibration.get(
                "trait_calibration_version_id"
            ),
            "simulation_model_version": row["model_version"],
            "simulation_created_at": row["created_at"],
        },
    }


def _normalise_case(
    connection: sqlite3.Connection,
    record: dict[str, Any],
    row_number: int,
    default_split: str,
    default_source_confidence: float,
) -> dict[str, Any]:
    actual = _probability(
        record.get("actual_adoption_rate", record.get("actual_rate")),
        "actual_adoption_rate",
        required=True,
    )
    split = str(record.get("split") or default_split).strip().lower()
    if split not in VALID_SPLITS:
        raise ValueError("split must be train, calibration, or test")
    source_confidence = _probability(
        record.get("source_confidence", default_source_confidence),
        "source_confidence",
        required=True,
    )
    sample_size = _optional_positive_int(record.get("sample_size"), "sample_size")
    observed_start, observed_start_value = _optional_iso_datetime(
        record.get("observed_start"), "observed_start"
    )
    observed_end, observed_end_value = _optional_iso_datetime(
        record.get("observed_end"), "observed_end"
    )
    if (
        observed_start_value is not None
        and observed_end_value is not None
        and observed_end_value.date() < observed_start_value.date()
    ):
        raise ValueError("observed_end cannot be earlier than observed_start")
    simulation_id = str(record.get("simulation_id") or "").strip()
    snapshot = (
        _load_simulation_snapshot(connection, simulation_id)
        if simulation_id
        else None
    )
    if simulation_id and snapshot is None:
        raise ValueError(f"simulation_id {simulation_id} does not exist")

    cohort_filters = _json_load(
        record.get("cohort_filters"), {}, "cohort_filters"
    )
    scenario_profile = _json_load(
        record.get("scenario_profile"), {}, "scenario_profile"
    )
    segments = _json_load(record.get("segments"), {}, "segments")
    if not isinstance(cohort_filters, dict):
        raise ValueError("cohort_filters must be a JSON object")
    if not isinstance(scenario_profile, dict):
        raise ValueError("scenario_profile must be a JSON object")
    if not isinstance(segments, dict):
        raise ValueError("segments must be a JSON object")

    if snapshot:
        cohort_filters = {**snapshot["cohort_filters"], **cohort_filters}
        scenario_profile = {**snapshot["scenario_profile"], **scenario_profile}
    for field in DEFAULT_SEGMENT_FIELDS:
        direct = record.get(field)
        if direct not in (None, ""):
            segments[field] = direct
        elif field in cohort_filters and cohort_filters[field] not in (None, ""):
            segments[field] = cohort_filters[field]
    if "product_category" not in segments and scenario_profile.get("product_category"):
        segments["product_category"] = scenario_profile["product_category"]

    predictions = dict(snapshot["predictions"]) if snapshot else {}
    for model_type in VALID_MODEL_TYPES:
        value = _probability(
            record.get(f"{model_type}_probability"),
            f"{model_type}_probability",
        )
        if value is not None:
            predictions[model_type] = {
                "probability": value,
                "model_version": str(
                    record.get(f"{model_type}_model_version")
                    or f"imported_{model_type}_prediction"
                ),
                "metadata": {"source": "import_record"},
            }

    database_version = (
        dict(snapshot["database_version"])
        if snapshot
        else {
            "schema_user_version": int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            ),
            "evaluation_migration": EVALUATION_MIGRATION_ID,
            "prediction_source": "import_record",
        }
    )
    external_case_id = str(
        record.get("external_case_id") or record.get("case_id") or f"row-{row_number}"
    ).strip()
    if not external_case_id:
        raise ValueError("external_case_id cannot be empty")

    scenario = str(record.get("scenario") or (snapshot or {}).get("scenario") or "").strip()
    cohort_id = str(record.get("cohort_id") or (snapshot or {}).get("cohort_id") or "").strip()
    cohort_name = str(
        record.get("cohort_name") or (snapshot or {}).get("cohort_name") or ""
    ).strip()
    return {
        "external_case_id": external_case_id,
        "simulation_id": simulation_id or None,
        "cohort_id": cohort_id or None,
        "cohort_name": cohort_name or None,
        "cohort_filters": cohort_filters,
        "scenario": scenario,
        "scenario_profile": scenario_profile,
        "actual_adoption_rate": actual,
        "sample_size": sample_size,
        "observed_start": observed_start,
        "observed_end": observed_end,
        "split": split,
        "source_confidence": source_confidence,
        "segments": segments,
        "notes": str(record.get("notes") or "").strip() or None,
        "database_version": database_version,
        "predictions": predictions,
    }


def import_evaluation_dataset(
    connection: sqlite3.Connection,
    *,
    name: str,
    description: str,
    source_name: str,
    source_uri: str,
    license_text: str,
    is_synthetic_demo: bool,
    default_split: str,
    default_source_confidence: float,
    content: str | None,
    file_name: str,
    records: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    init_evaluation_schema(connection)
    clean_name = name.strip()
    clean_source = source_name.strip()
    if not clean_name:
        raise EvaluationImportError(["dataset name cannot be empty"])
    if not clean_source:
        raise EvaluationImportError(["source name cannot be empty"])
    if default_split not in VALID_SPLITS:
        raise EvaluationImportError(["default_split must be train, calibration, or test"])
    if not 0 <= default_source_confidence <= 1:
        raise EvaluationImportError(
            ["default_source_confidence must be between 0 and 1"]
        )

    raw_records, import_format = parse_evaluation_content(content, file_name, records)
    normalized: list[dict[str, Any]] = []
    errors: list[str] = []
    external_ids: set[str] = set()
    for index, record in enumerate(raw_records, start=1):
        try:
            item = _normalise_case(
                connection,
                record,
                index,
                default_split,
                default_source_confidence,
            )
            if item["external_case_id"] in external_ids:
                raise ValueError(
                    f"duplicate external_case_id {item['external_case_id']}"
                )
            external_ids.add(item["external_case_id"])
            normalized.append(item)
        except ValueError as error:
            errors.append(f"row {index}: {error}")
    if errors:
        raise EvaluationImportError(errors)

    created_at = _utc_now()
    dataset_id = _stable_id("evaldata", clean_name, clean_source, created_at)
    sample_size_count = sum(item["sample_size"] is not None for item in normalized)
    observation_period_count = sum(
        item["observed_start"] is not None and item["observed_end"] is not None
        for item in normalized
    )
    context_count = sum(
        bool(item["scenario"])
        and bool(
            item["cohort_id"]
            or item["cohort_name"]
            or item["cohort_filters"]
            or item["segments"]
        )
        for item in normalized
    )
    prediction_counts = {
        model_type: sum(model_type in item["predictions"] for item in normalized)
        for model_type in VALID_MODEL_TYPES
    }
    missing_prediction_count = sum(not item["predictions"] for item in normalized)
    split_counts = {
        split: sum(item["split"] == split for item in normalized)
        for split in sorted(VALID_SPLITS)
    }
    average_confidence = sum(
        float(item["source_confidence"]) for item in normalized
    ) / len(normalized)
    warnings: list[str] = []
    if sample_size_count < len(normalized):
        warnings.append("Some cases have no sample_size; metric weighting will use 1.")
    if observation_period_count < len(normalized):
        warnings.append("Some cases do not contain a complete observation period.")
    if context_count < len(normalized):
        warnings.append("Some cases do not contain both scenario and cohort context.")
    if missing_prediction_count:
        warnings.append("Some cases contain no Rule, LLM, or Hybrid prediction.")
    if is_synthetic_demo:
        warnings.append("Synthetic demo data cannot validate real-market prediction quality.")
    if not source_uri.strip():
        warnings.append("Source URI is missing.")
    if not license_text.strip():
        warnings.append("Source license is missing.")
    quality_status = "ready_for_evaluation" if not warnings else "usable_with_warnings"
    quality = {
        "status": quality_status,
        "record_count": len(normalized),
        "sample_size_coverage": round(sample_size_count / len(normalized), 4),
        "observation_period_coverage": round(
            observation_period_count / len(normalized), 4
        ),
        "context_coverage": round(context_count / len(normalized), 4),
        "prediction_coverage": {
            model_type: round(count / len(normalized), 4)
            for model_type, count in prediction_counts.items()
        },
        "missing_prediction_cases": missing_prediction_count,
        "average_source_confidence": round(average_confidence, 4),
        "split_counts": split_counts,
        "warnings": warnings,
    }

    with connection:
        connection.execute(
            """
            INSERT INTO evaluation_datasets (
                dataset_id, name, description, source_name, source_uri,
                license_text, is_synthetic_demo, default_split, record_count,
                import_format, quality_status, quality_json, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                clean_name,
                description.strip(),
                clean_source,
                source_uri.strip(),
                license_text.strip(),
                int(is_synthetic_demo),
                default_split,
                len(normalized),
                import_format,
                quality_status,
                _json_dump(quality),
                _json_dump(metadata or {}),
                created_at,
            ),
        )
        for item in normalized:
            case_id = _stable_id(
                "evalcase", dataset_id, item["external_case_id"]
            )
            connection.execute(
                """
                INSERT INTO evaluation_cases (
                    case_id, dataset_id, external_case_id, simulation_id,
                    cohort_id, cohort_name, cohort_filters_json, scenario,
                    scenario_profile_json, actual_adoption_rate, sample_size,
                    observed_start, observed_end, split, source_confidence,
                    segments_json, notes, database_version_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    dataset_id,
                    item["external_case_id"],
                    item["simulation_id"],
                    item["cohort_id"],
                    item["cohort_name"],
                    _json_dump(item["cohort_filters"]),
                    item["scenario"],
                    _json_dump(item["scenario_profile"]),
                    item["actual_adoption_rate"],
                    item["sample_size"],
                    item["observed_start"],
                    item["observed_end"],
                    item["split"],
                    item["source_confidence"],
                    _json_dump(item["segments"]),
                    item["notes"],
                    _json_dump(item["database_version"]),
                    created_at,
                ),
            )
            for model_type, prediction in item["predictions"].items():
                probability = _probability(
                    prediction["probability"],
                    f"{model_type}_probability",
                    required=True,
                )
                prediction_id = _stable_id("evalpred", case_id, model_type)
                connection.execute(
                    """
                    INSERT INTO evaluation_predictions (
                        prediction_id, case_id, model_type, predicted_probability,
                        model_version, source_simulation_id, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prediction_id,
                        case_id,
                        model_type,
                        probability,
                        str(prediction["model_version"]),
                        item["simulation_id"],
                        _json_dump(prediction.get("metadata", {})),
                        created_at,
                    ),
                )
    return get_evaluation_dataset(connection, dataset_id, include_cases=False)


def _dataset_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "dataset_id": row["dataset_id"],
        "name": row["name"],
        "description": row["description"],
        "source_name": row["source_name"],
        "source_uri": row["source_uri"],
        "license": row["license_text"],
        "is_synthetic_demo": bool(row["is_synthetic_demo"]),
        "default_split": row["default_split"],
        "record_count": row["record_count"],
        "import_format": row["import_format"],
        "quality_status": row["quality_status"],
        "quality": json.loads(row["quality_json"]),
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "evaluation_run_count": row["evaluation_run_count"]
        if "evaluation_run_count" in row.keys()
        else 0,
    }


def list_evaluation_datasets(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    init_evaluation_schema(connection)
    rows = connection.execute(
        """
        SELECT d.*, COUNT(r.evaluation_run_id) AS evaluation_run_count
        FROM evaluation_datasets AS d
        LEFT JOIN evaluation_runs AS r ON r.dataset_id = d.dataset_id
        GROUP BY d.dataset_id
        ORDER BY d.created_at DESC
        """
    ).fetchall()
    return [_dataset_from_row(row) for row in rows]


def get_evaluation_dataset(
    connection: sqlite3.Connection,
    dataset_id: str,
    *,
    include_cases: bool = True,
) -> dict[str, Any] | None:
    init_evaluation_schema(connection)
    row = connection.execute(
        """
        SELECT d.*, COUNT(r.evaluation_run_id) AS evaluation_run_count
        FROM evaluation_datasets AS d
        LEFT JOIN evaluation_runs AS r ON r.dataset_id = d.dataset_id
        WHERE d.dataset_id = ?
        GROUP BY d.dataset_id
        """,
        (dataset_id,),
    ).fetchone()
    if row is None:
        return None
    result = _dataset_from_row(row)
    if not include_cases:
        return result
    case_rows = connection.execute(
        """
        SELECT * FROM evaluation_cases
        WHERE dataset_id = ?
        ORDER BY created_at, external_case_id
        """,
        (dataset_id,),
    ).fetchall()
    cases = []
    for case_row in case_rows:
        prediction_rows = connection.execute(
            """
            SELECT model_type, predicted_probability, model_version, metadata_json
            FROM evaluation_predictions
            WHERE case_id = ?
            ORDER BY model_type
            """,
            (case_row["case_id"],),
        ).fetchall()
        cases.append(
            {
                "case_id": case_row["case_id"],
                "external_case_id": case_row["external_case_id"],
                "simulation_id": case_row["simulation_id"],
                "cohort_id": case_row["cohort_id"],
                "cohort_name": case_row["cohort_name"],
                "cohort_filters": json.loads(case_row["cohort_filters_json"]),
                "scenario": case_row["scenario"],
                "scenario_profile": json.loads(case_row["scenario_profile_json"]),
                "actual_adoption_rate": case_row["actual_adoption_rate"],
                "sample_size": case_row["sample_size"],
                "observed_start": case_row["observed_start"],
                "observed_end": case_row["observed_end"],
                "split": case_row["split"],
                "source_confidence": case_row["source_confidence"],
                "segments": json.loads(case_row["segments_json"]),
                "notes": case_row["notes"],
                "database_version": json.loads(case_row["database_version_json"]),
                "predictions": {
                    prediction_row["model_type"]: {
                        "probability": prediction_row["predicted_probability"],
                        "model_version": prediction_row["model_version"],
                        "metadata": json.loads(prediction_row["metadata_json"]),
                    }
                    for prediction_row in prediction_rows
                },
            }
        )
    result["cases"] = cases
    return result


def calculate_adoption_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "case_count": 0,
            "total_metric_weight": 0,
            "observed_sample_size": 0,
            "missing_sample_size_count": 0,
            "mae": None,
            "rmse": None,
            "brier_score": None,
            "log_loss": None,
            "bias": None,
            "calibration_error": None,
            "within_5pp": None,
            "within_10pp": None,
            "calibration_bins": [],
        }
    normalized = []
    for record in records:
        predicted = _probability(
            record.get("predicted_probability"),
            "predicted_probability",
            required=True,
        )
        actual = _probability(
            record.get("actual_adoption_rate"),
            "actual_adoption_rate",
            required=True,
        )
        sample_size = _optional_positive_int(record.get("sample_size"), "sample_size")
        normalized.append(
            {
                **record,
                "predicted_probability": predicted,
                "actual_adoption_rate": actual,
                "sample_size": sample_size,
                "metric_weight": float(sample_size or 1),
            }
        )
    total_weight = sum(item["metric_weight"] for item in normalized)
    errors = [
        item["predicted_probability"] - item["actual_adoption_rate"]
        for item in normalized
    ]

    def weighted_average(values: list[float]) -> float:
        return sum(
            value * item["metric_weight"]
            for value, item in zip(values, normalized, strict=True)
        ) / total_weight

    mae = weighted_average([abs(error) for error in errors])
    mse = weighted_average([error * error for error in errors])
    bias = weighted_average(errors)
    epsilon = 1e-12
    log_losses = []
    for item in normalized:
        probability = min(max(item["predicted_probability"], epsilon), 1 - epsilon)
        actual = item["actual_adoption_rate"]
        log_losses.append(
            -(actual * math.log(probability) + (1 - actual) * math.log(1 - probability))
        )

    bins = []
    calibration_weighted_gap = 0.0
    for index in range(5):
        lower = index * 0.2
        upper = (index + 1) * 0.2
        members = [
            item
            for item in normalized
            if lower <= item["predicted_probability"] < upper
            or (index == 4 and item["predicted_probability"] == 1)
        ]
        if not members:
            continue
        bin_weight = sum(item["metric_weight"] for item in members)
        predicted_mean = sum(
            item["predicted_probability"] * item["metric_weight"] for item in members
        ) / bin_weight
        actual_mean = sum(
            item["actual_adoption_rate"] * item["metric_weight"] for item in members
        ) / bin_weight
        gap = predicted_mean - actual_mean
        calibration_weighted_gap += abs(gap) * bin_weight
        bins.append(
            {
                "lower": round(lower, 2),
                "upper": round(upper, 2),
                "case_count": len(members),
                "metric_weight": round(bin_weight, 2),
                "predicted_mean": round(predicted_mean, 6),
                "actual_mean": round(actual_mean, 6),
                "gap": round(gap, 6),
            }
        )

    return {
        "case_count": len(normalized),
        "total_metric_weight": round(total_weight, 2),
        "observed_sample_size": sum(
            item["sample_size"] or 0 for item in normalized
        ),
        "missing_sample_size_count": sum(
            item["sample_size"] is None for item in normalized
        ),
        "mae": round(mae, 6),
        "rmse": round(math.sqrt(mse), 6),
        "brier_score": round(mse, 6),
        "log_loss": round(weighted_average(log_losses), 6),
        "bias": round(bias, 6),
        "calibration_error": round(calibration_weighted_gap / total_weight, 6),
        "within_5pp": round(
            weighted_average([1.0 if abs(error) <= 0.05 else 0.0 for error in errors]),
            6,
        ),
        "within_10pp": round(
            weighted_average([1.0 if abs(error) <= 0.10 else 0.0 for error in errors]),
            6,
        ),
        "calibration_bins": bins,
    }


def _model_readiness(
    dataset: dict[str, Any],
    split: str,
    metrics: dict[str, Any],
    average_source_confidence: float,
) -> dict[str, Any]:
    reasons = []
    compatibility_status = dataset.get("metadata", {}).get("compatibility_status")
    if compatibility_status and compatibility_status != "product_compatible":
        status = "unvalidated"
        reasons.append(
            "External benchmark compatibility does not match the active product, "
            "so this run cannot validate or calibrate it automatically."
        )
        reasons.extend(dataset.get("metadata", {}).get("compatibility_reasons", []))
    elif dataset["is_synthetic_demo"]:
        status = "unvalidated"
        reasons.append("Synthetic/demo observations cannot validate real-market predictions.")
    elif split != "test":
        status = "unvalidated"
        reasons.append("Validation readiness is only assigned on a held-out test split.")
    elif not dataset.get("source_uri") or not dataset.get("license"):
        status = "needs_review"
        reasons.append("Source URI and license/permission metadata are required.")
    elif dataset.get("quality", {}).get("observation_period_coverage", 0.0) < 1.0:
        status = "needs_review"
        reasons.append("Every test case must include observed_start and observed_end.")
    elif dataset.get("quality", {}).get("context_coverage", 0.0) < 1.0:
        status = "needs_review"
        reasons.append("Every test case must include scenario and cohort context.")
    elif metrics["case_count"] < 30:
        status = "needs_review"
        reasons.append("At least 30 test cases are required by the prototype gate.")
    elif metrics["observed_sample_size"] < 500:
        status = "needs_review"
        reasons.append("At least 500 observed respondents/events are required.")
    elif metrics["missing_sample_size_count"]:
        status = "needs_review"
        reasons.append("Every test case must include sample_size.")
    elif average_source_confidence < 0.6:
        status = "needs_review"
        reasons.append("Average source confidence must be at least 0.60.")
    elif (
        metrics["mae"] <= 0.10
        and abs(metrics["bias"]) <= 0.05
        and metrics["calibration_error"] <= 0.10
    ):
        status = "validated"
        reasons.append("The model meets the current prototype evaluation thresholds.")
    else:
        status = "needs_review"
        reasons.append("One or more error or calibration thresholds were not met.")
    return {
        "status": status,
        "reasons": reasons,
        "threshold_policy": {
            "version": "prototype_adoption_gate_v1",
            "minimum_test_cases": 30,
            "minimum_observed_sample_size": 500,
            "minimum_average_source_confidence": 0.6,
            "requires_source_uri_and_license": True,
            "requires_complete_observation_period": True,
            "requires_scenario_and_cohort_context": True,
            "requires_product_compatible_observations": True,
            "maximum_mae": 0.10,
            "maximum_absolute_bias": 0.05,
            "maximum_calibration_error": 0.10,
        },
        "note": "Validated means this run meets the current prototype gate; it is not external scientific certification.",
    }


def _load_evaluation_records(
    connection: sqlite3.Connection,
    dataset_id: str,
    split: str,
    model_types: list[str],
) -> tuple[list[dict[str, Any]], list[sqlite3.Row]]:
    split_clause = "" if split == "all" else "AND c.split = ?"
    parameters: list[Any] = [dataset_id]
    if split != "all":
        parameters.append(split)
    case_rows = connection.execute(
        f"""
        SELECT c.*
        FROM evaluation_cases AS c
        WHERE c.dataset_id = ? {split_clause}
        ORDER BY c.created_at, c.external_case_id
        """,
        parameters,
    ).fetchall()
    if not case_rows:
        return [], []
    placeholders = ",".join("?" for _ in model_types)
    prediction_rows = connection.execute(
        f"""
        SELECT p.*, c.actual_adoption_rate, c.sample_size, c.source_confidence,
               c.external_case_id, c.cohort_name, c.scenario, c.segments_json
        FROM evaluation_predictions AS p
        JOIN evaluation_cases AS c ON c.case_id = p.case_id
        WHERE c.dataset_id = ? {split_clause}
          AND p.model_type IN ({placeholders})
        ORDER BY p.model_type, c.external_case_id
        """,
        parameters + model_types,
    ).fetchall()
    records = []
    for row in prediction_rows:
        records.append(
            {
                "prediction_id": row["prediction_id"],
                "case_id": row["case_id"],
                "external_case_id": row["external_case_id"],
                "model_type": row["model_type"],
                "model_version": row["model_version"],
                "predicted_probability": row["predicted_probability"],
                "actual_adoption_rate": row["actual_adoption_rate"],
                "sample_size": row["sample_size"],
                "source_confidence": row["source_confidence"],
                "cohort_name": row["cohort_name"],
                "scenario": row["scenario"],
                "segments": json.loads(row["segments_json"]),
            }
        )
    return records, case_rows


def run_evaluation(
    connection: sqlite3.Connection,
    dataset_id: str,
    *,
    split: str = "test",
    model_types: list[str] | None = None,
    segment_fields: list[str] | None = None,
) -> dict[str, Any] | None:
    init_evaluation_schema(connection)
    dataset = get_evaluation_dataset(connection, dataset_id, include_cases=False)
    if dataset is None:
        return None
    if split not in VALID_EVALUATION_SPLITS:
        raise ValueError("split must be train, calibration, test, or all")
    requested_models = list(dict.fromkeys(model_types or VALID_MODEL_TYPES))
    invalid_models = [
        model_type for model_type in requested_models if model_type not in VALID_MODEL_TYPES
    ]
    if invalid_models or not requested_models:
        raise ValueError("model_types must contain rule, llm, or hybrid")
    requested_segments = list(
        dict.fromkeys(segment_fields or list(DEFAULT_SEGMENT_FIELDS))
    )
    invalid_segments = [
        field for field in requested_segments if field not in DEFAULT_SEGMENT_FIELDS
    ]
    if invalid_segments:
        raise ValueError(
            f"unsupported segment fields: {', '.join(sorted(invalid_segments))}"
        )

    records, case_rows = _load_evaluation_records(
        connection, dataset_id, split, requested_models
    )
    case_ids_by_model = {
        model_type: {
            record["case_id"]
            for record in records
            if record["model_type"] == model_type
        }
        for model_type in requested_models
    }
    common_case_ids = (
        set.intersection(*case_ids_by_model.values())
        if requested_models and all(case_ids_by_model.values())
        else set()
    )
    average_source_confidence = (
        sum(float(row["source_confidence"]) for row in case_rows) / len(case_rows)
        if case_rows
        else 0.0
    )
    model_results = []
    for model_type in requested_models:
        model_records = [
            record for record in records if record["model_type"] == model_type
        ]
        common_records = [
            record for record in model_records if record["case_id"] in common_case_ids
        ]
        metrics = calculate_adoption_metrics(model_records)
        common_metrics = calculate_adoption_metrics(common_records)
        versions = sorted({record["model_version"] for record in model_records})
        readiness = _model_readiness(
            dataset, split, metrics, average_source_confidence
        )
        model_results.append(
            {
                "model_type": model_type,
                "model_versions": versions,
                "prediction_coverage": round(
                    len(model_records) / len(case_rows), 4
                )
                if case_rows
                else 0.0,
                "metrics": metrics,
                "common_case_metrics": common_metrics,
                "readiness": readiness,
            }
        )

    ranked = [
        item
        for item in model_results
        if item["metrics"]["mae"] is not None
    ]
    ranked.sort(
        key=lambda item: (
            item["common_case_metrics"]["mae"]
            if item["common_case_metrics"]["mae"] is not None
            else item["metrics"]["mae"],
            item["model_type"],
        )
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for field in requested_segments:
            value = record["segments"].get(field)
            if value in (None, ""):
                continue
            grouped[(record["model_type"], field, str(value))].append(record)
    segment_metrics = []
    for (model_type, field, value), members in grouped.items():
        metrics = calculate_adoption_metrics(members)
        segment_metrics.append(
            {
                "model_type": model_type,
                "segment_field": field,
                "segment_value": value,
                "metrics": metrics,
                "low_sample_warning": metrics["case_count"] < 5,
            }
        )
    segment_metrics.sort(
        key=lambda item: (
            -(item["metrics"]["mae"] or 0),
            item["model_type"],
            item["segment_field"],
            item["segment_value"],
        )
    )

    case_errors = []
    for record in records:
        error = record["predicted_probability"] - record["actual_adoption_rate"]
        case_errors.append(
            {
                "model_type": record["model_type"],
                "case_id": record["case_id"],
                "external_case_id": record["external_case_id"],
                "cohort_name": record["cohort_name"],
                "scenario": record["scenario"],
                "predicted_probability": record["predicted_probability"],
                "actual_adoption_rate": record["actual_adoption_rate"],
                "error": round(error, 6),
                "absolute_error": round(abs(error), 6),
                "segments": record["segments"],
            }
        )
    case_errors.sort(key=lambda item: -item["absolute_error"])

    best_model = ranked[0]["model_type"] if ranked else None
    best_status = ranked[0]["readiness"]["status"] if ranked else "unvalidated"
    coverage_counts = {key: len(value) for key, value in case_ids_by_model.items()}
    warnings = []
    if not case_rows:
        warnings.append("No cases exist for the selected split.")
    if not records:
        warnings.append("No selected model has a prediction for these cases.")
    if len(set(coverage_counts.values())) > 1:
        warnings.append(
            "Model coverage differs; ranking uses common cases where available."
        )
    if len(requested_models) > 1 and not common_case_ids:
        warnings.append("No common cases are available for a fair model comparison.")
    if dataset["is_synthetic_demo"]:
        warnings.append("This demo dataset is excluded from real-market readiness.")

    readiness = {
        "engineering_status": "complete",
        "prediction_validity": best_status,
        "best_model": best_model,
        "is_synthetic_demo": dataset["is_synthetic_demo"],
        "warnings": warnings,
        "display_note": (
            "Engineering complete. Prediction validity is unvalidated."
            if dataset["is_synthetic_demo"] or best_status == "unvalidated"
            else f"Engineering complete. Prediction validity: {best_status}."
        ),
    }
    created_at = _utc_now()
    evaluation_run_id = _stable_id(
        "evalrun", dataset_id, split, requested_models, created_at
    )
    config = {
        "metric_version": EVALUATION_METRIC_VERSION,
        "evaluation_migration": EVALUATION_MIGRATION_ID,
        "requested_models": requested_models,
        "segment_fields": requested_segments,
        "common_case_count": len(common_case_ids),
        "frozen_case_ids": [row["case_id"] for row in case_rows],
        "frozen_prediction_ids": [record["prediction_id"] for record in records],
        "deterministic": True,
        "random_seed": None,
    }
    metrics_payload = {
        "models": model_results,
        "best_model": best_model,
        "common_case_count": len(common_case_ids),
        "case_errors": case_errors[:20],
    }
    with connection:
        connection.execute(
            """
            INSERT INTO evaluation_runs (
                evaluation_run_id, dataset_id, split, requested_models_json,
                metrics_json, segment_metrics_json, readiness_json, case_count,
                prediction_count, config_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_run_id,
                dataset_id,
                split,
                _json_dump(requested_models),
                _json_dump(metrics_payload),
                _json_dump(segment_metrics),
                _json_dump(readiness),
                len(case_rows),
                len(records),
                _json_dump(config),
                created_at,
            ),
        )
    return get_evaluation_run(connection, evaluation_run_id)


def get_evaluation_run(
    connection: sqlite3.Connection, evaluation_run_id: str
) -> dict[str, Any] | None:
    init_evaluation_schema(connection)
    row = connection.execute(
        """
        SELECT r.*, d.name AS dataset_name, d.source_name,
               d.is_synthetic_demo, d.quality_json
        FROM evaluation_runs AS r
        JOIN evaluation_datasets AS d ON d.dataset_id = r.dataset_id
        WHERE r.evaluation_run_id = ?
        """,
        (evaluation_run_id,),
    ).fetchone()
    if row is None:
        return None
    metrics = json.loads(row["metrics_json"])
    return {
        "evaluation_run_id": row["evaluation_run_id"],
        "dataset_id": row["dataset_id"],
        "dataset_name": row["dataset_name"],
        "source_name": row["source_name"],
        "is_synthetic_demo": bool(row["is_synthetic_demo"]),
        "split": row["split"],
        "requested_models": json.loads(row["requested_models_json"]),
        "case_count": row["case_count"],
        "prediction_count": row["prediction_count"],
        "models": metrics["models"],
        "best_model": metrics["best_model"],
        "common_case_count": metrics["common_case_count"],
        "case_errors": metrics["case_errors"],
        "segment_metrics": json.loads(row["segment_metrics_json"]),
        "readiness": json.loads(row["readiness_json"]),
        "data_quality": json.loads(row["quality_json"]),
        "reproducibility": json.loads(row["config_json"]),
        "created_at": row["created_at"],
    }


def list_evaluation_runs(
    connection: sqlite3.Connection, dataset_id: str | None = None
) -> list[dict[str, Any]]:
    init_evaluation_schema(connection)
    if dataset_id:
        rows = connection.execute(
            """
            SELECT evaluation_run_id FROM evaluation_runs
            WHERE dataset_id = ? ORDER BY created_at DESC
            """,
            (dataset_id,),
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT evaluation_run_id FROM evaluation_runs ORDER BY created_at DESC"
        ).fetchall()
    return [
        result
        for row in rows
        if (result := get_evaluation_run(connection, row["evaluation_run_id"]))
        is not None
    ]


def evaluation_csv_template() -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "external_case_id",
            "simulation_id",
            "cohort_id",
            "cohort_name",
            "scenario",
            "actual_adoption_rate",
            "sample_size",
            "observed_start",
            "observed_end",
            "split",
            "source_confidence",
            "province",
            "city",
            "age_group",
            "gender",
            "income_band",
            "education_level",
            "urban_rural",
            "product_category",
            "rule_probability",
            "rule_model_version",
            "llm_probability",
            "llm_model_version",
            "hybrid_probability",
            "hybrid_model_version",
            "notes",
        ]
    )
    return output.getvalue()
