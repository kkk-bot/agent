import csv
import hashlib
import io
import json
import sqlite3
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation_harness import (
    get_evaluation_dataset,
    import_evaluation_dataset,
    init_evaluation_schema,
)


OBSERVED_VALIDATION_SCHEMA_VERSION = 13
OBSERVED_VALIDATION_MIGRATION_ID = "stage_13_observed_validation_v1"
UCI_BANK_ADAPTER_ID = "uci_bank_marketing_chronological_aggregate_v1"
UCI_BANK_SOURCE_URI = "https://archive.ics.uci.edu/dataset/222/bank"
UCI_BANK_DOWNLOAD_URI = (
    "https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
)
UCI_BANK_DOI = "10.24432/C5K306"
UCI_BANK_LICENSE = "CC BY 4.0"
UCI_BANK_LICENSE_URI = "https://creativecommons.org/licenses/by/4.0/"
UCI_BANK_ARCHIVE_SHA256 = (
    "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
)
UCI_BANK_PAYLOAD_SHA256 = (
    "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
)
UCI_BANK_OBSERVED_START = "2008-05-01"
UCI_BANK_OBSERVED_END = "2010-11-30"
UCI_BANK_EXPECTED_ROWS = 41_188
COFINFAD_ADAPTER_ID = "cofinfad_90_day_activity_v1"
COFINFAD_SOURCE_URI = "https://data.mendeley.com/datasets/mhb4zn3258/1"
COFINFAD_DOWNLOAD_URI = "https://huggingface.co/datasets/luisdavidtrejosrojas/cofinfad"
COFINFAD_DOI = "10.17632/mhb4zn3258.1"
COFINFAD_LICENSE = "CC BY 4.0 (publisher); ODC-By (download mirror)"
COFINFAD_LICENSE_URI = "https://creativecommons.org/licenses/by/4.0/"
COFINFAD_ARTIFACT_SHA256 = "7f06602368e414137749a9f8e32a016eb8ca1c47fc96f025c578c44a3b3c5b25"
COFINFAD_CUSTOMER_SHA256 = "bb3865b68c247caaa28821238c3d9fa9c745ca8837c42f89b5d7e310beb98c8d"
COFINFAD_TRANSACTION_SHA256 = "09fa21b8d74692cbfbf10ee58b55b00c874280a57aa926650e2fe55c60859ec6"
FINDEX_CHINA_SOURCE_ID = "world_bank_findex_2025_china_2024"
FINDEX_CHINA_ARTIFACT_SHA256 = "e8dca8f3898680d01f8346bd3472f14285c54e691fa389cf007a92fc25f40ccb"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def init_observed_validation_schema(connection: sqlite3.Connection) -> None:
    init_evaluation_schema(connection)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS observed_dataset_provenance (
            dataset_id TEXT PRIMARY KEY,
            adapter_id TEXT NOT NULL,
            source_doi TEXT NOT NULL,
            source_version TEXT NOT NULL,
            download_uri TEXT NOT NULL,
            license_id TEXT NOT NULL,
            license_uri TEXT NOT NULL,
            archive_sha256 TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            raw_record_count INTEGER NOT NULL,
            positive_record_count INTEGER NOT NULL,
            observation_start TEXT NOT NULL,
            observation_end TEXT NOT NULL,
            split_strategy TEXT NOT NULL,
            compatibility_status TEXT NOT NULL,
            compatibility_reasons_json TEXT NOT NULL,
            import_config_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (dataset_id) REFERENCES evaluation_datasets(dataset_id),
            UNIQUE (adapter_id, archive_sha256),
            CHECK (raw_record_count > 0),
            CHECK (positive_record_count >= 0),
            CHECK (compatibility_status IN (
                'product_compatible', 'external_benchmark_only', 'rejected'
            ))
        );

        CREATE INDEX IF NOT EXISTS idx_observed_provenance_compatibility
        ON observed_dataset_provenance(compatibility_status, created_at);

        CREATE TABLE IF NOT EXISTS observed_reference_sources (
            source_id TEXT PRIMARY KEY,
            source_name TEXT NOT NULL,
            source_doi TEXT NOT NULL,
            source_version TEXT NOT NULL,
            country TEXT NOT NULL,
            observation_year INTEGER NOT NULL,
            source_uri TEXT NOT NULL,
            download_uri TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            artifact_sha256 TEXT NOT NULL,
            usage_scope TEXT NOT NULL,
            automatic_calibration_allowed INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS observed_reference_metrics (
            source_id TEXT NOT NULL,
            metric_id TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            group_dimension TEXT NOT NULL,
            group_value TEXT NOT NULL,
            estimate REAL NOT NULL,
            PRIMARY KEY (source_id, metric_id, group_dimension, group_value),
            FOREIGN KEY (source_id) REFERENCES observed_reference_sources(source_id),
            CHECK (estimate >= 0 AND estimate <= 1)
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
            OBSERVED_VALIDATION_MIGRATION_ID,
            "Stage 13 - Observed Validation",
            _dump(
                {
                    "schema_version": OBSERVED_VALIDATION_SCHEMA_VERSION,
                    "tables": [
                        "observed_dataset_provenance",
                        "observed_reference_sources",
                        "observed_reference_metrics",
                    ],
                    "primary_reference": FINDEX_CHINA_SOURCE_ID,
                    "compatibility_gate": (
                        "external benchmarks cannot validate or calibrate a product "
                        "without matching geography, population, intervention and outcome"
                    ),
                }
            ),
            _now(),
        ),
    )
    current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if current_version < OBSERVED_VALIDATION_SCHEMA_VERSION:
        connection.execute(
            f"PRAGMA user_version = {OBSERVED_VALIDATION_SCHEMA_VERSION}"
        )
    connection.commit()


def _age_group(age: int) -> str:
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 45:
        return "35-44"
    if age < 60:
        return "45-59"
    if age < 65:
        return "60-64"
    return "65+"


def _read_uci_bank_archive(archive_path: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    archive = archive_path.read_bytes()
    archive_sha256 = _sha256(archive)
    if archive_sha256 != UCI_BANK_ARCHIVE_SHA256:
        raise ValueError(
            "UCI archive SHA-256 mismatch; refusing to import an unverified payload."
        )
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        nested = outer.read("bank-additional.zip")
    with zipfile.ZipFile(io.BytesIO(nested)) as inner:
        payload = inner.read("bank-additional/bank-additional-full.csv")
    payload_sha256 = _sha256(payload)
    if payload_sha256 != UCI_BANK_PAYLOAD_SHA256:
        raise ValueError(
            "UCI bank-additional-full.csv SHA-256 mismatch; import stopped."
        )
    text = payload.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text), delimiter=";"))
    required = {"age", "job", "contact", "month", "education", "y"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("UCI payload headers are missing required Bank Marketing fields.")
    if len(rows) != UCI_BANK_EXPECTED_ROWS:
        raise ValueError(
            f"Expected {UCI_BANK_EXPECTED_ROWS} UCI rows, found {len(rows)}."
        )
    if any(row.get("y") not in {"yes", "no"} for row in rows):
        raise ValueError("UCI target y contains an unsupported value.")
    return rows, {
        "archive_sha256": archive_sha256,
        "payload_sha256": payload_sha256,
        "raw_record_count": len(rows),
        "positive_record_count": sum(row["y"] == "yes" for row in rows),
    }


def build_uci_bank_evaluation_cases(
    archive_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, inspection = _read_uci_bank_archive(archive_path)
    train_end = int(len(rows) * 0.70)
    calibration_end = int(len(rows) * 0.85)
    aggregates: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"sample_size": 0, "positive": 0, "first_row": None, "last_row": None}
    )
    for row_index, row in enumerate(rows, start=1):
        zero_index = row_index - 1
        split = (
            "train"
            if zero_index < train_end
            else "calibration"
            if zero_index < calibration_end
            else "test"
        )
        age_group = _age_group(int(row["age"]))
        key = (split, age_group, row["job"], row["contact"])
        aggregate = aggregates[key]
        aggregate["sample_size"] += 1
        aggregate["positive"] += int(row["y"] == "yes")
        aggregate["first_row"] = aggregate["first_row"] or row_index
        aggregate["last_row"] = row_index

    scenario = (
        "A Portuguese bank contacted a client by telephone or cellular channel "
        "during its May 2008-November 2010 direct-marketing campaign and offered "
        "a term-deposit subscription. The observed outcome is whether the client subscribed."
    )
    cases = []
    for (split, age_group, occupation, contact_channel), values in sorted(
        aggregates.items()
    ):
        sample_size = int(values["sample_size"])
        cases.append(
            {
                "external_case_id": (
                    f"{split}:{age_group}:{occupation}:{contact_channel}"
                ),
                "cohort_name": (
                    f"Portugal bank clients · {age_group} · {occupation} · {contact_channel}"
                ),
                "cohort_filters": {
                    "external_dataset": "UCI Bank Marketing",
                    "country": "Portugal",
                    "age_group": age_group,
                    "occupation": occupation,
                    "contact_channel": contact_channel,
                },
                "scenario": scenario,
                "scenario_profile": {
                    "product_category": "bank_term_deposit",
                    "channel": contact_channel,
                    "intervention": "direct_marketing_contact",
                    "outcome": "term_deposit_subscription",
                    "domain_compatibility": "external_benchmark_only",
                },
                "actual_adoption_rate": values["positive"] / sample_size,
                "sample_size": sample_size,
                "observed_start": UCI_BANK_OBSERVED_START,
                "observed_end": UCI_BANK_OBSERVED_END,
                "split": split,
                "source_confidence": 0.75,
                "segments": {
                    "country": "Portugal",
                    "age_group": age_group,
                    "occupation": occupation,
                    "contact_channel": contact_channel,
                    "product_category": "bank_term_deposit",
                    "validation_domain": "external_bank_marketing",
                },
                "notes": (
                    "Aggregated from official chronological row order "
                    f"{values['first_row']}-{values['last_row']}. Exact per-row year "
                    "is not published; all cases retain the documented full observation window."
                ),
            }
        )
    inspection.update(
        {
            "aggregated_case_count": len(cases),
            "split_strategy": "chronological_row_order_70_15_15",
            "split_raw_record_counts": {
                "train": train_end,
                "calibration": calibration_end - train_end,
                "test": len(rows) - calibration_end,
            },
            "split_case_counts": {
                split: sum(case["split"] == split for case in cases)
                for split in ("train", "calibration", "test")
            },
            "overall_positive_rate": round(
                inspection["positive_record_count"] / len(rows), 6
            ),
        }
    )
    return cases, inspection


def _provenance_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "dataset_id": row["dataset_id"],
        "adapter_id": row["adapter_id"],
        "source_doi": row["source_doi"],
        "source_version": row["source_version"],
        "download_uri": row["download_uri"],
        "license_id": row["license_id"],
        "license_uri": row["license_uri"],
        "archive_sha256": row["archive_sha256"],
        "payload_sha256": row["payload_sha256"],
        "raw_record_count": row["raw_record_count"],
        "positive_record_count": row["positive_record_count"],
        "observation_start": row["observation_start"],
        "observation_end": row["observation_end"],
        "split_strategy": row["split_strategy"],
        "compatibility_status": row["compatibility_status"],
        "compatibility_reasons": json.loads(row["compatibility_reasons_json"]),
        "import_config": json.loads(row["import_config_json"]),
        "created_at": row["created_at"],
    }


def get_observed_dataset_provenance(
    connection: sqlite3.Connection, dataset_id: str
) -> dict[str, Any] | None:
    init_observed_validation_schema(connection)
    row = connection.execute(
        "SELECT * FROM observed_dataset_provenance WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()
    return _provenance_from_row(row) if row else None


def list_observed_dataset_provenance(
    connection: sqlite3.Connection,
) -> list[dict[str, Any]]:
    init_observed_validation_schema(connection)
    rows = connection.execute(
        "SELECT * FROM observed_dataset_provenance ORDER BY created_at DESC"
    ).fetchall()
    return [_provenance_from_row(row) for row in rows]


def import_uci_bank_marketing(
    connection: sqlite3.Connection,
    archive_path: Path,
) -> dict[str, Any]:
    init_observed_validation_schema(connection)
    cases, inspection = build_uci_bank_evaluation_cases(archive_path)
    existing = connection.execute(
        """
        SELECT dataset_id FROM observed_dataset_provenance
        WHERE adapter_id = ? AND archive_sha256 = ?
        """,
        (UCI_BANK_ADAPTER_ID, inspection["archive_sha256"]),
    ).fetchone()
    if existing:
        dataset = get_evaluation_dataset(
            connection, existing["dataset_id"], include_cases=False
        )
        return {
            "dataset": dataset,
            "provenance": get_observed_dataset_provenance(
                connection, existing["dataset_id"]
            ),
            "reused": True,
        }

    compatibility_reasons = [
        "Observed geography is Portugal, while the active synthetic population is China.",
        "Observed product is a bank term deposit, not the current AI finance assistant.",
        "Observed intervention is telephone/cellular direct marketing.",
        "Per-row year is withheld; the adapter uses documented chronological order and a coarse full window.",
    ]
    metadata = {
        "adapter_id": UCI_BANK_ADAPTER_ID,
        "source_doi": UCI_BANK_DOI,
        "citation": (
            "Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C5K306"
        ),
        "compatibility_status": "external_benchmark_only",
        "compatibility_reasons": compatibility_reasons,
        "automatic_calibration_allowed": False,
        "inspection": inspection,
    }
    dataset = import_evaluation_dataset(
        connection,
        name="UCI Bank Marketing · chronological observed pilot",
        description=(
            "Official observed Portuguese bank telemarketing outcomes, aggregated "
            "for a chronological engineering-validation pilot. Cross-domain only."
        ),
        source_name="UCI Machine Learning Repository",
        source_uri=UCI_BANK_SOURCE_URI,
        license_text=f"{UCI_BANK_LICENSE} ({UCI_BANK_LICENSE_URI})",
        is_synthetic_demo=False,
        default_split="test",
        default_source_confidence=0.75,
        content=None,
        file_name="uci-bank-marketing-observed-cases.json",
        records=cases,
        metadata=metadata,
    )
    created_at = _now()
    connection.execute(
        """
        INSERT INTO observed_dataset_provenance (
            dataset_id, adapter_id, source_doi, source_version, download_uri,
            license_id, license_uri, archive_sha256, payload_sha256,
            raw_record_count, positive_record_count, observation_start,
            observation_end, split_strategy, compatibility_status,
            compatibility_reasons_json, import_config_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset["dataset_id"],
            UCI_BANK_ADAPTER_ID,
            UCI_BANK_DOI,
            "UCI dataset 222; downloaded 2026-08-23",
            UCI_BANK_DOWNLOAD_URI,
            UCI_BANK_LICENSE,
            UCI_BANK_LICENSE_URI,
            inspection["archive_sha256"],
            inspection["payload_sha256"],
            inspection["raw_record_count"],
            inspection["positive_record_count"],
            UCI_BANK_OBSERVED_START,
            UCI_BANK_OBSERVED_END,
            inspection["split_strategy"],
            "external_benchmark_only",
            _dump(compatibility_reasons),
            _dump(inspection),
            created_at,
        ),
    )
    connection.commit()
    return {
        "dataset": get_evaluation_dataset(
            connection, dataset["dataset_id"], include_cases=False
        ),
        "provenance": get_observed_dataset_provenance(
            connection, dataset["dataset_id"]
        ),
        "reused": False,
    }


def _read_json_artifact(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    payload_bytes = path.read_bytes()
    artifact_sha256 = _sha256(payload_bytes)
    if artifact_sha256 != expected_sha256:
        raise ValueError("Observed-data artifact SHA-256 mismatch; import stopped.")
    payload = json.loads(payload_bytes)
    if not isinstance(payload, dict):
        raise ValueError("Observed-data artifact must be a JSON object.")
    return payload, artifact_sha256


def import_cofinfad_90_day_activity(
    connection: sqlite3.Connection, artifact_path: Path
) -> dict[str, Any]:
    init_observed_validation_schema(connection)
    payload, artifact_sha256 = _read_json_artifact(
        artifact_path, COFINFAD_ARTIFACT_SHA256
    )
    manifest = payload.get("manifest", {})
    records = payload.get("records", [])
    if (
        manifest.get("adapter_id") != COFINFAD_ADAPTER_ID
        or manifest.get("customer_file_sha256") != COFINFAD_CUSTOMER_SHA256
        or manifest.get("transaction_file_sha256") != COFINFAD_TRANSACTION_SHA256
        or manifest.get("raw_customer_count") != 48_723
        or manifest.get("raw_transaction_count") != 3_159_157
        or manifest.get("publisher_license") != "CC BY 4.0"
        or manifest.get("download_mirror_license") != "ODC-By"
        or manifest.get("source_churn_probability_used") is not False
        or len(records) != manifest.get("aggregated_case_count")
    ):
        raise ValueError("COFINFAD artifact manifest failed integrity checks.")
    source_bundle_sha256 = _sha256(
        f"{COFINFAD_CUSTOMER_SHA256}:{COFINFAD_TRANSACTION_SHA256}".encode()
    )
    existing = connection.execute(
        """SELECT dataset_id FROM observed_dataset_provenance
           WHERE adapter_id = ? AND archive_sha256 = ?""",
        (COFINFAD_ADAPTER_ID, source_bundle_sha256),
    ).fetchone()
    if existing:
        dataset_id = existing["dataset_id"]
        return {
            "dataset": get_evaluation_dataset(connection, dataset_id, include_cases=False),
            "provenance": get_observed_dataset_provenance(connection, dataset_id),
            "reused": True,
        }

    compatibility_reasons = [
        "Observed geography is Colombia, while the active synthetic population is China.",
        "Observed service is general fintech, not the current AI finance assistant.",
        "The outcome is a derived transaction-activity proxy, not confirmed account churn.",
        "Publisher-reported observational data may not represent the target product population.",
    ]
    metadata = {
        "adapter_id": COFINFAD_ADAPTER_ID,
        "source_doi": COFINFAD_DOI,
        "compatibility_status": "external_benchmark_only",
        "compatibility_reasons": compatibility_reasons,
        "automatic_calibration_allowed": False,
        "outcome_type": "90_day_transaction_activity_proxy",
        "inspection": manifest,
    }
    dataset = import_evaluation_dataset(
        connection,
        name="COFINFAD · 90-day observed transaction activity",
        description=(
            "Publisher-reported Colombian fintech transactions aggregated into a "
            "61-90 day activity outcome. External engineering benchmark only."
        ),
        source_name="COFINFAD · Mendeley Data",
        source_uri=COFINFAD_SOURCE_URI,
        license_text=f"{COFINFAD_LICENSE} ({COFINFAD_LICENSE_URI})",
        is_synthetic_demo=False,
        default_split="test",
        default_source_confidence=0.8,
        content=None,
        file_name=artifact_path.name,
        records=records,
        metadata=metadata,
    )
    connection.execute(
        """
        INSERT INTO observed_dataset_provenance (
            dataset_id, adapter_id, source_doi, source_version, download_uri,
            license_id, license_uri, archive_sha256, payload_sha256,
            raw_record_count, positive_record_count, observation_start,
            observation_end, split_strategy, compatibility_status,
            compatibility_reasons_json, import_config_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset["dataset_id"], COFINFAD_ADAPTER_ID, COFINFAD_DOI,
            "Mendeley Data version 1; published 2025-06-06",
            COFINFAD_DOWNLOAD_URI, COFINFAD_LICENSE, COFINFAD_LICENSE_URI,
            source_bundle_sha256, artifact_sha256,
            manifest["raw_customer_count"], manifest["retained_customer_count"],
            manifest["source_period"][0], manifest["source_period"][1],
            manifest["split_strategy"], "external_benchmark_only",
            _dump(compatibility_reasons), _dump(manifest), _now(),
        ),
    )
    connection.commit()
    return {
        "dataset": get_evaluation_dataset(
            connection, dataset["dataset_id"], include_cases=False
        ),
        "provenance": get_observed_dataset_provenance(
            connection, dataset["dataset_id"]
        ),
        "reused": False,
    }


def import_findex_china_reference(
    connection: sqlite3.Connection, artifact_path: Path
) -> dict[str, Any]:
    init_observed_validation_schema(connection)
    payload, artifact_sha256 = _read_json_artifact(
        artifact_path, FINDEX_CHINA_ARTIFACT_SHA256
    )
    manifest = payload.get("manifest", {})
    estimates = payload.get("estimates", [])
    if (
        manifest.get("source_id") != FINDEX_CHINA_SOURCE_ID
        or manifest.get("country") != "China"
        or manifest.get("survey_year") != 2024
        or manifest.get("evaluation_case_eligible") is not False
        or manifest.get("automatic_calibration_allowed") is not False
        or len(estimates) != manifest.get("estimate_count")
    ):
        raise ValueError("Global Findex China artifact failed integrity checks.")
    reused = connection.execute(
        "SELECT 1 FROM observed_reference_sources WHERE source_id = ?",
        (FINDEX_CHINA_SOURCE_ID,),
    ).fetchone() is not None
    if not reused:
        connection.execute(
            """
            INSERT INTO observed_reference_sources (
                source_id, source_name, source_doi, source_version, country,
                observation_year, source_uri, download_uri, source_sha256,
                artifact_sha256, usage_scope, automatic_calibration_allowed,
                metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                FINDEX_CHINA_SOURCE_ID, manifest["source_name"], manifest["doi"],
                manifest["catalog_version"], manifest["country"],
                manifest["survey_year"], manifest["catalog_uri"],
                manifest["download_uri"], manifest["source_sha256"],
                artifact_sha256, manifest["usage_scope"], 0,
                _dump(manifest), _now(),
            ),
        )
        connection.executemany(
            """
            INSERT INTO observed_reference_metrics (
                source_id, metric_id, metric_name, group_dimension,
                group_value, estimate
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    FINDEX_CHINA_SOURCE_ID, item["metric_id"], item["metric_name"],
                    item["group_dimension"], item["group_value"], item["estimate"],
                )
                for item in estimates
            ],
        )
        connection.commit()
    return get_observed_reference_source(connection, FINDEX_CHINA_SOURCE_ID) | {
        "reused": reused
    }


def get_observed_reference_source(
    connection: sqlite3.Connection, source_id: str
) -> dict[str, Any]:
    init_observed_validation_schema(connection)
    row = connection.execute(
        "SELECT * FROM observed_reference_sources WHERE source_id = ?", (source_id,)
    ).fetchone()
    if row is None:
        raise KeyError(source_id)
    metrics = connection.execute(
        """SELECT metric_id, metric_name, group_dimension, group_value, estimate
           FROM observed_reference_metrics WHERE source_id = ?
           ORDER BY metric_id, group_dimension, group_value""",
        (source_id,),
    ).fetchall()
    return {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "source_doi": row["source_doi"],
        "source_version": row["source_version"],
        "country": row["country"],
        "observation_year": row["observation_year"],
        "source_uri": row["source_uri"],
        "download_uri": row["download_uri"],
        "source_sha256": row["source_sha256"],
        "artifact_sha256": row["artifact_sha256"],
        "usage_scope": row["usage_scope"],
        "automatic_calibration_allowed": bool(row["automatic_calibration_allowed"]),
        "metadata": json.loads(row["metadata_json"]),
        "metrics": [dict(item) for item in metrics],
        "created_at": row["created_at"],
    }


def list_observed_reference_sources(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    init_observed_validation_schema(connection)
    source_ids = connection.execute(
        "SELECT source_id FROM observed_reference_sources ORDER BY created_at DESC"
    ).fetchall()
    return [get_observed_reference_source(connection, row["source_id"]) for row in source_ids]
