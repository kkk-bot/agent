import csv
import hashlib
import io
import json
import math
import sqlite3
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse


MARKET_MIGRATION_ID = "stage_3_market_data_v1"
MARKET_SCHEMA_VERSION = 3
MARKET_CONTEXT_VERSION = "market_context_v1"
WORLD_BANK_SOURCE_ID = "source_world_bank_wdi"
WORLD_BANK_API_BASE = "https://api.worldbank.org/v2"
WORLD_BANK_DATA360_API_BASE = "https://data360api.worldbank.org"
MAX_IMPORT_BYTES = 10 * 1024 * 1024
MAX_IMPORT_RECORDS = 10_000
PRODUCT_CATEGORIES = {
    "ai_learning",
    "ai_productivity",
    "consumer_subscription",
    "ecommerce",
    "social_community",
    "financial_service",
    "health_service",
    "generic",
}

WORLD_BANK_INDICATORS = {
    "wdi_gdp_growth": {
        "external_code": "NY.GDP.MKTP.KD.ZG",
        "name": "GDP growth (annual %)",
        "description": "Annual percentage growth rate of GDP at market prices.",
        "unit": "percent",
        "value_type": "rate",
        "lower_bound": -30.0,
        "upper_bound": 50.0,
        "max_age_days": 730,
        "signal": "economic_growth",
    },
    "wdi_inflation": {
        "external_code": "FP.CPI.TOTL.ZG",
        "name": "Inflation, consumer prices (annual %)",
        "description": "Annual percentage change in the consumer price index.",
        "unit": "percent",
        "value_type": "rate",
        "lower_bound": -20.0,
        "upper_bound": 200.0,
        "max_age_days": 730,
        "signal": "inflation_pressure",
    },
    "wdi_unemployment": {
        "external_code": "SL.UEM.TOTL.ZS",
        "name": "Unemployment, total (% of labor force)",
        "description": "Share of the labor force that is without work but available for employment.",
        "unit": "percent",
        "value_type": "rate",
        "lower_bound": 0.0,
        "upper_bound": 100.0,
        "max_age_days": 730,
        "signal": "labor_market_pressure",
    },
    "wdi_household_consumption_growth": {
        "external_code": "NE.CON.PRVT.KD.ZG",
        "name": "Household final consumption expenditure growth (annual %)",
        "description": "Annual percentage growth of household final consumption expenditure.",
        "unit": "percent",
        "value_type": "rate",
        "lower_bound": -50.0,
        "upper_bound": 100.0,
        "max_age_days": 730,
        "signal": "consumer_demand_growth",
    },
}


class MarketDataValidationError(ValueError):
    def __init__(self, errors: list[dict[str, Any]] | list[str]):
        normalized = [
            item if isinstance(item, dict) else {"message": str(item)} for item in errors
        ]
        super().__init__("; ".join(str(item.get("message", item)) for item in normalized))
        self.errors = normalized


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _stable_id(prefix: str, *parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _ensure_column(
    connection: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    if column not in _table_columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_market_data_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS market_data_sources (
            source_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            provider TEXT NOT NULL,
            source_type TEXT NOT NULL,
            base_uri TEXT NOT NULL,
            license_name TEXT NOT NULL,
            license_uri TEXT NOT NULL,
            commercial_use_status TEXT NOT NULL,
            attribution TEXT NOT NULL,
            geography_coverage TEXT NOT NULL,
            update_frequency TEXT NOT NULL,
            status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            CHECK (source_type IN ('api', 'file', 'manual')),
            CHECK (commercial_use_status IN ('allowed', 'review_required', 'prohibited')),
            CHECK (status IN ('active', 'inactive'))
        );

        CREATE TABLE IF NOT EXISTS market_indicators (
            indicator_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            external_code TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            unit TEXT NOT NULL,
            value_type TEXT NOT NULL,
            lower_bound REAL,
            upper_bound REAL,
            max_age_days INTEGER NOT NULL,
            use_in_simulation INTEGER NOT NULL DEFAULT 1,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (source_id, external_code),
            FOREIGN KEY (source_id) REFERENCES market_data_sources(source_id),
            CHECK (max_age_days > 0),
            CHECK (use_in_simulation IN (0, 1))
        );

        CREATE TABLE IF NOT EXISTS market_import_batches (
            batch_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            import_mode TEXT NOT NULL,
            file_name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            status TEXT NOT NULL,
            record_count INTEGER NOT NULL,
            inserted_count INTEGER NOT NULL,
            duplicate_count INTEGER NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES market_data_sources(source_id),
            CHECK (status IN ('completed'))
        );

        CREATE TABLE IF NOT EXISTS market_snapshots (
            snapshot_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            indicator_id TEXT NOT NULL,
            country TEXT NOT NULL,
            province TEXT,
            city TEXT,
            product_category TEXT,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT NOT NULL,
            source_updated_at TEXT,
            retrieved_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            confidence REAL NOT NULL,
            quality_flags_json TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            batch_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES market_data_sources(source_id),
            FOREIGN KEY (indicator_id) REFERENCES market_indicators(indicator_id),
            FOREIGN KEY (batch_id) REFERENCES market_import_batches(batch_id),
            CHECK (confidence >= 0 AND confidence <= 1),
            CHECK (period_start <= period_end)
        );

        CREATE TABLE IF NOT EXISTS market_contexts (
            market_context_id TEXT PRIMARY KEY,
            scenario_id TEXT,
            scenario_version_id TEXT,
            cohort_id TEXT,
            as_of_date TEXT NOT NULL,
            country TEXT NOT NULL,
            province TEXT,
            city TEXT,
            product_category TEXT NOT NULL,
            snapshot_ids_json TEXT NOT NULL,
            context_json TEXT NOT NULL,
            coverage REAL NOT NULL,
            confidence REAL NOT NULL,
            freshness_status TEXT NOT NULL,
            resolver_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            CHECK (coverage >= 0 AND coverage <= 1),
            CHECK (confidence >= 0 AND confidence <= 1),
            CHECK (freshness_status IN ('fresh', 'mixed', 'stale', 'unavailable'))
        );

        CREATE INDEX IF NOT EXISTS idx_market_sources_status
            ON market_data_sources(status, provider);
        CREATE INDEX IF NOT EXISTS idx_market_indicators_source
            ON market_indicators(source_id, use_in_simulation);
        CREATE INDEX IF NOT EXISTS idx_market_snapshots_lookup
            ON market_snapshots(indicator_id, country, province, city, product_category, period_end);
        CREATE INDEX IF NOT EXISTS idx_market_snapshots_batch
            ON market_snapshots(batch_id);
        CREATE INDEX IF NOT EXISTS idx_market_contexts_scenario
            ON market_contexts(scenario_id, scenario_version_id, as_of_date);
        CREATE INDEX IF NOT EXISTS idx_market_contexts_cohort
            ON market_contexts(cohort_id, created_at);
        """
    )
    if "simulation_runs" in _table_names(connection):
        _ensure_column(connection, "simulation_runs", "market_context_id", "TEXT")
    seed_market_catalog(connection)
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            MARKET_MIGRATION_ID,
            "Stage 3 - Real Market Data Interface",
            _json_dump(
                {
                    "schema_version": MARKET_SCHEMA_VERSION,
                    "context_version": MARKET_CONTEXT_VERSION,
                    "tables": [
                        "market_data_sources",
                        "market_indicators",
                        "market_import_batches",
                        "market_snapshots",
                        "market_contexts",
                    ],
                }
            ),
            _now(),
        ),
    )
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version < MARKET_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {MARKET_SCHEMA_VERSION}")
    connection.commit()


def seed_market_catalog(connection: sqlite3.Connection) -> None:
    timestamp = _now()
    connection.execute(
        """
        INSERT OR IGNORE INTO market_data_sources (
            source_id, name, provider, source_type, base_uri, license_name,
            license_uri, commercial_use_status, attribution, geography_coverage,
            update_frequency, status, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            WORLD_BANK_SOURCE_ID,
            "World Development Indicators",
            "World Bank",
            "api",
            WORLD_BANK_DATA360_API_BASE,
            "CC BY 4.0 (default World Bank open-data license; indicator exceptions must be reviewed)",
            "https://datacatalog.worldbank.org/public-licenses",
            "allowed",
            "World Bank, World Development Indicators",
            "country",
            "source-dependent",
            "active",
            _json_dump(
                {
                    "api_documentation": "https://data360.worldbank.org/en/api",
                    "legacy_api_documentation": "https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures",
                    "authentication": "none",
                    "adapter": "world_bank_data360_wdi_v1",
                    "license_note": "Check indicator metadata for third-party exceptions before redistribution.",
                }
            ),
            timestamp,
            timestamp,
        ),
    )
    source_metadata = _json_dump(
        {
            "api_documentation": "https://data360.worldbank.org/en/api",
            "legacy_api_documentation": "https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures",
            "authentication": "none",
            "adapter": "world_bank_data360_wdi_v1",
            "license_note": "Check indicator metadata for third-party exceptions before redistribution.",
        }
    )
    connection.execute(
        """
        UPDATE market_data_sources
        SET base_uri = ?, metadata_json = ?,
            commercial_use_status = 'review_required', updated_at = ?
        WHERE source_id = ?
          AND (
              base_uri != ? OR metadata_json != ?
              OR commercial_use_status != 'review_required'
          )
        """,
        (
            WORLD_BANK_DATA360_API_BASE,
            source_metadata,
            timestamp,
            WORLD_BANK_SOURCE_ID,
            WORLD_BANK_DATA360_API_BASE,
            source_metadata,
        ),
    )
    for indicator_id, indicator in WORLD_BANK_INDICATORS.items():
        connection.execute(
            """
            INSERT OR IGNORE INTO market_indicators (
                indicator_id, source_id, external_code, name, description, unit,
                value_type, lower_bound, upper_bound, max_age_days,
                use_in_simulation, metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                indicator_id,
                WORLD_BANK_SOURCE_ID,
                indicator["external_code"],
                indicator["name"],
                indicator["description"],
                indicator["unit"],
                indicator["value_type"],
                indicator["lower_bound"],
                indicator["upper_bound"],
                indicator["max_age_days"],
                _json_dump({"signal": indicator["signal"], "country_code": "CHN"}),
                timestamp,
                timestamp,
            ),
        )


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def _source_record(row: sqlite3.Row) -> dict[str, Any]:
    value = _row_dict(row)
    value["metadata"] = json.loads(value.pop("metadata_json"))
    return value


def _indicator_record(row: sqlite3.Row) -> dict[str, Any]:
    value = _row_dict(row)
    value["metadata"] = json.loads(value.pop("metadata_json"))
    value["use_in_simulation"] = bool(value["use_in_simulation"])
    return value


def _snapshot_record(row: sqlite3.Row) -> dict[str, Any]:
    value = _row_dict(row)
    value["quality_flags"] = json.loads(value.pop("quality_flags_json"))
    value["raw"] = json.loads(value.pop("raw_json"))
    return value


def list_market_sources(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM market_data_sources ORDER BY provider, name"
    ).fetchall()
    result = []
    for row in rows:
        source = _source_record(row)
        counts = connection.execute(
            """
            SELECT COUNT(DISTINCT indicator_id) AS indicator_count,
                   COUNT(*) AS snapshot_count,
                   MAX(period_end) AS latest_period,
                   MAX(retrieved_at) AS last_retrieved_at
            FROM market_snapshots WHERE source_id = ?
            """,
            (source["source_id"],),
        ).fetchone()
        source.update(_row_dict(counts))
        result.append(source)
    return result


def get_market_source(
    connection: sqlite3.Connection, source_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM market_data_sources WHERE source_id = ?", (source_id,)
    ).fetchone()
    return _source_record(row) if row else None


def list_market_indicators(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM market_indicators ORDER BY source_id, name"
    ).fetchall()
    return [_indicator_record(row) for row in rows]


def create_market_indicator(
    connection: sqlite3.Connection,
    *,
    source_id: str,
    external_code: str,
    name: str,
    description: str,
    unit: str,
    value_type: str,
    lower_bound: float | None,
    upper_bound: float | None,
    max_age_days: int,
    use_in_simulation: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = get_market_source(connection, source_id)
    errors = []
    if source is None or source["status"] != "active":
        errors.append({"field": "source_id", "message": "active source is required"})
    clean = {
        "external_code": external_code.strip(),
        "name": name.strip(),
        "description": description.strip(),
        "unit": unit.strip(),
        "value_type": value_type.strip(),
    }
    for field, value in clean.items():
        if not value:
            errors.append({"field": field, "message": f"{field} is required"})
    if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
        errors.append({"field": "lower_bound", "message": "lower_bound cannot exceed upper_bound"})
    if max_age_days <= 0 or max_age_days > 3650:
        errors.append({"field": "max_age_days", "message": "max_age_days must be between 1 and 3650"})
    if errors:
        raise MarketDataValidationError(errors)
    indicator_id = _stable_id("market_indicator", source_id, clean["external_code"])
    timestamp = _now()
    try:
        connection.execute(
            """
            INSERT INTO market_indicators (
                indicator_id, source_id, external_code, name, description, unit,
                value_type, lower_bound, upper_bound, max_age_days,
                use_in_simulation, metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                indicator_id,
                source_id,
                clean["external_code"],
                clean["name"],
                clean["description"],
                clean["unit"],
                clean["value_type"],
                lower_bound,
                upper_bound,
                max_age_days,
                1 if use_in_simulation else 0,
                _json_dump(metadata or {}),
                timestamp,
                timestamp,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise MarketDataValidationError(["indicator already exists for this source"] ) from exc
    connection.commit()
    row = connection.execute(
        "SELECT * FROM market_indicators WHERE indicator_id = ?", (indicator_id,)
    ).fetchone()
    return _indicator_record(row)


def create_market_source(
    connection: sqlite3.Connection,
    *,
    name: str,
    provider: str,
    source_type: str,
    base_uri: str,
    license_name: str,
    license_uri: str,
    commercial_use_status: str,
    attribution: str,
    geography_coverage: str,
    update_frequency: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors = []
    values = {
        "name": name.strip(),
        "provider": provider.strip(),
        "base_uri": base_uri.strip(),
        "license_name": license_name.strip(),
        "license_uri": license_uri.strip(),
        "attribution": attribution.strip(),
        "geography_coverage": geography_coverage.strip(),
        "update_frequency": update_frequency.strip(),
    }
    for field, value in values.items():
        if not value:
            errors.append({"field": field, "message": f"{field} is required"})
    if source_type not in {"api", "file", "manual"}:
        errors.append({"field": "source_type", "message": "unsupported source_type"})
    if commercial_use_status not in {"allowed", "review_required", "prohibited"}:
        errors.append(
            {"field": "commercial_use_status", "message": "unsupported commercial use status"}
        )
    for field in ("base_uri", "license_uri"):
        uri = values[field]
        if uri and urlparse(uri).scheme not in {"http", "https"}:
            errors.append({"field": field, "message": f"{field} must be an HTTP(S) URL"})
    if errors:
        raise MarketDataValidationError(errors)
    timestamp = _now()
    source_id = _stable_id("market_source", values["provider"], values["name"])
    connection.execute(
        """
        INSERT INTO market_data_sources (
            source_id, name, provider, source_type, base_uri, license_name,
            license_uri, commercial_use_status, attribution, geography_coverage,
            update_frequency, status, metadata_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
        """,
        (
            source_id,
            values["name"],
            values["provider"],
            source_type,
            values["base_uri"],
            values["license_name"],
            values["license_uri"],
            commercial_use_status,
            values["attribution"],
            values["geography_coverage"],
            values["update_frequency"],
            _json_dump(metadata or {}),
            timestamp,
            timestamp,
        ),
    )
    connection.commit()
    return get_market_source(connection, source_id) or {}


def _parse_iso_date(value: Any, field: str, row_number: int) -> date:
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError):
        raise MarketDataValidationError(
            [{"row": row_number, "field": field, "message": f"{field} must be YYYY-MM-DD"}]
        )


def _parse_optional_iso_date(value: Any, field: str, row_number: int) -> str | None:
    if value in (None, ""):
        return None
    return _parse_iso_date(value, field, row_number).isoformat()


def parse_market_file(
    *, file_name: str, content: str | None, records: list[dict[str, Any]] | None
) -> tuple[list[dict[str, Any]], str]:
    if records is not None:
        parsed = records
        raw_for_checksum = _json_dump(records)
    else:
        raw_for_checksum = str(content or "")
        if len(raw_for_checksum.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise MarketDataValidationError(["market data file must be 10MB or smaller"])
        suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
        try:
            if suffix == "csv":
                parsed = [dict(row) for row in csv.DictReader(io.StringIO(raw_for_checksum))]
            elif suffix == "json":
                payload = json.loads(raw_for_checksum)
                parsed = payload.get("records") if isinstance(payload, dict) else payload
            else:
                raise MarketDataValidationError(["file must be CSV or JSON"])
        except (csv.Error, json.JSONDecodeError) as exc:
            raise MarketDataValidationError([f"could not parse market data file: {exc}"]) from exc
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise MarketDataValidationError(["market data payload must be a list of objects"])
    if not parsed:
        raise MarketDataValidationError(["market data payload is empty"])
    if len(parsed) > MAX_IMPORT_RECORDS:
        raise MarketDataValidationError(
            [f"market data import supports at most {MAX_IMPORT_RECORDS:,} records"]
        )
    return parsed, hashlib.sha256(raw_for_checksum.encode("utf-8")).hexdigest()


def _indicator_lookup(connection: sqlite3.Connection) -> tuple[dict[str, sqlite3.Row], dict[str, sqlite3.Row]]:
    rows = connection.execute("SELECT * FROM market_indicators").fetchall()
    return (
        {row["indicator_id"]: row for row in rows},
        {row["external_code"]: row for row in rows},
    )


def normalize_market_records(
    connection: sqlite3.Connection,
    source_id: str,
    records: list[dict[str, Any]],
    *,
    retrieved_at: str | None = None,
) -> list[dict[str, Any]]:
    source = get_market_source(connection, source_id)
    if source is None or source["status"] != "active":
        raise MarketDataValidationError(["market data source does not exist or is inactive"])
    if source["commercial_use_status"] == "prohibited":
        raise MarketDataValidationError(["source is prohibited for this product"])
    by_id, by_code = _indicator_lookup(connection)
    normalized: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    retrieved = retrieved_at or _now()
    for row_number, record in enumerate(records, start=2):
        indicator = by_id.get(str(record.get("indicator_id") or "").strip())
        if indicator is None:
            indicator = by_code.get(
                str(record.get("external_code") or record.get("indicator_code") or "").strip()
            )
        if indicator is None or indicator["source_id"] != source_id:
            errors.append(
                {"row": row_number, "field": "indicator_id", "message": "unknown indicator for source"}
            )
            continue
        try:
            value = float(record.get("value"))
        except (TypeError, ValueError):
            errors.append({"row": row_number, "field": "value", "message": "value must be numeric"})
            continue
        if not math.isfinite(value):
            errors.append({"row": row_number, "field": "value", "message": "value must be finite"})
            continue
        if indicator["lower_bound"] is not None and value < indicator["lower_bound"]:
            errors.append(
                {"row": row_number, "field": "value", "message": f"value is below {indicator['lower_bound']}"}
            )
        if indicator["upper_bound"] is not None and value > indicator["upper_bound"]:
            errors.append(
                {"row": row_number, "field": "value", "message": f"value is above {indicator['upper_bound']}"}
            )
        country = str(record.get("country") or "").strip()
        if not country:
            errors.append({"row": row_number, "field": "country", "message": "country is required"})
        try:
            period_start = _parse_iso_date(record.get("period_start"), "period_start", row_number)
            period_end = _parse_iso_date(record.get("period_end"), "period_end", row_number)
        except MarketDataValidationError as exc:
            errors.extend(exc.errors)
            continue
        if period_start > period_end:
            errors.append(
                {"row": row_number, "field": "period_end", "message": "period_end cannot precede period_start"}
            )
        unit = str(record.get("unit") or indicator["unit"]).strip()
        if unit != indicator["unit"]:
            errors.append(
                {"row": row_number, "field": "unit", "message": f"unit must be {indicator['unit']}"}
            )
        try:
            confidence = float(record.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = -1.0
        if not 0 <= confidence <= 1:
            errors.append(
                {"row": row_number, "field": "confidence", "message": "confidence must be between 0 and 1"}
            )
        product_category = str(record.get("product_category") or "").strip() or None
        if product_category and product_category not in PRODUCT_CATEGORIES:
            errors.append(
                {"row": row_number, "field": "product_category", "message": "unsupported product category"}
            )
        source_uri = str(record.get("source_uri") or source["base_uri"]).strip()
        if urlparse(source_uri).scheme not in {"http", "https"}:
            errors.append(
                {"row": row_number, "field": "source_uri", "message": "source_uri must be HTTP(S)"}
            )
        source_updated_at = None
        try:
            source_updated_at = _parse_optional_iso_date(
                record.get("source_updated_at"), "source_updated_at", row_number
            )
        except MarketDataValidationError as exc:
            errors.extend(exc.errors)
        expires_at = (period_end + timedelta(days=int(indicator["max_age_days"]))).isoformat()
        quality_flags = list(record.get("quality_flags") or [])
        if source_updated_at is None:
            quality_flags.append("source_update_date_missing")
        if not record.get("province"):
            quality_flags.append("country_level_only")
        normalized.append(
            {
                "source_id": source_id,
                "indicator_id": indicator["indicator_id"],
                "country": country,
                "province": str(record.get("province") or "").strip() or None,
                "city": str(record.get("city") or "").strip() or None,
                "product_category": product_category,
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
                "value": round(value, 8),
                "unit": unit,
                "source_updated_at": source_updated_at,
                "retrieved_at": retrieved,
                "expires_at": expires_at,
                "confidence": round(confidence, 4),
                "quality_flags": sorted(set(str(item) for item in quality_flags if str(item))),
                "source_uri": source_uri,
                "raw": record.get("raw") if isinstance(record.get("raw"), dict) else record,
            }
        )
    if errors:
        raise MarketDataValidationError(errors)
    return normalized


def import_market_snapshots(
    connection: sqlite3.Connection,
    *,
    source_id: str,
    file_name: str,
    content: str | None = None,
    records: list[dict[str, Any]] | None = None,
    import_mode: str = "file",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed, checksum = parse_market_file(file_name=file_name, content=content, records=records)
    timestamp = _now()
    normalized = normalize_market_records(
        connection, source_id, parsed, retrieved_at=timestamp
    )
    batch_id = _stable_id("market_batch", source_id, checksum, timestamp)
    connection.execute(
        """
        INSERT INTO market_import_batches (
            batch_id, source_id, import_mode, file_name, checksum, status,
            record_count, inserted_count, duplicate_count, metadata_json,
            created_at, completed_at
        ) VALUES (?, ?, ?, ?, ?, 'completed', ?, 0, 0, ?, ?, ?)
        """,
        (
            batch_id,
            source_id,
            import_mode,
            file_name,
            checksum,
            len(normalized),
            _json_dump(metadata or {}),
            timestamp,
            timestamp,
        ),
    )
    inserted = 0
    duplicates = 0
    snapshot_ids = []
    for record in normalized:
        identity = {
            key: record[key]
            for key in (
                "source_id",
                "indicator_id",
                "country",
                "province",
                "city",
                "product_category",
                "period_start",
                "period_end",
                "value",
                "unit",
                "source_uri",
            )
        }
        snapshot_id = _stable_id("market_snapshot", _json_dump(identity))
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO market_snapshots (
                snapshot_id, source_id, indicator_id, country, province, city,
                product_category, period_start, period_end, value, unit,
                source_updated_at, retrieved_at, expires_at, confidence,
                quality_flags_json, source_uri, raw_json, batch_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                record["source_id"],
                record["indicator_id"],
                record["country"],
                record["province"],
                record["city"],
                record["product_category"],
                record["period_start"],
                record["period_end"],
                record["value"],
                record["unit"],
                record["source_updated_at"],
                record["retrieved_at"],
                record["expires_at"],
                record["confidence"],
                _json_dump(record["quality_flags"]),
                record["source_uri"],
                _json_dump(record["raw"]),
                batch_id,
                timestamp,
            ),
        )
        if cursor.rowcount:
            inserted += 1
        else:
            duplicates += 1
        snapshot_ids.append(snapshot_id)
    connection.execute(
        """
        UPDATE market_import_batches
        SET inserted_count = ?, duplicate_count = ?
        WHERE batch_id = ?
        """,
        (inserted, duplicates, batch_id),
    )
    connection.commit()
    return {
        "batch_id": batch_id,
        "source_id": source_id,
        "record_count": len(normalized),
        "inserted_count": inserted,
        "duplicate_count": duplicates,
        "snapshot_ids": snapshot_ids,
        "checksum": checksum,
        "created_at": timestamp,
    }


def list_market_snapshots(
    connection: sqlite3.Connection,
    *,
    source_id: str | None = None,
    indicator_id: str | None = None,
    country: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    where = []
    params: list[Any] = []
    for column, value in (
        ("source_id", source_id),
        ("indicator_id", indicator_id),
        ("country", country),
    ):
        if value:
            where.append(f"{column} = ?")
            params.append(value)
    where_sql = "WHERE " + " AND ".join(where) if where else ""
    rows = connection.execute(
        f"""
        SELECT * FROM market_snapshots
        {where_sql}
        ORDER BY period_end DESC, source_updated_at DESC, created_at DESC
        LIMIT ?
        """,
        (*params, min(max(int(limit), 1), 1000)),
    ).fetchall()
    return [_snapshot_record(row) for row in rows]


def world_bank_records_from_payloads(
    payloads: list[Any], *, country: str = "China"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_external = {
        value["external_code"]: indicator_id
        for indicator_id, value in WORLD_BANK_INDICATORS.items()
    }
    records: list[dict[str, Any]] = []
    metadata = {"provider": "World Bank", "lastupdated": [], "response_count": 0}
    errors: list[dict[str, Any]] = []
    for payload_index, payload in enumerate(payloads, start=1):
        if isinstance(payload, dict) and isinstance(payload.get("value"), list):
            observations = payload["value"]
            retrieved_date = datetime.now(timezone.utc).date().isoformat()
            metadata["lastupdated"].append(retrieved_date)
            for observation in observations:
                if not isinstance(observation, dict) or observation.get("OBS_VALUE") is None:
                    continue
                data360_indicator = str(observation.get("INDICATOR") or "")
                indicator_id = next(
                    (
                        internal_id
                        for internal_id, indicator in WORLD_BANK_INDICATORS.items()
                        if data360_indicator
                        == f"WB_WDI_{indicator['external_code'].replace('.', '_')}"
                    ),
                    None,
                )
                if indicator_id is None:
                    continue
                year = str(observation.get("TIME_PERIOD") or "")
                if not year.isdigit() or len(year) != 4:
                    continue
                external_code = WORLD_BANK_INDICATORS[indicator_id]["external_code"]
                source_uri = (
                    f"{WORLD_BANK_DATA360_API_BASE}/data360/data"
                    f"?DATABASE_ID=WB_WDI&INDICATOR={data360_indicator}&REF_AREA=CHN"
                )
                records.append(
                    {
                        "indicator_id": indicator_id,
                        "external_code": external_code,
                        "country": country,
                        "period_start": f"{year}-01-01",
                        "period_end": f"{year}-12-31",
                        "value": observation["OBS_VALUE"],
                        "unit": "percent",
                        "source_updated_at": None,
                        "confidence": 0.82,
                        "quality_flags": [
                            "official_international_source",
                            "annual_frequency",
                            "data360_api",
                            "source_update_date_unavailable",
                        ],
                        "source_uri": source_uri,
                        "raw": observation,
                    }
                )
            continue
        if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[0], dict):
            errors.append({"payload": payload_index, "message": "invalid World Bank response"})
            continue
        header = payload[0]
        observations = payload[1] or []
        last_updated = header.get("lastupdated")
        if last_updated:
            metadata["lastupdated"].append(str(last_updated))
        if not isinstance(observations, list):
            errors.append({"payload": payload_index, "message": "World Bank observations must be a list"})
            continue
        for observation in observations:
            if not isinstance(observation, dict) or observation.get("value") is None:
                continue
            indicator = observation.get("indicator") or {}
            external_code = str(indicator.get("id") or "")
            indicator_id = by_external.get(external_code)
            if indicator_id is None:
                continue
            year = str(observation.get("date") or "")
            if not year.isdigit() or len(year) != 4:
                continue
            country_name = str((observation.get("country") or {}).get("value") or country)
            source_uri = (
                f"{WORLD_BANK_API_BASE}/country/CHN/indicator/{external_code}"
                f"?source=2&format=json"
            )
            records.append(
                {
                    "indicator_id": indicator_id,
                    "external_code": external_code,
                    "country": country_name,
                    "period_start": f"{year}-01-01",
                    "period_end": f"{year}-12-31",
                    "value": observation["value"],
                    "unit": "percent",
                    "source_updated_at": last_updated,
                    "confidence": 0.85,
                    "quality_flags": ["official_international_source", "annual_frequency"],
                    "source_uri": source_uri,
                    "raw": observation,
                }
            )
    if errors:
        raise MarketDataValidationError(errors)
    metadata["lastupdated"] = sorted(set(metadata["lastupdated"]))
    metadata["response_count"] = len(records)
    if not records:
        raise MarketDataValidationError(["World Bank responses contained no usable observations"])
    return records, metadata


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(max(float(value), lower), upper)


def _cohort_geography(cohort: dict[str, Any] | None) -> dict[str, str | None]:
    filters = (cohort or {}).get("filters", {})
    return {
        "country": str(filters.get("country") or "China"),
        "province": str(filters.get("province") or "").strip() or None,
        "city": str(filters.get("city") or "").strip() or None,
    }


def _geography_score(
    snapshot: sqlite3.Row,
    geography: dict[str, str | None],
    product_category: str,
) -> int | None:
    if snapshot["country"] != geography["country"]:
        return None
    score = 1
    if snapshot["province"]:
        if snapshot["province"] != geography["province"]:
            return None
        score += 4
    if snapshot["city"]:
        if snapshot["city"] != geography["city"]:
            return None
        score += 8
    if snapshot["product_category"]:
        if snapshot["product_category"] != product_category:
            return None
        score += 3
    return score


def _select_market_snapshots(
    connection: sqlite3.Connection,
    *,
    geography: dict[str, str | None],
    product_category: str,
    as_of_date: date,
    snapshot_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    if snapshot_ids:
        placeholders = ",".join("?" for _ in snapshot_ids)
        rows = connection.execute(
            f"""
            SELECT s.*, i.name AS indicator_name, i.external_code,
                   i.max_age_days, i.metadata_json AS indicator_metadata_json,
                   d.name AS source_name, d.provider, d.license_name,
                   d.license_uri, d.attribution, d.commercial_use_status
            FROM market_snapshots s
            JOIN market_indicators i ON i.indicator_id = s.indicator_id
            JOIN market_data_sources d ON d.source_id = s.source_id
            WHERE s.snapshot_id IN ({placeholders})
            """,
            snapshot_ids,
        ).fetchall()
        if len(rows) != len(set(snapshot_ids)):
            raise MarketDataValidationError(["one or more requested market snapshots do not exist"])
        if any(row["period_end"] > as_of_date.isoformat() for row in rows):
            raise MarketDataValidationError(["requested market snapshot is later than as_of_date"])
        return rows
    indicator_rows = connection.execute(
        """
        SELECT * FROM market_indicators
        WHERE use_in_simulation = 1
        ORDER BY indicator_id
        """
    ).fetchall()
    selected = []
    for indicator in indicator_rows:
        candidates = connection.execute(
            """
            SELECT s.*, i.name AS indicator_name, i.external_code,
                   i.max_age_days, i.metadata_json AS indicator_metadata_json,
                   d.name AS source_name, d.provider, d.license_name,
                   d.license_uri, d.attribution, d.commercial_use_status
            FROM market_snapshots s
            JOIN market_indicators i ON i.indicator_id = s.indicator_id
            JOIN market_data_sources d ON d.source_id = s.source_id
            WHERE s.indicator_id = ? AND s.period_end <= ?
              AND d.status = 'active' AND d.commercial_use_status != 'prohibited'
            ORDER BY s.period_end DESC, s.source_updated_at DESC, s.created_at DESC
            """,
            (indicator["indicator_id"], as_of_date.isoformat()),
        ).fetchall()
        ranked = []
        for candidate in candidates:
            score = _geography_score(candidate, geography, product_category)
            if score is not None:
                ranked.append((score, candidate["period_end"], candidate["created_at"], candidate))
        if ranked:
            selected.append(max(ranked, key=lambda item: item[:3])[3])
    return selected


def _signal_summary(values: dict[str, float]) -> dict[str, Any]:
    gdp = values.get("wdi_gdp_growth")
    consumption = values.get("wdi_household_consumption_growth")
    inflation = values.get("wdi_inflation")
    unemployment = values.get("wdi_unemployment")
    growth_components = []
    if gdp is not None:
        growth_components.append(_clamp((gdp + 5.0) / 15.0))
    if consumption is not None:
        growth_components.append(_clamp((consumption + 5.0) / 15.0))
    demand_signal = sum(growth_components) / len(growth_components) if growth_components else 0.5
    inflation_pressure = _clamp(((inflation if inflation is not None else 2.0) - 2.0) / 10.0)
    labor_pressure = _clamp(((unemployment if unemployment is not None else 4.0) - 4.0) / 12.0)
    demand_signal = _clamp(demand_signal - 0.12 * labor_pressure)
    growth_reference = consumption if consumption is not None else gdp
    if growth_reference is None:
        outlook = "unknown"
    elif growth_reference >= 5:
        outlook = "expansion"
    elif growth_reference >= 2:
        outlook = "stable"
    elif growth_reference >= 0:
        outlook = "slowdown"
    else:
        outlook = "recession"
    return {
        "macro_demand_signal": round(demand_signal, 4),
        "inflation_pressure": round(inflation_pressure, 4),
        "labor_market_pressure": round(labor_pressure, 4),
        "economic_outlook": outlook,
        "rule_adjustment_cap": 0.08,
        "method": "market_signal_normalization_v1",
        "note": "Macro indicators provide context, not a direct estimate of product adoption.",
    }


def resolve_market_context(
    connection: sqlite3.Connection,
    *,
    scenario_profile: dict[str, Any],
    cohort: dict[str, Any] | None,
    scenario_reference: dict[str, Any] | None = None,
    as_of_date: str | None = None,
    snapshot_ids: list[str] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    try:
        resolved_date = date.fromisoformat(as_of_date) if as_of_date else datetime.now(timezone.utc).date()
    except ValueError as exc:
        raise MarketDataValidationError(["market as_of_date must be YYYY-MM-DD"]) from exc
    geography = _cohort_geography(cohort)
    product_category = str(scenario_profile.get("product_category") or "generic")
    selected = _select_market_snapshots(
        connection,
        geography=geography,
        product_category=product_category,
        as_of_date=resolved_date,
        snapshot_ids=snapshot_ids,
    )
    required_count = int(
        connection.execute(
            "SELECT COUNT(*) FROM market_indicators WHERE use_in_simulation = 1"
        ).fetchone()[0]
    )
    snapshot_values: dict[str, float] = {}
    snapshots = []
    freshness_values = []
    confidence_values = []
    warnings = []
    for row in selected:
        period_end = date.fromisoformat(row["period_end"])
        age_days = max((resolved_date - period_end).days, 0)
        max_age_days = int(row["max_age_days"])
        freshness_factor = 1.0 if age_days <= max_age_days else max(0.25, max_age_days / max(age_days, 1))
        is_stale = age_days > max_age_days
        effective_confidence = float(row["confidence"]) * freshness_factor
        snapshot_values[row["indicator_id"]] = float(row["value"])
        freshness_values.append(not is_stale)
        confidence_values.append(effective_confidence)
        if is_stale:
            warnings.append(
                f"{row['indicator_id']} is stale: {age_days} days old (limit {max_age_days})."
            )
        snapshots.append(
            {
                "snapshot_id": row["snapshot_id"],
                "indicator_id": row["indicator_id"],
                "indicator_name": row["indicator_name"],
                "external_code": row["external_code"],
                "value": row["value"],
                "unit": row["unit"],
                "period_start": row["period_start"],
                "period_end": row["period_end"],
                "age_days": age_days,
                "max_age_days": max_age_days,
                "freshness": "stale" if is_stale else "fresh",
                "confidence": row["confidence"],
                "effective_confidence": round(effective_confidence, 4),
                "geography_level": "city" if row["city"] else "province" if row["province"] else "country",
                "source_id": row["source_id"],
                "source_name": row["source_name"],
                "provider": row["provider"],
                "license_name": row["license_name"],
                "license_uri": row["license_uri"],
                "attribution": row["attribution"],
                "source_uri": row["source_uri"],
                "source_updated_at": row["source_updated_at"],
                "quality_flags": json.loads(row["quality_flags_json"]),
            }
        )
    coverage = len(selected) / required_count if required_count else 0.0
    confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
    if not selected:
        freshness_status = "unavailable"
        warnings.append("No eligible market snapshots were available; market factors were not applied.")
    elif all(freshness_values):
        freshness_status = "fresh"
    elif any(freshness_values):
        freshness_status = "mixed"
    else:
        freshness_status = "stale"
    missing = sorted(
        set(WORLD_BANK_INDICATORS) - set(snapshot_values)
    )
    if missing:
        warnings.append("Missing simulation indicators: " + ", ".join(missing) + ".")
    signals = _signal_summary(snapshot_values) if selected else {
        "macro_demand_signal": 0.5,
        "inflation_pressure": 0.0,
        "labor_market_pressure": 0.0,
        "economic_outlook": "unknown",
        "rule_adjustment_cap": 0.0,
        "method": "market_data_unavailable",
        "note": "No market values were applied.",
    }
    reference = scenario_reference or {}
    snapshot_id_values = sorted(item["snapshot_id"] for item in snapshots)
    context_identity = _json_dump(
        {
            "scenario_id": reference.get("scenario_id"),
            "scenario_version_id": reference.get("scenario_version_id"),
            "cohort_id": (cohort or {}).get("cohort_id"),
            "as_of_date": resolved_date.isoformat(),
            "geography": geography,
            "product_category": product_category,
            "snapshot_ids": snapshot_id_values,
            "resolver": MARKET_CONTEXT_VERSION,
        }
    )
    market_context_id = _stable_id("market_context", context_identity)
    context = {
        "market_context_id": market_context_id,
        "status": "resolved" if coverage >= 1 and freshness_status == "fresh" else "partial" if selected else "unavailable",
        "resolver_version": MARKET_CONTEXT_VERSION,
        "as_of_date": resolved_date.isoformat(),
        "geography": geography,
        "product_category": product_category,
        "snapshot_ids": snapshot_id_values,
        "snapshots": snapshots,
        "indicator_values": snapshot_values,
        "signals": signals,
        "coverage": round(coverage, 4),
        "confidence": round(confidence, 4),
        "freshness_status": freshness_status,
        "missing_indicators": missing,
        "warnings": warnings,
        "provenance_note": "Only frozen source snapshots listed here affect this simulation.",
    }
    if persist:
        connection.execute(
            """
            INSERT OR IGNORE INTO market_contexts (
                market_context_id, scenario_id, scenario_version_id, cohort_id,
                as_of_date, country, province, city, product_category,
                snapshot_ids_json, context_json, coverage, confidence,
                freshness_status, resolver_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                market_context_id,
                reference.get("scenario_id"),
                reference.get("scenario_version_id"),
                (cohort or {}).get("cohort_id"),
                resolved_date.isoformat(),
                geography["country"],
                geography["province"],
                geography["city"],
                product_category,
                _json_dump(snapshot_id_values),
                _json_dump(context),
                context["coverage"],
                context["confidence"],
                freshness_status,
                MARKET_CONTEXT_VERSION,
                _now(),
            ),
        )
        connection.commit()
    return context


def get_market_context(
    connection: sqlite3.Connection, market_context_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT context_json FROM market_contexts WHERE market_context_id = ?",
        (market_context_id,),
    ).fetchone()
    return json.loads(row["context_json"]) if row else None


def apply_market_context_to_profile(
    scenario_profile: dict[str, Any], market_context: dict[str, Any]
) -> dict[str, Any]:
    profile = deepcopy(scenario_profile)
    signals = market_context.get("signals", {})
    is_active = bool(market_context.get("snapshots"))
    profile.update(
        {
            "market_data_active": is_active,
            "market_context_id": market_context.get("market_context_id"),
            "market_data_coverage": market_context.get("coverage", 0.0),
            "market_data_confidence": market_context.get("confidence", 0.0),
            "market_data_freshness": market_context.get("freshness_status", "unavailable"),
            "macro_demand_signal": signals.get("macro_demand_signal", 0.5),
            "inflation_pressure": signals.get("inflation_pressure", 0.0),
            "labor_market_pressure": signals.get("labor_market_pressure", 0.0),
            "market_context": market_context,
        }
    )
    market_outlook = signals.get("economic_outlook", "unknown")
    if (
        profile.get("economic_outlook", "unknown") == "unknown"
        and market_outlook != "unknown"
    ):
        outlook = market_outlook
        profile["economic_outlook"] = outlook
        profile["economic_pressure"] = {
            "expansion": 0.0,
            "stable": 0.2,
            "slowdown": 0.65,
            "recession": 1.0,
            "unknown": 0.0,
        }[outlook]
        profile["economic_tailwind"] = 1.0 if outlook == "expansion" else 0.0
        profile["economic_outlook_source"] = "market_context"
    else:
        profile["economic_outlook_source"] = "scenario_text"
    return profile


def market_context_for_report(context: dict[str, Any]) -> str:
    if not context or not context.get("snapshots"):
        return "- No eligible market snapshot was applied. Missing values remain Unknown."
    lines = [
        f"- context ID: {context.get('market_context_id')}",
        f"- as-of date: {context.get('as_of_date')}",
        f"- status / freshness: {context.get('status')} / {context.get('freshness_status')}",
        f"- coverage / confidence: {context.get('coverage', 0.0):.1%} / {context.get('confidence', 0.0):.2f}",
        f"- geography: {context.get('geography')}",
        f"- product category: {context.get('product_category')}",
        "- frozen indicators:",
    ]
    for item in context.get("snapshots", []):
        lines.append(
            f"  - {item.get('indicator_name')}: {item.get('value')} {item.get('unit')} "
            f"({item.get('period_end')}, {item.get('freshness')}, source={item.get('provider')}, "
            f"snapshot={item.get('snapshot_id')})"
        )
    for warning in context.get("warnings", []):
        lines.append(f"- warning: {warning}")
    lines.extend(
        [
            "- interpretation: macro indicators modify only bounded market-context factors; they are not direct product adoption rates.",
            "- attribution: "
            + "; ".join(
                sorted({item.get("attribution", "") for item in context.get("snapshots", []) if item.get("attribution")})
            ),
        ]
    )
    return "\n".join(lines)
