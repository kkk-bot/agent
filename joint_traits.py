import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Any


JOINT_TRAIT_MODEL_VERSION = "joint_traits_structural_prior_v1"
JOINT_TRAIT_REFERENCE_YEAR = 2020
JOINT_TRAIT_MIGRATION_ID = "stage_4_joint_trait_distribution_v1"
JOINT_TRAIT_SCHEMA_VERSION = 4
JOINT_TRAIT_NAMES = (
    "risk_aversion",
    "price_sensitivity",
    "privacy_concern",
    "innovation_adoption",
    "trust_need",
    "social_influence",
)
JOINT_TRAIT_GROUP_FIELDS = (
    "age_group",
    "gender",
    "urban_rural",
    "education_level",
    "income_band",
)
JOINT_TRAIT_SEED = "synthetic-population-joint-traits-v1"
JOINT_TRAIT_BASELINE_RETENTION = 0.55

# This matrix is a conservative structural prior, not a China empirical estimate.
# Modest directional relationships are encoded while leaving substantial
# trait-specific variance on the diagonal.
JOINT_TRAIT_CORRELATION_MATRIX = (
    (1.0, 0.2875, 0.2925, -0.36, 0.32, -0.1125),
    (0.2875, 1.0, 0.1525, -0.255, 0.16, -0.1225),
    (0.2925, 0.1525, 1.0, -0.225, 0.2525, -0.03),
    (-0.36, -0.255, -0.225, 1.0, -0.2175, 0.39),
    (0.32, 0.16, 0.2525, -0.2175, 1.0, 0.0325),
    (-0.1125, -0.1225, -0.03, 0.39, 0.0325, 1.0),
)
JOINT_TRAIT_SOURCE_REFERENCES = (
    {
        "source_id": "frey_et_al_2017_risk_preference",
        "name": "Risk preference shares the psychometric structure of major psychological traits",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5627985/",
        "role": "directional_evidence",
        "note": (
            "Supports weak links between risk preference and personality. "
            "No respondent data or published coefficients are copied into this model."
        ),
    },
    {
        "source_id": "wvs_china_2018_aggregate",
        "name": "World Values Survey Wave 7 - China 2018",
        "url": "https://datacatalog.ihsn.org/catalog/11561",
        "role": "marginal_anchor_only",
        "note": (
            "Existing public aggregate proxies anchor selected national trait means; "
            "they do not identify this correlation matrix."
        ),
    },
)


def init_joint_trait_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            migration_id TEXT PRIMARY KEY,
            stage_name TEXT NOT NULL,
            details_json TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trait_joint_models (
            trait_joint_model_version_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reference_year INTEGER NOT NULL,
            trait_names_json TEXT NOT NULL,
            correlation_matrix_json TEXT NOT NULL,
            group_fields_json TEXT NOT NULL,
            deterministic_seed TEXT NOT NULL,
            baseline_retention REAL NOT NULL,
            method TEXT NOT NULL,
            evidence_level TEXT NOT NULL,
            source_references_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_trait_joint_models_status
            ON trait_joint_models(status, created_at);

        CREATE TABLE IF NOT EXISTS trait_joint_statistics (
            trait_joint_model_version_id TEXT NOT NULL,
            reference_year INTEGER NOT NULL,
            agent_count INTEGER NOT NULL,
            total_weight REAL NOT NULL,
            statistics_json TEXT NOT NULL,
            residual_correlations_json TEXT NOT NULL,
            computed_at TEXT NOT NULL,
            PRIMARY KEY (trait_joint_model_version_id, reference_year),
            FOREIGN KEY (trait_joint_model_version_id)
                REFERENCES trait_joint_models(trait_joint_model_version_id)
        );
        """
    )
    applied_at = datetime.now(timezone.utc).isoformat()
    connection.execute(
        """
        INSERT OR IGNORE INTO schema_migrations (
            migration_id, stage_name, details_json, applied_at
        ) VALUES (?, ?, ?, ?)
        """,
        (
            JOINT_TRAIT_MIGRATION_ID,
            "Stage 4 Joint Trait Distributions",
            json.dumps(
                {
                    "schema_version": JOINT_TRAIT_SCHEMA_VERSION,
                    "tables": [
                        "trait_joint_models",
                        "trait_joint_statistics",
                    ],
                    "agent_column": "trait_joint_model_version_id",
                }
            ),
            applied_at,
        ),
    )
    current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if current_version < JOINT_TRAIT_SCHEMA_VERSION:
        connection.execute(f"PRAGMA user_version = {JOINT_TRAIT_SCHEMA_VERSION}")


def seed_joint_trait_model(connection: sqlite3.Connection) -> None:
    validate_correlation_matrix(JOINT_TRAIT_CORRELATION_MATRIX)
    now = datetime.now(timezone.utc).isoformat()
    connection.execute(
        """
        UPDATE trait_joint_models
        SET status = 'superseded'
        WHERE status = 'active' AND trait_joint_model_version_id != ?
        """,
        (JOINT_TRAIT_MODEL_VERSION,),
    )
    connection.execute(
        """
        INSERT INTO trait_joint_models (
            trait_joint_model_version_id, status, reference_year,
            trait_names_json, correlation_matrix_json, group_fields_json,
            deterministic_seed, baseline_retention, method, evidence_level,
            source_references_json, confidence, note, created_at
        ) VALUES (?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trait_joint_model_version_id) DO UPDATE SET
            status = excluded.status,
            reference_year = excluded.reference_year,
            trait_names_json = excluded.trait_names_json,
            correlation_matrix_json = excluded.correlation_matrix_json,
            group_fields_json = excluded.group_fields_json,
            deterministic_seed = excluded.deterministic_seed,
            baseline_retention = excluded.baseline_retention,
            method = excluded.method,
            evidence_level = excluded.evidence_level,
            source_references_json = excluded.source_references_json,
            confidence = excluded.confidence,
            note = excluded.note
        """,
        (
            JOINT_TRAIT_MODEL_VERSION,
            JOINT_TRAIT_REFERENCE_YEAR,
            json.dumps(JOINT_TRAIT_NAMES),
            json.dumps(JOINT_TRAIT_CORRELATION_MATRIX),
            json.dumps(JOINT_TRAIT_GROUP_FIELDS),
            JOINT_TRAIT_SEED,
            JOINT_TRAIT_BASELINE_RETENTION,
            "marginal_mean_balanced_correlated_residual_blend",
            "conservative_structural_prior",
            json.dumps(JOINT_TRAIT_SOURCE_REFERENCES),
            0.30,
            (
                "Preserves one-way weighted means for age, gender, urban/rural, education "
                "and income margins. Correlation directions are a transparent low-confidence "
                "prior and must be replaced when licensed joint China microdata is available."
            ),
            now,
        ),
    )


def get_active_joint_trait_model(connection: sqlite3.Connection) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT *
        FROM trait_joint_models
        WHERE status = 'active'
        ORDER BY created_at DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return {
            "trait_joint_model_version_id": None,
            "trait_names": [],
            "correlation_matrix": [],
            "group_fields": [],
            "source_references": [],
            "confidence": 0.0,
            "evidence_level": "none",
            "note": "No active joint trait model.",
        }
    return {
        "trait_joint_model_version_id": row["trait_joint_model_version_id"],
        "status": row["status"],
        "reference_year": row["reference_year"],
        "trait_names": json.loads(row["trait_names_json"]),
        "correlation_matrix": json.loads(row["correlation_matrix_json"]),
        "group_fields": json.loads(row["group_fields_json"]),
        "deterministic_seed": row["deterministic_seed"],
        "baseline_retention": row["baseline_retention"],
        "method": row["method"],
        "evidence_level": row["evidence_level"],
        "source_references": json.loads(row["source_references_json"]),
        "confidence": row["confidence"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


def validate_correlation_matrix(matrix: Any, tolerance: float = 1e-8) -> None:
    size = len(JOINT_TRAIT_NAMES)
    if not isinstance(matrix, (list, tuple)) or len(matrix) != size:
        raise ValueError(f"correlation matrix must be {size}x{size}")
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != size:
            raise ValueError(f"correlation matrix must be {size}x{size}")
    for index in range(size):
        if abs(float(matrix[index][index]) - 1.0) > tolerance:
            raise ValueError("correlation matrix diagonal must equal 1")
        for other in range(size):
            value = float(matrix[index][other])
            if not -1.0 <= value <= 1.0:
                raise ValueError("correlation values must be between -1 and 1")
            if abs(value - float(matrix[other][index])) > tolerance:
                raise ValueError("correlation matrix must be symmetric")
    cholesky(matrix)


def cholesky(matrix: Any) -> list[list[float]]:
    size = len(matrix)
    result = [[0.0 for _ in range(size)] for _ in range(size)]
    for row in range(size):
        for column in range(row + 1):
            subtotal = sum(
                result[row][index] * result[column][index]
                for index in range(column)
            )
            if row == column:
                diagonal = float(matrix[row][row]) - subtotal
                if diagonal <= 1e-10:
                    raise ValueError("correlation matrix must be positive definite")
                result[row][column] = math.sqrt(diagonal)
            else:
                result[row][column] = (
                    float(matrix[row][column]) - subtotal
                ) / result[column][column]
    return result


def deterministic_normal_vector(
    identity: str,
    seed: str,
    size: int,
) -> list[float]:
    normal = NormalDist()
    values = []
    for index in range(size):
        digest = hashlib.sha256(f"{seed}|{identity}|{index}".encode("utf-8")).digest()
        integer = int.from_bytes(digest[:8], "big")
        uniform = (integer + 0.5) / (2**64)
        uniform = min(max(uniform, 1e-12), 1.0 - 1e-12)
        values.append(normal.inv_cdf(uniform))
    return values


def correlated_normal_vector(
    identity: str,
    seed: str,
    factor: list[list[float]],
) -> list[float]:
    independent = deterministic_normal_vector(identity, seed, len(factor))
    return [
        sum(factor[row][column] * independent[column] for column in range(row + 1))
        for row in range(len(factor))
    ]


def weighted_mean(values: list[float], weights: list[float]) -> float:
    total_weight = sum(weights)
    if total_weight <= 0:
        return 0.0
    return sum(value * weight for value, weight in zip(values, weights)) / total_weight


def weighted_std(values: list[float], weights: list[float], mean: float) -> float:
    total_weight = sum(weights)
    if total_weight <= 0:
        return 0.0
    variance = sum(
        weight * (value - mean) ** 2
        for value, weight in zip(values, weights)
    ) / total_weight
    return math.sqrt(max(variance, 0.0))


def shift_to_weighted_mean(
    values: list[float],
    weights: list[float],
    target_mean: float,
) -> list[float]:
    low = -1.0
    high = 1.0
    for _ in range(60):
        offset = (low + high) / 2.0
        shifted = [min(max(value + offset, 0.0), 1.0) for value in values]
        current = weighted_mean(shifted, weights)
        if current < target_mean:
            low = offset
        else:
            high = offset
    offset = (low + high) / 2.0
    return [min(max(value + offset, 0.0), 1.0) for value in values]


def apply_joint_trait_model(
    records: list[dict[str, Any]],
    model: dict[str, Any],
) -> list[dict[str, Any]]:
    if not records:
        return []
    trait_names = tuple(model["trait_names"])
    matrix = model["correlation_matrix"]
    validate_correlation_matrix(matrix)
    factor = cholesky(matrix)
    group_fields = tuple(model["group_fields"])
    retention = float(model["baseline_retention"])
    if not 0.0 <= retention <= 1.0:
        raise ValueError("baseline_retention must be between 0 and 1")
    innovation_share = math.sqrt(max(1.0 - retention**2, 0.0))
    seed = str(model["deterministic_seed"])

    margin_groups: dict[str, dict[Any, list[int]]] = {}
    for field in group_fields:
        groups: dict[Any, list[int]] = {}
        for index, record in enumerate(records):
            groups.setdefault(record.get(field), []).append(index)
        margin_groups[field] = groups

    transformed = [
        {
            **record,
            "traits": {
                trait_name: float(record["traits"][trait_name])
                for trait_name in trait_names
            },
        }
        for record in records
    ]
    latent = [
        correlated_normal_vector(str(record["agent_id"]), seed, factor)
        for record in records
    ]
    weights = [float(record["weight"]) for record in records]
    target_margins: dict[str, dict[Any, dict[str, float]]] = {}
    for field, groups in margin_groups.items():
        target_margins[field] = {}
        for value, indices in groups.items():
            group_weights = [weights[index] for index in indices]
            target_margins[field][value] = {
                trait_name: weighted_mean(
                    [
                        float(records[index]["traits"][trait_name])
                        for index in indices
                    ],
                    group_weights,
                )
                for trait_name in trait_names
            }

    values_by_trait: dict[str, list[float]] = {}
    for trait_index, trait_name in enumerate(trait_names):
        baseline = [
            float(record["traits"][trait_name]) for record in records
        ]
        target_mean = weighted_mean(baseline, weights)
        baseline_std = weighted_std(baseline, weights, target_mean)
        raw_noise = [row[trait_index] for row in latent]
        noise_mean = weighted_mean(raw_noise, weights)
        noise_std = weighted_std(raw_noise, weights, noise_mean)
        normalized_noise = [
            (value - noise_mean) / noise_std for value in raw_noise
        ]
        proposed = [
            target_mean
            + retention * (value - target_mean)
            + innovation_share * baseline_std * noise
            for value, noise in zip(baseline, normalized_noise)
        ]
        values_by_trait[trait_name] = shift_to_weighted_mean(
            proposed, weights, target_mean
        )

    # Iterative marginal balancing keeps each demographic dimension's weighted
    # mean while allowing heterogeneity inside the full cross-classified cell.
    for _ in range(12):
        for field, groups in margin_groups.items():
            for value, indices in groups.items():
                group_weights = [weights[index] for index in indices]
                for trait_name in trait_names:
                    trait_values = values_by_trait[trait_name]
                    current_mean = weighted_mean(
                        [trait_values[index] for index in indices],
                        group_weights,
                    )
                    target_mean = target_margins[field][value][trait_name]
                    delta = target_mean - current_mean
                    for index in indices:
                        trait_values[index] = min(
                            max(trait_values[index] + delta, 0.0), 1.0
                        )

    for trait_name in trait_names:
        baseline = [
            float(record["traits"][trait_name]) for record in records
        ]
        target_mean = weighted_mean(baseline, weights)
        corrected = shift_to_weighted_mean(
            values_by_trait[trait_name], weights, target_mean
        )
        for index, value in enumerate(corrected):
            transformed[index]["traits"][trait_name] = round(value, 6)
    return transformed


def weighted_trait_statistics(
    records: list[dict[str, Any]],
    trait_names: tuple[str, ...] = JOINT_TRAIT_NAMES,
) -> dict[str, Any]:
    if not records:
        return {"means": {}, "standard_deviations": {}, "correlations": {}}
    weights = [float(record["weight"]) for record in records]
    means = {
        trait: weighted_mean(
            [float(record["traits"][trait]) for record in records], weights
        )
        for trait in trait_names
    }
    standard_deviations = {
        trait: weighted_std(
            [float(record["traits"][trait]) for record in records],
            weights,
            means[trait],
        )
        for trait in trait_names
    }
    correlations: dict[str, float] = {}
    total_weight = sum(weights)
    for left_index, left in enumerate(trait_names):
        for right in trait_names[left_index + 1 :]:
            covariance = sum(
                weight
                * (float(record["traits"][left]) - means[left])
                * (float(record["traits"][right]) - means[right])
                for record, weight in zip(records, weights)
            ) / total_weight
            denominator = standard_deviations[left] * standard_deviations[right]
            correlations[f"{left}|{right}"] = (
                covariance / denominator if denominator > 1e-12 else 0.0
            )
    return {
        "means": {key: round(value, 6) for key, value in means.items()},
        "standard_deviations": {
            key: round(value, 6) for key, value in standard_deviations.items()
        },
        "correlations": {
            key: round(value, 6) for key, value in correlations.items()
        },
    }


def weighted_residual_correlations(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...] = JOINT_TRAIT_GROUP_FIELDS,
    trait_names: tuple[str, ...] = JOINT_TRAIT_NAMES,
) -> dict[str, float]:
    if not records:
        return {}
    groups: dict[tuple[Any, ...], list[int]] = {}
    for index, record in enumerate(records):
        key = tuple(record.get(field) for field in group_fields)
        groups.setdefault(key, []).append(index)
    residual_records = [
        {
            "agent_id": record["agent_id"],
            "weight": float(record["weight"]),
            "traits": {trait: 0.0 for trait in trait_names},
        }
        for record in records
    ]
    for indices in groups.values():
        weights = [float(records[index]["weight"]) for index in indices]
        for trait in trait_names:
            mean = weighted_mean(
                [float(records[index]["traits"][trait]) for index in indices],
                weights,
            )
            for index in indices:
                residual_records[index]["traits"][trait] = (
                    float(records[index]["traits"][trait]) - mean
                )
    return weighted_trait_statistics(
        residual_records, trait_names
    )["correlations"]
