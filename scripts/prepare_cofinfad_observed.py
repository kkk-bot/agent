import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any


CUSTOMER_SHA256 = "bb3865b68c247caaa28821238c3d9fa9c745ca8837c42f89b5d7e310beb98c8d"
TRANSACTIONS_SHA256 = "09fa21b8d74692cbfbf10ee58b55b00c874280a57aa926650e2fe55c60859ec6"
EXPECTED_CUSTOMERS = 48_723
EXPECTED_TRANSACTIONS = 3_159_157


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def age_group(age: int) -> str:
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


def split_for(first_transaction: date) -> str | None:
    if date(2023, 1, 4) <= first_transaction <= date(2023, 1, 25):
        return "train"
    if date(2023, 1, 26) <= first_transaction <= date(2023, 2, 9):
        return "calibration"
    if date(2023, 2, 10) <= first_transaction <= date(2023, 8, 10):
        return "test"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a compact, source-hashed COFINFAD 90-day activity artifact."
    )
    parser.add_argument("--customers", type=Path, required=True)
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    customer_sha = sha256(args.customers)
    transaction_sha = sha256(args.transactions)
    if customer_sha != CUSTOMER_SHA256 or transaction_sha != TRANSACTIONS_SHA256:
        raise SystemExit("COFINFAD source hash mismatch; refusing to prepare artifact.")

    customers: dict[str, dict[str, Any]] = {}
    with args.customers.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            first_transaction = date.fromisoformat(row["first_transaction_date"])
            split = split_for(first_transaction)
            if split is None:
                continue
            customer_id = row["customer_id"]
            customers[customer_id] = {
                "first_transaction": first_transaction,
                "split": split,
                "age_group": age_group(int(row["age"])),
                "gender": row["gender"],
                "income_bracket": row["income_bracket"],
                "retained": False,
            }
    if not customers or len(customers) > EXPECTED_CUSTOMERS:
        raise SystemExit("Unexpected eligible customer count.")

    transaction_count = 0
    with args.transactions.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            transaction_count += 1
            customer = customers.get(row["customer_id"])
            if customer is None or customer["retained"]:
                continue
            transaction_date = date.fromisoformat(row["date"])
            window_start = customer["first_transaction"] + timedelta(days=60)
            window_end = customer["first_transaction"] + timedelta(days=90)
            if window_start <= transaction_date <= window_end:
                customer["retained"] = True
    if transaction_count != EXPECTED_TRANSACTIONS:
        raise SystemExit(
            f"Expected {EXPECTED_TRANSACTIONS} transactions, found {transaction_count}."
        )

    aggregates: dict[tuple[str, str, str, str], dict[str, int]] = defaultdict(
        lambda: {"sample_size": 0, "retained": 0}
    )
    split_customer_counts = defaultdict(int)
    split_retained_counts = defaultdict(int)
    for customer in customers.values():
        key = (
            customer["split"],
            customer["age_group"],
            customer["gender"],
            customer["income_bracket"],
        )
        aggregates[key]["sample_size"] += 1
        aggregates[key]["retained"] += int(customer["retained"])
        split_customer_counts[customer["split"]] += 1
        split_retained_counts[customer["split"]] += int(customer["retained"])

    windows = {
        "train": {"cohort_start": "2023-01-04", "cohort_end": "2023-01-25", "observed_end": "2023-04-25"},
        "calibration": {"cohort_start": "2023-01-26", "cohort_end": "2023-02-09", "observed_end": "2023-05-10"},
        "test": {"cohort_start": "2023-02-10", "cohort_end": "2023-08-10", "observed_end": "2023-11-08"},
    }
    records = []
    for (split, group, gender, income), values in sorted(aggregates.items()):
        sample_size = values["sample_size"]
        records.append(
            {
                "external_case_id": f"{split}:{group}:{gender}:{income}",
                "cohort_name": f"COFINFAD · {group} · {gender} · {income}",
                "cohort_filters": {
                    "external_dataset": "COFINFAD",
                    "country": "Colombia",
                    "first_transaction_cohort": windows[split]["cohort_start"] + "/" + windows[split]["cohort_end"],
                    "age_group": group,
                    "gender": gender,
                    "income_band": income,
                },
                "scenario": (
                    "A Colombian fintech customer completed a first transaction in 2023. "
                    "The observed outcome is whether the customer completed at least one "
                    "real transaction during days 61-90 after that first transaction."
                ),
                "scenario_profile": {
                    "product_category": "digital_financial_services",
                    "behavior_stage": "90_day_transaction_activity",
                    "outcome": "transaction_in_days_61_90",
                    "domain_compatibility": "external_benchmark_only",
                },
                "actual_adoption_rate": values["retained"] / sample_size,
                "sample_size": sample_size,
                "observed_start": windows[split]["cohort_start"],
                "observed_end": windows[split]["observed_end"],
                "split": split,
                "source_confidence": 0.8,
                "segments": {
                    "country": "Colombia",
                    "age_group": group,
                    "gender": gender,
                    "income_band": income,
                    "product_category": "digital_financial_services",
                    "validation_domain": "external_fintech_retention_proxy",
                },
                "notes": (
                    "Publisher-reported observational transactions. The label is a derived "
                    "90-day transaction-activity proxy, not the source churn_probability field "
                    "and not a confirmed account-cancellation label."
                ),
            }
        )

    payload = {
        "manifest": {
            "adapter_id": "cofinfad_90_day_activity_v1",
            "source_doi": "10.17632/mhb4zn3258.1",
            "publisher_uri": "https://data.mendeley.com/datasets/mhb4zn3258/1",
            "download_mirror_uri": "https://huggingface.co/datasets/luisdavidtrejosrojas/cofinfad",
            "publisher_license": "CC BY 4.0",
            "download_mirror_license": "ODC-By",
            "source_period": ["2023-01-04", "2023-12-29"],
            "customer_file_sha256": customer_sha,
            "transaction_file_sha256": transaction_sha,
            "raw_customer_count": EXPECTED_CUSTOMERS,
            "raw_transaction_count": transaction_count,
            "eligible_customer_count": len(customers),
            "retained_customer_count": sum(item["retained"] for item in customers.values()),
            "split_strategy": "first_transaction_date_cohort",
            "outcome_definition": "at_least_one_transaction_in_days_61_90",
            "split_customer_counts": dict(split_customer_counts),
            "split_retained_counts": dict(split_retained_counts),
            "aggregated_case_count": len(records),
            "excluded_insufficient_90_day_followup": EXPECTED_CUSTOMERS - len(customers),
            "source_churn_probability_used": False,
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["manifest"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
