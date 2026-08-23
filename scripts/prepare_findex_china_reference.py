import argparse
import csv
import hashlib
import json
from pathlib import Path


SOURCE_SHA256 = "dce89f60a9aceaf60a7be62b56b6a52e4d47405ee48fe2e2227da60f2a9d51cd"
SOURCE_URI = (
    "https://thedocs.worldbank.org/en/doc/"
    "be6615202d1f08a25855c8ac2d615122-0050012025/related/"
    "GlobalFindexDatabase2025.csv"
)
CATALOG_URI = "https://microdata.worldbank.org/catalog/7884"
METRICS = {
    "account_t_d": "Has an account",
    "dig_acc": "Has a digitally enabled account",
    "borrow_any_t_d": "Borrowed",
    "save_any_t_d": "Saved",
    "merchant_pay": "Made a digital merchant payment",
    "fin25e2": "Used a mobile phone or card for an in-store purchase",
    "fin26b": "Used a mobile phone or the internet to buy something online",
    "internet": "Used the internet within the past three months",
    "con18": "Has a PIN or password on mobile phone",
    "con21": "Received a scam text or call",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract public China 2024 reference estimates from Global Findex 2025."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_hash = sha256(args.source)
    if source_hash != SOURCE_SHA256:
        raise SystemExit("Global Findex source hash mismatch; refusing to prepare artifact.")

    with args.source.open(encoding="utf-8-sig", newline="") as source:
        rows = [
            row
            for row in csv.DictReader(source)
            if row["codewb"] == "CHN" and row["year"] == "2024"
        ]
    if len(rows) != 11:
        raise SystemExit(f"Expected 11 China 2024 aggregate rows, found {len(rows)}.")

    estimates = []
    for row in rows:
        for metric_id, metric_name in METRICS.items():
            raw = row.get(metric_id, "NA")
            if raw in {"", "NA"}:
                continue
            estimate = float(raw)
            if not 0 <= estimate <= 1:
                raise SystemExit(f"Invalid estimate for {metric_id}: {raw}")
            estimates.append(
                {
                    "metric_id": metric_id,
                    "metric_name": metric_name,
                    "group_dimension": row["group"],
                    "group_value": row["group2"],
                    "estimate": estimate,
                }
            )

    payload = {
        "manifest": {
            "source_id": "world_bank_findex_2025_china_2024",
            "source_name": "World Bank Global Findex 2025 · China",
            "reference_id": "CHN_2024_FINDEX_v02_M",
            "doi": "10.48529/8qab-jz64",
            "country": "China",
            "survey_year": 2024,
            "published_year": 2025,
            "catalog_version": "v02 (2025-12-12)",
            "catalog_uri": CATALOG_URI,
            "download_uri": SOURCE_URI,
            "source_sha256": source_hash,
            "official_microdata_case_count": 4020,
            "aggregate_group_count": len(rows),
            "estimate_count": len(estimates),
            "data_type": "official_weighted_aggregate_reference",
            "usage_scope": "population_and_market_reference_only",
            "evaluation_case_eligible": False,
            "automatic_calibration_allowed": False,
            "limitations": [
                "The public country CSV contains weighted estimates, not exact group denominators.",
                "This is a cross-sectional survey, not longitudinal customer retention data.",
                "China used an abridged phone/web survey in 2024.",
                "Microdata is governed by separate click-through terms and is not redistributed here.",
            ],
        },
        "estimates": estimates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["manifest"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
