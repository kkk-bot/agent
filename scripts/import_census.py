import argparse
import sys
import urllib.request
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import get_connection, import_census_csv, init_database  # noqa: E402


DEFAULT_FILES = {
    "city": {
        "url": "https://raw.githubusercontent.com/leiii/census/main/data/census/census_city_2010-2020_v1.csv",
        "path": ROOT_DIR / "data" / "census_city_2010-2020_v1.csv",
    },
    "county": {
        "url": "https://raw.githubusercontent.com/leiii/census/main/data/census/census_county_2010-2020_v1.csv",
        "path": ROOT_DIR / "data" / "census_county_2010-2020_v1.csv",
    },
}


def download_file(url: str, output_file: Path) -> None:
    output_file.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as response:
        output_file.write_bytes(response.read())


def ensure_default_files(download: bool) -> list[Path]:
    csv_files = []
    for config in DEFAULT_FILES.values():
        path = config["path"]
        if not path.exists() and download:
            print(f"Downloading {path.name}...")
            download_file(config["url"], path)
        if path.exists():
            csv_files.append(path)
    return csv_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import census CSV files into the local population SQLite database."
    )
    parser.add_argument(
        "csv_files",
        nargs="*",
        type=Path,
        help="Optional CSV files to import. If omitted, files under data/ are used.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download default leiii/census CSV files if they are missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_files = args.csv_files or ensure_default_files(args.download)
    if not csv_files:
        print("No census CSV files found.")
        print("Run: python scripts/import_census.py --download")
        return

    connection = get_connection()
    init_database(connection)
    total = 0
    try:
        for csv_file in csv_files:
            imported = import_census_csv(connection, csv_file)
            total += imported
            print(f"Imported {imported} population cells from {csv_file}")
    finally:
        connection.close()

    print(f"Done. Total population cells imported: {total}")


if __name__ == "__main__":
    main()
