import argparse
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from observed_validation import init_observed_validation_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the Stage 13 observed-validation schema.")
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    connection = sqlite3.connect(args.database)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        init_observed_validation_schema(connection)
        print(f"schema={connection.execute('PRAGMA user_version').fetchone()[0]}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
