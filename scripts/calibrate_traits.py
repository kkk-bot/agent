import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import (  # noqa: E402
    get_connection,
    init_database,
    migrate_agents_to_active_trait_calibration,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply the active source-backed trait calibration to existing Agents."
    )
    parser.add_argument("--year", type=int, default=2020)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    connection = get_connection()
    init_database(connection)
    try:
        result = migrate_agents_to_active_trait_calibration(
            connection, year=args.year
        )
    finally:
        connection.close()
    print(result)


if __name__ == "__main__":
    main()
