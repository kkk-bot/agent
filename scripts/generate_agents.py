import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import (  # noqa: E402
    generate_synthetic_agents,
    get_connection,
    get_database_summary,
    init_database,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate weighted synthetic agents from population_cells."
    )
    parser.add_argument("--year", type=int, default=2020, help="Population cell year.")
    parser.add_argument(
        "--version",
        default="v2_source_calibrated",
        help="Generation version label for repeatable updates.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=5000.0,
        help="Skip generated agents below this represented population weight.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    connection = get_connection()
    init_database(connection)
    try:
        count = generate_synthetic_agents(
            connection,
            year=args.year,
            version=args.version,
            min_weight=args.min_weight,
        )
        summary = get_database_summary(connection)
    finally:
        connection.close()

    print(f"Generated synthetic agents: {count}")
    print(f"Database summary: {summary}")


if __name__ == "__main__":
    main()
