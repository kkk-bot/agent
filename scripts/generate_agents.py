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
        default=None,
        help="Generation version label. Defaults to the dominant existing version, or v2_source_calibrated for a fresh database.",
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
        existing = connection.execute(
            """
            SELECT version, COUNT(*) AS agent_count
            FROM synthetic_agents
            WHERE year = ?
            GROUP BY version
            ORDER BY agent_count DESC
            LIMIT 1
            """,
            (args.year,),
        ).fetchone()
        version = args.version or (
            existing["version"] if existing is not None else "v2_source_calibrated"
        )
        count = generate_synthetic_agents(
            connection,
            year=args.year,
            version=version,
            min_weight=args.min_weight,
        )
        summary = get_database_summary(connection)
    finally:
        connection.close()

    print(f"Generated synthetic agents: {count}")
    print(f"Generation version: {version}")
    print(f"Database summary: {summary}")


if __name__ == "__main__":
    main()
