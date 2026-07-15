import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import (  # noqa: E402
    generate_synthetic_agents,
    get_active_population_base,
    get_connection,
    get_database_summary,
    init_database,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild the active non-overlapping population base."
    )
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--min-weight", type=float, default=5000.0)
    parser.add_argument("--version", default=None)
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
        before = get_database_summary(connection)
        generated = generate_synthetic_agents(
            connection,
            year=args.year,
            version=version,
            min_weight=args.min_weight,
        )
        after = get_database_summary(connection)
        population_base = get_active_population_base(connection)
    finally:
        connection.close()

    print(f"Population base version: {population_base['population_base_version_id']}")
    print(f"Generation version: {version}")
    print(f"Generated agents: {generated}")
    print(f"Before: {before}")
    print(f"After: {after}")


if __name__ == "__main__":
    main()
