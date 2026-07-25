import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import get_connection, init_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the Stage 6 behavior journey schema."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("database/population.db"),
    )
    args = parser.parse_args()

    connection = get_connection(args.database)
    try:
        init_database(connection)
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        migration = connection.execute(
            """
            SELECT migration_id
            FROM schema_migrations
            WHERE migration_id = 'stage_6_behavior_journey_v1'
            """
        ).fetchone()
        print(f"database={args.database}")
        print(f"user_version={version}")
        print(f"migration_applied={bool(migration)}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
