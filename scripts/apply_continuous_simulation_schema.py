import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from continuous_simulation import CONTINUOUS_MIGRATION_ID  # noqa: E402
from population_db import get_connection, init_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the Stage 8 continuous Agent simulation schema."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("database/population.db"),
    )
    args = parser.parse_args()

    connection = get_connection(args.database)
    try:
        before = {
            "population_cells": connection.execute(
                "SELECT COUNT(*) FROM population_cells"
            ).fetchone()[0],
            "synthetic_agents": connection.execute(
                "SELECT COUNT(*) FROM synthetic_agents"
            ).fetchone()[0],
            "represented_weight": connection.execute(
                "SELECT COALESCE(SUM(weight), 0) FROM synthetic_agents"
            ).fetchone()[0],
            "baseline_observations": connection.execute(
                "SELECT COUNT(*) FROM baseline_observations"
            ).fetchone()[0],
            "foreign_key_warnings": len(
                connection.execute("PRAGMA foreign_key_check").fetchall()
            ),
        }
        init_database(connection)
        after = {
            "population_cells": connection.execute(
                "SELECT COUNT(*) FROM population_cells"
            ).fetchone()[0],
            "synthetic_agents": connection.execute(
                "SELECT COUNT(*) FROM synthetic_agents"
            ).fetchone()[0],
            "represented_weight": connection.execute(
                "SELECT COALESCE(SUM(weight), 0) FROM synthetic_agents"
            ).fetchone()[0],
            "baseline_observations": connection.execute(
                "SELECT COUNT(*) FROM baseline_observations"
            ).fetchone()[0],
            "foreign_key_warnings": len(
                connection.execute("PRAGMA foreign_key_check").fetchall()
            ),
        }
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        migration = connection.execute(
            """
            SELECT migration_id
            FROM schema_migrations
            WHERE migration_id = ?
            """,
            (CONTINUOUS_MIGRATION_ID,),
        ).fetchone()
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        unchanged = before == after
        print(f"database={args.database}")
        print(f"user_version={version}")
        print(f"migration_applied={bool(migration)}")
        print(f"integrity_check={integrity}")
        print(f"domain_counts_unchanged={unchanged}")
        print(f"before={before}")
        print(f"after={after}")
        if version != 7 or not migration or integrity != "ok" or not unchanged:
            raise SystemExit("Stage 8 migration verification failed")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
