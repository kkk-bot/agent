import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from evidence_calibration import (  # noqa: E402
    EVIDENCE_MIGRATION_ID,
    EVIDENCE_SCHEMA_VERSION,
)
from population_db import get_connection, init_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the Stage 10 evidence and calibration schema."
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
        }
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        migration = connection.execute(
            "SELECT migration_id FROM schema_migrations WHERE migration_id = ?",
            (EVIDENCE_MIGRATION_ID,),
        ).fetchone()
        source_count = connection.execute(
            "SELECT COUNT(*) FROM evidence_sources"
        ).fetchone()[0]
        claim_count = connection.execute(
            "SELECT COUNT(*) FROM evidence_claims"
        ).fetchone()[0]
        print(f"database={args.database}")
        print(f"user_version={version}")
        print(f"migration_applied={bool(migration)}")
        print(f"evidence_sources={source_count}")
        print(f"evidence_claims={claim_count}")
        print(f"domain_counts_unchanged={before == after}")
        print(f"before={before}")
        print(f"after={after}")
        if (
            version != EVIDENCE_SCHEMA_VERSION
            or not migration
            or source_count < 6
            or claim_count < 24
            or before != after
        ):
            raise SystemExit("Stage 10 migration verification failed")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
