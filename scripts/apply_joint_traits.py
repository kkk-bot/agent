import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from population_db import (  # noqa: E402
    get_connection,
    init_database,
    migrate_agents_to_active_joint_trait_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply the active versioned joint trait model while preserving "
            "demographic-group weighted means."
        )
    )
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument(
        "--database",
        type=Path,
        default=ROOT_DIR / "database" / "population.db",
        help="SQLite database path. Use a copied database for migration QA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    connection = get_connection(args.database)
    init_database(connection)
    try:
        result = migrate_agents_to_active_joint_trait_model(
            connection, year=args.year
        )
    finally:
        connection.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
