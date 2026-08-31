#!/bin/zsh

set -eu

PROJECT_DIR="${0:A:h:h}"
DATABASE_PATH="${1:-$PROJECT_DIR/database/population-stage13.db}"
LOG_PATH="${2:-$PROJECT_DIR/logs/uvicorn-8011.log}"
PID_PATH="${3:-$PROJECT_DIR/logs/uvicorn-8011.pid}"
PYTHON_PATH="$PROJECT_DIR/.venv/bin/python"

if [[ "$DATABASE_PATH" != /* ]]; then
  DATABASE_PATH="$PROJECT_DIR/$DATABASE_PATH"
fi

cd "$PROJECT_DIR"
echo "$$" > "$PID_PATH"
exec env SYNTHETIC_POPULATION_DB="$DATABASE_PATH" \
  "$PYTHON_PATH" -m uvicorn main:app --host 127.0.0.1 --port 8011 \
  >> "$LOG_PATH" 2>&1
