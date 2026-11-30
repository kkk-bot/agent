#!/bin/zsh

set -eu

PROJECT_DIR="${0:A:h:h}"
SESSION_NAME="synthetic-agent-8011"
SERVER_HOST="127.0.0.1"
SERVER_PORT="8011"
PYTHON_PATH="$PROJECT_DIR/.venv/bin/python"
RUNNER_PATH="$PROJECT_DIR/scripts/run_server_8011.sh"
DATABASE_PATH="${SYNTHETIC_POPULATION_DB:-$PROJECT_DIR/database/population-stage13.db}"
LOG_PATH="$PROJECT_DIR/logs/uvicorn-8011.log"
PID_PATH="$PROJECT_DIR/logs/uvicorn-8011.pid"
HEALTH_URL="http://$SERVER_HOST:$SERVER_PORT/health"

if [[ "$DATABASE_PATH" != /* ]]; then
  DATABASE_PATH="$PROJECT_DIR/$DATABASE_PATH"
fi

screen_running() {
  /usr/bin/screen -ls 2>/dev/null \
    | /usr/bin/grep -Eq "[[:digit:]]+[.]${SESSION_NAME}[[:space:]]"
}

health_ok() {
  /usr/bin/curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

managed_pid() {
  local pid command cwd
  if [[ ! -f "$PID_PATH" ]]; then
    return 1
  fi
  pid="$(<"$PID_PATH")"
  if [[ "$pid" != <-> ]]; then
    return 1
  fi
  command="$(/bin/ps -p "$pid" -o command= 2>/dev/null || true)"
  if [[ "$command" != *"-m uvicorn main:app"* || "$command" != *"--port 8011"* ]]; then
    return 1
  fi
  cwd="$(
    /usr/sbin/lsof -a -p "$pid" -d cwd -Fn 2>/dev/null \
      | /usr/bin/sed -n 's/^n//p'
  )"
  if [[ "$cwd" != "$PROJECT_DIR" ]]; then
    return 1
  fi
  echo "$pid"
}

wait_for_health() {
  local attempt
  for attempt in {1..50}; do
    if health_ok; then
      return 0
    fi
    /bin/sleep 0.2
  done
  return 1
}

wait_for_stop() {
  local attempt
  for attempt in {1..25}; do
    if ! health_ok && ! managed_pid >/dev/null; then
      return 0
    fi
    /bin/sleep 0.2
  done
  return 1
}

start_server() {
  local pid=""
  pid="$(managed_pid || true)"
  if health_ok; then
    if screen_running && [[ -n "$pid" ]]; then
      echo "8011 服务已在运行：$HEALTH_URL"
      return 0
    fi
    echo "8011 已被非托管进程占用；为避免停止错误进程，本脚本未做修改。" >&2
    return 1
  fi

  if screen_running; then
    echo "发现无健康响应的旧 screen 会话，正在清理后重启。"
    stop_server
  fi

  if [[ ! -x "$PYTHON_PATH" ]]; then
    echo "虚拟环境不可用：$PYTHON_PATH" >&2
    echo "请先修复或重建 .venv。" >&2
    return 1
  fi
  if [[ ! -x "$RUNNER_PATH" ]]; then
    echo "服务运行脚本不可执行：$RUNNER_PATH" >&2
    return 1
  fi
  if [[ ! -f "$DATABASE_PATH" ]]; then
    echo "数据库不存在：$DATABASE_PATH" >&2
    return 1
  fi
  if ! "$PYTHON_PATH" -c "import fastapi, httpx, uvicorn" >/dev/null 2>&1; then
    echo "虚拟环境缺少 fastapi、httpx 或 uvicorn，请检查 requirements.txt。" >&2
    return 1
  fi

  /bin/mkdir -p "$PROJECT_DIR/logs"
  /usr/bin/screen -dmS "$SESSION_NAME" \
    /bin/zsh "$RUNNER_PATH" "$DATABASE_PATH" "$LOG_PATH" "$PID_PATH" \
    </dev/null >/dev/null 2>&1

  if wait_for_health; then
    echo "8011 服务已由 detached screen 托管：$HEALTH_URL"
    echo "页面：http://$SERVER_HOST:$SERVER_PORT/#workspace=research-agent"
    echo "日志：$LOG_PATH"
    return 0
  fi

  echo "8011 服务未能通过健康检查。最近日志：" >&2
  if [[ -f "$LOG_PATH" ]]; then
    /usr/bin/tail -n 40 "$LOG_PATH" >&2
  fi
  stop_server || true
  return 1
}

stop_server() {
  local pid=""
  pid="$(managed_pid || true)"
  if screen_running && [[ -z "$pid" ]]; then
    echo "发现同名 screen 会话，但无法验证其 PID、命令和工作目录；拒绝停止。" >&2
    return 1
  fi
  if ! screen_running && [[ -z "$pid" ]]; then
    if health_ok; then
      echo "8011 由非托管进程提供服务；本脚本不会停止它。" >&2
      return 1
    fi
    echo "8011 服务未运行。"
    return 0
  fi

  if screen_running; then
    /usr/bin/screen -S "$SESSION_NAME" -p 0 -X stuff $'\003'
  elif [[ -n "$pid" ]]; then
    /bin/kill -TERM "$pid"
  fi
  if wait_for_stop; then
    if screen_running; then
      /usr/bin/screen -S "$SESSION_NAME" -X quit || true
    fi
    /bin/rm -f "$PID_PATH"
    echo "8011 screen 服务已停止。"
    return 0
  fi
  echo "已向受管服务发送停止信号，但 8011 仍有健康响应。" >&2
  return 1
}

show_status() {
  local pid=""
  pid="$(managed_pid || true)"
  if screen_running && health_ok && [[ -n "$pid" ]]; then
    echo "状态：运行中（screen: $SESSION_NAME）"
    echo "健康检查：$HEALTH_URL"
    echo "数据库：$DATABASE_PATH"
    echo "日志：$LOG_PATH"
    return 0
  fi
  if screen_running && health_ok; then
    echo "状态：同名 screen 和 8011 均存在，但无法验证受管 PID；请人工检查。" >&2
    return 1
  fi
  if screen_running; then
    echo "状态：screen 会话存在，但健康检查失败。" >&2
    echo "请运行：$0 logs" >&2
    return 1
  fi
  if health_ok && [[ -n "$pid" ]]; then
    echo "状态：服务可访问，但 screen 会话已丢失；可用 stop 后重新 start。" >&2
    return 1
  fi
  if health_ok; then
    echo "状态：8011 可访问，但不是由 $SESSION_NAME 管理。" >&2
    return 1
  fi
  echo "状态：未运行。"
  return 1
}

show_logs() {
  if [[ ! -f "$LOG_PATH" ]]; then
    echo "尚无日志：$LOG_PATH"
    return 0
  fi
  /usr/bin/tail -n 80 "$LOG_PATH"
}

show_help() {
  echo "用法：$0 {start|status|restart|stop|logs}"
  echo "默认数据库：$DATABASE_PATH"
}

case "${1:-}" in
  start)
    start_server
    ;;
  status)
    show_status
    ;;
  restart)
    stop_server
    start_server
    ;;
  stop)
    stop_server
    ;;
  logs)
    show_logs
    ;;
  *)
    show_help
    exit 2
    ;;
esac
