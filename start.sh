#!/usr/bin/env sh
set -eu

mkdir -p "${STORAGE_ROOT:-/tmp/cosmolens_storage}/uploads" \
         "${STORAGE_ROOT:-/tmp/cosmolens_storage}/workspaces" \
         "${STORAGE_ROOT:-/tmp/cosmolens_storage}/outputs" \
         "${STORAGE_ROOT:-/tmp/cosmolens_storage}/reports"

# Auto-detect Siril CLI if not pinned
if [ -z "${SIRIL_EXECUTABLE:-}" ] && command -v siril-cli >/dev/null 2>&1; then
  export SIRIL_EXECUTABLE="$(command -v siril-cli)"
fi

# Start persistent worker in background inside the same container
python backend/app/worker.py &
WORKER_PID=$!

cleanup() {
  kill -TERM "$WORKER_PID" 2>/dev/null || true
}
trap cleanup TERM INT

exec uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port "${PORT:-10000}" --workers 1
