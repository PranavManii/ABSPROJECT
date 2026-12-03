#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -d ".venv" ]; then
  python3.11 -m venv .venv || python3 -m venv .venv
fi

PY="$REPO_ROOT/.venv/bin/python"
"$PY" -m pip install --upgrade pip

if [ "${CPU_ONLY:-0}" = "1" ]; then
  "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

cd "$REPO_ROOT/backend"
if [ "${WITH_DEV:-0}" = "1" ]; then
  "$PY" -m pip install -e ".[dev]" --no-build-isolation
else
  "$PY" -m pip install -e . --no-build-isolation
fi

cd "$REPO_ROOT/frontend"
npm install

echo "Setup complete."
echo "Start backend: cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000"
echo "Start frontend: cd frontend && npm run dev"
