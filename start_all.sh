#!/usr/bin/env bash
set -euo pipefail

# Resolve project directory (handles spaces in path)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==> Creating/updating virtual environment (.venv)"
python3 -m venv .venv

# Use venv's Python and Pip explicitly to avoid PATH issues
PY="${SCRIPT_DIR}/.venv/bin/python"
PIP="${SCRIPT_DIR}/.venv/bin/pip"

echo "==> Installing dependencies"
"$PIP" install --upgrade pip
"$PIP" install -r "${SCRIPT_DIR}/requirements.txt"

echo "==> Environment check (.env)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  echo "  .env present"
  # Show whether keys are detected without printing secrets
  DOTENV_PATH="${SCRIPT_DIR}/.env" "$PY" - <<'PY'
import os
from dotenv import load_dotenv

dotenv_path = os.environ.get('DOTENV_PATH')
if dotenv_path and os.path.isfile(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path, override=False)
url = os.getenv('SUPABASE_URL')
key = os.getenv('SUPABASE_API_KEY')
print(f"  SUPABASE_URL: {'set' if url else 'missing'}")
print(f"  SUPABASE_API_KEY: {'set' if key else 'missing'}")
PY
else
  echo "  .env missing (Supabase uploads will be skipped)"
fi

echo "==> Running quick webcam permission check (5s)"
BACKEND_FLAG=("--backend" "avfoundation")
if [[ "$(uname -s)" != "Darwin" ]]; then
  BACKEND_FLAG=("--backend" "any")
fi

set +e
"$PY" "${SCRIPT_DIR}/test_camera.py" "${BACKEND_FLAG[@]}" --duration 5 --no-preview
CAM_STATUS=$?
set -e

if [[ $CAM_STATUS -ne 0 ]]; then
  echo "!! Camera check failed. On macOS, grant Camera permission to Python/your IDE, then re-run."
  echo "   System Settings → Privacy & Security → Camera"
  echo "   You can also try: python3 test_camera.py --backend avfoundation --index 0"
else
  echo "==> Camera check passed"
fi

echo "==> Starting CCTV server (Ctrl+C to stop)"
"$PY" "${SCRIPT_DIR}/main.py"

