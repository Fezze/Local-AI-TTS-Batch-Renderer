#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if (( $# > 1 )) || [[ $# == 1 && "$1" != "--dev" ]]; then
  echo "Usage: setup.sh [--dev]" >&2
  exit 2
fi

find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [ -x "$HOME/.local/bin/uv" ]; then
    printf '%s\n' "$HOME/.local/bin/uv"
    return 0
  fi
  if [ -x "$HOME/snap/code/current/.local/bin/uv" ]; then
    printf '%s\n' "$HOME/snap/code/current/.local/bin/uv"
    return 0
  fi
  return 1
}

install_uv() (
  local installer
  installer="$(mktemp)"
  trap 'rm -f "$installer"' EXIT
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf --connect-timeout 15 --max-time 120 -o "$installer" https://astral.sh/uv/install.sh || return 1
  elif command -v wget >/dev/null 2>&1; then
    wget --timeout=30 --tries=2 -O "$installer" https://astral.sh/uv/install.sh || return 1
  else
    return 1
  fi
  sh "$installer"
)

if [[ -L .venv || ( -e .venv && ! -d .venv ) ]]; then
  echo "Expected .venv to be a local directory." >&2
  exit 2
fi
if ! mkdir .setup-lock; then
  echo "Another setup may be active. Check .setup-lock before retrying." >&2
  exit 2
fi
trap 'rmdir .setup-lock' EXIT

venv_python_ready() {
  [[ -x ./.venv/bin/python ]] && ./.venv/bin/python -I -c '
import pathlib, sys
sys.exit(not (sys.version_info >= (3, 11) and pathlib.Path(sys.prefix).resolve() == pathlib.Path(".venv").resolve()))
'
}

if [[ -d ".venv" ]] && ! venv_python_ready; then
  echo "Existing .venv is broken; recreating it." >&2
  backup="$(mktemp -d .venv-backup.XXXXXXXX)"
  mv .venv "$backup/environment"
  echo "Previous environment saved in $backup/environment" >&2
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [ ! -d ".venv" ]; then
  if [ -n "$PYTHON_BIN" ]; then
    "$PYTHON_BIN" -m venv .venv
  elif command -v python3.12 >/dev/null 2>&1 && python3.12 -c 'import venv, ensurepip' 2>/dev/null; then
    python3.12 -m venv .venv
  elif command -v python3.11 >/dev/null 2>&1 && python3.11 -c 'import venv, ensurepip' 2>/dev/null; then
    python3.11 -m venv .venv
  else
    UV_BIN="$(find_uv || true)"
    if [ -z "$UV_BIN" ]; then
      install_uv || { echo "Install uv or Python 3.11+ with venv." >&2; exit 2; }
      UV_BIN="$(find_uv || true)"
    fi
    if [ -z "$UV_BIN" ]; then
      echo "Could not create .venv. Install python3.12-venv or uv, then rerun setup." >&2
      exit 2
    fi
    "$UV_BIN" python install 3.12
    "$UV_BIN" venv --seed --python 3.12 .venv
  fi
fi
venv_python_ready || { echo "Expected Python 3.11+ inside .venv" >&2; exit 2; }
python_bin=./.venv/bin/python
requirements=(-r requirements.txt)
if [[ "${1:-}" == "--dev" ]]; then
  requirements+=(-r requirements-dev.txt)
fi
uv_bin="$(find_uv || true)"
if [[ -n "$uv_bin" ]]; then
  "$uv_bin" pip install --python "$python_bin" "${requirements[@]}"
else
  "$python_bin" -m pip --version >/dev/null 2>&1 || "$python_bin" -m ensurepip
  "$python_bin" -m pip install "${requirements[@]}"
fi
if ! "$python_bin" scripts/check_runtime.py; then
  gpu_spec="$(grep '^onnxruntime-gpu==' requirements.txt)"
  if [[ -n "$uv_bin" ]]; then
    "$uv_bin" pip install --python "$python_bin" --reinstall --no-deps "$gpu_spec"
  else
    "$python_bin" -m pip install --force-reinstall --no-deps "$gpu_spec"
  fi
  "$python_bin" scripts/check_runtime.py
fi
