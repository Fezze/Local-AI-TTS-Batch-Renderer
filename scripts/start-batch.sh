#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model_free_command=0
for argument in "$@"; do
  case "$argument" in
    -h|--help)
      model_free_command=1
      break
      ;;
  esac
done
if [[ "$model_free_command" == "1" ]]; then
  exec ./.venv/bin/python ./run_tts_batch.py "$@"
fi
doctor=check
if [[ "${SKIP_DOCTOR:-0}" == "1" ]]; then
  doctor=skip
fi
exec ./.venv/bin/python ./scripts/launch.py batch "$doctor" "$@"
