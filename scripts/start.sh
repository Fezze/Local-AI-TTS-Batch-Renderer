#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model_free_command=0
for argument in "$@"; do
  case "$argument" in
    -h|--help|--list-chapters|--wav-to-mp3|--wav-to-mp3=*)
      model_free_command=1
      break
      ;;
  esac
done
if [[ "$model_free_command" == "1" ]]; then
  exec ./.venv/bin/python ./md_to_audio.py "$@"
fi
doctor=check
if [[ "${SKIP_DOCTOR:-0}" == "1" ]]; then
  doctor=skip
fi
exec ./.venv/bin/python ./scripts/launch.py single "$doctor" "$@"
