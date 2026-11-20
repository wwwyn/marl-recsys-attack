#!/usr/bin/env bash
set -euo pipefail
MARL_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${MARL_SCRIPT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${MARL_PYTHON:-python}" -m surrogate_rec.evaluate_attack --use_rating 1 "$@"
