#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"

python scripts/train_model.py       --data-dir data       --artifacts-dir artifacts       --reports-dir reports       "$@"
