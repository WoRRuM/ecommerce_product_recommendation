#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"
export MODEL_PATH="${MODEL_PATH:-artifacts/ecommerce_recommender.joblib}"

uvicorn ecommerce_recommender.service:app --host 0.0.0.0 --port 8000
