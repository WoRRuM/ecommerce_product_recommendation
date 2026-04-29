#!/usr/bin/env bash
set -euo pipefail

export MLFLOW_BACKEND_STORE_URI="${MLFLOW_BACKEND_STORE_URI:-sqlite:///mlflow.db}"
export MLFLOW_ARTIFACT_ROOT="${MLFLOW_ARTIFACT_ROOT:-./mlruns}"
export MLFLOW_HOST="${MLFLOW_HOST:-0.0.0.0}"
export MLFLOW_PORT="${MLFLOW_PORT:-5000}"

mkdir -p "${MLFLOW_ARTIFACT_ROOT}"

mlflow server       --backend-store-uri "${MLFLOW_BACKEND_STORE_URI}"       --default-artifact-root "${MLFLOW_ARTIFACT_ROOT}"       --host "${MLFLOW_HOST}"       --port "${MLFLOW_PORT}"
