"""Airflow DAG for scheduled recommender retraining.

Place this file into the Airflow DAGs folder. The DAG assumes that the project
repository is available on the scheduler/worker host and that data/archive.zip
is refreshed by an upstream ingestion process.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_DIR = "/opt/ecommerce_product_recommendation_project"

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="ecommerce_recommender_weekly_retrain",
    description="Weekly retraining pipeline for product recommendations",
    default_args=default_args,
    schedule_interval="0 3 * * 1",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["recommender", "ecommerce", "lightgbm"],
) as dag:
    validate_data = BashOperator(
        task_id="validate_raw_data",
        bash_command=(
            f"test -f {PROJECT_DIR}/data/archive.zip && "
            f"cd {PROJECT_DIR} && unzip -l data/archive.zip | "
            "grep -E 'events.csv|category_tree.csv|item_properties_part1.csv|item_properties_part2.csv'"
        ),
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "PYTHONPATH=src python scripts/train_model.py "
            "--data-dir data --artifacts-dir artifacts --reports-dir reports --enable-mlflow"
        ),
    )

    smoke_test_api = BashOperator(
        task_id="smoke_test_artifact",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "PYTHONPATH=src python - <<'PY'\n"
            "from ecommerce_recommender.model import EcommerceProductRecommender\n"
            "model = EcommerceProductRecommender.load('artifacts/ecommerce_recommender.joblib')\n"
            "print(model.recommend(history=[{'itemid': 355908, 'event': 'view'}], top_k=3))\n"
            "PY"
        ),
    )

    validate_data >> train_model >> smoke_test_api
