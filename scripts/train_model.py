#!/usr/bin/env python
"""Train and evaluate the e-commerce recommender.

Run from project root:
    PYTHONPATH=src python scripts/train_model.py --data-dir data --artifacts-dir artifacts

The script is optimised for a small VM:
- one shared LightGBM ranker instead of many item-specific models;
- compact temporal split;
- n_jobs=2 for LightGBM;
- item properties are streamed in chunks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecommerce_recommender.config import N_JOBS, RANDOM_STATE
from ecommerce_recommender.data import load_events, load_item_categories
from ecommerce_recommender.features import (
    blend_scores,
    build_feature_tables,
    build_period_dataset,
    get_feature_columns,
)
from ecommerce_recommender.metrics import evaluate_ranked_dataframe


def downcast_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce artifact size without losing meaningful precision."""
    frame = df.copy()
    for col in frame.select_dtypes(include=["float64"]).columns:
        frame[col] = frame[col].astype("float32")
    for col in frame.select_dtypes(include=["int64"]).columns:
        frame[col] = pd.to_numeric(frame[col], downcast="integer")
    return frame


def add_heuristic_score(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame["heuristic_score"] = (
        frame.get("source_recent", 0) * 10
        + frame.get("source_category", 0) * 5
        + frame["item_score"] * 0.0001
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--enable-mlflow", action="store_true")
    args = parser.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()

    events = load_events(args.data_dir)
    item_categories = load_item_categories(args.data_dir)

    train_df, train_truth, _ = build_period_dataset(
        events=events,
        item_categories=item_categories,
        feature_end="2015-08-01",
        label_end="2015-09-01",
        include_label_positives=True,
        candidate_params={
            "n_global": 80,
            "n_recent": 20,
            "n_category_items": 15,
            "n_top_categories": 3,
        },
    )
    val_df, val_truth, _ = build_period_dataset(
        events=events,
        item_categories=item_categories,
        feature_end="2015-09-01",
        label_end="2015-09-19",
        include_label_positives=False,
        candidate_params={
            "n_global": 120,
            "n_recent": 30,
            "n_category_items": 20,
            "n_top_categories": 3,
        },
    )

    feature_cols = get_feature_columns(train_df, val_df)
    X_train = train_df[feature_cols].astype("float32")
    y_train = train_df["label"].astype("int8")
    X_val = val_df[feature_cols].astype("float32")
    y_val = val_df["label"].astype("int8")

    known_validation_users = set(
        events.loc[events["datetime"] < pd.Timestamp("2015-09-01"), "visitorid"].astype(int)
    )
    known_truth = {
        int(user_id): items
        for user_id, items in val_truth.items()
        if int(user_id) in known_validation_users
    }

    val_df = add_heuristic_score(val_df)

    model_metrics: list[dict[str, float | str]] = []

    for name, score_col in [
        ("popularity", "item_score"),
        ("heuristic_rules", "heuristic_score"),
    ]:
        all_metrics = evaluate_ranked_dataframe(val_df, val_truth, score_col, k=10)
        known_metrics = evaluate_ranked_dataframe(
            val_df[val_df["visitorid"].isin(known_truth.keys())],
            known_truth,
            score_col,
            k=10,
        )
        model_metrics.append(
            {
                "model": name,
                "MAP@10_all": all_metrics["map@10"],
                "Recall@10_all": all_metrics["recall@10"],
                "HitRate@10_all": all_metrics["hit_rate@10"],
                "MAP@10_known": known_metrics["map@10"],
                "Recall@10_known": known_metrics["recall@10"],
                "HitRate@10_known": known_metrics["hit_rate@10"],
            }
        )

    logistic = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    logistic.fit(X_train, y_train)
    val_df["logreg_score"] = logistic.predict_proba(X_val)[:, 1]
    all_metrics = evaluate_ranked_dataframe(val_df, val_truth, "logreg_score", k=10)
    known_metrics = evaluate_ranked_dataframe(
        val_df[val_df["visitorid"].isin(known_truth.keys())],
        known_truth,
        "logreg_score",
        k=10,
    )
    model_metrics.append(
        {
            "model": "logistic_regression",
            "MAP@10_all": all_metrics["map@10"],
            "Recall@10_all": all_metrics["recall@10"],
            "HitRate@10_all": all_metrics["hit_rate@10"],
            "MAP@10_known": known_metrics["map@10"],
            "Recall@10_known": known_metrics["recall@10"],
            "HitRate@10_known": known_metrics["hit_rate@10"],
        }
    )

    scale_pos_weight = (len(y_train) - int(y_train.sum())) / max(1, int(y_train.sum()))
    search_space = [
        {
            "name": "lgbm_small_regularized",
            "n_estimators": 120,
            "learning_rate": 0.06,
            "num_leaves": 15,
            "max_depth": 5,
            "min_child_samples": 40,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        },
        {
            "name": "lgbm_medium",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 30,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        },
        {
            "name": "lgbm_slow_regularized",
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 7,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.2,
            "reg_lambda": 2.0,
        },
    ]

    best_model = None
    best_row: dict[str, float | str] | None = None
    best_scores = None
    alpha = 0.7
    item_score_log_max = float(np.log1p(val_df["item_score"].max())) + 1e-9

    for params in search_space:
        params = params.copy()
        name = str(params.pop("name"))
        model = LGBMClassifier(
            objective="binary",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbose=-1,
            **params,
        )
        model.fit(X_train, y_train)
        raw_scores = model.predict_proba(X_val)[:, 1]
        val_df[f"{name}_raw_score"] = raw_scores
        val_df[f"{name}_score"] = blend_scores(
            raw_scores,
            val_df,
            alpha=alpha,
            item_score_log_max=item_score_log_max,
        )

        all_metrics = evaluate_ranked_dataframe(val_df, val_truth, f"{name}_score", k=10)
        known_metrics = evaluate_ranked_dataframe(
            val_df[val_df["visitorid"].isin(known_truth.keys())],
            known_truth,
            f"{name}_score",
            k=10,
        )

        row = {
            "model": name,
            "candidate_AUC": float(roc_auc_score(y_val, raw_scores)),
            "candidate_AP": float(average_precision_score(y_val, raw_scores)),
            "MAP@10_all": all_metrics["map@10"],
            "Recall@10_all": all_metrics["recall@10"],
            "HitRate@10_all": all_metrics["hit_rate@10"],
            "MAP@10_known": known_metrics["map@10"],
            "Recall@10_known": known_metrics["recall@10"],
            "HitRate@10_known": known_metrics["hit_rate@10"],
        }
        model_metrics.append(row)

        if best_row is None or row["MAP@10_known"] > best_row["MAP@10_known"]:
            best_row = row
            best_model = model
            best_scores = raw_scores

    assert best_model is not None
    assert best_row is not None

    # Rebuild serving statistics using all available interactions.
    serving_cutoff = int((events["datetime"].max() + pd.Timedelta(milliseconds=1)).timestamp() * 1000)
    serving_tables = build_feature_tables(events, item_categories, serving_cutoff)

    item_stats = downcast_frame(serving_tables["item_stats"])
    category_stats = downcast_frame(serving_tables["category_stats"])
    item_categories = downcast_frame(item_categories)

    artifact = {
        "model": best_model,
        "feature_cols": feature_cols,
        "item_stats": item_stats,
        "category_stats": category_stats,
        "item_categories": item_categories,
        "global_top": serving_tables["global_top"],
        "category_top_items": serving_tables["category_top_items"],
        "blend_alpha": alpha,
        "item_score_log_max": float(np.log1p(item_stats["item_score"].max())) + 1e-9,
        "metadata": {
            "model_version": "1.0.0",
            "target": "next-period addtocart or transaction",
            "chosen_model": best_row["model"],
            "primary_metric": "MAP@10_known",
            "trained_at_unix": time.time(),
            "fit_seconds_total": time.time() - started_at,
            "feature_columns": feature_cols,
            "data_period_min": str(events["datetime"].min()),
            "data_period_max": str(events["datetime"].max()),
        },
    }

    model_path = args.artifacts_dir / "ecommerce_recommender.joblib"
    joblib.dump(artifact, model_path, compress=3)

    metrics = {
        "final_model": best_row,
        "all_models": model_metrics,
        "validation": {
            "candidate_rows": int(len(val_df)),
            "positive_candidate_rows": int(y_val.sum()),
            "truth_users_all": int(len(val_truth)),
            "truth_users_known": int(len(known_truth)),
            "truth_items_all": int(sum(len(v) for v in val_truth.values())),
            "truth_items_known": int(sum(len(v) for v in known_truth.values())),
        },
        "artifact_path": str(model_path),
    }

    with (args.artifacts_dir / "metrics.json").open("w", encoding="utf-8") as file_obj:
        json.dump(metrics, file_obj, ensure_ascii=False, indent=2)

    feature_importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": best_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(args.artifacts_dir / "feature_importance.csv", index=False)

    if args.enable_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("ecommerce-product-recommendations")
            with mlflow.start_run(run_name="final_blended_lgbm_ranker"):
                mlflow.log_params(best_model.get_params())
                mlflow.log_param("blend_alpha", alpha)
                mlflow.log_metrics(
                    {
                        "MAP10_known": float(best_row["MAP@10_known"]),
                        "Recall10_known": float(best_row["Recall@10_known"]),
                        "MAP10_all": float(best_row["MAP@10_all"]),
                        "Recall10_all": float(best_row["Recall@10_all"]),
                    }
                )
                mlflow.log_artifact(str(model_path))
                mlflow.log_artifact(str(args.artifacts_dir / "metrics.json"))
                mlflow.log_artifact(str(args.artifacts_dir / "feature_importance.csv"))
        except Exception as exc:
            print(f"MLflow logging skipped: {exc}")

    print(json.dumps(metrics["final_model"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
