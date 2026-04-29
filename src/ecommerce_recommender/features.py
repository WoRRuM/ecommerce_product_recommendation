"""Feature engineering and candidate generation.

The recommender uses a two-stage design:
1. Generate a small, business-reasonable candidate set.
2. Rank candidates with a LightGBM binary ranker and a simple behavioural
   blend score.

This design avoids scoring all 235k items for every user and fits weak VMs.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import EVENT_WEIGHTS, POSITIVE_EVENTS, RANDOM_STATE
from .metrics import truth_from_events


def add_event_weight(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    frame["event_weight"] = frame["event"].map(EVENT_WEIGHTS).astype("float32")
    return frame


def prepare_feature_frame(
    feature_events: pd.DataFrame,
    item_categories: pd.DataFrame,
) -> pd.DataFrame:
    frame = add_event_weight(feature_events)
    return frame.merge(item_categories, on="itemid", how="left")


def build_feature_tables(
    feature_events: pd.DataFrame,
    item_categories: pd.DataFrame,
    cutoff_ts: int,
    global_top_n: int = 200,
    category_top_n: int = 30,
) -> dict[str, object]:
    """Build aggregate tables for ranking features and candidate generation."""
    frame = prepare_feature_frame(feature_events, item_categories)

    item_counts = frame.groupby(["itemid", "event"], observed=True).size().unstack(fill_value=0)
    for col in ("view", "addtocart", "transaction"):
        if col not in item_counts.columns:
            item_counts[col] = 0
    item_counts = (
        item_counts[["view", "addtocart", "transaction"]]
        .rename(
            columns={
                "view": "item_view_count",
                "addtocart": "item_cart_count",
                "transaction": "item_tx_count",
            }
        )
        .reset_index()
    )

    item_score = (
        frame.groupby("itemid", observed=True)["event_weight"]
        .sum()
        .rename("item_score")
        .reset_index()
    )
    item_users = (
        frame.groupby("itemid", observed=True)["visitorid"]
        .nunique()
        .rename("item_user_count")
        .reset_index()
    )
    item_last = (
        frame.groupby("itemid", observed=True)["timestamp"]
        .max()
        .rename("item_last_ts")
        .reset_index()
    )

    item_stats = (
        item_counts.merge(item_score, on="itemid", how="outer")
        .merge(item_users, on="itemid", how="outer")
        .merge(item_last, on="itemid", how="outer")
        .merge(item_categories.drop_duplicates("itemid"), on="itemid", how="left")
    )
    item_stats["item_cart_rate"] = item_stats["item_cart_count"] / (
        item_stats["item_view_count"] + 1
    )
    item_stats["item_tx_rate"] = item_stats["item_tx_count"] / (
        item_stats["item_view_count"] + 1
    )
    item_stats["item_recency_days"] = (cutoff_ts - item_stats["item_last_ts"]) / 86_400_000.0

    category_stats = (
        frame.dropna(subset=["categoryid"])
        .groupby("categoryid", observed=True)
        .agg(
            cat_score=("event_weight", "sum"),
            cat_events=("event_weight", "size"),
            cat_users=("visitorid", "nunique"),
            cat_cart_count=("event", lambda values: (values == "addtocart").sum()),
            cat_tx_count=("event", lambda values: (values == "transaction").sum()),
        )
        .reset_index()
    )
    category_stats["cat_cart_rate"] = category_stats["cat_cart_count"] / (
        category_stats["cat_events"] + 1
    )

    user_counts = frame.groupby(["visitorid", "event"], observed=True).size().unstack(fill_value=0)
    for col in ("view", "addtocart", "transaction"):
        if col not in user_counts.columns:
            user_counts[col] = 0
    user_counts = (
        user_counts[["view", "addtocart", "transaction"]]
        .rename(
            columns={
                "view": "user_view_count",
                "addtocart": "user_cart_count",
                "transaction": "user_tx_count",
            }
        )
        .reset_index()
    )
    user_other = (
        frame.groupby("visitorid", observed=True)
        .agg(
            user_score=("event_weight", "sum"),
            user_distinct_items=("itemid", "nunique"),
            user_last_ts=("timestamp", "max"),
        )
        .reset_index()
    )
    user_stats = user_counts.merge(user_other, on="visitorid", how="outer")
    user_stats["user_recency_days"] = (cutoff_ts - user_stats["user_last_ts"]) / 86_400_000.0

    sorted_items = item_stats.sort_values(["categoryid", "item_score"], ascending=[True, False])
    category_top_items: dict[int, list[int]] = {}
    for category_id, group in sorted_items.dropna(subset=["categoryid"]).groupby(
        "categoryid", sort=False
    ):
        category_top_items[int(category_id)] = (
            group["itemid"].head(category_top_n).astype("int32").tolist()
        )

    global_top = (
        item_stats.sort_values("item_score", ascending=False)["itemid"]
        .head(global_top_n)
        .astype("int32")
        .tolist()
    )

    return {
        "item_stats": item_stats,
        "user_stats": user_stats,
        "category_stats": category_stats,
        "category_top_items": category_top_items,
        "global_top": global_top,
        "feature_frame": frame,
    }


def generate_candidates(
    feature_events: pd.DataFrame,
    item_categories: pd.DataFrame,
    item_stats: pd.DataFrame,
    category_top_items: Mapping[int, Sequence[int]],
    global_top: Sequence[int],
    users: Sequence[int],
    label_truth: Mapping[int, set[int]] | None = None,
    include_label_positives: bool = False,
    n_global: int = 80,
    n_recent: int = 20,
    n_category_items: int = 15,
    n_top_categories: int = 3,
) -> pd.DataFrame:
    """Create candidate items for selected users."""
    if len(users) == 0:
        return pd.DataFrame(columns=["visitorid", "itemid"])

    users_array = np.array(list(users), dtype=np.int32)
    parts: list[pd.DataFrame] = []

    top_global = np.array(list(global_top)[:n_global], dtype=np.int32)
    if len(top_global) > 0:
        parts.append(
            pd.DataFrame(
                {
                    "visitorid": np.repeat(users_array, len(top_global)),
                    "itemid": np.tile(top_global, len(users_array)),
                    "source_global": 1,
                }
            )
        )

    feature_for_users = feature_events.loc[
        feature_events["visitorid"].isin(users_array),
        ["visitorid", "itemid", "timestamp", "event"],
    ].copy()

    if not feature_for_users.empty:
        recent = (
            feature_for_users.sort_values(["visitorid", "timestamp"], ascending=[True, False])
            .drop_duplicates(["visitorid", "itemid"])
            .groupby("visitorid")
            .head(n_recent)[["visitorid", "itemid"]]
        )
        recent["source_recent"] = 1
        parts.append(recent)

        with_categories = (
            feature_for_users.merge(item_categories, on="itemid", how="left")
            .dropna(subset=["categoryid"])
            .copy()
        )
        if not with_categories.empty:
            with_categories["event_weight"] = (
                with_categories["event"].map(EVENT_WEIGHTS).astype("float32")
            )
            top_categories = (
                with_categories.groupby(["visitorid", "categoryid"], observed=True)["event_weight"]
                .sum()
                .reset_index()
                .sort_values(["visitorid", "event_weight"], ascending=[True, False])
                .groupby("visitorid")
                .head(n_top_categories)
            )

            rows: list[tuple[int, int, int]] = []
            for row in top_categories.itertuples(index=False):
                items = list(category_top_items.get(int(row.categoryid), []))[:n_category_items]
                rows.extend((int(row.visitorid), int(item_id), 1) for item_id in items)

            if rows:
                parts.append(pd.DataFrame(rows, columns=["visitorid", "itemid", "source_category"]))

    if include_label_positives and label_truth:
        rows = [
            (int(user_id), int(item_id), 1)
            for user_id, items in label_truth.items()
            for item_id in items
        ]
        if rows:
            parts.append(
                pd.DataFrame(rows, columns=["visitorid", "itemid", "source_label_positive"])
            )

    if not parts:
        return pd.DataFrame(columns=["visitorid", "itemid"])

    candidates = pd.concat(parts, ignore_index=True)
    source_cols = [col for col in candidates.columns if col.startswith("source_")]
    return candidates.groupby(["visitorid", "itemid"], as_index=False)[source_cols].max()


def add_candidate_features(
    candidates: pd.DataFrame,
    feature_events: pd.DataFrame,
    item_categories: pd.DataFrame,
    item_stats: pd.DataFrame,
    user_stats: pd.DataFrame,
    category_stats: pd.DataFrame,
    cutoff_ts: int,
    truth: Mapping[int, set[int]] | None = None,
) -> pd.DataFrame:
    """Attach ranking features and labels to candidate rows."""
    df = candidates.copy()

    if truth is not None:
        positives = [
            (int(user_id), int(item_id))
            for user_id, items in truth.items()
            for item_id in items
        ]
        positive_df = pd.DataFrame(positives, columns=["visitorid", "itemid"])
        positive_df["label"] = 1
        df = df.merge(positive_df, on=["visitorid", "itemid"], how="left")
        df["label"] = df["label"].fillna(0).astype("int8")

    feature_for_users = feature_events[
        feature_events["visitorid"].isin(df["visitorid"].unique())
    ].copy()
    feature_for_users["event_weight"] = (
        feature_for_users["event"].map(EVENT_WEIGHTS).astype("float32")
    )

    pair_counts = (
        feature_for_users.groupby(["visitorid", "itemid", "event"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    for col in ("view", "addtocart", "transaction"):
        if col not in pair_counts.columns:
            pair_counts[col] = 0
    pair_counts = (
        pair_counts[["view", "addtocart", "transaction"]]
        .rename(
            columns={
                "view": "ui_view_count",
                "addtocart": "ui_cart_count",
                "transaction": "ui_tx_count",
            }
        )
        .reset_index()
    )
    pair_other = (
        feature_for_users.groupby(["visitorid", "itemid"], observed=True)
        .agg(ui_score=("event_weight", "sum"), ui_last_ts=("timestamp", "max"))
        .reset_index()
    )
    pair_stats = pair_counts.merge(pair_other, on=["visitorid", "itemid"], how="outer")
    pair_stats["ui_recency_days"] = (cutoff_ts - pair_stats["ui_last_ts"]) / 86_400_000.0

    df = df.merge(item_stats, on="itemid", how="left")
    df = df.merge(user_stats, on="visitorid", how="left")
    df = df.merge(pair_stats, on=["visitorid", "itemid"], how="left")
    df = df.merge(category_stats, on="categoryid", how="left")

    feature_categories = (
        feature_for_users.merge(item_categories, on="itemid", how="left")
        .dropna(subset=["categoryid"])
        .copy()
    )
    if not feature_categories.empty:
        user_category = (
            feature_categories.groupby(["visitorid", "categoryid"], observed=True)["event_weight"]
            .sum()
            .rename("user_cat_score")
            .reset_index()
        )
        df = df.merge(user_category, on=["visitorid", "categoryid"], how="left")
    else:
        df["user_cat_score"] = 0.0

    for source_col in ("source_global", "source_recent", "source_category", "source_label_positive"):
        if source_col not in df.columns:
            df[source_col] = 0

    for col in df.columns:
        if col not in ("visitorid", "itemid", "label"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["has_user_item_history"] = (df["ui_score"] > 0).astype("int8")
    df["candidate_source_count"] = df[
        [col for col in df.columns if col.startswith("source_")]
    ].sum(axis=1)

    drop_cols = [col for col in ("item_last_ts", "user_last_ts", "ui_last_ts") if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def build_period_dataset(
    events: pd.DataFrame,
    item_categories: pd.DataFrame,
    feature_end: str | pd.Timestamp,
    label_end: str | pd.Timestamp,
    users_limit: int | None = None,
    seed: int = RANDOM_STATE,
    include_label_positives: bool = True,
    candidate_params: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[int, set[int]], dict[str, object]]:
    """Build labelled candidate dataset for a temporal holdout period."""
    feature_end = pd.Timestamp(feature_end)
    label_end = pd.Timestamp(label_end)

    feature_events = events[events["datetime"] < feature_end].copy()
    label_events = events[
        (events["datetime"] >= feature_end) & (events["datetime"] < label_end)
    ].copy()

    truth = truth_from_events(label_events, POSITIVE_EVENTS)
    users = list(truth.keys())

    if users_limit is not None and len(users) > users_limit:
        rng = np.random.default_rng(seed)
        users = list(map(int, rng.choice(users, users_limit, replace=False)))
        truth = {user_id: truth[user_id] for user_id in users}

    cutoff_ts = int(feature_end.timestamp() * 1000)
    tables = build_feature_tables(feature_events, item_categories, cutoff_ts)

    params = {
        "n_global": 80,
        "n_recent": 20,
        "n_category_items": 15,
        "n_top_categories": 3,
    }
    if candidate_params:
        params.update(candidate_params)

    candidates = generate_candidates(
        feature_events=feature_events,
        item_categories=item_categories,
        item_stats=tables["item_stats"],
        category_top_items=tables["category_top_items"],
        global_top=tables["global_top"],
        users=users,
        label_truth=truth,
        include_label_positives=include_label_positives,
        **params,
    )

    dataset = add_candidate_features(
        candidates=candidates,
        feature_events=feature_events,
        item_categories=item_categories,
        item_stats=tables["item_stats"],
        user_stats=tables["user_stats"],
        category_stats=tables["category_stats"],
        cutoff_ts=cutoff_ts,
        truth=truth,
    )

    metadata = {
        "feature_events_shape": tuple(feature_events.shape),
        "label_events_shape": tuple(label_events.shape),
        "n_truth_users": len(truth),
        "n_truth_items": int(sum(len(items) for items in truth.values())),
        "feature_end": str(feature_end),
        "label_end": str(label_end),
    }
    tables["metadata"] = metadata
    tables.pop("feature_frame", None)
    return dataset, truth, tables


def get_feature_columns(train_df: pd.DataFrame, validation_df: pd.DataFrame | None = None) -> list[str]:
    """Select numeric model features and remove identifiers/leakage columns."""
    excluded = {"visitorid", "itemid", "label", "source_label_positive"}
    columns = [col for col in train_df.columns if col not in excluded]

    if validation_df is not None:
        columns = [col for col in columns if col in validation_df.columns]

    return [
        col for col in columns
        if pd.api.types.is_numeric_dtype(train_df[col])
    ]


def blend_scores(
    model_scores: np.ndarray,
    candidate_df: pd.DataFrame,
    alpha: float,
    item_score_log_max: float | None = None,
) -> np.ndarray:
    """Blend LightGBM score with a simple behavioural candidate-source score."""
    if item_score_log_max is None:
        item_score_log_max = float(np.log1p(candidate_df["item_score"].max())) + 1e-9

    item_norm = np.log1p(candidate_df["item_score"].fillna(0).to_numpy()) / (
        item_score_log_max + 1e-9
    )
    heuristic = (
        candidate_df.get("source_recent", 0).to_numpy() * 1.0
        + candidate_df.get("source_category", 0).to_numpy() * 0.5
        + item_norm * 0.05
    )
    heuristic = heuristic / (float(np.max(heuristic)) + 1e-9) if len(heuristic) else heuristic
    return alpha * model_scores + (1 - alpha) * heuristic
