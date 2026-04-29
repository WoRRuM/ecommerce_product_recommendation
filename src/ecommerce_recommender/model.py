"""Inference class for the e-commerce recommender."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_TOP_K, EVENT_WEIGHTS


@dataclass
class RecommendationResult:
    itemid: int
    score: float
    rank: int


class EcommerceProductRecommender:
    """Two-stage recommender: candidate generation + LightGBM ranking.

    The service can work in two modes:
    - with request-level user history, which is the recommended production path;
    - without history, where it falls back to global popularity.
    """

    def __init__(self, artifact: dict[str, Any]):
        self.model = artifact.get("model")
        self.feature_cols: list[str] = list(artifact["feature_cols"])
        self.item_stats: pd.DataFrame = artifact["item_stats"].copy()
        self.category_stats: pd.DataFrame = artifact["category_stats"].copy()
        self.item_categories: pd.DataFrame = artifact["item_categories"].copy()
        self.global_top: list[int] = [int(value) for value in artifact["global_top"]]
        self.category_top_items: dict[int, list[int]] = {
            int(key): [int(item) for item in value]
            for key, value in artifact["category_top_items"].items()
        }
        self.metadata: dict[str, Any] = artifact.get("metadata", {})
        self.blend_alpha: float = float(artifact.get("blend_alpha", 0.7))
        self.item_score_log_max: float = float(artifact.get("item_score_log_max", 1.0))
        self.model_version: str = str(self.metadata.get("model_version", "1.0.0"))

        self.category_by_item = dict(
            zip(
                self.item_categories["itemid"].astype(int),
                self.item_categories["categoryid"].astype(int),
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "EcommerceProductRecommender":
        artifact = joblib.load(path)
        return cls(artifact)

    @staticmethod
    def _normalise_history(history: Iterable[dict[str, Any]] | None) -> pd.DataFrame:
        if not history:
            return pd.DataFrame(columns=["timestamp", "visitorid", "event", "itemid"])

        now_ms = int(time.time() * 1000)
        rows: list[dict[str, Any]] = []
        for record in history:
            if "itemid" not in record:
                continue
            event = str(record.get("event", "view"))
            if event not in EVENT_WEIGHTS:
                event = "view"
            rows.append(
                {
                    "timestamp": int(record.get("timestamp", now_ms)),
                    "visitorid": int(record.get("visitorid", 0)),
                    "event": event,
                    "itemid": int(record["itemid"]),
                }
            )

        if not rows:
            return pd.DataFrame(columns=["timestamp", "visitorid", "event", "itemid"])

        frame = pd.DataFrame(rows)
        frame["event_weight"] = frame["event"].map(EVENT_WEIGHTS).astype("float32")
        return frame

    def _candidate_frame(
        self,
        history_df: pd.DataFrame,
        top_k: int,
        filter_purchased: bool,
        n_global: int = 120,
        n_recent: int = 30,
        n_category_items: int = 20,
        n_top_categories: int = 3,
    ) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []

        global_items = self.global_top[: max(n_global, top_k)]
        if global_items:
            parts.append(pd.DataFrame({"itemid": global_items, "source_global": 1}))

        if not history_df.empty:
            recent = (
                history_df.sort_values("timestamp", ascending=False)
                .drop_duplicates("itemid")
                .head(n_recent)[["itemid"]]
                .copy()
            )
            recent["source_recent"] = 1
            parts.append(recent)

            history_with_category = history_df[["itemid", "event_weight"]].copy()
            history_with_category["categoryid"] = history_with_category["itemid"].map(
                self.category_by_item
            )
            history_with_category = history_with_category.dropna(subset=["categoryid"])
            if not history_with_category.empty:
                top_categories = (
                    history_with_category.groupby("categoryid")["event_weight"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(n_top_categories)
                    .index
                )
                rows: list[tuple[int, int]] = []
                for category_id in top_categories:
                    rows.extend(
                        (int(item_id), 1)
                        for item_id in self.category_top_items.get(int(category_id), [])[
                            :n_category_items
                        ]
                    )
                if rows:
                    parts.append(pd.DataFrame(rows, columns=["itemid", "source_category"]))

        if not parts:
            parts.append(pd.DataFrame({"itemid": self.global_top[: max(top_k, 20)], "source_global": 1}))

        candidates = pd.concat(parts, ignore_index=True)
        source_cols = [col for col in candidates.columns if col.startswith("source_")]
        candidates = candidates.groupby("itemid", as_index=False)[source_cols].max()

        if filter_purchased and not history_df.empty:
            purchased = set(
                history_df.loc[history_df["event"].eq("transaction"), "itemid"].astype(int)
            )
            if purchased:
                candidates = candidates[~candidates["itemid"].isin(purchased)].copy()

        if candidates.empty:
            candidates = pd.DataFrame({"itemid": self.global_top[: max(top_k, 20)], "source_global": 1})

        for col in ("source_global", "source_recent", "source_category"):
            if col not in candidates.columns:
                candidates[col] = 0

        return candidates

    def _build_features(self, candidates: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
        df = candidates.copy()
        df["visitorid"] = 0

        df = df.merge(self.item_stats, on="itemid", how="left")
        df = df.merge(self.category_stats, on="categoryid", how="left")

        now_ms = int(time.time() * 1000)
        if not history_df.empty:
            cutoff_ts = max(now_ms, int(history_df["timestamp"].max()))

            counts = history_df["event"].value_counts()
            user_stats = {
                "user_view_count": int(counts.get("view", 0)),
                "user_cart_count": int(counts.get("addtocart", 0)),
                "user_tx_count": int(counts.get("transaction", 0)),
                "user_score": float(history_df["event_weight"].sum()),
                "user_distinct_items": int(history_df["itemid"].nunique()),
                "user_recency_days": float(
                    (cutoff_ts - int(history_df["timestamp"].max())) / 86_400_000.0
                ),
            }

            pair_counts = (
                history_df.groupby(["itemid", "event"], observed=True)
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
                history_df.groupby("itemid", observed=True)
                .agg(ui_score=("event_weight", "sum"), ui_last_ts=("timestamp", "max"))
                .reset_index()
            )
            pair_stats = pair_counts.merge(pair_other, on="itemid", how="outer")
            pair_stats["ui_recency_days"] = (
                cutoff_ts - pair_stats["ui_last_ts"]
            ) / 86_400_000.0
            pair_stats = pair_stats.drop(columns=["ui_last_ts"])

            user_category = history_df[["itemid", "event_weight"]].copy()
            user_category["categoryid"] = user_category["itemid"].map(self.category_by_item)
            user_category = user_category.dropna(subset=["categoryid"])
            if not user_category.empty:
                user_category = (
                    user_category.groupby("categoryid")["event_weight"]
                    .sum()
                    .rename("user_cat_score")
                    .reset_index()
                )
            else:
                user_category = pd.DataFrame(columns=["categoryid", "user_cat_score"])

            df = df.merge(pair_stats, on="itemid", how="left")
            df = df.merge(user_category, on="categoryid", how="left")
        else:
            user_stats = {
                "user_view_count": 0,
                "user_cart_count": 0,
                "user_tx_count": 0,
                "user_score": 0.0,
                "user_distinct_items": 0,
                "user_recency_days": 0.0,
            }
            df["ui_view_count"] = 0
            df["ui_cart_count"] = 0
            df["ui_tx_count"] = 0
            df["ui_score"] = 0.0
            df["ui_recency_days"] = 0.0
            df["user_cat_score"] = 0.0

        for key, value in user_stats.items():
            df[key] = value

        for col in ("source_global", "source_recent", "source_category"):
            if col not in df.columns:
                df[col] = 0

        for col in df.columns:
            if col not in ("visitorid", "itemid"):
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        df["has_user_item_history"] = (df["ui_score"] > 0).astype("int8")
        df["candidate_source_count"] = df[
            [col for col in df.columns if col.startswith("source_")]
        ].sum(axis=1)

        for feature in self.feature_cols:
            if feature not in df.columns:
                df[feature] = 0.0

        return df

    def _blend(self, model_scores: np.ndarray, features: pd.DataFrame) -> np.ndarray:
        item_norm = np.log1p(features["item_score"].fillna(0).to_numpy()) / (
            self.item_score_log_max + 1e-9
        )
        heuristic = (
            features.get("source_recent", pd.Series(0, index=features.index)).to_numpy() * 1.0
            + features.get("source_category", pd.Series(0, index=features.index)).to_numpy() * 0.5
            + item_norm * 0.05
        )
        if len(heuristic) > 0:
            heuristic = heuristic / (float(np.max(heuristic)) + 1e-9)
        return self.blend_alpha * model_scores + (1.0 - self.blend_alpha) * heuristic

    def recommend(
        self,
        visitorid: int | None = None,
        history: Iterable[dict[str, Any]] | None = None,
        top_k: int = DEFAULT_TOP_K,
        filter_purchased: bool = True,
    ) -> list[dict[str, float | int]]:
        history_df = self._normalise_history(history)
        if visitorid is not None and not history_df.empty:
            history_df["visitorid"] = int(visitorid)

        candidates = self._candidate_frame(
            history_df=history_df,
            top_k=top_k,
            filter_purchased=filter_purchased,
        )
        features = self._build_features(candidates, history_df)
        model_scores = self.model.predict_proba(features[self.feature_cols].astype("float32"))[:, 1]
        final_scores = self._blend(model_scores, features)

        scored = features[["itemid"]].copy()
        scored["score"] = final_scores
        scored = scored.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)

        return [
            {
                "itemid": int(row.itemid),
                "score": float(row.score),
                "rank": int(rank),
            }
            for rank, row in enumerate(scored.itertuples(index=False), start=1)
        ]
