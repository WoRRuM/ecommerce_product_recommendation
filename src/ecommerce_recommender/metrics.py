"""Offline ranking metrics for e-commerce recommendations."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set

import numpy as np
import pandas as pd


def apk(actual: Set[int], predicted: Sequence[int], k: int = 10) -> float:
    """Average Precision@k for a single user."""
    if not actual:
        return 0.0

    score = 0.0
    hits = 0
    seen: set[int] = set()

    for rank, item_id in enumerate(predicted[:k], start=1):
        if item_id in actual and item_id not in seen:
            hits += 1
            score += hits / rank
            seen.add(item_id)

    return score / min(len(actual), k)


def evaluate_recommendations(
    recommendations: Mapping[int, Sequence[int]],
    truth: Mapping[int, Set[int]],
    k: int = 10,
) -> dict[str, float]:
    """Calculate MAP@k, Recall@k, Precision@k and HitRate@k."""
    if not truth:
        return {
            f"map@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            "users": 0,
        }

    map_values: list[float] = []
    recall_values: list[float] = []
    precision_values: list[float] = []
    hit_values: list[float] = []

    for user_id, actual in truth.items():
        predicted = list(recommendations.get(int(user_id), []))[:k]
        hits = len(set(predicted) & actual)

        map_values.append(apk(actual, predicted, k))
        recall_values.append(hits / len(actual) if actual else 0.0)
        precision_values.append(hits / k)
        hit_values.append(float(hits > 0))

    return {
        f"map@{k}": float(np.mean(map_values)),
        f"recall@{k}": float(np.mean(recall_values)),
        f"precision@{k}": float(np.mean(precision_values)),
        f"hit_rate@{k}": float(np.mean(hit_values)),
        "users": int(len(truth)),
    }


def evaluate_ranked_dataframe(
    df: pd.DataFrame,
    truth: Mapping[int, Set[int]],
    score_col: str,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate candidate table with columns visitorid, itemid and score_col."""
    if df.empty:
        return evaluate_recommendations({}, truth, k)

    ranked = (
        df[["visitorid", "itemid", score_col]]
        .sort_values(["visitorid", score_col], ascending=[True, False])
        .groupby("visitorid")["itemid"]
        .apply(lambda values: [int(v) for v in values.head(k)])
        .to_dict()
    )
    return evaluate_recommendations(ranked, truth, k)


def truth_from_events(
    events: pd.DataFrame,
    positive_events: Iterable[str] = ("addtocart", "transaction"),
) -> dict[int, set[int]]:
    """Create validation truth from positive events."""
    positives = events[events["event"].isin(list(positive_events))]
    return (
        positives.groupby("visitorid")["itemid"]
        .apply(lambda items: set(map(int, items)))
        .to_dict()
    )
