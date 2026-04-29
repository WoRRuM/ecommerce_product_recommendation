"""FastAPI service for product recommendations."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .model import EcommerceProductRecommender
from .schemas import RecommendationRequest, RecommendationResponse


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "ecommerce_recommender.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

app = FastAPI(
    title="E-commerce Product Recommender",
    description="Candidate-generation and LightGBM ranker service.",
    version="1.0.0",
)

REQUEST_COUNT = Counter(
    "recommender_requests_total",
    "Total number of recommendation requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "recommender_request_latency_seconds",
    "Recommendation request latency in seconds",
    ["endpoint"],
)
RETURNED_ITEMS = Histogram(
    "recommender_returned_items",
    "Number of items returned by the recommender",
    buckets=(1, 3, 5, 10, 20, 50),
)
COLD_START_REQUESTS = Counter(
    "recommender_cold_start_requests_total",
    "Number of requests without user history",
)
MODEL_LOADED = Gauge("recommender_model_loaded", "1 if model artifact is loaded")


recommender: EcommerceProductRecommender | None = None


@app.on_event("startup")
def load_model() -> None:
    global recommender
    if not MODEL_PATH.exists():
        MODEL_LOADED.set(0)
        return
    recommender = EcommerceProductRecommender.load(MODEL_PATH)
    MODEL_LOADED.set(1)


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok" if recommender is not None else "model_not_loaded",
        "model_loaded": recommender is not None,
        "model_path": str(MODEL_PATH),
    }


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest) -> RecommendationResponse:
    start_time = time.perf_counter()
    endpoint = "/recommend"

    if recommender is None:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    try:
        if not request.history:
            COLD_START_REQUESTS.inc()

        recommendations = recommender.recommend(
            visitorid=request.visitorid,
            history=[record.model_dump(exclude_none=True) for record in request.history],
            top_k=request.top_k,
            filter_purchased=request.filter_purchased,
        )
        RETURNED_ITEMS.observe(len(recommendations))
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        return RecommendationResponse(
            visitorid=request.visitorid,
            model_version=recommender.model_version,
            recommendations=recommendations,
        )
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start_time)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
