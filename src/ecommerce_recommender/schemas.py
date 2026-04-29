"""API request and response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EventRecord(BaseModel):
    itemid: int = Field(..., description="Product identifier")
    event: Literal["view", "addtocart", "transaction"] = Field(
        "view",
        description="User action for this item",
    )
    timestamp: int | None = Field(
        None,
        description="Unix timestamp in milliseconds. Current time is used if omitted.",
    )


class RecommendationRequest(BaseModel):
    visitorid: int | None = Field(None, description="Optional visitor identifier")
    history: list[EventRecord] = Field(
        default_factory=list,
        description="Recent user behaviour. Passing history improves personalisation.",
    )
    top_k: int = Field(10, ge=1, le=50)
    filter_purchased: bool = Field(
        True,
        description="Do not recommend items already purchased in request history.",
    )


class RecommendationItem(BaseModel):
    itemid: int
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    visitorid: int | None
    model_version: str
    recommendations: list[RecommendationItem]
