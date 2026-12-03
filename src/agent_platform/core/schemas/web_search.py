from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class WebSearchQuery(BaseModel, frozen=True):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=20)
    # Results published at or after this instant are dropped; undated ones too.
    published_before: datetime | None = None

    @field_validator("published_before")
    @classmethod
    def _require_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)


class WebSearchResult(BaseModel, frozen=True):
    url: str
    title: str
    snippet: str
    # Only when the source states it; never inferred.
    published_at: datetime | None
    retrieved_at: datetime
    provider: str

    # Aware so the `published_before` filter can always compare them.
    @field_validator("published_at", "retrieved_at")
    @classmethod
    def _require_timezone(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value
