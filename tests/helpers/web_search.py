from datetime import UTC, datetime
from typing import Any

from agent_platform.core.interfaces.web_search.base import BaseWebSearchProvider
from agent_platform.core.interfaces.web_search.config import WebSearchConfig
from agent_platform.core.schemas import WebSearchQuery, WebSearchResult

FIXED_NOW = datetime(2025, 3, 4, 5, 6, 7, tzinfo=UTC)


class FixedClock:
    def __init__(self, now: datetime = FIXED_NOW) -> None:
        self._now = now
        self.reads = 0

    def now(self) -> datetime:
        self.reads += 1
        return self._now


def make_web_result(**overrides: Any) -> WebSearchResult:
    fields: dict[str, Any] = {
        "url": "https://a.test/post",
        "title": "A post",
        "snippet": "A snippet",
        "published_at": datetime(2024, 5, 1, 10, tzinfo=UTC),
        "retrieved_at": datetime(2025, 1, 1, tzinfo=UTC),
        "provider": "fake",
    }
    return WebSearchResult(**{**fields, **overrides})


class FakeWebSearchProvider(BaseWebSearchProvider[WebSearchConfig]):
    def __init__(
        self,
        results: list[WebSearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._results = results or []
        self._error = error
        self.calls: list[tuple[WebSearchQuery, WebSearchConfig | None]] = []

    def _search(self, query, config=None):
        return self._respond(query, config)

    async def _asearch(self, query, config=None):
        return self._respond(query, config)

    def _respond(self, query, config):
        self.calls.append((query, config))
        if self._error is not None:
            raise self._error
        return list(self._results)
