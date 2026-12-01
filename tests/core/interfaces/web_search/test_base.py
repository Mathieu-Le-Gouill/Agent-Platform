from datetime import UTC, datetime

import pytest

from agent_platform.core.interfaces.web_search.base import BaseWebSearchProvider
from agent_platform.core.interfaces.web_search.config import WebSearchConfig
from agent_platform.core.schemas import WebSearchQuery, WebSearchResult

_BOUND = datetime(2024, 6, 1, tzinfo=UTC)
_RETRIEVED = datetime(2025, 1, 1, tzinfo=UTC)


def _result(name: str, published_at: datetime | None) -> WebSearchResult:
    return WebSearchResult(
        url=f"https://{name}.test",
        title=name,
        snippet=name,
        published_at=published_at,
        retrieved_at=_RETRIEVED,
        provider="fake",
    )


class _FakeProvider(BaseWebSearchProvider[WebSearchConfig]):
    def __init__(self, results: list[WebSearchResult]) -> None:
        self._results = results
        self.seen: list[tuple[WebSearchQuery, WebSearchConfig | None]] = []

    def _search(self, query, config=None):
        self.seen.append((query, config))
        return list(self._results)

    async def _asearch(self, query, config=None):
        self.seen.append((query, config))
        return list(self._results)


_RESULTS = [
    _result("old", datetime(2024, 5, 31, 23, 59, tzinfo=UTC)),
    _result("undated", None),
    _result("at-bound", _BOUND),
    _result("new", datetime(2024, 7, 1, tzinfo=UTC)),
]


class TestPublishedBeforeFilter:
    def test_drops_undated_and_results_at_or_after_the_bound(self):
        provider = _FakeProvider(_RESULTS)
        found = provider.search(WebSearchQuery(query="q", published_before=_BOUND))
        assert [r.title for r in found] == ["old"]

    async def test_async_path_applies_the_same_filter(self):
        provider = _FakeProvider(_RESULTS)
        found = await provider.asearch(
            WebSearchQuery(query="q", published_before=_BOUND)
        )
        assert [r.title for r in found] == ["old"]

    def test_compares_instants_across_timezones(self):
        from datetime import timedelta, timezone

        # 23:00 at UTC+5 on June 1st is 18:00 UTC: before a 2024-06-01 19:00 UTC bound.
        published = datetime(2024, 6, 1, 23, tzinfo=timezone(timedelta(hours=5)))
        provider = _FakeProvider([_result("tz", published)])
        bound = datetime(2024, 6, 1, 19, tzinfo=UTC)
        found = provider.search(WebSearchQuery(query="q", published_before=bound))
        assert [r.title for r in found] == ["tz"]

    def test_keeps_everything_without_a_bound(self):
        provider = _FakeProvider(_RESULTS)
        assert len(provider.search(WebSearchQuery(query="q"))) == 4


class TestTruncation:
    def test_truncates_to_max_results(self):
        provider = _FakeProvider(_RESULTS)
        found = provider.search(WebSearchQuery(query="q", max_results=2))
        assert [r.title for r in found] == ["old", "undated"]

    async def test_truncates_after_filtering_on_the_async_path(self):
        provider = _FakeProvider(_RESULTS)
        found = await provider.asearch(
            WebSearchQuery(query="q", max_results=1, published_before=_BOUND)
        )
        assert [r.title for r in found] == ["old"]


class TestDelegation:
    def test_passes_query_and_config_to_the_provider(self):
        provider = _FakeProvider([])
        query = WebSearchQuery(query="q")
        config = WebSearchConfig(timeout=3.0)
        provider.search(query, config)
        assert provider.seen == [(query, config)]

    def test_cannot_instantiate_without_the_hooks(self):
        class Incomplete(BaseWebSearchProvider[WebSearchConfig]):
            pass

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]
