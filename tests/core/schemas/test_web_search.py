from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent_platform.core.schemas import WebSearchQuery, WebSearchResult

_NOW = datetime(2024, 1, 1, tzinfo=UTC)


class TestWebSearchQuery:
    def test_defaults(self):
        query = WebSearchQuery(query="python")
        assert query.max_results == 5
        assert query.published_before is None

    def test_is_frozen(self):
        query = WebSearchQuery(query="python")
        with pytest.raises(ValidationError):
            query.max_results = 3

    def test_rejects_empty_query(self):
        with pytest.raises(ValidationError):
            WebSearchQuery(query="")

    @pytest.mark.parametrize("max_results", [0, 21])
    def test_rejects_max_results_out_of_bounds(self, max_results):
        with pytest.raises(ValidationError):
            WebSearchQuery(query="q", max_results=max_results)

    @pytest.mark.parametrize("max_results", [1, 20])
    def test_accepts_max_results_bounds(self, max_results):
        assert WebSearchQuery(query="q", max_results=max_results).max_results == (
            max_results
        )

    def test_rejects_naive_published_before(self):
        with pytest.raises(ValidationError, match="timezone"):
            WebSearchQuery(query="q", published_before=datetime(2024, 1, 1))

    def test_accepts_aware_published_before(self):
        assert WebSearchQuery(query="q", published_before=_NOW).published_before == _NOW


class TestWebSearchResult:
    def test_is_frozen(self):
        result = WebSearchResult(
            url="https://a.test",
            title="t",
            snippet="s",
            published_at=None,
            retrieved_at=_NOW,
            provider="fake",
        )
        with pytest.raises(ValidationError):
            result.title = "other"

    @pytest.mark.parametrize("field", ["published_at", "retrieved_at"])
    def test_rejects_naive_datetimes(self, field):
        fields = {
            "url": "https://a.test",
            "title": "t",
            "snippet": "s",
            "published_at": _NOW,
            "retrieved_at": _NOW,
            "provider": "fake",
            field: datetime(2024, 1, 1),
        }
        with pytest.raises(ValidationError, match="timezone"):
            WebSearchResult(**fields)
