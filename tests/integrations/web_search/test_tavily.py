import json
import os
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest
from pydantic import SecretStr

from agent_platform.core.credentials import ClientOptions
from agent_platform.core.errors import MissingCredentialError, ProviderError
from agent_platform.core.schemas import WebSearchQuery
from agent_platform.integrations.credentials import TavilyCredentials
from agent_platform.integrations.web_search.tavily.config import TavilyWebSearchConfig
from agent_platform.integrations.web_search.tavily.provider import (
    TavilyWebSearch,
    _parse_published,
)
from tests.helpers.web_search import FIXED_NOW as _NOW
from tests.helpers.web_search import FixedClock

_KEY = "tvly-secret-key"
_PROVIDER_MODULE = "agent_platform.integrations.web_search.tavily.provider"


class _Recorder:
    """An `httpx.MockTransport` handler that records requests and replays statuses."""

    def __init__(self, *responses: httpx.Response) -> None:
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests), len(self._responses)) - 1
        return self._responses[index]

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def _ok(*results: dict) -> httpx.Response:
    return httpx.Response(200, json={"results": list(results)})


def _hit(**overrides) -> dict:
    hit = {
        "url": "https://a.test/post",
        "title": "A post",
        "content": "A snippet",
        "score": 0.9,
    }
    return {**hit, **overrides}


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock()


@pytest.fixture
def make_provider(mocker, clock):
    def make(recorder: _Recorder, **kwargs) -> TavilyWebSearch:
        transport = httpx.MockTransport(recorder)
        real_sync, real_async = httpx.Client, httpx.AsyncClient
        mocker.patch(
            f"{_PROVIDER_MODULE}.httpx.Client",
            side_effect=lambda **kw: real_sync(transport=transport, **kw),
        )
        mocker.patch(
            f"{_PROVIDER_MODULE}.httpx.AsyncClient",
            side_effect=lambda **kw: real_async(transport=transport, **kw),
        )
        kwargs.setdefault("credentials", TavilyCredentials(api_key=SecretStr(_KEY)))
        return TavilyWebSearch(clock=clock, **kwargs)

    return make


class TestRequest:
    async def test_posts_the_documented_body_url_and_headers(self, make_provider):
        recorder = _Recorder(_ok())
        await make_provider(recorder).asearch(
            WebSearchQuery(query="python", max_results=3)
        )

        request = recorder.requests[0]
        assert request.method == "POST"
        assert str(request.url) == "https://api.tavily.com/search"
        assert request.headers["Authorization"] == f"Bearer {_KEY}"
        assert recorder.body == {
            "query": "python",
            "max_results": 3,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "include_published_date": True,
        }

    async def test_sends_end_date_the_day_before_published_before(self, make_provider):
        recorder = _Recorder(_ok())
        bound = datetime(2024, 6, 1, 12, tzinfo=UTC)
        await make_provider(recorder).asearch(
            WebSearchQuery(query="q", published_before=bound)
        )
        assert recorder.body["end_date"] == "2024-05-31"
        assert recorder.body["filter_by_published_date"] is True

    async def test_end_date_uses_the_utc_day(self, make_provider):
        recorder = _Recorder(_ok())
        # 2024-06-01 01:00 at UTC+5 is 2024-05-31 20:00 UTC.
        bound = datetime(2024, 6, 1, 1, tzinfo=timezone(timedelta(hours=5)))
        await make_provider(recorder).asearch(
            WebSearchQuery(query="q", published_before=bound)
        )
        assert recorder.body["end_date"] == "2024-05-30"

    async def test_no_end_date_without_a_bound(self, make_provider):
        recorder = _Recorder(_ok())
        await make_provider(recorder).asearch(WebSearchQuery(query="q"))
        assert "end_date" not in recorder.body
        assert "filter_by_published_date" not in recorder.body

    async def test_base_url_comes_from_client_options(self, make_provider):
        recorder = _Recorder(_ok())
        provider = make_provider(
            recorder, client_options=ClientOptions(base_url="https://proxy.test")
        )
        await provider.asearch(WebSearchQuery(query="q"))
        assert str(recorder.requests[0].url) == "https://proxy.test/search"

    async def test_config_timeout_is_forwarded_to_the_http_client(self, make_provider):
        provider = make_provider(_Recorder(_ok()))
        await provider.asearch(
            WebSearchQuery(query="q"), TavilyWebSearchConfig(timeout=7.5)
        )
        assert httpx.AsyncClient.call_args.kwargs["timeout"] == 7.5

    async def test_client_options_timeout_is_forwarded_to_the_http_client(
        self, make_provider
    ):
        provider = make_provider(
            _Recorder(_ok()), client_options=ClientOptions(timeout=4.0)
        )
        await provider.asearch(WebSearchQuery(query="q"))
        assert httpx.AsyncClient.call_args.kwargs["timeout"] == 4.0

    def test_sync_path_sends_the_same_request(self, make_provider):
        recorder = _Recorder(_ok())
        make_provider(recorder).search(WebSearchQuery(query="q"))
        assert recorder.requests[0].headers["Authorization"] == f"Bearer {_KEY}"
        assert recorder.body["query"] == "q"


class TestResponseMapping:
    async def test_maps_results_and_reads_the_clock_once(self, make_provider, clock):
        recorder = _Recorder(
            _ok(
                _hit(published_date="2024-05-01T10:00:00Z"),
                _hit(url="https://b.test", title="B", content="B text"),
            )
        )
        results = await make_provider(recorder).asearch(WebSearchQuery(query="q"))

        first, second = results
        assert first.url == "https://a.test/post"
        assert first.title == "A post"
        assert first.snippet == "A snippet"
        assert first.published_at == datetime(2024, 5, 1, 10, tzinfo=UTC)
        assert first.provider == "tavily"
        assert second.published_at is None
        assert first.retrieved_at == second.retrieved_at == _NOW
        assert clock.reads == 1

    def test_sync_path_maps_results(self, make_provider):
        recorder = _Recorder(_ok(_hit(published_date="2024-05-01")))
        (result,) = make_provider(recorder).search(WebSearchQuery(query="q"))
        assert result.snippet == "A snippet"
        assert result.retrieved_at == _NOW

    async def test_base_filter_drops_undated_results_when_bounded(self, make_provider):
        recorder = _Recorder(
            _ok(
                _hit(title="old", published_date="2024-01-01"),
                _hit(title="undated"),
                _hit(title="new", published_date="2024-07-01"),
            )
        )
        results = await make_provider(recorder).asearch(
            WebSearchQuery(query="q", published_before=datetime(2024, 6, 1, tzinfo=UTC))
        )
        assert [r.title for r in results] == ["old"]

    async def test_an_out_of_range_date_is_kept_undated_without_a_bound(
        self, make_provider
    ):
        recorder = _Recorder(_ok(_hit(published_date="9999-12-31T23:00:00-05:00")))
        (result,) = await make_provider(recorder).asearch(WebSearchQuery(query="q"))
        assert result.published_at is None

    async def test_an_out_of_range_date_is_dropped_when_bounded(self, make_provider):
        recorder = _Recorder(_ok(_hit(published_date="0001-01-01T01:00:00+05:00")))
        results = await make_provider(recorder).asearch(
            WebSearchQuery(query="q", published_before=datetime(2024, 6, 1, tzinfo=UTC))
        )
        assert results == []

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, json={}),
            httpx.Response(200, json={"results": [{"title": "t", "content": "c"}]}),
        ],
        ids=["no-results-key", "hit-without-url"],
    )
    async def test_a_malformed_body_is_a_non_retryable_provider_error(
        self, make_provider, no_retry_sleep, response
    ):
        recorder = _Recorder(response)
        with pytest.raises(ProviderError) as caught:
            await make_provider(recorder).asearch(WebSearchQuery(query="q"))
        assert caught.value.retryable is False
        assert len(recorder.requests) == 1


class TestParsePublished:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("2024-05-01T10:00:00Z", datetime(2024, 5, 1, 10, tzinfo=UTC)),
            ("2024-05-01T10:00:00+02:00", datetime(2024, 5, 1, 8, tzinfo=UTC)),
            ("Wed, 01 May 2024 10:00:00 GMT", datetime(2024, 5, 1, 10, tzinfo=UTC)),
            ("2024-05-01T10:00:00", datetime(2024, 5, 1, 10, tzinfo=UTC)),
            (
                "2024-05-01",
                datetime(2024, 5, 1, 23, 59, 59, 999999, tzinfo=UTC),
            ),
        ],
    )
    def test_parses(self, value, expected):
        assert _parse_published(value) == expected

    @pytest.mark.parametrize(
        "value",
        [
            "2024-05-01T00:00:00Z",
            "2024-05-01T00:00:00",
            "Wed, 01 May 2024 00:00:00 GMT",
            "2024-05-01T00:00:00+02:00",
            "2024-05-01T00:00:00-05:00",
        ],
    )
    def test_a_midnight_timestamp_is_read_as_its_whole_day(self, value):
        # A day-granular source often reports midnight; fail closed.
        assert _parse_published(value) == datetime(
            2024, 5, 1, 23, 59, 59, 999999, tzinfo=UTC
        )

    @pytest.mark.parametrize(
        "value",
        [
            None,
            "",
            "   ",
            "not a date",
            20240501,
            "2024-W10",
            "2024-W10-1",
            "2024-13-45",
            "9999-12-31T23:00:00-05:00",
            "0001-01-01T01:00:00+05:00",
        ],
    )
    def test_unparseable_or_absent_is_none(self, value):
        assert _parse_published(value) is None

    def test_a_date_only_value_never_slips_under_its_own_day(self):
        published = _parse_published("2024-05-01")
        assert published is not None
        assert not published < datetime(2024, 5, 1, tzinfo=UTC)


class TestCredentials:
    async def test_missing_key_raises_before_any_request(self, make_provider):
        recorder = _Recorder(_ok())
        provider = make_provider(recorder, credentials=TavilyCredentials(api_key=None))
        with pytest.raises(MissingCredentialError):
            await provider.asearch(WebSearchQuery(query="q"))
        assert recorder.requests == []

    def test_missing_key_raises_on_the_sync_path(self, make_provider):
        provider = make_provider(
            _Recorder(_ok()), credentials=TavilyCredentials(api_key=None)
        )
        with pytest.raises(MissingCredentialError):
            provider.search(WebSearchQuery(query="q"))


class TestErrors:
    # The 503 / 400 / connection-error rule is pinned in
    # tests/integrations/test_non_llm_retry_rule.py.
    async def test_a_rejected_key_is_a_non_retryable_provider_error(
        self, make_provider, no_retry_sleep
    ):
        recorder = _Recorder(httpx.Response(401, json={"detail": "bad key"}))
        with pytest.raises(ProviderError) as caught:
            await make_provider(recorder).asearch(WebSearchQuery(query="q"))
        assert caught.value.retryable is False
        assert len(recorder.requests) == 1

    async def test_a_transient_failure_recovers(self, make_provider, no_retry_sleep):
        recorder = _Recorder(
            httpx.Response(503), _ok(_hit(published_date="2024-05-01"))
        )
        results = await make_provider(recorder).asearch(WebSearchQuery(query="q"))
        assert len(results) == 1
        assert len(recorder.requests) == 2

    async def test_the_api_key_never_appears_in_the_error_or_its_logs(
        self, make_provider, no_retry_sleep, caplog
    ):
        recorder = _Recorder(httpx.Response(500, text=f"echo {_KEY}"))
        with pytest.raises(ProviderError) as caught:
            await make_provider(recorder).asearch(WebSearchQuery(query="q"))

        assert _KEY not in str(caught.value)
        assert _KEY not in caplog.text


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("TAVILY_API_KEY"), reason="TAVILY_API_KEY unset")
async def test_live_search_returns_results():
    from agent_platform.core.clock import SystemClock

    provider = TavilyWebSearch(clock=SystemClock())
    results = await provider.asearch(
        WebSearchQuery(query="python language", max_results=2)
    )
    assert results
    assert all(r.provider == "tavily" for r in results)


def test_config_defaults():
    assert TavilyWebSearchConfig().timeout is None
