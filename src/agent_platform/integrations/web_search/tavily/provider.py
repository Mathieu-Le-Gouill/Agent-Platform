from __future__ import annotations

import functools
import re
from datetime import UTC, date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from agent_platform.core.clock import Clock
from agent_platform.core.credentials import (
    ClientOptions,
    resolve_client_options,
    resolve_credentials,
    resolve_timeout,
)
from agent_platform.core.errors import ProviderError, error_logged, require_secret
from agent_platform.core.interfaces.web_search.base import BaseWebSearchProvider
from agent_platform.core.retry import with_retry
from agent_platform.core.schemas.web_search import WebSearchQuery, WebSearchResult
from agent_platform.integrations.credentials import TavilyCredentials
from agent_platform.integrations.sdk_errors import translate_sdk_error
from agent_platform.integrations.web_search.tavily.config import TavilyWebSearchConfig

_DEFAULT_BASE_URL = "https://api.tavily.com"
_SEARCH_PATH = "/search"
_ERROR_MESSAGE = "Web search failed"
_translate = functools.partial(translate_sdk_error, operation=_ERROR_MESSAGE)


class TavilyWebSearch(BaseWebSearchProvider[TavilyWebSearchConfig]):
    def __init__(
        self,
        credentials: TavilyCredentials | None = None,
        client_options: ClientOptions | None = None,
        *,
        clock: Clock,
    ) -> None:
        self._credentials = resolve_credentials(credentials, TavilyCredentials)
        self._client_options = resolve_client_options(client_options)
        self._clock = clock

    def _search(
        self,
        query: WebSearchQuery,
        config: TavilyWebSearchConfig | None = None,
    ) -> list[WebSearchResult]:
        config = config or TavilyWebSearchConfig()
        with httpx.Client(**self._client_kwargs(config)) as client:
            response = client.post(_SEARCH_PATH, json=_payload(query))
            response.raise_for_status()
            return self._results(response.json())

    @error_logged(re_raise=ProviderError, message=_ERROR_MESSAGE)
    @with_retry(translate=_translate)
    async def _asearch(
        self,
        query: WebSearchQuery,
        config: TavilyWebSearchConfig | None = None,
    ) -> list[WebSearchResult]:
        config = config or TavilyWebSearchConfig()
        async with httpx.AsyncClient(**self._client_kwargs(config)) as client:
            response = await client.post(_SEARCH_PATH, json=_payload(query))
            response.raise_for_status()
            return self._results(response.json())

    def _client_kwargs(self, config: TavilyWebSearchConfig) -> dict[str, Any]:
        api_key = require_secret(
            self._credentials.api_key,
            "Tavily API key is required but was not provided",
        )
        kwargs: dict[str, Any] = {
            "headers": {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.get_secret_value()}",
            },
            "base_url": self._client_options.base_url or _DEFAULT_BASE_URL,
        }
        timeout = resolve_timeout(config.timeout, self._client_options)
        if timeout is not None:
            kwargs["timeout"] = timeout
        return kwargs

    def _results(self, body: dict[str, Any]) -> list[WebSearchResult]:
        retrieved_at = self._clock.now()
        return [
            WebSearchResult(
                url=hit["url"],
                title=hit["title"],
                snippet=hit["content"],
                published_at=_parse_published(hit.get("published_date")),
                retrieved_at=retrieved_at,
                provider="tavily",
            )
            for hit in body["results"]
        ]


def _payload(query: WebSearchQuery) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": query.query,
        "max_results": query.max_results,
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False,
        # Tavily omits `published_date` unless asked (except for topic=news).
        "include_published_date": True,
    }
    if query.published_before is not None:
        # The vendor filter is day-granular and best effort; the base class
        # filter is the one every provider gets. Filtering undated results vendor-side keeps
        # them from using up `max_results` before the base class drops them.
        day_before = query.published_before.astimezone(UTC) - timedelta(days=1)
        payload["end_date"] = day_before.date().isoformat()
        payload["filter_by_published_date"] = True
    return payload


def _parse_published(value: Any) -> datetime | None:
    """Parse a vendor date, failing closed: a date-only value, or a midnight
    timestamp (how day-granular sources often report), means the end of that
    day, so it never slips under a `published_before`."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        if _DATE_ONLY.fullmatch(text):
            return datetime.combine(date.fromisoformat(text), time.max, tzinfo=UTC)
        if _ISO_DATETIME.match(text):
            parsed = datetime.fromisoformat(text)
        else:
            parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        if parsed.timetz().replace(tzinfo=None) == time.min:
            parsed = datetime.combine(parsed.date(), time.max, tzinfo=parsed.tzinfo)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError, OverflowError):
        return None


# Calendar dates only: `fromisoformat` also accepts ISO week dates ("2024-W10"),
# which name a whole week and would slip under the bound.
_DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]")
