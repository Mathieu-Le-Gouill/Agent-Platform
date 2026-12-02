from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from agent_platform.core.interfaces.web_search.config import WebSearchConfig
from agent_platform.core.schemas.web_search import WebSearchQuery, WebSearchResult

ConfigT = TypeVar("ConfigT", bound=WebSearchConfig)


class BaseWebSearchProvider(ABC, Generic[ConfigT]):
    """Searches the web and returns dated snippets.

    `search`/`asearch` are template methods: a provider implements `_search`/
    `_asearch`, and the `published_before` filter and the `max_results` cut
    run here, so no provider can skip them.

    The filter checks the publication date the source states, not the
    snippet's content: a page edited after that date, or one that states a
    false date, still passes. Strict point-in-time work needs archived
    snapshots, not a live search.
    """

    def search(
        self,
        query: WebSearchQuery,
        config: ConfigT | None = None,
    ) -> list[WebSearchResult]:
        return _apply_query(query, self._search(query, config))

    async def asearch(
        self,
        query: WebSearchQuery,
        config: ConfigT | None = None,
    ) -> list[WebSearchResult]:
        return _apply_query(query, await self._asearch(query, config))

    @abstractmethod
    def _search(
        self,
        query: WebSearchQuery,
        config: ConfigT | None = None,
    ) -> list[WebSearchResult]: ...

    @abstractmethod
    async def _asearch(
        self,
        query: WebSearchQuery,
        config: ConfigT | None = None,
    ) -> list[WebSearchResult]: ...


def _apply_query(
    query: WebSearchQuery, results: list[WebSearchResult]
) -> list[WebSearchResult]:
    bound = query.published_before
    if bound is not None:
        # Fail closed: an undated page can describe the future.
        results = [
            r for r in results if r.published_at is not None and r.published_at < bound
        ]
    return results[: query.max_results]
