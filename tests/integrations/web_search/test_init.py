import pytest

import agent_platform.integrations.web_search as web_search_module


class TestWebSearchInitExports:
    def test_tavily_is_lazily_importable(self):
        cls = web_search_module.TavilyWebSearch
        assert cls.__name__ == "TavilyWebSearch"

    def test_unknown_attribute_raises(self):
        with pytest.raises(AttributeError):
            web_search_module.NotAProvider

    def test_dir_includes_providers(self):
        assert "TavilyWebSearch" in dir(web_search_module)
