from yolov8.gui.widgets import market_page as market_page_module


def test_market_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._populate_cards()

    assert page is not None
    assert market_page_module._PluginCard.__module__.endswith("market_page_helpers")
    assert page._setup_ui.__module__.endswith("market_page_sections")
    assert page._make_detail_panel.__module__.endswith("market_page_sections")
    assert len(page._cards) == len(market_page_module._BUILTIN_PLUGINS)


def test_market_page_custom_plugin_can_start_without_import_module(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)

    class _FakePlugin:
        def __init__(self, cfg=None):
            self.cfg = cfg
            self.started = False

        def start(self):
            self.started = True

    plugin = {
        "id": "custom_demo",
        "name": "自定义插件",
        "version": "0.0.1",
        "author": "test",
        "category": "自定义",
        "description": "test plugin",
        "dependencies": [],
        "module": r"D:\\fake_plugin.py",
        "class": "_FakePlugin",
        "icon": "🔌",
        "color": "#6366F1",
        "status": "stopped",
        "_custom_cls": _FakePlugin,
    }
    card = market_page_module._PluginCard(plugin)
    page._cards[plugin["id"]] = card
    page._selected_plugin = plugin

    page._on_start_plugin()

    assert plugin["id"] in page._plugin_instances
    assert page._plugin_instances[plugin["id"]].started is True
    assert plugin["status"] == "running"
