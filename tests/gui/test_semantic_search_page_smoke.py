from yolov8.gui.widgets import semantic_search_page as semantic_search_page_module


def test_semantic_search_page_uses_extracted_helpers(qtbot, monkeypatch):
    monkeypatch.setattr(
        semantic_search_page_module.SemanticSearchPage,
        "_load_engine_async",
        lambda self: None,
    )
    page = semantic_search_page_module.SemanticSearchPage()
    qtbot.addWidget(page)

    assert page is not None
    assert semantic_search_page_module._SearchWorker.__module__.endswith(
        "semantic_search_page_helpers"
    )
    assert semantic_search_page_module._IndexWorker.__module__.endswith(
        "semantic_search_page_helpers"
    )
    assert semantic_search_page_module._ResultCard.__module__.endswith(
        "semantic_search_page_helpers"
    )
    assert page._make_control_panel.__func__.__module__.endswith(
        "semantic_search_page_sections"
    )
    assert page._make_result_area.__func__.__module__.endswith(
        "semantic_search_page_sections"
    )
    assert page._make_empty_state.__func__.__module__.endswith(
        "semantic_search_page_sections"
    )
