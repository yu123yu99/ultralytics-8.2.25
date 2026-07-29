from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHeaderView, QLabel, QPushButton, QTableWidgetItem

from yolov8.gui.widgets.ui_components import (
    BatchActionBar,
    batch_table_update,
    configure_data_table,
    create_action_toolbar,
    create_data_table,
    create_keyboard_hint_bar,
    create_log_panel,
    create_table_card,
    empty_state_widget,
    error_state_widget,
    loading_state_widget,
    primary_button,
    secondary_button,
    set_table_empty_state,
    workflow_step_button,
)


def test_common_buttons_are_keyboard_accessible(qtbot):
    primary = primary_button("执行")
    secondary = secondary_button("取消")
    workflow = workflow_step_button("数据治理", "进入质量检查")
    qtbot.addWidget(primary)
    qtbot.addWidget(secondary)
    qtbot.addWidget(workflow)

    assert primary.cursor().shape() == Qt.CursorShape.PointingHandCursor
    assert primary.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert primary.accessibleName() == "执行"
    assert secondary.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert workflow.toolTip() == "进入质量检查"


def test_action_toolbar_groups_actions_without_breaking_callbacks(qtbot):
    triggered = []
    toolbar = create_action_toolbar(
        (
            ("刷新", lambda: triggered.append("refresh"), "secondary"),
            ("执行", lambda: triggered.append("run"), "primary"),
        )
    )
    qtbot.addWidget(toolbar)

    buttons = toolbar.findChildren(QLabel)
    action_buttons = toolbar.findChildren(QPushButton)

    assert toolbar.objectName() == "ActionToolbar"
    assert toolbar.accessibleName() == "操作工具栏"
    assert toolbar.property("align") == "right"
    assert not buttons
    assert [button.text() for button in action_buttons] == ["刷新", "执行"]

    action_buttons[1].click()
    assert triggered == ["run"]


def test_common_table_and_state_panels_have_stable_contract(qtbot):
    table = create_data_table(["名称", "状态"], stretch_column=0, sorting=True)
    empty = empty_state_widget("暂无数据", "完成一次扫描后会自动显示结果")
    loading = loading_state_widget("正在加载模型交付中心")
    error = error_state_widget("加载失败", "请重试")
    batch_bar = BatchActionBar()
    qtbot.addWidget(table)
    qtbot.addWidget(empty)
    qtbot.addWidget(loading)
    qtbot.addWidget(error)
    qtbot.addWidget(batch_bar)

    assert table.objectName() == "DataTable"
    assert table.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert table.isSortingEnabled()
    set_table_empty_state(table, True, title="暂无记录", message="筛选后没有结果")
    assert table.property("empty") is True
    assert table.property("emptyTitle") == "暂无记录"
    assert table.property("emptyMessage") == "筛选后没有结果"
    set_table_empty_state(table, False)
    assert table.property("empty") is False
    assert table.property("emptyTitle") == ""
    assert table.property("emptyMessage") == ""
    assert empty.objectName() == "EmptyStatePanel"
    assert loading.objectName() == "LoadingStatePanel"
    assert error.objectName() == "ErrorStatePanel"
    assert empty._badge_label.objectName() == "EmptyStateBadge"
    assert loading._badge_label.objectName() == "LoadingStateBadge"
    assert error._badge_label.objectName() == "ErrorStateBadge"
    assert empty._badge_label.text() == "待处理"
    assert loading._badge_label.text() == "加载中"
    assert error._badge_label.text() == "需处理"
    assert loading._title_label.text() == "正在加载"
    assert "模型交付中心" in loading._message_label.text()
    assert batch_bar._title_label.objectName() == "BatchActionTitle"
    assert batch_bar._title_label.text() == "批量操作"
    assert batch_bar._count_label.objectName() == "BatchActionCount"
    assert batch_bar._count_label.text() == "已选择 0 项"
    assert batch_bar.property("active") is False
    batch_bar.set_selected_count(3)
    assert batch_bar._count_label.text() == "已选择 3 项"
    assert batch_bar._count_label.property("active") is True
    assert batch_bar.property("active") is True


def test_table_card_log_panel_and_keyboard_hint_bar_contract(qtbot):
    card, table = create_table_card("验收记录", ["时间", "状态"], stretch_all=True, single_selection=True)
    log_card, log_edit = create_log_panel("运行日志", placeholder_text="暂无日志")
    hint_bar = create_keyboard_hint_bar((("Ctrl+K", "全局搜索"), ("Enter", "打开当前项")))
    qtbot.addWidget(card)
    qtbot.addWidget(log_card)
    qtbot.addWidget(hint_bar)

    assert card.objectName() == "Card"
    assert table.objectName() == "DataTable"
    assert table.accessibleName() == "验收记录"
    assert log_edit.objectName() == "LogTextEdit"
    assert log_edit.placeholderText() == "暂无日志"
    assert hint_bar.objectName() == "KeyboardHintBar"
    hint_items = hint_bar.findChildren(QFrame, "KeyboardHintItem")
    hint_keys = hint_bar.findChildren(QLabel, "KeyboardHintKey")
    hint_labels = hint_bar.findChildren(QLabel, "KeyboardHintLabel")
    assert len(hint_items) == 2
    assert [label.text() for label in hint_keys] == ["Ctrl+K", "Enter"]
    assert [label.text() for label in hint_labels] == ["全局搜索", "打开当前项"]

    configure_data_table(table, ["名称", "结果"], stretch_column=1, accessible_name="更新后的表格")
    assert table.columnCount() == 2
    assert table.accessibleName() == "更新后的表格"


def test_batch_table_update_restores_resize_and_widget_state(qtbot):
    table = create_data_table(["名称", "状态"], stretch_column=1)
    qtbot.addWidget(table)
    header = table.horizontalHeader()
    original_modes = [
        header.sectionResizeMode(column)
        for column in range(table.columnCount())
    ]

    with batch_table_update(table, block_signals=True):
        assert table.signalsBlocked()
        assert not table.updatesEnabled()
        assert all(
            header.sectionResizeMode(column) == QHeaderView.ResizeMode.Fixed
            for column in range(table.columnCount())
        )
        table.setRowCount(1)
        table.setItem(0, 0, QTableWidgetItem("模型"))
        table.setItem(0, 1, QTableWidgetItem("就绪"))

    assert not table.signalsBlocked()
    assert table.updatesEnabled()
    assert [
        header.sectionResizeMode(column)
        for column in range(table.columnCount())
    ] == original_modes
    assert table.item(0, 0).text() == "模型"
