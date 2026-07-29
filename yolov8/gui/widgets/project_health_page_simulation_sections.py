"""PySide6 section builder for hardware-free acceptance."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyle,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default


def _set_standard_icon(button: QPushButton, pixmap: QStyle.StandardPixmap, tooltip: str) -> None:
    button.setIcon(button.style().standardIcon(pixmap))
    button.setToolTip(tooltip)


def build_simulation_acceptance_panel(self) -> QFrame:
    """Build the acceptance controls, suite ledger, retained gaps, and output view."""
    frame = QFrame()
    self._simulation_panel = frame
    self._simulation_panel_default_max_height = frame.maximumHeight()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("无硬件验收")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._simulation_summary_lbl = QLabel("正在加载验收配置...")
    self._simulation_summary_lbl.setObjectName("MutedText")
    self._simulation_summary_lbl.setWordWrap(True)
    layout.addWidget(self._simulation_summary_lbl)

    controls = QGridLayout()
    controls.setHorizontalSpacing(8)
    controls.setVerticalSpacing(8)
    self._simulation_suite_combo = QComboBox()
    self._simulation_suite_combo.setMinimumWidth(
        get_gui_int_default("project_health.simulation_acceptance.suite_selector_min_width_px")
    )
    controls.addWidget(self._simulation_suite_combo, 0, 0, 1, 2)

    self._simulation_preflight_btn = QPushButton("环境预检")
    self._simulation_preflight_btn.setObjectName("BtnSecondary")
    _set_standard_icon(
        self._simulation_preflight_btn,
        QStyle.StandardPixmap.SP_BrowserReload,
        "检查无硬件验收依赖与运行能力",
    )
    self._simulation_preflight_btn.clicked.connect(self._run_simulation_preflight)
    controls.addWidget(self._simulation_preflight_btn, 0, 2)

    self._simulation_run_all_btn = QPushButton("运行全部")
    self._simulation_run_all_btn.setObjectName("BtnPrimary")
    _set_standard_icon(self._simulation_run_all_btn, QStyle.StandardPixmap.SP_MediaPlay, "运行全部验收套件")
    self._simulation_run_all_btn.clicked.connect(self._run_all_simulation_suites)
    controls.addWidget(self._simulation_run_all_btn, 0, 3)

    self._simulation_cancel_btn = QPushButton("取消")
    self._simulation_cancel_btn.setObjectName("BtnSecondary")
    _set_standard_icon(self._simulation_cancel_btn, QStyle.StandardPixmap.SP_MediaStop, "取消当前验收任务")
    self._simulation_cancel_btn.clicked.connect(self._cancel_simulation_acceptance)
    self._simulation_cancel_btn.setEnabled(False)
    controls.addWidget(self._simulation_cancel_btn, 0, 4)

    self._simulation_run_suite_btn = QPushButton("重跑所选套件")
    self._simulation_run_suite_btn.setObjectName("BtnSecondary")
    _set_standard_icon(
        self._simulation_run_suite_btn,
        QStyle.StandardPixmap.SP_MediaPlay,
        "仅运行当前选择的验收套件",
    )
    self._simulation_run_suite_btn.clicked.connect(self._run_selected_simulation_suite)
    controls.addWidget(self._simulation_run_suite_btn, 1, 2)

    self._simulation_open_report_btn = QPushButton("打开报告")
    self._simulation_open_report_btn.setObjectName("BtnSecondary")
    _set_standard_icon(
        self._simulation_open_report_btn,
        QStyle.StandardPixmap.SP_DirOpenIcon,
        "打开 JUnit 验收报告所在目录",
    )
    self._simulation_open_report_btn.clicked.connect(self._open_simulation_report_directory)
    controls.addWidget(self._simulation_open_report_btn, 1, 3)
    controls.setColumnStretch(1, 1)
    layout.addLayout(controls)

    self._simulation_table = QTableWidget(0, 5)
    self._simulation_table.setObjectName("DataTable")
    self._simulation_table.setHorizontalHeaderLabels(["验收套件", "预检", "运行", "最低用例", "说明"])
    self._simulation_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._simulation_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    for column in (0, 1, 2, 3):
        self._simulation_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    self._simulation_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    self._simulation_table.setMinimumHeight(
        get_gui_int_default("project_health.simulation_acceptance.suite_table_min_height_px")
    )
    layout.addWidget(self._simulation_table, 1)

    gap_title = QLabel("保留验证边界")
    gap_title.setObjectName("SectionTitle")
    layout.addWidget(gap_title)

    self._simulation_gap_table = QTableWidget(0, 3)
    self._simulation_gap_table.setObjectName("DataTable")
    self._simulation_gap_table.setHorizontalHeaderLabels(["类别", "验证目标", "原因"])
    self._simulation_gap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._simulation_gap_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._simulation_gap_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._simulation_gap_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    self._simulation_gap_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
    self._simulation_gap_table.setMinimumHeight(
        get_gui_int_default("project_health.simulation_acceptance.gap_table_min_height_px")
    )
    layout.addWidget(self._simulation_gap_table)

    output_title = QLabel("最近运行输出")
    output_title.setObjectName("SectionTitle")
    layout.addWidget(output_title)
    self._simulation_output_text = QTextEdit()
    self._simulation_output_text.setObjectName("CodeDisplay")
    self._simulation_output_text.setReadOnly(True)
    self._simulation_output_text.setMinimumHeight(
        get_gui_int_default("project_health.simulation_acceptance.output_min_height_px")
    )
    layout.addWidget(self._simulation_output_text)

    self._simulation_detail_widgets = (
        self._simulation_suite_combo,
        self._simulation_preflight_btn,
        self._simulation_run_all_btn,
        self._simulation_cancel_btn,
        self._simulation_run_suite_btn,
        self._simulation_open_report_btn,
        self._simulation_table,
        gap_title,
        self._simulation_gap_table,
        output_title,
        self._simulation_output_text,
    )

    self._refresh_simulation_acceptance_panel()
    return frame


__all__ = ["build_simulation_acceptance_panel"]
