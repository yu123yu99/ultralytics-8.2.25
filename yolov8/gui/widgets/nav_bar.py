#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
左侧图标导航栏 (NavBar)

风格：暗黑背景 + 悬浮时 Neon Cyan 高亮 + 选中时图标变青色。
按五大功能分类组织：
  推理&检测 / 训练&优化 / 模型管理 / 数据集工具 / 插件&系统
"""
from __future__ import annotations

from typing import ClassVar

from PySide6.QtCore    import Qt, Signal
from PySide6.QtGui     import QPainter
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QPushButton,
    QLabel
)
from yolov8.gui.widgets.nav_icons import SVG_ICONS as _SVG_ICONS
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


class _NavButton(QPushButton):
    """
    导航按钮：左侧 SVG 图标(18px) + 右侧文字标签，横排布局。
    选中/悬浮时整行高亮为 Neon Cyan。
    """
    def __init__(self, icon_key: str, label: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("NavBtn")
        self._label = label
        self.setAccessibleName(label)
        self.setToolTip(label)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(34)
        # 使用 QHBoxLayout 内嵌图标 widget + 文字 label
        from PySide6.QtWidgets import QHBoxLayout
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 8, 0)
        lay.setSpacing(8)
        self._icon_lbl = QLabel()
        self._icon_lbl.setFixedSize(18, 18)
        self._icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self._icon_lbl)
        self._text_lbl = QLabel(label)
        self._text_lbl.setObjectName("NavBtnText")
        self._text_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self._text_lbl, 1)
        self._svg_src = _SVG_ICONS.get(icon_key, _SVG_ICONS["settings"])

        from yolov8.config.config_utils import GUIConfigManager
        self._config = GUIConfigManager()
        self._color_idle = self._config.get("gui.theme_colors.nav_btn_idle", "#6B7280")
        self._color_active = self._config.get("gui.theme_colors.nav_btn_active", "#00E5FF")
        self._bg_active = self._config.get("gui.theme_colors.nav_btn_active_bg", "rgba(0, 229, 255, 0.08)")
        self._bg_hover = self._config.get("gui.theme_colors.nav_btn_hover_bg", "rgba(0, 229, 255, 0.06)")

        self._apply_color(self._color_idle, active=False)

    def _apply_color(self, color: str, active: bool) -> None:
        # 更新图标颜色
        svg = self._svg_src.replace("currentColor", color)
        from PySide6.QtCore import QByteArray
        from PySide6.QtGui  import QPixmap
        from PySide6.QtSvg  import QSvgRenderer
        renderer = QSvgRenderer(QByteArray(svg.encode()))
        px = QPixmap(18, 18)
        px.fill(Qt.GlobalColor.transparent)
        p = QPainter(px)
        renderer.render(p)
        p.end()
        self._icon_lbl.setPixmap(px)

    def enterEvent(self, e):
        if not self.isChecked():
            self._apply_color(self._color_active, active=False)
        super().enterEvent(e)

    def leaveEvent(self, e):
        if not self.isChecked():
            self._apply_color(self._color_idle, active=False)
        super().leaveEvent(e)

    def set_collapsed(self, collapsed: bool) -> None:
        """展开/收缩模式：收缩时隐藏文字标签，图标靠左显示。"""
        self._text_lbl.setVisible(not collapsed)
        hint = "\u60ac\u505c\u5de6\u4fa7\u5bfc\u822a\u53ef\u5c55\u5f00\u6587\u5b57" if collapsed else "\u70b9\u51fb\u8fdb\u5165\u8be5\u529f\u80fd"
        self.setToolTip(self._label)
        self.setStatusTip(hint)
        self.setAccessibleDescription(f"{self._label} - {hint}")
        lay = self.layout()
        if lay:
            if collapsed:
                # 收缩：左边距 10px，图标在 44px 内靠右一点
                lay.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                lay.setContentsMargins(10, 0, 0, 0)
                lay.setSpacing(0)
            else:
                lay.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                lay.setContentsMargins(16, 0, 8, 0)
                lay.setSpacing(8)

    def setChecked(self, v: bool) -> None:
        super().setChecked(v)
        if v:
            self._apply_color(self._color_active, active=True)
        else:
            self._apply_color(self._color_idle, active=False)


class _NavSection(QFrame):
    """
    可折叠导航分组容器：点击标题行展开 / 收起该组按钮。
    """

    def __init__(self, title: str, expanded: bool = False,
                 parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("NavSection")
        self._expanded = expanded
        self._build(title)

    def _build(self, title: str) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── 标题行（点击切换） ────────────────────────
        self._header = QPushButton()
        self._header.setObjectName("NavSectionHeader")
        self._header.setFlat(True)
        self._header.setCheckable(False)
        self._header.clicked.connect(self._toggle)
        apply_action_button_metrics(self._header)
        outer.addWidget(self._header)

        # ── 按钮容器 ──────────────────────────────────
        self._body = QFrame()
        self._body.setObjectName("NavSectionBody")
        self._body_lay = QVBoxLayout(self._body)
        self._body_lay.setContentsMargins(0, 2, 0, 4)
        self._body_lay.setSpacing(1)
        self._body_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        outer.addWidget(self._body)

        self._title = title
        self._update_header()

    def _update_header(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        self._header.setText(f"  {arrow}  {self._title}")
        action_text = "收起" if self._expanded else "展开"
        self._header.setToolTip(f"{action_text}{self._title}")
        self._body.setVisible(self._expanded)

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self._update_header()

    def add_button(self, btn: _NavButton) -> None:
        self._body_lay.addWidget(btn)

    def expand(self) -> None:
        self._expanded = True
        self._update_header()

    def collapse(self) -> None:
        self._expanded = False
        self._update_header()

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        """导航栏整体收缩时，隐藏分组标题行，无论分组是否展开都显示按钮。"""
        self._header.setVisible(not collapsed)
        if collapsed:
            self._body.setVisible(True)
            # 收缩时去掉右边距，让按钮框框更靠左（视觉上居中于 44px 内）
            self._body_lay.setContentsMargins(0, 0, 0, 0)
        else:
            # 恢复分组的展开/收起状态
            self._body_lay.setContentsMargins(0, 2, 0, 4)
            self._body.setVisible(self._expanded)


class NavBar(QFrame):
    """
    左侧功能分类导航栏 — 手风琴折叠样式。

    每个功能分类默认折叠（推理&检测默认展开），
    点击分类标题左侧箭头即可展开/收起，大幅节省纵向空间。

    Signals:
        page_changed (str): 点击导航项时发出对应页面 ID。
    """

    page_changed = Signal(str)

    # 导航栏宽度常量
    _EXPANDED_W  = 160    # 展开宽度
    _COLLAPSED_W = 44     # 收缩宽度
    _NAV_WIDTH   = 160    # 初始宽度（展开状）

    # 分类结构: (分类标题, default_expanded, [(page_id, label, icon_key), ...])
    _SECTIONS: ClassVar[list[tuple[str, bool, list[tuple[str, str, str]]]]] = [
        ("推理 & 检测", True, [
            ("home",        "主控台",       "home"),
            ("production_dashboard", "生产驾驶舱", "profiler"),
            ("runtime_guard", "运行守护", "profiler"),
            ("ops_governance_hub", "运维治理中心", "database"),
            ("multi_site_ops_center", "多站点运维中心", "cluster"),
            ("industrial_access_center", "感知接入中心", "multicam"),
            ("track",       "目标跟踪",     "track"),
        ]),
        ("训练 & 优化", False, [
            ("train",       "训练管理",     "train"),
            ("distill",     "知识蒸馏",     "distill"),
            ("automl",      "AutoML 搜索",  "automl"),
            ("attention",   "注意力机制",   "attention"),
            ("incremental", "增量学习",     "incremental"),
        ]),
        ("模型管理", False, [
            ("model_library", "模型库",   "database"),
            ("model_evaluation_center", "模型评估中心", "validate"),
            ("model_release_linkage", "发布联动", "cluster"),
            ("model_delivery", "模型交付中心", "deploy"),
        ]),
        ("数据集 & AI", False, [
            ("dataset",         "数据集管理",   "database"),
            ("vlm",             "VLM 分析",     "tag"),
            ("semantic_search", "语义推理检索", "semantic_search"),
            ("open_vocab",      "零样本检测",   "open_vocab"),
            ("flywheel",        "数据飞轮",     "flywheel"),
            ("hard_review",     "复核工作站",   "validate"),
            ("bi_dashboard",    "BI 仪表盘",    "profiler"),
        ]),
        ("插件 & 系统", False, [
            ("safety_audit_center", "安全审计中心", "security_hub"),
            ("system_ops_center", "系统运维中心", "cluster"),
            ("plugin_ecosystem_center", "插件生态中心", "market"),
            ("project_health",   "项目健康",     "security_hub"),
            ("settings",         "系统设置",     "settings"),
        ]),
    ]
    _PAGE_ALIASES: ClassVar[dict[str, str]] = {
        "dataset_mix": "dataset",
        "export": "model_delivery",
        "prune": "model_delivery",
        "quantize": "model_delivery",
        "compress": "model_delivery",
        "deploy": "model_delivery",
        "ops_closed_loop": "ops_governance_hub",
        "ops_governance_center": "ops_governance_hub",
        "ops_config_approval": "ops_governance_hub",
        "ops_inbox": "ops_governance_hub",
        "ops_policy_orchestration": "ops_governance_hub",
        "ops_policy_delivery_center": "ops_governance_hub",
        "ops_periodic_report_center": "ops_governance_hub",
        "camera_health_history": "multi_site_ops_center",
        "multi_site_registry": "multi_site_ops_center",
        "multi_site_batch": "multi_site_ops_center",
        "multi_site_batch_report": "multi_site_ops_center",
        "multi_site_health": "multi_site_ops_center",
        "multi_site_topology": "multi_site_ops_center",
        "multi_site_effect_compare": "multi_site_ops_center",
        "field_acceptance_score": "multi_site_ops_center",
        "validate": "model_evaluation_center",
        "compare": "model_evaluation_center",
        "profiler": "model_evaluation_center",
        "multicam": "industrial_access_center",
        "rtsp_manager": "industrial_access_center",
        "calibration": "industrial_access_center",
        "radar_3d": "industrial_access_center",
        "map_fusion": "industrial_access_center",
        "protocol_hub": "industrial_access_center",
        "industrial_safety": "safety_audit_center",
        "security_hub": "safety_audit_center",
        "audit_log": "safety_audit_center",
        "alert_rule": "safety_audit_center",
        "notification_hub": "safety_audit_center",
        "api": "system_ops_center",
        "mlops": "system_ops_center",
        "cluster": "system_ops_center",
        "acceptance_report_center": "system_ops_center",
        "plugins": "plugin_ecosystem_center",
        "market": "plugin_ecosystem_center",
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("NavBar")
        # 默认启动为收缩状态
        self._collapsed = True
        self._hover_expanded = False
        self.setFixedWidth(self._COLLAPSED_W)
        self._buttons: dict[str, _NavButton] = {}
        self._sections: list[_NavSection] = []
        self._build_ui()

    def _build_ui(self) -> None:
        from PySide6.QtWidgets import QScrollArea

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 10)
        root.setSpacing(0)

        # ── Logo 标题行 + ≡ 切换按钮 ──────────────────
        from PySide6.QtWidgets import QHBoxLayout
        from PySide6.QtCore    import QPropertyAnimation, QEasingCurve

        hdr = QHBoxLayout()
        hdr.setContentsMargins(8, 0, 4, 0)
        hdr.setSpacing(0)

        self._logo_lbl = QLabel("● YOLO")
        self._logo_lbl.setObjectName("NavLogoLabel")
        hdr.addWidget(self._logo_lbl, 1)

        # ≡ 展开/收缩按钮
        self._toggle_btn = QPushButton("≡")
        self._toggle_btn.setObjectName("NavToggleBtn")
        apply_action_button_metrics(self._toggle_btn, fixed_width=32)
        self._toggle_btn.setFlat(True)
        self._toggle_btn.setToolTip("收缩导航栏")
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.clicked.connect(self._toggle_sidebar)
        hdr.addWidget(self._toggle_btn)
        root.addLayout(hdr)

        # 分隔线
        sep = QFrame()
        sep.setObjectName("NavSeparator")
        sep.setFixedHeight(1)
        root.addWidget(sep)
        root.addSpacing(4)

        # ── 宽度平滑动画 ──────────────────────────────
        self._anim  = QPropertyAnimation(self, b"minimumWidth")
        self._anim2 = QPropertyAnimation(self, b"maximumWidth")
        for a in (self._anim, self._anim2):
            a.setDuration(160)
            a.setEasingCurve(QEasingCurve.Type.OutCubic)

        # ── 滚动区（内容超出时可滚动） ──────────────
        scroll = QScrollArea()
        scroll.setObjectName("NavScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        container = QFrame()
        container.setObjectName("NavScrollContainer")
        c_lay = QVBoxLayout(container)
        c_lay.setContentsMargins(0, 0, 4, 0)
        c_lay.setSpacing(2)
        c_lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        for section_title, default_expanded, items in self._SECTIONS:
            section = _NavSection(section_title, expanded=default_expanded,
                                  parent=container)
            self._sections.append(section)

            for page_id, label, icon_key in items:
                btn = _NavButton(icon_key, label, self)
                btn.clicked.connect(
                    lambda _, pid=page_id: self._on_btn_clicked(pid))
                self._buttons[page_id] = btn
                section.add_button(btn)

            c_lay.addWidget(section)

        c_lay.addStretch(1)
        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        # 应用默认收缩状态（无动画）
        self._apply_collapsed_state()

    def _apply_collapsed_state(self) -> None:
        """立即应用收缩状态，无需动画（初始化时使用）。"""
        self._apply_visual_collapsed_state(True, animated=False)

    def _apply_visual_collapsed_state(self, collapsed: bool, *, animated: bool) -> None:
        target_w = self._COLLAPSED_W if collapsed else self._EXPANDED_W
        if animated:
            current_w = self.width()
            for anim in (self._anim, self._anim2):
                anim.stop()
                anim.setStartValue(current_w)
                anim.setEndValue(target_w)
                anim.start()
        else:
            self.setMinimumWidth(target_w)
            self.setMaximumWidth(target_w)

        for btn in self._buttons.values():
            btn.set_collapsed(collapsed)
        for section in self._sections:
            section.set_sidebar_collapsed(collapsed)

        if collapsed:
            self._logo_lbl.setText("●")
            self._toggle_btn.setToolTip("展开导航栏")
        else:
            self._logo_lbl.setText("● YOLO")
            self._toggle_btn.setToolTip("收缩导航栏")

    def enterEvent(self, event) -> None:
        if self._collapsed and not self._hover_expanded:
            self._hover_expanded = True
            self._apply_visual_collapsed_state(False, animated=True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_expanded:
            self._hover_expanded = False
            self._apply_visual_collapsed_state(True, animated=True)
        super().leaveEvent(event)

    def _on_btn_clicked(self, page_id: str) -> None:
        for pid, btn in self._buttons.items():
            btn.setChecked(pid == page_id)
        # 自动展开该按钮所在的分组
        for section_title, _expanded, items in self._SECTIONS:
            ids = [i[0] for i in items]
            if page_id in ids:
                for idx, (st, _, _items) in enumerate(self._SECTIONS):
                    if st == section_title and idx < len(self._sections):
                        self._sections[idx].expand()
        self.page_changed.emit(page_id)

    def _toggle_sidebar(self) -> None:
        """  / ≡ 按钮：平滑切换宽边栏展开/收缩。"""
        self._hover_expanded = False
        self._collapsed = not self._collapsed
        self._apply_visual_collapsed_state(self._collapsed, animated=True)

    def set_page(self, page_id: str) -> None:
        """外部强制切换选中页。"""
        self._on_btn_clicked(self._PAGE_ALIASES.get(page_id, page_id))
