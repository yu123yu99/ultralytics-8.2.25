#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
布局编排器 (LayoutManager)

负责将所有功能卡片控件按 Modular Command Center 风格的网格
安排到主窗口中居区域，解耦布局逻辑与业务逻辑。

延迟加载策略：
  - Dashboard 卡片（VideoCard/StatsCard/HardwareCard 等 8 个）在启动时立即初始化。
  - 其余 22 个功能页面延迟到第一次访问时初始化，显著减少冷启动时间。
"""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QGraphicsOpacityEffect,
    QWidget,
    QVBoxLayout,
)
from PySide6.QtCore import QPropertyAnimation, QEasingCurve, Qt, Signal

# 仅导入 Dashboard 卡片（启动必需）
from yolov8.gui.widgets import VideoCard, StatsCard, ChartCard, HardwareCard, LogCard
from yolov8.gui.widgets.class_filter_card import ClassFilterCard
from yolov8.gui.widgets.model_info_card import ModelInfoCard
from yolov8.gui.widgets.quick_action_panel import QuickActionPanel
from yolov8.gui.widgets.ui_components import apply_accessibility_basics
from yolov8.gui.main_window.dashboard_layout import (
    DashboardLayoutMode,
    DashboardLayoutSettings,
)
from yolov8.utils.config import get_config_manager

if TYPE_CHECKING:
    from yolov8.gui.widgets.settings_page import SettingsPage
    from yolov8.gui.widgets.train_page import TrainPage
    from yolov8.gui.widgets.vlm_page import VLMPage


LOGGER = logging.getLogger(__name__)

_VERTICALLY_SCROLLABLE_PAGE_IDS = frozenset(
    {
        "dataset",
        "flywheel",
        "hard_review",
        "incremental",
        "model_release_linkage",
        "train",
        "vlm",
    }
)

_HOME_RUNTIME_STATES = {
    "Running": (
        "LoadingStatePanel",
        "LoadingStateBadge",
        "LIVE",
        "推理中 · 实时画面已连接",
        "检测结果、统计和日志正在同步更新。",
    ),
    "Reconnecting": (
        "LoadingStatePanel",
        "LoadingStateBadge",
        "RETRY",
        "正在重连 · 推理流暂时中断",
        "系统正在自动恢复视频源，请稍候。",
    ),
    "Error": (
        "ErrorStatePanel",
        "ErrorStateBadge",
        "ERROR",
        "推理异常 · 当前任务需要处理",
        "请查看底部状态和运行日志获取详细原因。",
    ),
    "Stopped": (
        "EmptyStatePanel",
        "EmptyStateBadge",
        "READY",
        "待机 · 当前没有活动推理流",
        "实时画面、统计和日志将在任务启动后同步更新。",
    ),
}

# 下列页面模块延迟加载，它们将在 switch_page 时按需 import


class _DashboardScrollArea(QScrollArea):
    """Report viewport width changes without coupling LayoutManager to events."""

    viewport_resized = Signal(int)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.viewport_resized.emit(self.viewport().width())


class LayoutManager:
    """
    主窗口中央区域的布局管理器。

    网格规划（2 行 × 4 列）：
    ┌──────────────────┬────────────┬────────────┬────────────┐
    │                  │            │            │            │
    │    VideoCard     │ StatsCard  │ HardwareCard│ClassFilter │
    │  (row=0, col=0)  │(r=0, c=1)  │(r=0,c=2)   │(r=0, c=3)  │
    │                  │            │            │            │
    ├──────────────────┼────────────┤────────────┼────────────┤
    │                  │            │            │            │
    │    ChartCard     │  LogCard   │ HardwareCard│ModelInfo   │
    │  (row=1, col=0)  │(r=1, c=1)  │(跨 2 行)   │(r=1, c=3)  │
    │                  │            │            │            │
    └──────────────────┴────────────┴────────────┴────────────┘
    """

    def __init__(self, container: QWidget, config_manager: Any | None = None) -> None:
        self._container = container
        self._config = (
            config_manager if config_manager is not None else get_config_manager()
        )
        self._dashboard_settings = DashboardLayoutSettings.from_config(self._config)
        self._stacked = QStackedWidget(container)
        self._pages: dict[str, QWidget] = {}
        self._page_hosts: dict[str, QWidget] = {}
        self._pending_page_contexts: dict[str, dict[str, Any]] = {}
        self._page_aliases = self._build_page_aliases()
        # 延迟工厂表： page_id -> Callable[[], QWidget]
        self._lazy_registry: dict[str, Callable[[], QWidget]] = {}
        self._lazy_constructor_kwargs: dict[str, dict[str, Any]] = {}
        self._page_anim = None  # 页面切换淡入动画句柄（防止 resume 警告）

        # Dashboard 页面（启动必需，立即初始化）
        self._dashboard_page = QWidget()
        dashboard_layout = QVBoxLayout(self._dashboard_page)
        dashboard_layout.setContentsMargins(8, 8, 8, 8)
        dashboard_layout.setSpacing(8)
        self.quick_action_panel = QuickActionPanel(
            self._dashboard_page,
            layout_settings=self._dashboard_settings,
        )
        dashboard_layout.addWidget(self.quick_action_panel)
        self.home_empty_state = self._create_home_empty_state(self._dashboard_page)
        self._home_status_badge = self.home_empty_state.findChild(
            QLabel, "EmptyStateBadge"
        )
        self._home_status_title = self.home_empty_state.findChild(
            QLabel, "HomeEmptyStateTitle"
        )
        self._home_status_detail = self.home_empty_state.findChild(
            QLabel, "HomeEmptyStateDetail"
        )
        dashboard_layout.addWidget(self.home_empty_state)

        self._grid_scroll = _DashboardScrollArea(self._dashboard_page)
        self._grid_scroll.setObjectName("DashboardScrollArea")
        self._grid_scroll.setWidgetResizable(True)
        self._grid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._grid_scroll.viewport_resized.connect(self._update_dashboard_layout)
        dashboard_layout.addWidget(self._grid_scroll, 1)

        grid_host = QWidget()
        grid_host.setObjectName("DashboardGridHost")
        grid_host.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._grid_host = grid_host
        self._grid_scroll.setWidget(grid_host)
        self._grid = QGridLayout(grid_host)
        self._grid.setContentsMargins(8, 8, 8, 8)
        self._grid.setSpacing(8)
        self._create_widgets()
        self._arrange_widgets()
        self._add_page("home", self._dashboard_page)

        # 延迟页面工厂表（页面在首次访问时才初始化）
        self._register_lazy_pages()

        # 容器布局
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._stacked)

        self.switch_page("home")

    @staticmethod
    def _create_home_empty_state(parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("EmptyStatePanel")
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)

        badge = QLabel("READY", panel)
        badge.setObjectName("EmptyStateBadge")
        layout.addWidget(badge, 0)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = QLabel("待机 · 当前没有活动推理流", panel)
        title.setObjectName("HomeEmptyStateTitle")
        detail = QLabel("实时画面、统计和日志将在任务启动后同步更新。", panel)
        detail.setObjectName("HomeEmptyStateDetail")
        detail.setWordWrap(True)

        text_layout.addWidget(title)
        text_layout.addWidget(detail)
        layout.addLayout(text_layout, 1)
        return panel

    def set_home_runtime_status(self, status: str) -> None:
        """Keep the dashboard status summary aligned with the inference thread."""
        state = _HOME_RUNTIME_STATES.get(status, _HOME_RUNTIME_STATES["Stopped"])
        panel_name, badge_name, badge_text, title_text, detail_text = state

        self.home_empty_state.setObjectName(panel_name)
        self._home_status_badge.setObjectName(badge_name)
        self._home_status_badge.setText(badge_text)
        self._home_status_title.setText(title_text)
        self._home_status_detail.setText(detail_text)

        for widget in (self.home_empty_state, self._home_status_badge):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    @staticmethod
    def _build_page_aliases() -> dict[str, tuple[str, dict[str, Any]]]:
        aliases: dict[str, tuple[str, dict[str, Any]]] = {}
        for tab_id in ("export", "prune", "quantize", "compress", "deploy"):
            aliases[tab_id] = ("model_delivery", {"delivery_tab": tab_id})
        aliases["dataset_mix"] = ("dataset", {"dataset_tab": "dataset_mix"})
        for tab_id in (
            "ops_closed_loop",
            "ops_governance_center",
            "ops_config_approval",
            "ops_inbox",
            "ops_policy_orchestration",
            "ops_policy_delivery_center",
            "ops_periodic_report_center",
        ):
            aliases[tab_id] = ("ops_governance_hub", {"ops_governance_tab": tab_id})
        for tab_id in (
            "multi_site_registry",
            "multi_site_batch",
            "multi_site_batch_report",
            "multi_site_health",
            "multi_site_topology",
            "multi_site_effect_compare",
            "camera_health_history",
            "field_acceptance_score",
        ):
            aliases[tab_id] = ("multi_site_ops_center", {"multi_site_tab": tab_id})
        for tab_id in ("validate", "compare", "profiler"):
            aliases[tab_id] = (
                "model_evaluation_center",
                {"model_evaluation_tab": tab_id},
            )
        for tab_id in (
            "multicam",
            "rtsp_manager",
            "calibration",
            "radar_3d",
            "map_fusion",
            "protocol_hub",
        ):
            aliases[tab_id] = (
                "industrial_access_center",
                {"industrial_access_tab": tab_id},
            )
        for tab_id in (
            "industrial_safety",
            "security_hub",
            "audit_log",
            "alert_rule",
            "notification_hub",
        ):
            aliases[tab_id] = ("safety_audit_center", {"safety_audit_tab": tab_id})
        for tab_id in ("api", "mlops", "cluster", "acceptance_report_center"):
            aliases[tab_id] = ("system_ops_center", {"system_ops_tab": tab_id})
        for tab_id in ("plugins", "market"):
            aliases[tab_id] = (
                "plugin_ecosystem_center",
                {"plugin_ecosystem_tab": tab_id},
            )
        return aliases

    def _resolve_page_alias(
        self,
        page_id: str,
        context: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        merged_context = dict(context or {})
        alias = self._page_aliases.get(page_id)
        if alias is None:
            return page_id, merged_context
        target_page_id, alias_context = alias
        resolved_context = dict(alias_context)
        resolved_context.update(merged_context)
        return target_page_id, resolved_context

    def _register_lazy_pages(self) -> None:
        """注册所有功能页面的延迟工厂函数（页面仅在首次访问时初始化）。"""

        def r(
            page_id: str,
            module: str,
            cls: str,
            *,
            constructor_kwargs: dict[str, Any] | None = None,
        ) -> None:
            """helper: 用 importlib 注册延迟加载工厂。"""
            self._lazy_constructor_kwargs[page_id] = dict(
                constructor_kwargs or {}
            )

            def factory(
                m=module,
                c=cls,
                registered_page_id=page_id,
            ) -> QWidget:
                page_kwargs = dict(
                    self._lazy_constructor_kwargs.get(registered_page_id, {})
                )
                return getattr(importlib.import_module(m), c)(**page_kwargs)

            self._lazy_registry[page_id] = factory

        r("train", "yolov8.gui.widgets.train_page", "TrainPage")
        r(
            "production_dashboard",
            "yolov8.gui.widgets.production_dashboard_page",
            "ProductionDashboardPage",
        )
        r("runtime_guard", "yolov8.gui.widgets.runtime_guard_page", "RuntimeGuardPage")
        r(
            "ops_governance_hub",
            "yolov8.gui.widgets.ops_governance_hub_page",
            "OpsGovernanceHubPage",
        )
        r(
            "industrial_access_center",
            "yolov8.gui.widgets.industrial_access_center_page",
            "IndustrialAccessCenterPage",
        )
        r(
            "model_evaluation_center",
            "yolov8.gui.widgets.model_evaluation_center_page",
            "ModelEvaluationCenterPage",
        )
        r(
            "safety_audit_center",
            "yolov8.gui.widgets.safety_audit_center_page",
            "SafetyAuditCenterPage",
        )
        r(
            "system_ops_center",
            "yolov8.gui.widgets.system_ops_center_page",
            "SystemOpsCenterPage",
        )
        r(
            "plugin_ecosystem_center",
            "yolov8.gui.widgets.plugin_ecosystem_center_page",
            "PluginEcosystemCenterPage",
        )
        r(
            "multi_site_ops_center",
            "yolov8.gui.widgets.multi_site_ops_center_page",
            "MultiSiteOpsCenterPage",
        )
        r("settings", "yolov8.gui.widgets.settings_page", "SettingsPage")
        r("track", "yolov8.gui.widgets.track_page", "TrackPage")
        r("model_library", "yolov8.gui.widgets.model_library_page", "ModelLibraryPage")
        r(
            "model_release_linkage",
            "yolov8.gui.widgets.model_release_linkage_page",
            "ModelReleaseLinkagePage",
        )
        r(
            "model_delivery",
            "yolov8.gui.widgets.model_delivery_page",
            "ModelDeliveryCenterPage",
        )
        r("automl", "yolov8.gui.widgets.automl_page", "AutoMLPage")
        r("vlm", "yolov8.gui.widgets.vlm_page", "VLMPage")
        r("dataset", "yolov8.gui.widgets.dataset_page", "DatasetPage")
        r("distill", "yolov8.gui.widgets.distill_page", "DistillPage")
        r("attention", "yolov8.gui.widgets.attention_page", "AttentionPage")
        r(
            "incremental",
            "yolov8.gui.widgets.incremental_train_page",
            "IncrementalTrainPage",
        )
        # 次世代高阶 AI 功能页面
        r(
            "semantic_search",
            "yolov8.gui.widgets.semantic_search_page",
            "SemanticSearchPage",
        )
        r("open_vocab", "yolov8.gui.widgets.open_vocab_page", "OpenVocabPage")
        r("flywheel", "yolov8.gui.widgets.flywheel_page", "FlywheelPage")
        # 工控报警、RTSP 流调度等入口已融合到中心页标签。
        # 插件管理与插件市场已融合到 PluginEcosystemCenterPage 的标签页。
        # AI 难样本人工复核工作站
        r(
            "hard_review",
            "yolov8.gui.widgets.hard_example_review_page",
            "HardExampleReviewPage",
        )
        # 时序 BI 大屏
        r("bi_dashboard", "yolov8.gui.widgets.bi_dashboard_page", "BIDashboardPage")
        # 系统运维、工业接入和安全审计子功能已融合到各自中心页标签。
        # 数据集混合已融合到 DatasetPage 的 dataset_mix 标签页，由页面别名统一跳转。
        # 项目健康中心：环境、配置、依赖、模型资产与编码守卫
        r(
            "project_health",
            "yolov8.gui.widgets.project_health_page",
            "ProjectHealthPage",
            constructor_kwargs={"defer_initial_health": True},
        )

    # ------------------------------------------------------------------
    # 控件创建
    # ------------------------------------------------------------------

    def _create_widgets(self) -> None:
        self.video_card = VideoCard("实时推理画面")
        self.video_card.setMinimumSize(
            self._dashboard_settings.video_card_min_width_px,
            self._dashboard_settings.video_card_min_height_px,
        )
        self.stats_card = StatsCard()
        self.chart_card = ChartCard("训练进度")
        self.hardware_card = HardwareCard()
        self.log_card = LogCard("运行日志")
        self.class_filter_card = ClassFilterCard()
        self.model_info_card = ModelInfoCard()

    # 正常态列/行 stretch（常量）
    _COL_STRETCH_NORMAL = (5, 3, 2, 2)
    _COL_STRETCH_INFERENCE = (9, 1, 1, 1)
    _ROW_STRETCH_NORMAL = (4, 3)
    _ROW_STRETCH_INFERENCE = (1, 0)

    def _arrange_widgets(self) -> None:
        self._inference_mode_active = False
        self._dashboard_layout_mode: DashboardLayoutMode | None = None
        self._update_dashboard_layout(
            self._dashboard_settings.wide_breakpoint_px, force=True
        )

    @property
    def dashboard_layout_mode(self) -> DashboardLayoutMode | None:
        return self._dashboard_layout_mode

    def _update_dashboard_layout(
        self, viewport_width: int, *, force: bool = False
    ) -> None:
        mode = self._dashboard_settings.dashboard_mode(max(1, int(viewport_width)))
        if mode == self._dashboard_layout_mode and not force:
            return
        self._dashboard_layout_mode = mode
        self._clear_dashboard_grid_constraints()
        if self._inference_mode_active:
            self._arrange_inference_dashboard(mode)
        else:
            self._arrange_idle_dashboard(mode)
        self._grid.invalidate()
        self._grid.activate()

    def _clear_dashboard_grid_constraints(self) -> None:
        for widget in (
            self.video_card,
            self.stats_card,
            self.hardware_card,
            self.class_filter_card,
            self.chart_card,
            self.log_card,
            self.model_info_card,
        ):
            self._grid.removeWidget(widget)
        for column in range(4):
            self._grid.setColumnStretch(column, 0)
            self._grid.setColumnMinimumWidth(column, 0)
        for row in range(7):
            self._grid.setRowStretch(row, 0)
            self._grid.setRowMinimumHeight(row, 0)

    def _arrange_idle_dashboard(self, mode: DashboardLayoutMode) -> None:
        g = self._grid
        if mode == "wide":
            for column, stretch in enumerate(self._COL_STRETCH_NORMAL):
                g.setColumnStretch(column, stretch)
            g.addWidget(self.video_card, 0, 0)
            g.addWidget(self.stats_card, 0, 1)
            g.addWidget(self.hardware_card, 0, 2, 2, 1)
            g.addWidget(self.class_filter_card, 0, 3)
            g.addWidget(self.chart_card, 1, 0)
            g.addWidget(self.log_card, 1, 1)
            g.addWidget(self.model_info_card, 1, 3)
            self._grid_host.setMinimumHeight(
                self._dashboard_settings.grid_height_wide_px
            )
            return
        if mode == "compact":
            g.setColumnStretch(0, 1)
            g.setColumnStretch(1, 1)
            g.addWidget(self.video_card, 0, 0, 1, 2)
            g.addWidget(self.stats_card, 1, 0)
            g.addWidget(self.hardware_card, 1, 1)
            g.addWidget(self.chart_card, 2, 0)
            g.addWidget(self.log_card, 2, 1)
            g.addWidget(self.class_filter_card, 3, 0)
            g.addWidget(self.model_info_card, 3, 1)
            self._grid_host.setMinimumHeight(
                self._dashboard_settings.grid_height_compact_px
            )
            return

        for row, widget in enumerate(
            (
                self.video_card,
                self.stats_card,
                self.hardware_card,
                self.chart_card,
                self.log_card,
                self.class_filter_card,
                self.model_info_card,
            )
        ):
            g.addWidget(widget, row, 0)
        g.setColumnStretch(0, 1)
        self._grid_host.setMinimumHeight(self._dashboard_settings.grid_height_single_px)

    def _arrange_inference_dashboard(self, mode: DashboardLayoutMode) -> None:
        g = self._grid
        if mode == "wide":
            for column, stretch in enumerate(self._COL_STRETCH_INFERENCE):
                g.setColumnStretch(column, stretch)
            g.addWidget(self.video_card, 0, 0, 2, 2)
            g.addWidget(self.stats_card, 0, 2)
            g.addWidget(self.hardware_card, 0, 3)
            g.addWidget(self.class_filter_card, 1, 2, 1, 2)
            self._grid_host.setMinimumHeight(
                self._dashboard_settings.grid_height_wide_px
            )
            return
        if mode == "compact":
            g.setColumnStretch(0, 1)
            g.setColumnStretch(1, 1)
            g.addWidget(self.video_card, 0, 0, 1, 2)
            g.addWidget(self.stats_card, 1, 0)
            g.addWidget(self.hardware_card, 1, 1)
            g.addWidget(self.class_filter_card, 2, 0, 1, 2)
            self._grid_host.setMinimumHeight(
                self._dashboard_settings.grid_height_compact_px
            )
            return

        for row, widget in enumerate(
            (
                self.video_card,
                self.stats_card,
                self.hardware_card,
                self.class_filter_card,
            )
        ):
            g.addWidget(widget, row, 0)
        g.setColumnStretch(0, 1)
        self._grid_host.setMinimumHeight(self._dashboard_settings.grid_height_single_px)

    # ------------------------------------------------------------------
    # 页面切换
    # ------------------------------------------------------------------

    def _add_page(self, name: str, page: QWidget) -> None:
        if name not in self._pages:
            apply_accessibility_basics(page)
            self._pages[name] = page
            host = self._build_page_host(name, page)
            self._page_hosts[name] = host
            self._stacked.addWidget(host)

    @staticmethod
    def _build_page_host(name: str, page: QWidget) -> QWidget:
        if name not in _VERTICALLY_SCROLLABLE_PAGE_IDS:
            return page

        scroll = QScrollArea()
        scroll.setObjectName("TopLevelPageScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        page.setProperty("topLevelPage", True)
        minimum_readable_height = max(
            page.minimumSizeHint().height(),
            page.sizeHint().height(),
        )
        if minimum_readable_height > 0:
            page.setMinimumHeight(minimum_readable_height)
        scroll.setWidget(page)
        return scroll

    def _get_page(self, page_id: str) -> QWidget | None:
        """按需实例化延迟页面并缓存。"""
        alias = self._page_aliases.get(page_id)
        if alias is not None:
            target_page_id, alias_context = alias
            center_page = self._get_page(target_page_id)
            if center_page is None:
                return None
            set_current_tab = getattr(center_page, "set_current_tab", None)
            if callable(set_current_tab):
                tab_id = next(iter(alias_context.values()), "")
                tab_page = set_current_tab(str(tab_id), context=alias_context)
                return tab_page if isinstance(tab_page, QWidget) else center_page
            return center_page
        if page_id not in self._pages:
            factory = self._lazy_registry.get(page_id)
            if factory is None:
                return None
            page = factory()
            self._add_page(page_id, page)
        return self._pages.get(page_id)

    def get_page(self, page_id: str) -> QWidget | None:
        """公开的按需页面访问入口，供主窗口连接跨页面实时数据流。"""
        return self._get_page(page_id)

    def get_loaded_page(self, page_id: str) -> QWidget | None:
        """Return an already-created page without triggering lazy construction."""
        return self._pages.get(page_id)

    def prime_lazy_page(self, page_id: str, **constructor_kwargs: Any) -> bool:
        """Update constructor inputs for a page that has not been created yet."""
        if page_id in self._pages or page_id not in self._lazy_registry:
            return False
        self._lazy_constructor_kwargs.setdefault(page_id, {}).update(
            constructor_kwargs
        )
        return True

    def get_loaded_center_tab(self, center_page_id: str, tab_id: str) -> QWidget | None:
        """Return a tab page that has already been loaded inside a center page."""
        center_page = self._pages.get(center_page_id)
        loaded_pages = getattr(center_page, "_loaded_pages", None)
        if isinstance(loaded_pages, dict):
            page = loaded_pages.get(tab_id)
            if isinstance(page, QWidget):
                return page
        return None

    def queue_page_context(self, page_id: str, context: dict[str, Any] | None) -> None:
        """缓存页面深链上下文，等待页面切换时再投递。"""
        if context:
            self._pending_page_contexts[page_id] = dict(context)
        else:
            self._pending_page_contexts.pop(page_id, None)

    def switch_page_with_context(
        self, page_id: str, context: dict[str, Any] | None
    ) -> None:
        """带上下文切换页面，供跨页深链联动使用。"""
        page_id, context = self._resolve_page_alias(page_id, context)
        self.queue_page_context(page_id, context)
        self.switch_page(page_id)

    def switch_page(self, page_id: str) -> None:
        """切换到指定页面（按需延迟初始化），并播放淡入动效。"""
        page_id, alias_context = self._resolve_page_alias(page_id)
        if alias_context:
            self.queue_page_context(page_id, alias_context)
        page = self._get_page(page_id) or self._pages.get(page_id)
        if page is not None:
            self._stacked.setCurrentWidget(self._page_hosts.get(page_id, page))
            self._dispatch_page_context(page_id, page)
            self._animate_page_entry(page)

    def _dispatch_page_context(self, page_id: str, page: QWidget) -> None:
        """向页面投递一次性深链上下文。"""
        context = self._pending_page_contexts.pop(page_id, None)
        if not context:
            return
        for handler_name in ("apply_navigation_context", "set_navigation_context"):
            handler = getattr(page, handler_name, None)
            if callable(handler):
                try:
                    handler(dict(context))
                except Exception as exc:
                    LOGGER.warning("页面上下文投递失败：%s", page_id, exc_info=exc)
                break

    def _animate_page_entry(self, page: QWidget) -> None:
        """为页面播放 200ms 透明度淡入动画。"""
        # 先停止上一个动画，防止 Qt 对非暂停动画调用 resume() 时产生警告
        if self._page_anim is not None:
            self._page_anim.stop()
            self._page_anim = None

        effect = QGraphicsOpacityEffect(page)
        page.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(200)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        # 动画结束后清除 effect，避免影响子控件渲染
        anim.finished.connect(lambda: page.setGraphicsEffect(None))
        anim.start()
        # 保持引用防止被 GC
        self._page_anim = anim

    # ------------------------------------------------------------------
    # 推理模式布局切换（方案F：状态驱动路由）
    # ------------------------------------------------------------------

    def set_inference_mode(self, active: bool) -> None:
        """
        推理模式切换：
          active=True  → 视频区占满第一行，下半行（chart/log/model_info）隐藏
          active=False → 恢复正常四列两行比例
        """
        self.set_home_runtime_status("Running" if active else "Stopped")
        if active == self._inference_mode_active:
            return
        self._inference_mode_active = active

        # 推理时隐藏下半行三个卡片，腾出纵向空间
        for w in (self.chart_card, self.log_card, self.model_info_card):
            w.setVisible(not active)

        self._update_dashboard_layout(self._grid_scroll.viewport().width(), force=True)

        # 确保主控台页面是当前页
        self.switch_page("home")

    # ------------------------------------------------------------------
    # 公开页面属性（供 MainWindow 信号连接使用）
    # ------------------------------------------------------------------

    @property
    def settings_page(self) -> "SettingsPage":
        """返回系统设置页面实例（延迟加载）。"""
        return self._get_page("settings")

    @property
    def train_page(self) -> "TrainPage":
        """返回训练管理页面实例（延迟加载）。"""
        return self._get_page("train")

    @property
    def vlm_page(self) -> "VLMPage":
        """返回 VLM 分析页面实例（延迟加载）。"""
        return self._get_page("vlm")

    @property
    def semantic_search_page(self):
        """返回语义检索页面实例（延迟加载）。"""
        return self._get_page("semantic_search")

    @property
    def open_vocab_page(self):
        """返回零样本检测页面实例（延迟加载）。"""
        return self._get_page("open_vocab")

    @property
    def flywheel_page(self):
        """返回数据飞轮看板页面实例（延迟加载）。"""
        return self._get_page("flywheel")

    @property
    def alert_rule_page(self):
        """返回工控报警规则联动页面实例（延迟加载）。"""
        return self._get_page("alert_rule")

    @property
    def rtsp_manager_page(self):
        """返回 RTSP 多路流调度页面实例（延迟加载）。"""
        return self._get_page("rtsp_manager")

    @property
    def market_page(self):
        """返回插件市场页面实例（延迟加载）。"""
        return self._get_page("market")

    @property
    def radar_3d_page(self):
        """返回三维数字孪生全息雷达看板实例（延迟加载）。"""
        return self._get_page("radar_3d")

    @property
    def protocol_hub_page(self):
        """返回工业通信协议中枢页面实例（延迟加载）。"""
        return self._get_page("protocol_hub")

    @property
    def project_health_page(self):
        """返回项目健康中心页面实例（延迟加载）。"""
        return self._get_page("project_health")

    @property
    def camera_health_history_page(self):
        return self._get_page("camera_health_history")

    @property
    def runtime_guard_page(self):
        return self._get_page("runtime_guard")

    @property
    def ops_closed_loop_page(self):
        return self._get_page("ops_closed_loop")

    @property
    def acceptance_report_center_page(self):
        return self._get_page("acceptance_report_center")

    @property
    def model_library_page(self):
        """返回模型库页面实例（延迟加载）。"""
        return self._get_page("model_library")

    @property
    def model_release_linkage_page(self):
        return self._get_page("model_release_linkage")

    @property
    def ops_inbox_page(self):
        return self._get_page("ops_inbox")

    @property
    def ops_periodic_report_center_page(self):
        return self._get_page("ops_periodic_report_center")

    @property
    def multi_site_effect_compare_page(self):
        return self._get_page("multi_site_effect_compare")
