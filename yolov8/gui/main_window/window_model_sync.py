#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Page routing and model asset synchronization Mixin for MainWindow."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class WindowModelSyncMixin:
    """MainWindow 页面路由与模型资产同步 Mixin"""

    def _on_page_changed(self, page_id: str) -> None:
        model_library_was_loaded = True
        if page_id == "model_library":
            get_loaded_page = getattr(
                self._layout_manager,
                "get_loaded_page",
                None,
            )
            if callable(get_loaded_page):
                model_library_was_loaded = get_loaded_page(page_id) is not None
            else:
                loaded_pages = getattr(self._layout_manager, "_pages", None)
                if isinstance(loaded_pages, dict):
                    model_library_was_loaded = page_id in loaded_pages

        self._layout_manager.switch_page(page_id)
        logger.debug("切换页面: %s", page_id)

        if page_id == "train":
            self._ensure_train_page_model_sync_connected()
        elif page_id == "model_library":
            self._ensure_model_library_signal_connected()
            if model_library_was_loaded:
                self._refresh_model_library_page()
        elif page_id == "model_release_linkage":
            self._ensure_model_release_linkage_signal_connected()
        elif page_id == "project_health":
            self._ensure_project_health_model_sync_connected()
            self._refresh_project_health_page()
        elif page_id in ("validate", "model_evaluation_center"):
            self._refresh_validate_page_preferred_model()

    def _ensure_train_page_model_sync_connected(self) -> None:
        if self._train_page_model_sync_connected:
            return
        try:
            train_page = self._layout_manager.train_page
            train_page.trained_model_synced.connect(self._on_trained_model_synced)
            self._train_page_model_sync_connected = True
        except Exception as exc:
            logger.warning("连接训练模型同步信号失败: %s", exc)

    def _ensure_project_health_model_sync_connected(self) -> None:
        if self._project_health_model_sync_connected:
            return
        try:
            health_page = self._layout_manager.project_health_page
            health_page.model_assets_updated.connect(self._on_project_health_model_assets_updated)
            self._project_health_model_sync_connected = True
        except Exception as exc:
            logger.warning("连接项目健康模型同步信号失败: %s", exc)

    def _ensure_model_library_signal_connected(self) -> None:
        if self._model_library_signal_connected:
            return
        try:
            model_library_page = self._layout_manager.model_library_page
            model_library_page.prediction_default_changed.connect(
                self._on_model_library_prediction_default_changed
            )
            model_library_page.training_default_changed.connect(
                self._on_model_library_training_default_changed
            )
            model_library_page.model_assets_updated.connect(self._on_model_library_assets_updated)
            self._model_library_signal_connected = True
        except Exception as exc:
            logger.warning("连接模型库页面信号失败: %s", exc)

    def _ensure_model_release_linkage_signal_connected(self) -> None:
        if self._model_release_linkage_signal_connected:
            return
        try:
            model_release_linkage_page = self._layout_manager.model_release_linkage_page
            model_release_linkage_page.prediction_default_changed.connect(
                self._on_model_library_prediction_default_changed
            )
            self._model_release_linkage_signal_connected = True
        except Exception as exc:
            logger.warning("连接模型发布联动页信号失败: %s", exc)

    def _refresh_validate_page_preferred_model(self, *, force: bool = False) -> None:
        try:
            validate_page = (
                self._layout_manager.get_loaded_center_tab("model_evaluation_center", "validate")
                or self._layout_manager._pages.get("validate")
            )
            if validate_page and hasattr(validate_page, "refresh_preferred_model_path"):
                validate_page.refresh_preferred_model_path(force=force)
        except Exception as exc:
            logger.warning("刷新验证页模型失败: %s", exc)

    def _refresh_model_library_page(self) -> None:
        try:
            model_library_page = self._layout_manager._pages.get("model_library")
            if model_library_page and hasattr(model_library_page, "_refresh_models"):
                model_library_page._refresh_models(show_toast=False)
        except Exception as exc:
            logger.warning("刷新模型库页面失败: %s", exc)

    def _refresh_project_health_page(self) -> None:
        try:
            project_health_page = self._layout_manager._pages.get("project_health")
            refresh_on_activation = getattr(
                project_health_page,
                "_refresh_health_on_activation",
                None,
            )
            if callable(refresh_on_activation):
                refresh_on_activation()
            elif project_health_page and hasattr(project_health_page, "_refresh_health"):
                project_health_page._refresh_health(show_toast=False)
        except Exception as exc:
            logger.warning("刷新项目健康中心失败: %s", exc)

    def _on_trained_model_synced(self, model_path: str) -> None:
        try:
            self.control_bar.refresh_model_list()
        except Exception as exc:
            logger.warning("刷新模型列表失败: %s", exc)

        self._refresh_validate_page_preferred_model(force=True)
        self._layout_manager.log_card.append(
            f"训练模型已同步到统一目录: {Path(model_path).name}",
            "OK",
        )

    def _on_project_health_model_assets_updated(self, paths) -> None:
        try:
            self.control_bar.refresh_model_list()
        except Exception as exc:
            logger.warning("刷新模型列表失败: %s", exc)

        self._refresh_validate_page_preferred_model(force=False)
        self._refresh_model_library_page()
        count = len(paths or [])
        self._layout_manager.log_card.append(
            f"历史训练模型归档完成: {count} 个文件已进入统一模型目录",
            "OK",
        )

    def _on_model_library_prediction_default_changed(self, model_path: str) -> None:
        try:
            self.control_bar.refresh_model_list(preferred_model_path=model_path)
            self._on_model_changed(model_path)
        except Exception as exc:
            logger.warning("刷新推理默认模型显示失败: %s", exc)

        self._layout_manager.log_card.append(
            f"推理默认模型已切换: {Path(model_path).name}",
            "OK",
        )

    def _on_model_library_training_default_changed(self, model_path: str) -> None:
        try:
            self.control_bar.refresh_model_list()
        except Exception as exc:
            logger.warning("刷新模型列表失败: %s", exc)

        self._refresh_validate_page_preferred_model(force=True)
        self._layout_manager.log_card.append(
            f"训练默认模型已切换: {Path(model_path).name}",
            "OK",
        )

    def _on_model_library_assets_updated(self, paths) -> None:
        try:
            self.control_bar.refresh_model_list()
        except Exception as exc:
            logger.warning("刷新模型列表失败: %s", exc)

        self._refresh_validate_page_preferred_model(force=True)
        self._refresh_project_health_page()
        count = len(paths or [])
        self._layout_manager.log_card.append(
            f"模型库已更新: {count} 个模型文件发生变更",
            "OK",
        )
