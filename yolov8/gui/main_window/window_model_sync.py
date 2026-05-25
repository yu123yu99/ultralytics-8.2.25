#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Page routing and model asset synchronization for MainWindow."""

from __future__ import annotations

import logging
from pathlib import Path


logger = logging.getLogger(__name__)


def _on_page_changed(self, page_id: str) -> None:
        self._layout_manager.switch_page(page_id)
        logger.debug("切换页面: %s", page_id)

        if page_id == "dataset":
            self.open_dialog_by_name("dataset")
        elif page_id == "train":
            self._ensure_train_page_model_sync_connected()
        elif page_id == "model_library":
            self._ensure_model_library_signal_connected()
        elif page_id == "model_release_linkage":
            self._ensure_model_release_linkage_signal_connected()
        elif page_id == "project_health":
            self._ensure_project_health_model_sync_connected()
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
        count = len(paths or [])
        self._layout_manager.log_card.append(
            f"模型库已更新: {count} 个模型文件发生变更",
            "OK",
        )


_MODEL_SYNC_METHODS = ('_on_page_changed', '_ensure_train_page_model_sync_connected', '_ensure_project_health_model_sync_connected', '_ensure_model_library_signal_connected', '_ensure_model_release_linkage_signal_connected', '_refresh_validate_page_preferred_model', '_on_trained_model_synced', '_on_project_health_model_assets_updated', '_on_model_library_prediction_default_changed', '_on_model_library_training_default_changed', '_on_model_library_assets_updated')


def install_window_model_sync(window_cls) -> None:
    for name in _MODEL_SYNC_METHODS:
        setattr(window_cls, name, globals()[name])


__all__ = ["install_window_model_sync"]
