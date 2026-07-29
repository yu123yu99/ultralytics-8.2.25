#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Online augmentation parameter panel for TrainPage."""

from __future__ import annotations

from typing import ClassVar

from yolov8.gui.widgets.train_page_helpers_common import (
    GUIConfigManager,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
    Qt,
    logger,
)

class _AugParamPanel(QWidget):
    """
    在线数据增强超参配置面板（嵌入可折叠 Section 中）。
    提供 Mosaic / MixUp / CopyPaste / 旋转 / HSV 等滑块与数值输入。
    所有初始值从 config.yaml 读取。
    """

    # 参数定义：(内部 key, 显示名, 最小值, 最大值, 默认值, 步长, 小数位, 提示文字)
    _PARAMS: ClassVar[list[tuple]] = [
        ("mosaic",      "Mosaic 概率",      0.0, 1.0, 1.0,  0.05, 2, "马赛克拼贴概率（推荐保持 1.0，对复杂场景效果最佳）"),
        ("mixup",       "MixUp 概率",       0.0, 1.0, 0.0,  0.05, 2, "MixUp 图像混合概率（阶段二微调建议降低至 0.0–0.1）"),
        ("copy_paste",  "CopyPaste 概率",   0.0, 1.0, 0.0,  0.05, 2, "Copy-Paste 实例混贴概率（适合实例稀少的类别如'动物'）"),
        ("fliplr",      "左右翻转概率",     0.0, 1.0, 0.5,  0.05, 2, "随机水平翻转"),
        ("flipud",      "上下翻转概率",     0.0, 1.0, 0.0,  0.05, 2, "随机垂直翻转（行车场景一般保持 0）"),
        ("degrees",     "旋转角度范围",     0.0, 90.0, 0.0, 1.0,  1, "随机旋转 ±N 度，0 = 不旋转"),
        ("translate",   "平移比例",         0.0, 0.5,  0.1, 0.01, 2, "随机平移（图像宽/高的比例）"),
        ("scale",       "缩放范围",         0.0, 1.0,  0.5, 0.05, 2, "随机缩放增益（0.5 = ±50%）"),
        ("shear",       "剪切角度",         0.0, 45.0, 0.0, 1.0,  1, "随机剪切 ±N 度"),
        ("perspective", "透视强度",         0.0, 0.001,0.0, 0.0001, 4,"透视变换强度（0 = 关闭）"),
        ("hsv_h",       "HSV 色相抖动",     0.0, 0.1,  0.015,0.005, 3,"色相随机偏移量"),
        ("hsv_s",       "HSV 饱和度抖动",   0.0, 1.0,  0.7,  0.05, 2, "饱和度随机扰动强度"),
        ("hsv_v",       "HSV 明度抖动",     0.0, 1.0,  0.4,  0.05, 2, "明度随机扰动强度（模拟阴暗/强光）"),
    ]

    def __init__(self, config: GUIConfigManager, parent=None):
        super().__init__(parent)
        self._config  = config
        self._spins: dict[str, QDoubleSpinBox] = {}
        self._sliders: dict[str, QSlider]       = {}
        self._build_ui()
        self._load_from_config()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # 顶部说明
        hint = QLabel(
            "💡 以下参数在训练时直接透传给 YOLO model.train()，"
            "可实现阶段一「全局底座」的在线动态天气增强。"
        )
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        root.addWidget(hint)

        # 参数网格
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)

        row = 0
        for key, label, vmin, vmax, vdef, step, dec, tooltip in self._PARAMS:
            # 标签
            lbl = QLabel(f"{label}:")
            lbl.setObjectName("MutedText")
            lbl.setToolTip(tooltip)
            lbl.setFixedWidth(120)
            grid.addWidget(lbl, row, 0)

            # 滑块（映射到整数刻度）
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setFixedWidth(160)
            steps_total = max(1, int((vmax - vmin) / step))
            slider.setRange(0, steps_total)
            slider.setValue(int((vdef - vmin) / step))
            slider.setObjectName("AugSlider")
            grid.addWidget(slider, row, 1)

            # 数值输入框
            spin = QDoubleSpinBox()
            spin.setRange(vmin, vmax)
            spin.setSingleStep(step)
            spin.setDecimals(dec)
            spin.setValue(vdef)
            spin.setFixedWidth(80)
            spin.setObjectName("AugSpinBox")
            spin.setToolTip(tooltip)
            grid.addWidget(spin, row, 2)

            # 双向绑定
            _step = step
            _vmin = vmin
            _steps_t = steps_total
            def _slider_changed(val, s=spin, mn=_vmin, st=_step):
                s.blockSignals(True)
                s.setValue(mn + val * st)
                s.blockSignals(False)
            def _spin_changed(val, sl=slider, mn=_vmin, st=_step, mx=_steps_t):
                sl.blockSignals(True)
                sl.setValue(min(mx, max(0, round((val - mn) / st))))
                sl.blockSignals(False)
            slider.valueChanged.connect(_slider_changed)
            spin.valueChanged.connect(_spin_changed)

            self._spins[key]   = spin
            self._sliders[key] = slider
            row += 1

        root.addLayout(grid)

        # 底部按钮行
        btn_row = QHBoxLayout()
        save_btn = QPushButton("💾 保存到 config.yaml")
        save_btn.setObjectName("BtnAugSave")
        save_btn.clicked.connect(self._save_to_config)

        reset_btn = QPushButton("↺ 恢复默认")
        reset_btn.setObjectName("BtnAugReset")
        reset_btn.clicked.connect(self._reset_defaults)

        btn_row.addWidget(save_btn)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

    def _load_from_config(self):
        """从 config.yaml 读取已存储的增强参数并更新控件。"""
        for key, _, vmin, vmax, vdef, _step, _, _ in self._PARAMS:
            cfg_val = self._config.get(f"training.augmentation.{key}", vdef)
            try:
                val = float(cfg_val)
                val = max(vmin, min(vmax, val))
                spin = self._spins[key]
                spin.setValue(val)
            except (TypeError, ValueError) as exc:
                logger.warning("Ignoring invalid augmentation value for %s: %s", key, exc)

    def _save_to_config(self):
        """将当前控件值写入 config.yaml。"""
        for key in self._spins:
            self._config.set(f"training.augmentation.{key}", self._spins[key].value())
        try:
            self._config.save()
            from yolov8.gui.widgets.toast_notification import ToastNotification
            ToastNotification.show_message("✅ 增强参数已保存到 config.yaml", level="OK")
        except Exception as exc:
            logger.warning("增强参数保存失败: %s", exc)

    def _reset_defaults(self):
        """恢复所有参数到内置默认值。"""
        for key, _, _, _, vdef, _step, _, _ in self._PARAMS:
            self._spins[key].setValue(vdef)

    def get_aug_params(self) -> dict:
        """返回当前所有增强参数值，供 _TrainWorker 使用。"""
        return {key: spin.value() for key, spin in self._spins.items()}


__all__ = ["_AugParamPanel"]
