#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
类别过滤卡 (ClassFilterCard)

显示 YOLO 模型支持的所有类别，用户通过勾选框控制
哪些类别参与推理（只发送选中的类别 ID 列表给 VideoThread）。
"""
from __future__ import annotations

from PySide6.QtCore    import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QWidget, QCheckBox, QSpacerItem, QSizePolicy, QLineEdit
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


# COCO 80 类默认标签（当模型信息不可用时的后备）
_COCO_NAMES: dict[int, str] = {
    0:"人", 1:"自行车", 2:"汽车", 3:"摩托车", 4:"飞机", 5:"巴士",
    6:"火车", 7:"卡车", 8:"船", 9:"红绿灯", 10:"消防栓",
    11:"停车标牌", 12:"停车计时器", 13:"长凳", 14:"鸟", 15:"猫",
    16:"狗", 17:"马", 18:"羊", 19:"牛", 20:"象",
    21:"熊", 22:"斑马", 23:"长颈鹿", 24:"背包", 25:"雨伞",
    26:"手提包", 27:"领带", 28:"手提箱", 29:"飞盘", 30:"滑雪板",
    31:"单板滑雪", 32:"运动球", 33:"风筝", 34:"棒球棒", 35:"棒球手套",
    36:"滑板", 37:"冲浪板", 38:"网球拍", 39:"瓶子", 40:"酒杯",
    41:"杯子", 42:"叉子", 43:"刀", 44:"匙", 45:"碗",
    46:"香蕉", 47:"苹果", 48:"三明治", 49:"橙子", 50:"椰花椰菜",
    51:"胡萝卜", 52:"热狗", 53:"比萨", 54:"甜甜圈", 55:"蛋糕",
    56:"椅子", 57:"沙发", 58:"盆栽", 59:"床", 60:"餐桌",
    61:"马桶", 62:"电视", 63:"笔记本", 64:"鼠标", 65:"遥控器",
    66:"键盘", 67:"手机", 68:"微波炉", 69:"烤箱", 70:"烤面包机",
    71:"水槽", 72:"冰箱", 73:"书", 74:"时钟", 75:"花瓶",
    76:"剪刀", 77:"泰迪熊", 78:"吹风机", 79:"牙刷",
}


class ClassFilterCard(QFrame):
    """
    类别过滤卡片。

    Signals:
        filter_changed (list[int] | None):
            勾选变化时发出，携带选中的类别 ID 列表；
            若全选则发出 None（不过滤）。
    """

    filter_changed = Signal(object)   # list[int] | None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(160)
        self._checkboxes: dict[int, QCheckBox] = {}
        self._names: dict[int, str]            = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # ── 标题行 ─────────────────────────────────
        title_row = QHBoxLayout()
        lbl = QLabel("类别过滤")
        lbl.setObjectName("CardTitle")
        title_row.addWidget(lbl)
        title_row.addStretch()

        self._filter_chip = QLabel("无类别")
        self._filter_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._filter_chip.setStyleSheet(
            self._chip_style("#64748B", "rgba(31, 41, 55, 0.62)")
        )
        title_row.addWidget(self._filter_chip)

        btn_all  = QPushButton("全选")
        btn_none = QPushButton("清空")
        for btn in (btn_all, btn_none):
            btn.setObjectName("BtnSecondary")
            apply_action_button_metrics(btn, fixed_width=64)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_all.clicked.connect(self._select_all)
        btn_none.clicked.connect(self._select_none)
        title_row.addWidget(btn_all)
        title_row.addWidget(btn_none)
        root.addLayout(title_row)

        # 计数标签
        self._count_label = QLabel("0 / 0 类已选中")
        self._count_label.setStyleSheet("color: #6B7280; font-size: 10px;")
        root.addWidget(self._count_label)

        self._source_label = QLabel("当前类别源：待同步")
        self._source_label.setStyleSheet(
            "color: #4B5563; font-size: 10px; "
            "background: transparent; border: none;"
        )
        root.addWidget(self._source_label)

        self._search_edit = QLineEdit()
        self._search_edit.setObjectName("ClassFilterSearch")
        self._search_edit.setPlaceholderText("\u641c\u7d22\u7c7b\u522b")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setStyleSheet(
            """
            QLineEdit#ClassFilterSearch {
                color: #E5E7EB;
                background: rgba(15, 23, 42, 0.70);
                border: 1px solid rgba(34, 211, 238, 0.22);
                border-radius: 8px;
                padding: 5px 8px;
                font-size: 11px;
            }
            QLineEdit#ClassFilterSearch:focus {
                border-color: rgba(34, 211, 238, 0.55);
            }
            """
        )
        self._search_edit.textChanged.connect(self._apply_search_filter)
        root.addWidget(self._search_edit)

        # ── 可滚动类别列表 ──────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self._scroll_body = QWidget()
        self._scroll_body.setStyleSheet("background: transparent;")
        self._scroll_layout = QVBoxLayout(self._scroll_body)
        self._scroll_layout.setSpacing(2)
        self._scroll_layout.setContentsMargins(0, 0, 4, 0)

        scroll.setWidget(self._scroll_body)
        root.addWidget(scroll, 1)

        # 预填充 COCO 80 类列表（推理后可通过 load_names 实时更新）
        self.load_names(_COCO_NAMES)

    @staticmethod
    def _chip_style(color: str, background: str) -> str:
        return (
            f"color: {color}; background: {background};"
            "border: 1px solid rgba(148, 163, 184, 0.22);"
            "border-radius: 8px; font-size: 10px; font-weight: 800;"
            "padding: 3px 8px;"
        )

    def _set_filter_chip(self, text: str, color: str, background: str) -> None:
        self._filter_chip.setText(text)
        self._filter_chip.setStyleSheet(self._chip_style(color, background))

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    # ── 英文 COCO 类名 → 中文对照表 ─────────────────
    _EN_TO_CN: dict[str, str] = {
        "person": "人", "bicycle": "自行车", "car": "汽车",
        "motorcycle": "摩托车", "airplane": "飞机", "bus": "公共汽车",
        "train": "火车", "truck": "卡车", "boat": "船",
        "traffic light": "红绿灯", "fire hydrant": "消防栓",
        "stop sign": "停车标牌", "parking meter": "停车计时器",
        "bench": "长椅", "bird": "鸟", "cat": "猫", "dog": "狗",
        "horse": "马", "sheep": "羊", "cow": "牛", "elephant": "象",
        "bear": "熊", "zebra": "斑马", "giraffe": "长颈鹿",
        "backpack": "背包", "umbrella": "雨伞", "handbag": "手提包",
        "tie": "领带", "suitcase": "行李箱", "frisbee": "飞盘",
        "skis": "滑雪板", "snowboard": "单板滑雪",
        "sports ball": "运动球", "kite": "风筝",
        "baseball bat": "棒球棒", "baseball glove": "棒球手套",
        "skateboard": "滑板", "surfboard": "冲浪板",
        "tennis racket": "网球拍", "bottle": "瓶子",
        "wine glass": "酒杯", "cup": "杯子", "fork": "叉子",
        "knife": "刀", "spoon": "匙", "bowl": "碗",
        "banana": "香蕉", "apple": "苹果", "sandwich": "三明治",
        "orange": "橙子", "broccoli": "西兰花",
        "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "比萨",
        "donut": "甜甜圈", "cake": "蛋糕",
        "chair": "椅子", "couch": "沙发", "potted plant": "盆栽",
        "bed": "床", "dining table": "餐桌",
        "toilet": "马桶", "tv": "电视", "laptop": "笔记本",
        "mouse": "鼠标", "remote": "遥控器",
        "keyboard": "键盘", "cell phone": "手机",
        "microwave": "微波炉", "oven": "烤箱", "toaster": "烤面包机",
        "sink": "水槽", "refrigerator": "冰箱",
        "book": "书", "clock": "时钟", "vase": "花瓶",
        "scissors": "剪刀", "teddy bear": "泰迪熊",
        "hair drier": "吹风机", "toothbrush": "牙刷",
    }

    def load_names(self, names: dict[int, str]) -> None:
        """
        从模型的 names 字典更新类别列表（可在推理第一帧时调用）。
        英文类名自动查 _EN_TO_CN 转换为中文，无翻译则保留原名。
        """
        # 英文 → 中文转换
        cn_names = {
            cid: self._EN_TO_CN.get(name.lower(),
                  _COCO_NAMES.get(cid, name))
            for cid, name in names.items()
        }
        if cn_names == self._names:
            return
        self._names = cn_names
        source_text = "COCO 默认" if names == _COCO_NAMES else "模型同步"
        self._source_label.setText(f"当前类别源：{source_text}")

        # 清空旧控件
        while self._scroll_layout.count():
            item = self._scroll_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._checkboxes.clear()

        for cid in sorted(cn_names.keys()):
            cb = QCheckBox(f"  {cn_names[cid]}")
            cb.setChecked(True)
            cb.setStyleSheet("color: #D1D5DB; font-size: 11px;")
            cb.stateChanged.connect(self._on_changed)
            self._checkboxes[cid] = cb
            self._scroll_layout.addWidget(cb)

        self._scroll_layout.addStretch()
        self._apply_search_filter(self._search_edit.text())
        self._update_count_label()
        self._emit_filter()

    def selected_ids(self) -> list[int] | None:
        """
        返回当前已勾选的类别 ID 列表；全选时返回 None。
        """
        selected = [cid for cid, cb in self._checkboxes.items() if cb.isChecked()]
        return None if len(selected) == len(self._checkboxes) else selected

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _select_all(self) -> None:
        for cb in self._checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)
        self._update_count_label()
        self._emit_filter()

    def _select_none(self) -> None:
        for cb in self._checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
        self._update_count_label()
        self._emit_filter()

    def _on_changed(self) -> None:
        self._update_count_label()
        self._emit_filter()

    def _apply_search_filter(self, text: str) -> None:
        query = str(text or "").strip().lower()
        for checkbox in self._checkboxes.values():
            checkbox.setVisible(not query or query in checkbox.text().strip().lower())

    def _update_count_label(self) -> None:
        sel  = sum(1 for cb in self._checkboxes.values() if cb.isChecked())
        total = len(self._checkboxes)
        self._count_label.setText(f"{sel} / {total} 类已选中")
        self._update_filter_chip(sel, total)

    def _update_filter_chip(self, selected: int, total: int) -> None:
        if total == 0:
            self._set_filter_chip("无类别", "#64748B", "rgba(31, 41, 55, 0.62)")
        elif selected == total:
            self._set_filter_chip("全部类别", "#39FF14", "rgba(20, 83, 45, 0.28)")
        elif selected == 0:
            self._set_filter_chip("未选择", "#F59E0B", "rgba(120, 53, 15, 0.30)")
        else:
            self._set_filter_chip("已过滤", "#22D3EE", "rgba(8, 145, 178, 0.14)")

    def _emit_filter(self) -> None:
        self.filter_changed.emit(self.selected_ids())
