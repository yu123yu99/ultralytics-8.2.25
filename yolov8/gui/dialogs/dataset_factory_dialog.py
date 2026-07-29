#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集工厂对话框 (DatasetFactoryDialog)

职责：
  1. 自动扫描 scripts/ 目录下所有含 DATASET_META 字典的 .py 脚本
  2. 提供生成器下拉选择、参数配置表单（输出目录/图片数/验证集比例）
  3. 通过后台线程以子进程方式调用脚本，实时捕获 stdout 日志输出
  4. 完成后弹出 Toast 通知，并提示预览图路径
"""
from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock

from PySide6.QtCore    import Qt, Signal, QThread
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QComboBox, QLineEdit, QPushButton, QTextEdit,
    QSpinBox, QDoubleSpinBox, QFileDialog, QCheckBox,
    QSpacerItem, QSizePolicy, QFrame, QScrollArea, QWidget,
    QGridLayout
)

from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    shutdown_thread,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.utils.common.process_utils import terminate_process_tree

logger = logging.getLogger(__name__)

# scripts/ 根目录（相对于项目根，使用 __file__ 定位）
_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


# ─────────────────────────────────────────────────────────────
# 脚本扫描
# ─────────────────────────────────────────────────────────────

def _scan_factory_scripts(scripts_dir: Path) -> list[dict]:
    """
    扫描 scripts/ 目录，提取所有含 DATASET_META 字典的脚本信息。
    返回列表，每项格式：
        { "path": Path, "display_name": str, "description": str }
    """
    results: list[dict] = []
    if not scripts_dir.exists():
        return results

    for py_file in sorted(scripts_dir.glob("*.py")):
        try:
            source = py_file.read_text(encoding="utf-8", errors="ignore")
            tree   = ast.parse(source, filename=str(py_file))
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "DATASET_META" not in targets:
                continue
            # 安全求值常量字典
            try:
                meta = ast.literal_eval(node.value)
                if not isinstance(meta, dict):
                    continue
                results.append({
                    "path":         py_file,
                    "display_name": meta.get("display_name", py_file.stem),
                    "description":  meta.get("description", ""),
                    "classes":      meta.get("classes", []),
                })
            except (ValueError, TypeError):
                pass
            break   # 每个文件只取第一个 DATASET_META

    return results


# ─────────────────────────────────────────────────────────────
# 后台执行线程
# ─────────────────────────────────────────────────────────────

class _FactoryThread(QThread):
    """通过子进程调用生成脚本，实时转发 stdout 到 log_line 信号。"""

    log_line       = Signal(str)
    finished_ok    = Signal(str)   # 发送预览图路径
    error_occurred = Signal(str)
    cancelled      = Signal()

    def __init__(
        self,
        script_path: Path,
        env: dict[str, str],
        *,
        terminate_timeout_seconds: float,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._script = script_path
        self._env    = env
        self._terminate_timeout_seconds = max(0.0, float(terminate_timeout_seconds))
        self._process: subprocess.Popen[str] | None = None
        self._process_lock = Lock()

    def request_stop(self) -> None:
        """请求取消并终止由本线程启动的完整进程树。"""
        self.requestInterruption()
        with self._process_lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            terminate_process_tree(process, self._terminate_timeout_seconds)
        except Exception as exc:
            logger.warning("终止数据集工厂进程失败: %s", exc)

    def run(self) -> None:
        process: subprocess.Popen[str] | None = None
        try:
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return

            proc_env = os.environ.copy()
            proc_env.update(self._env)
            proc_env.setdefault("PYTHONIOENCODING", "utf-8")
            proc_env.setdefault("PYTHONUTF8", "1")

            process = subprocess.Popen(  # noqa: S603 - active Python and selected script
                [sys.executable, str(self._script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=proc_env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with self._process_lock:
                self._process = process

            if self.isInterruptionRequested():
                terminate_process_tree(process, self._terminate_timeout_seconds)

            preview_path = ""
            for line in process.stdout:  # type: ignore[union-attr]
                output_line = line.rstrip()
                self.log_line.emit(output_line)
                if "预览图路径:" in output_line:
                    preview_path = output_line.split("预览图路径:")[-1].strip()

            process.wait()
            if self.isInterruptionRequested():
                self.cancelled.emit()
            elif process.returncode == 0:
                self.finished_ok.emit(preview_path)
            else:
                self.error_occurred.emit(f"脚本退出码 {process.returncode}")
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                logger.exception("工厂线程异常")
                self.error_occurred.emit(str(exc))
        finally:
            if process is not None and process.stdout is not None:
                process.stdout.close()
            with self._process_lock:
                if self._process is process:
                    self._process = None


# ─────────────────────────────────────────────────────────────
# 对话框主体
# ─────────────────────────────────────────────────────────────

class DatasetFactoryDialog(QDialog):
    """数据集工厂对话框：自动扫描生成器脚本并提供完整的参数配置与运行界面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._thread: _FactoryThread | None = None
        self._scripts: list[dict] = _scan_factory_scripts(_SCRIPTS_DIR)

        self.setWindowTitle("🏭 数据集工厂")
        self.setMinimumSize(600, 520)
        self.setModal(True)
        self._build_ui()
        self._populate_combo()

    # ── UI 构建 ───────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        # 标题
        title = QLabel("🏭  数据集工厂")
        title.setObjectName("CardTitleAccent")
        root.addWidget(title)

        desc = QLabel(
            "自动扫描 <code>scripts/</code> 目录下注册的生成器，"
            "配置参数后一键生成 YOLO 格式数据集。"
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedText")
        root.addWidget(desc)

        root.addWidget(self._make_separator())

        # 生成器选择
        gen_row = QHBoxLayout()
        gen_row.addWidget(self._lbl("生成器:"))
        self._combo = QComboBox()
        self._combo.setMinimumWidth(220)
        self._combo.currentIndexChanged.connect(self._on_combo_changed)
        gen_row.addWidget(self._combo, 1)
        root.addLayout(gen_row)

        # 描述标签
        self._desc_lbl = QLabel("")
        self._desc_lbl.setWordWrap(True)
        self._desc_lbl.setObjectName("SecondaryText")
        root.addWidget(self._desc_lbl)

        root.addWidget(self._make_separator())

        # 输出目录
        out_row = QHBoxLayout()
        out_row.addWidget(self._lbl("输出目录:"))
        self._out_edit = QLineEdit()
        self._out_edit.setPlaceholderText("选择或输入输出目录路径…")
        out_row.addWidget(self._out_edit, 1)
        btn_browse = QPushButton("浏览")
        btn_browse.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn_browse, fixed_width=60)
        btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_browse.clicked.connect(self._on_browse)
        out_row.addWidget(btn_browse)
        root.addLayout(out_row)

        # 图片数 + 验证集比例
        param_row = QHBoxLayout()
        param_row.addWidget(self._lbl("图片总数:"))
        self._num_spin = QSpinBox()
        self._num_spin.setRange(10, 100_000)
        self._num_spin.setValue(500)
        self._num_spin.setSingleStep(100)
        self._num_spin.setFixedWidth(90)
        param_row.addWidget(self._num_spin)
        param_row.addSpacing(20)
        param_row.addWidget(self._lbl("验证集比例:"))
        self._val_spin = QDoubleSpinBox()
        self._val_spin.setRange(0.05, 0.5)
        self._val_spin.setValue(0.2)
        self._val_spin.setSingleStep(0.05)
        self._val_spin.setDecimals(2)
        self._val_spin.setFixedWidth(70)
        param_row.addWidget(self._val_spin)
        param_row.addStretch()
        root.addLayout(param_row)

        # 真实背景目录（可选）
        bg_row = QHBoxLayout()
        bg_lbl = self._lbl("背景目录:")
        bg_row.addWidget(bg_lbl)
        self._bg_edit = QLineEdit()
        self._bg_edit.setPlaceholderText("（可选）选择含真实背景图片的文件夹，为空则使用纯色背景…")
        bg_row.addWidget(self._bg_edit, 1)
        btn_bg = QPushButton("浏览")
        btn_bg.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn_bg, fixed_width=60)
        btn_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_bg.clicked.connect(self._on_browse_bg)
        bg_row.addWidget(btn_bg)
        root.addLayout(bg_row)

        root.addWidget(self._make_separator())

        # ── 类别选择区域 ──
        cls_hdr = QHBoxLayout()
        cls_lbl = QLabel("🏷️  类别选择")
        cls_lbl.setObjectName("SecondaryText")
        cls_hdr.addWidget(cls_lbl)
        cls_hdr.addStretch()

        btn_all = QPushButton("全选")
        btn_all.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn_all, fixed_width=64)
        btn_all.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_all.clicked.connect(self._on_select_all)
        cls_hdr.addWidget(btn_all)

        btn_none = QPushButton("全不选")
        btn_none.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn_none, fixed_width=76)
        btn_none.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_none.clicked.connect(self._on_select_none)
        cls_hdr.addWidget(btn_none)
        root.addLayout(cls_hdr)

        # 可滚动复选框容器
        self._cls_scroll = QScrollArea()
        self._cls_scroll.setWidgetResizable(True)
        self._cls_scroll.setFixedHeight(110)
        self._cls_scroll.setObjectName("FactoryScrollArea")
        self._cls_inner = QWidget()
        self._cls_inner.setObjectName("FactoryScrollContent")
        self._cls_grid  = QGridLayout(self._cls_inner)
        self._cls_grid.setContentsMargins(6, 4, 6, 4)
        self._cls_grid.setSpacing(4)
        self._cls_scroll.setWidget(self._cls_inner)
        self._cls_checks: list[QCheckBox] = []
        root.addWidget(self._cls_scroll)

        root.addWidget(self._make_separator())
        log_lbl = QLabel("📋 实时日志")
        log_lbl.setObjectName("SecondaryText")
        root.addWidget(log_lbl)

        self._log = QTextEdit()
        self._log.setObjectName("LogTextEdit")
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("点击「开始生成」后日志将在此实时显示…")
        self._log.setMinimumHeight(160)
        root.addWidget(self._log, 1)

        # 按钮行
        btn_row = QHBoxLayout()
        btn_row.addSpacerItem(
            QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))

        self._btn_close = QPushButton("关闭")
        self._btn_close.setObjectName("BtnSecondary")
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self._btn_close)

        self._btn_cancel = QPushButton("取消生成")
        self._btn_cancel.setObjectName("BtnWarning")
        self._btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel)
        apply_action_button_metrics(self._btn_cancel)
        btn_row.addWidget(self._btn_cancel)

        self._btn_start = QPushButton("🚀  开始生成")
        self._btn_start.setObjectName("BtnPrimary")
        self._btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_start.clicked.connect(self._on_start)
        btn_row.addWidget(self._btn_start)

        root.addLayout(btn_row)

    # ── 填充下拉 ──────────────────────────────────────────────

    def _populate_combo(self) -> None:
        self._combo.clear()
        if not self._scripts:
            self._combo.addItem("（未找到任何生成器脚本）")
            self._btn_start.setEnabled(False)
            return

        for info in self._scripts:
            self._combo.addItem(info["display_name"])

        self._on_combo_changed(0)

    def _on_combo_changed(self, index: int) -> None:
        if 0 <= index < len(self._scripts):
            desc  = self._scripts[index]["description"]
            sname = self._scripts[index]["path"].name
            self._desc_lbl.setText(f"脚本: {sname}　　{desc}")
            # 自动填充默认输出目录
            default_out = str(
                Path("datasets") / self._scripts[index]["path"].stem.replace("generate_", "")
            )
            if not self._out_edit.text():
                self._out_edit.setText(default_out)
            # 刷新类别复选框
            self._refresh_class_checkboxes(self._scripts[index].get("classes", []))

    # ── 槽函数 ────────────────────────────────────────────────

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输出目录",
                                                   self._out_edit.text())
        if folder:
            self._out_edit.setText(folder)

    def _on_browse_bg(self) -> None:
        """浏览选择真实背景图片目录（可选）。"""
        folder = QFileDialog.getExistingDirectory(
            self, "选择含真实背景图片的文件夹（jpg/png）")
        if folder:
            self._bg_edit.setText(folder)

    def _on_start(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        idx = self._combo.currentIndex()
        if idx < 0 or idx >= len(self._scripts):
            return

        out_dir = self._out_edit.text().strip()
        if not out_dir:
            self._log_line("⚠️ 请先填写输出目录")
            return

        self._log.clear()
        self._log_line(f"🔧 生成器: {self._scripts[idx]['display_name']}")
        self._log_line(f"📂 输出目录: {out_dir}")
        self._log_line(f"🖼️  图片数: {self._num_spin.value()}　验证集比例: {self._val_spin.value()}")

        # 收集已选中的类别
        checked = [cb.text() for cb in self._cls_checks if cb.isChecked()]
        if self._cls_checks and not checked:
            self._log_line("⚠️ 未选中任何类别，请至少勾选一个")
            return
        if checked:
            self._log_line(f"🏷️  已选类别({len(checked)}): {', '.join(checked[:8])}{'…' if len(checked)>8 else ''}")

        self._log_line("─" * 50)

        env = {
            "FACTORY_OUTPUT_DIR":  out_dir,
            "FACTORY_NUM_IMAGES":  str(self._num_spin.value()),
            "FACTORY_VAL_RATIO":   str(self._val_spin.value()),
        }
        # 只有有限制时才传递（全选等于不传）
        all_classes = self._scripts[idx].get("classes", [])
        if checked and set(checked) != set(all_classes):
            env["FACTORY_SELECTED_CLASSES"] = ",".join(checked)
        # 真实背景目录（可选）
        bg_dir = self._bg_edit.text().strip()
        if bg_dir:
            env["FACTORY_BG_DIR"] = bg_dir
            self._log_line(f"🌄  背景目录: {bg_dir}")

        self._thread = _FactoryThread(
            self._scripts[idx]["path"],
            env,
            terminate_timeout_seconds=(
                get_gui_int_default(
                    "dataset_factory_dialog.process_terminate_timeout_ms"
                )
                / 1000.0
            ),
            parent=self,
        )
        self._thread.log_line.connect(self._log_line)
        self._thread.finished_ok.connect(self._on_done)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.cancelled.connect(self._on_cancelled)
        self._thread.finished.connect(self._on_thread_finished)
        self._set_running_state(True)
        self._thread.start()

    def _on_cancel(self) -> None:
        thread = self._thread
        if thread is None or not thread.isRunning():
            return
        self._btn_cancel.setEnabled(False)
        self._log_line("⏳ 正在取消并回收生成进程…")
        thread.request_stop()

    def _on_done(self, preview_path: str) -> None:
        self._log_line("─" * 50)
        self._log_line("✅  生成成功！")
        if preview_path:
            self._log_line(f"🖼️  预览图目录: {preview_path}")

        try:
            from yolov8.gui.widgets.toast_notification import ToastNotification
            ToastNotification.show_message("数据集生成完成！", level="OK")
        except Exception as exc:
            logger.warning("Failed to show dataset factory completion notification: %s", exc)

    def _on_error(self, msg: str) -> None:
        self._log_line(f"❌ 生成失败: {msg}")
        try:
            from yolov8.gui.widgets.toast_notification import ToastNotification
            ToastNotification.show_message(f"生成失败: {msg[:50]}", level="ERROR")
        except Exception as exc:
            logger.warning("Failed to show dataset factory error notification: %s", exc)

    def _on_cancelled(self) -> None:
        self._log_line("已取消数据集生成，后台进程已停止。")

    def _on_thread_finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self._btn_start.setEnabled(not running and bool(self._scripts))
        self._btn_start.setText("⏳  生成中…" if running else "🚀  开始生成")
        self._btn_cancel.setEnabled(running)
        self._btn_close.setEnabled(True)

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "dataset_factory_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self._thread is thread:
            self._thread = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._log_line("生成进程仍在停止，请稍后再次关闭。")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._log_line("生成进程仍在停止，请稍后再次关闭。")
            event.ignore()
            return
        super().closeEvent(event)

    # ── 工具函数 ──────────────────────────────────────────────

    def _log_line(self, text: str, color: str | None = None) -> None:
        append_plain_text(self._log, text)

    @staticmethod
    def _lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("SecondaryText")
        lbl.setFixedWidth(72)
        return lbl

    @staticmethod
    def _make_separator() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setObjectName("SeparatorLine")
        return line

    def _refresh_class_checkboxes(self, classes: list[str]) -> None:
        """
        切换生成器时动态重建类别复选框网格。
        - 若脚本未提供 classes 列表，显示提示文字。
        - 复选框按每行 4 列排列。
        """
        # 清除旧复选框
        self._cls_checks.clear()
        while self._cls_grid.count():
            item = self._cls_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not classes:
            lbl = QLabel("（此生成器未声明类别列表，将生成全部默认类别）")
            lbl.setObjectName("MutedText")
            self._cls_grid.addWidget(lbl, 0, 0, 1, 4)
            return

        cols = 4
        for idx, cls_name in enumerate(classes):
            cb = QCheckBox(cls_name)
            cb.setChecked(True)
            row, col = divmod(idx, cols)
            self._cls_grid.addWidget(cb, row, col)
            self._cls_checks.append(cb)

    def _on_select_all(self) -> None:
        """全选所有类别复选框。"""
        for cb in self._cls_checks:
            cb.setChecked(True)

    def _on_select_none(self) -> None:
        """取消勾选所有类别复选框。"""
        for cb in self._cls_checks:
            cb.setChecked(False)
