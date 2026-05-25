#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集群管理控制中心 (ClusterPage)

GUI 包装:
  - cluster_discovery_engine.py  (ClusterDiscoveryEngine / ClusterDiscoveryThread)
  - cluster_task_engine.py       (ClusterMasterClient / ClusterWorkerServer / TaskSpec)
  - cluster_security_manager     (密钥 / IP 白名单 / 安全等级 / 审计日志)

布局 (3 标签页):
  [节点总览]  实时节点列表 + 负载仪表 + 任务分发
  [从机模式]  本机作为 Worker 节点启动 / 停止
  [集群安全]  通信密钥 / IP 白名单 / 最近访问审计日志
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLineEdit,
    QTableWidgetItem,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.cluster_page_helpers import (
    _DiscoveryQThread,
    _SendTaskThread,
    _WorkerThread,
)
from yolov8.gui.widgets.cluster_page_sections import (
    install_cluster_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


# ─── 主页面 ────────────────────────────────────────────────────────
class ClusterPage(QWidget):
    """集群管理控制中心页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._disc_thread: Optional[_DiscoveryQThread] = None
        self._task_thread: Optional[_SendTaskThread] = None
        self._worker_thread: Optional[_WorkerThread] = None
        self._nodes_cache: dict = {}
        self._build_ui()

    # ── 节点探测槽 ─────────────────────────────────────────────────
    def _on_toggle_discovery(self) -> None:
        if self._disc_thread and self._disc_thread.isRunning():
            self._disc_thread.stop()
            self._disc_thread = None
            self._btn_start_disc.setText("启动集群探测")
            self._disc_status_lbl.setText("状态: 已停止")
            ToastNotification.show_message("集群探测已停止", level="INFO")
        else:
            self._disc_thread = _DiscoveryQThread(parent=self)
            self._disc_thread.nodes_updated.connect(self._on_nodes_updated)
            self._disc_thread.start()
            self._btn_start_disc.setText("停止探测")
            self._disc_status_lbl.setText("状态: 探测中…")
            ToastNotification.show_message("集群探测已启动（UDP 广播 57421）", level="INFO")

    def _on_nodes_updated(self, nodes: dict) -> None:
        self._nodes_cache = nodes
        self._node_table.setRowCount(0)
        for data in nodes.values():
            row = self._node_table.rowCount()
            self._node_table.insertRow(row)
            vals = [
                data.get("hostname", "?"),
                data.get("ip", "?"),
                data.get("platform", "?"),
                data.get("status", "?"),
                f"{data.get('cpu_pct', 0):.1f}",
                f"{data.get('mem_pct', 0):.1f}",
                f"{data.get('gpu_pct', 0):.1f}",
                f"{data.get('gpu_temp', 0):.0f}°C",
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                if c == 3 and v == "ONLINE":
                    item.setForeground(Qt.GlobalColor.green)
                elif c == 3 and v == "OFFLINE":
                    item.setForeground(Qt.GlobalColor.red)
                self._node_table.setItem(row, c, item)
        self._disc_status_lbl.setText(
            f"状态: 探测中  |  发现节点: {len(nodes)}")

    def _on_node_double_click(self, row: int, _col: int) -> None:
        ip_item = self._node_table.item(row, 1)
        if ip_item:
            self._target_ip_edit.setText(ip_item.text())

    # ── 任务分发槽 ─────────────────────────────────────────────────
    def _on_ping(self) -> None:
        ip = self._target_ip_edit.text().strip()
        if not ip:
            ToastNotification.show_message("请输入目标 IP", level="WARN"); return
        self._task_log.append(f"[连通性测试] 正在 Ping {ip} …")
        try:
            from yolov8.core.cluster_task_engine import ClusterMasterClient
            st = ClusterMasterClient.ping(ip)
            color = "#10B981" if st == "ok" else "#EF4444"
            self._task_log.append(
                f'<span style="color:{color}">[连通性测试] {ip} → {st}</span>')
        except Exception as exc:
            self._task_log.append(f"[错误] {exc}")

    def _on_send_task(self) -> None:
        if self._task_thread and self._task_thread.isRunning():
            ToastNotification.show_message("任务仍在运行中", level="WARN"); return
        ip  = self._target_ip_edit.text().strip()
        src = self._src_edit.text().strip()
        if not ip or not src:
            ToastNotification.show_message("请填写目标 IP 和视频源", level="WARN"); return
        try:
            model_path = self._config.get_model_path("yolov8/weights/yolov8n.pt")
        except Exception:
            model_path = "yolov8/weights/yolov8n.pt"

        spec = {
            "task_id":    f"task-{uuid.uuid4().hex[:8]}",
            "source":     src,
            "model_path": model_path,
            "conf":       self._conf_spin.value(),
            "imgsz":      640,
            "device":     "cpu",
        }
        self._task_thread = _SendTaskThread(ip, spec, parent=self)
        self._task_thread.log_line.connect(self._task_log.append)
        self._task_thread.finished_ok.connect(
            lambda: ToastNotification.show_message("任务发送成功", level="OK"))
        self._task_thread.start()
        ToastNotification.show_message(f"正在向 {ip} 发送任务…", level="INFO")

    def _on_stop_task(self) -> None:
        ip = self._target_ip_edit.text().strip()
        if not ip:
            ToastNotification.show_message("请输入目标 IP", level="WARN"); return
        try:
            from yolov8.core.cluster_task_engine import ClusterMasterClient
            ClusterMasterClient.stop_task(ip)
            self._task_log.append(f"[Master] 已向 {ip} 发送停止指令")
        except Exception as exc:
            self._task_log.append(f"[错误] {exc}")

    # ── Worker 槽 ──────────────────────────────────────────────────
    def _on_toggle_worker(self) -> None:
        if self._worker_thread and self._worker_thread.isRunning():
            self._worker_thread.stop_server()
            self._worker_thread = None
            self._btn_worker_start.setText("启动从机服务")
            ToastNotification.show_message("从机服务已停止", level="INFO")
        else:
            self._worker_thread = _WorkerThread(parent=self)
            self._worker_thread.log_line.connect(self._worker_log.append)
            self._worker_thread.start()
            self._btn_worker_start.setText("停止从机服务")
            ToastNotification.show_message("从机服务已启动", level="INFO")

    # ── 安全配置槽 ─────────────────────────────────────────────────
    def _on_load_security_config(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            mode = csm.get_mode()
            self._mode_combo.setCurrentIndex(0 if mode == "standard" else 1)
            self._on_load_whitelist()
        except Exception as exc:
            logger.debug("加载安全配置失败: %s", exc)

    def _on_load_key(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            key = csm.get_key() or ""
            self._key_edit.setText(key)
            ToastNotification.show_message("已从数据库加载密钥", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"加载密钥失败: {exc}", level="ERROR")

    def _on_gen_key(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            key = csm.generate_new_key()
            self._key_edit.setText(key)
            ToastNotification.show_message("新密钥已生成并保存", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"生成密钥失败: {exc}", level="ERROR")

    def _on_export_token(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            token = csm.export_worker_config()
            self._token_edit.setText(token)
            ToastNotification.show_message("配对令牌已生成，请复制给从机", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"导出令牌失败: {exc}", level="ERROR")

    def _on_import_token(self) -> None:
        token = self._token_edit.text().strip()
        if not token:
            ToastNotification.show_message("请先粘贴令牌", level="WARN"); return
        try:
            from yolov8.utils.cluster_security_manager import ClusterSecurityManager
            cfg = ClusterSecurityManager.import_worker_config(token)
            if cfg is None:
                ToastNotification.show_message("令牌格式无效", level="ERROR"); return
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            csm.set_key(cfg.get("key", ""))
            csm.set_mode(cfg.get("mode", "standard"))
            self._key_edit.setText(cfg.get("key", ""))
            self._mode_combo.setCurrentIndex(0 if cfg.get("mode") == "standard" else 1)
            ToastNotification.show_message(
                f"已从令牌导入配置  主节点: {cfg.get('master_ip','')}",
                level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"导入失败: {exc}", level="ERROR")

    def _on_save_mode(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            mode = "strict" if self._mode_combo.currentIndex() == 1 else "standard"
            csm.set_mode(mode)
            ToastNotification.show_message(f"安全等级已设置: {mode}", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"保存失败: {exc}", level="ERROR")

    def _on_add_ip(self) -> None:
        ip = self._wl_edit.text().strip()
        if not ip:
            return
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            csm.add_ip(ip)
            self._on_load_whitelist()
            self._wl_edit.clear()
            ToastNotification.show_message(f"已添加 {ip} 到白名单", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"添加失败: {exc}", level="ERROR")

    def _on_remove_ip(self) -> None:
        ip = self._wl_edit.text().strip()
        if not ip:
            return
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            csm.remove_ip(ip)
            self._on_load_whitelist()
            ToastNotification.show_message(f"已从白名单移除 {ip}", level="OK")
        except Exception as exc:
            ToastNotification.show_message(f"移除失败: {exc}", level="ERROR")

    def _on_load_whitelist(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            wl = csm.get_whitelist()
            self._wl_list.setPlainText("\n".join(wl) if wl else "（白名单为空）")
        except Exception as _e:
            logger.debug("加载集群白名单失败: %s", _e)

    def _on_refresh_audit(self) -> None:
        try:
            from yolov8.utils.cluster_security_manager import cluster_security_manager as csm
            logs = csm.get_recent_logs(50)
            self._audit_table.setRowCount(0)
            for entry in logs:
                row = self._audit_table.rowCount()
                self._audit_table.insertRow(row)
                vals = [
                    str(entry.get("time", "")),
                    str(entry.get("ip", "")),
                    str(entry.get("status", "")),
                    str(entry.get("detail", "")),
                ]
                for c, v in enumerate(vals):
                    item = QTableWidgetItem(v)
                    if c == 2 and v == "BLOCKED":
                        item.setForeground(Qt.GlobalColor.red)
                    elif c == 2 and v == "ALLOWED":
                        item.setForeground(Qt.GlobalColor.green)
                    self._audit_table.setItem(row, c, item)
            count = self._audit_table.rowCount()
            ToastNotification.show_message(f"已加载 {count} 条审计记录", level="INFO")
        except Exception as exc:
            ToastNotification.show_message(f"加载审计日志失败: {exc}", level="ERROR")


install_cluster_page_sections(ClusterPage)
