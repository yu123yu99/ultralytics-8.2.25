"""OPC-UA tab for industrial safety."""

from __future__ import annotations

from yolov8.core.protocol_runtime_config import cfg_get, float_or_default, load_runtime_config
from yolov8.gui.widgets.industrial_safety_common import *  # noqa: F403

class _OPCUATab(QWidget):
    """OPC-UA 工业协议客户端界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._client = None
        self._setup_ui()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── 连接配置 ─────────────────────────────────────────────────────────
        conn_box = QGroupBox("OPC-UA 服务端连接配置")
        conn_box.setStyleSheet(_group_style())
        ch = QHBoxLayout(conn_box)
        ch.setSpacing(8)

        cfg = load_runtime_config()
        self._opc_endpoint = QLineEdit(str(cfg_get(cfg, "opcua.endpoint", "") or ""))
        _apply_input(self._opc_endpoint)
        self._opc_namespace = QLineEdit(str(cfg_get(cfg, "opcua.namespace", "") or ""))
        _apply_input(self._opc_namespace)
        self._opc_timeout = QDoubleSpinBox()
        self._opc_timeout.setRange(1, 60)
        self._opc_timeout.setValue(float_or_default(cfg_get(cfg, "opcua.timeout_sec", 1), 1.0))
        _apply_input(self._opc_timeout)
        self._opc_user = QLineEdit(); self._opc_user.setPlaceholderText("用户名（可选）")
        _apply_input(self._opc_user)
        self._opc_pass = QLineEdit(); self._opc_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self._opc_pass.setPlaceholderText("密码（可选）")
        _apply_input(self._opc_pass)

        for lbl, w in [("端点:", self._opc_endpoint), ("命名空间:", self._opc_namespace),
                        ("超时(s):", self._opc_timeout),
                        ("用户名:", self._opc_user), ("密码:", self._opc_pass)]:
            ch.addWidget(QLabel(lbl))
            ch.addWidget(w)

        self._opc_status_lbl = QLabel("未连接")
        self._opc_status_lbl.setStyleSheet(f"color: {_ERROR}; font-size: 11px; font-weight: 600;")
        connect_btn    = _btn("连接",   _SUCCESS)
        disconnect_btn = _btn("断开",   _ERROR)
        reconnect_cb   = QCheckBox("自动重连")
        reconnect_cb.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 11px;")
        connect_btn.clicked.connect(self._on_connect)
        disconnect_btn.clicked.connect(self._on_disconnect)
        ch.addWidget(connect_btn); ch.addWidget(disconnect_btn)
        ch.addWidget(reconnect_cb)
        ch.addWidget(self._opc_status_lbl)
        ch.addStretch()
        root.addWidget(conn_box)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")

        # ── 读写节点面板 ─────────────────────────────────────────────────────
        rw_box = QGroupBox("节点读写操作")
        rw_box.setStyleSheet(_group_style())
        rl = QVBoxLayout(rw_box)
        rf = QFormLayout(); rf.setSpacing(8)

        self._opc_node_id = QLineEdit("ns=2;i=1001")
        self._opc_node_id.setPlaceholderText("如 ns=2;i=1001 或 ns=2;s=Temperature")
        _apply_input(self._opc_node_id)
        self._opc_write_val = QLineEdit("0")
        _apply_input(self._opc_write_val)
        self._opc_period = QSpinBox()
        self._opc_period.setRange(100, 60000); self._opc_period.setValue(500)
        self._opc_period.setSuffix(" ms")
        _apply_input(self._opc_period)

        rf.addRow("节点 ID:", self._opc_node_id)
        rf.addRow("写入值:", self._opc_write_val)
        rf.addRow("订阅周期:", self._opc_period)
        rl.addLayout(rf)

        btn_row = QHBoxLayout()
        read_btn  = _btn("读取节点", _CYAN)
        write_btn = _btn("写入节点", _WARN)
        sub_btn   = _btn("订阅变更", _ORANGE)
        read_btn.clicked.connect(self._on_read)
        write_btn.clicked.connect(self._on_write)
        sub_btn.clicked.connect(self._on_subscribe)
        for b in [read_btn, write_btn, sub_btn]:
            btn_row.addWidget(b)
        btn_row.addStretch()
        rl.addLayout(btn_row)

        self._opc_result_lbl = QLabel("节点值: --")
        self._opc_result_lbl.setStyleSheet(
            f"color: {_CYAN}; font-size: 18px; font-weight: 700; padding: 8px;"
        )
        rl.addWidget(self._opc_result_lbl)
        splitter.addWidget(rw_box)

        # ── 事件日志 ─────────────────────────────────────────────────────────
        log_box = QGroupBox("OPC-UA 操作日志")
        log_box.setStyleSheet(_group_style())
        ll = QVBoxLayout(log_box)
        self._opc_log = QTextEdit(); self._opc_log.setReadOnly(True)
        self._opc_log.setStyleSheet(_log_style())
        clear_btn = _btn("清空", _TEXT_DIM)
        clear_btn.clicked.connect(self._opc_log.clear)
        ll.addWidget(self._opc_log, 1); ll.addWidget(clear_btn)
        splitter.addWidget(log_box)

        splitter.setSizes([500, 540])
        root.addWidget(splitter, 1)

    def _on_connect(self):
        try:
            from yolov8.core.protocols.opcua_client import OPCUAClient, OPCUAConfig
            cfg = OPCUAConfig(
                endpoint=self._opc_endpoint.text().strip(),
                namespace=self._opc_namespace.text().strip(),
                timeout_sec=self._opc_timeout.value(),
                username=self._opc_user.text().strip() or None,
                password=self._opc_pass.text().strip() or None,
            )
            self._client = OPCUAClient(endpoint=cfg.endpoint)
            self._client._config = cfg
            ok = self._client.connect()
            if ok:
                self._opc_status_lbl.setText("已连接")
                self._opc_status_lbl.setStyleSheet(f"color: {_SUCCESS}; font-size: 11px; font-weight: 600;")
                self._opc_log.append(f"[{_ts()}] [OK] 已连接: {cfg.endpoint}")
            else:
                self._opc_log.append(f"[{_ts()}] [ERROR] 连接失败（检查端点地址和 asyncua 安装）")
        except Exception as e:
            self._opc_log.append(f"[{_ts()}] [ERROR] 异常: {e}")

    def _on_disconnect(self):
        if self._client:
            self._client.disconnect()
            self._client = None
        self._opc_status_lbl.setText("已断开")
        self._opc_status_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        self._opc_log.append(f"[{_ts()}] 已断开连接")

    def _on_read(self):
        if not self._client:
            self._opc_log.append(f"[{_ts()}] [ERROR] 请先连接 OPC-UA 服务端"); return
        node_id = self._opc_node_id.text().strip()
        val = self._client.read_node(node_id)
        self._opc_result_lbl.setText(f"节点 {node_id} = {val}")
        self._opc_log.append(f"[{_ts()}] 读取 {node_id} = {val}")

    def _on_write(self):
        if not self._client:
            self._opc_log.append(f"[{_ts()}] [ERROR] 请先连接 OPC-UA 服务端"); return
        node_id = self._opc_node_id.text().strip()
        raw = self._opc_write_val.text().strip()
        try:
            val = int(raw) if raw.isdigit() else float(raw)
        except Exception:
            val = raw
        ok = self._client.write_node(node_id, val)
        status = "[OK]" if ok else "[ERROR]"
        self._opc_log.append(f"[{_ts()}] {status} 写入 {node_id} = {val}")

    def _on_subscribe(self):
        if not self._client:
            self._opc_log.append(f"[{_ts()}] [ERROR] 请先连接 OPC-UA 服务端"); return
        node_id = self._opc_node_id.text().strip()

        def on_change(val):
            from PySide6.QtCore import QMetaObject, Qt, Q_ARG
            msg = f"[{_ts()}] [EVENT] 订阅回调 {node_id} -> {val}"
            QMetaObject.invokeMethod(
                self._opc_log, "append",
                Qt.ConnectionType.QueuedConnection,
                Q_ARG(str, msg),
            )

        ok = self._client.subscribe(node_id, on_change, self._opc_period.value())
        status = "[OK] 已订阅" if ok else "[ERROR] 订阅失败"
        self._opc_log.append(f"[{_ts()}] {status}: {node_id}")


__all__ = ['_OPCUATab']
