"""Model encryption tab for industrial safety."""

from __future__ import annotations

from yolov8.gui.widgets.industrial_safety_common import *  # noqa: F403

class _ModelEncryptionTab(QWidget):
    """模型资产 AES-256-GCM 加密界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── 机器指纹卡片 ──────────────────────────────────────────────────────
        fp_box = QGroupBox("机器硬件指纹")
        fp_box.setStyleSheet(_group_style())
        fh = QHBoxLayout(fp_box)
        self._fp_lbl = QLineEdit("（点击右侧按钮生成）")
        self._fp_lbl.setReadOnly(True)
        _apply_input(self._fp_lbl)
        fp_btn = _btn("生成指纹", _CYAN)
        fp_btn.clicked.connect(self._on_gen_fingerprint)
        fh.addWidget(QLabel("SHA-256 指纹:"))
        fh.addWidget(self._fp_lbl, 1)
        fh.addWidget(fp_btn)
        root.addWidget(fp_box)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")

        # ── 加密面板 ──────────────────────────────────────────────────────────
        enc_box = QGroupBox("模型加密")
        enc_box.setStyleSheet(_group_style())
        el = QVBoxLayout(enc_box)
        ef = QFormLayout()
        ef.setSpacing(8)

        self._enc_src = _path_input("选择 .pt / .onnx 模型文件")
        self._enc_dst = _path_input("输出 .enc 加密文件路径")
        self._enc_pass= QLineEdit()
        self._enc_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self._enc_pass.setPlaceholderText("密码短语（建议 ≥ 16 位，含大小写+数字+符号）")
        _apply_input(self._enc_pass)
        self._bind_machine_cb = QCheckBox("绑定机器指纹（防密钥跨机复制）")
        self._bind_machine_cb.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 11px;")

        self._enc_src_btn = _btn("浏览", _TEXT_MUTED)
        self._enc_src_btn.clicked.connect(lambda: self._browse(self._enc_src, "model"))
        self._enc_dst_btn = _btn("浏览", _TEXT_MUTED)
        self._enc_dst_btn.clicked.connect(lambda: self._browse(self._enc_dst, "enc"))

        src_row = QHBoxLayout(); src_row.addWidget(self._enc_src, 1); src_row.addWidget(self._enc_src_btn)
        dst_row = QHBoxLayout(); dst_row.addWidget(self._enc_dst, 1); dst_row.addWidget(self._enc_dst_btn)

        src_wrap = QWidget(); src_wrap.setLayout(src_row)
        dst_wrap = QWidget(); dst_wrap.setLayout(dst_row)
        ef.addRow("源模型:", src_wrap)
        ef.addRow("输出路径:", dst_wrap)
        ef.addRow("密码短语:", self._enc_pass)
        ef.addRow("", self._bind_machine_cb)
        el.addLayout(ef)

        enc_btn = _btn("立即加密", _WARN)
        enc_btn.clicked.connect(self._on_encrypt)
        el.addWidget(enc_btn)

        self._enc_log = QTextEdit(); self._enc_log.setReadOnly(True)
        self._enc_log.setStyleSheet(_log_style()); self._enc_log.setFixedHeight(120)
        el.addWidget(self._enc_log)
        splitter.addWidget(enc_box)

        # ── 解密/加载面板 ─────────────────────────────────────────────────────
        dec_box = QGroupBox("模型解密 / 内存加载测试")
        dec_box.setStyleSheet(_group_style())
        dl = QVBoxLayout(dec_box)
        df = QFormLayout()
        df.setSpacing(8)

        self._dec_src = _path_input("选择 .enc 加密文件")
        self._dec_dst = _path_input("（可选）输出明文路径")
        self._dec_pass= QLineEdit()
        self._dec_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self._dec_pass.setPlaceholderText("密码短语（与加密时相同）")
        _apply_input(self._dec_pass)
        self._bind_dec_cb = QCheckBox("验证机器指纹")
        self._bind_dec_cb.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 11px;")
        self._backend_sel = QComboBox()
        self._backend_sel.addItems(["Ultralytics（推荐）", "PyTorch", "ONNX Runtime"])
        _apply_input(self._backend_sel)

        self._dec_src_btn = _btn("浏览", _TEXT_MUTED)
        self._dec_src_btn.clicked.connect(lambda: self._browse(self._dec_src, "enc_r"))
        self._dec_dst_btn = _btn("浏览", _TEXT_MUTED)
        self._dec_dst_btn.clicked.connect(lambda: self._browse(self._dec_dst, "model_save"))

        dec_src_row = QHBoxLayout(); dec_src_row.addWidget(self._dec_src, 1); dec_src_row.addWidget(self._dec_src_btn)
        dec_dst_row = QHBoxLayout(); dec_dst_row.addWidget(self._dec_dst, 1); dec_dst_row.addWidget(self._dec_dst_btn)

        src_wrap2 = QWidget(); src_wrap2.setLayout(dec_src_row)
        dst_wrap2 = QWidget(); dst_wrap2.setLayout(dec_dst_row)
        df.addRow("加密文件:", src_wrap2)
        df.addRow("明文输出:", dst_wrap2)
        df.addRow("密码短语:", self._dec_pass)
        df.addRow("后端:", self._backend_sel)
        df.addRow("", self._bind_dec_cb)
        dl.addLayout(df)

        dec_row = QHBoxLayout()
        mem_load_btn = _btn("内存加载测试", _SUCCESS)
        mem_load_btn.setToolTip("在内存中直接解密并加载，不写入磁盘")
        mem_load_btn.clicked.connect(self._on_mem_load)
        to_file_btn  = _btn("解密到文件",   _ORANGE)
        to_file_btn.clicked.connect(self._on_decrypt_to_file)
        dec_row.addWidget(mem_load_btn); dec_row.addWidget(to_file_btn); dec_row.addStretch()
        dl.addLayout(dec_row)

        self._dec_log = QTextEdit(); self._dec_log.setReadOnly(True)
        self._dec_log.setStyleSheet(_log_style()); self._dec_log.setFixedHeight(120)
        dl.addWidget(self._dec_log)
        splitter.addWidget(dec_box)

        splitter.setSizes([520, 520])
        root.addWidget(splitter, 1)

    def _on_gen_fingerprint(self):
        try:
            from yolov8.deployment.model_encryption import ModelEncryption
            fp = ModelEncryption.get_machine_fingerprint()
            self._fp_lbl.setText(fp)
        except Exception as e:
            self._fp_lbl.setText(f"错误: {e}")

    def _on_encrypt(self):
        src  = self._enc_src.text().strip()
        dst  = self._enc_dst.text().strip()
        pwd  = self._enc_pass.text().strip()
        bind = self._bind_machine_cb.isChecked()
        if not src or not dst or not pwd:
            self._enc_log.append("[ERROR] 请填写源模型路径、输出路径和密码短语")
            return
        try:
            from yolov8.deployment.model_encryption import ModelEncryption
            self._enc_log.append(f"[RUN] 加密中... {src}")
            enc = ModelEncryption(passphrase=pwd, bind_machine=bind)
            result = enc.encrypt_file(src, dst)
            self._enc_log.append(f"[OK] 加密完成: {result}")
        except Exception as e:
            self._enc_log.append(f"[ERROR] 加密失败: {e}")

    def _on_mem_load(self):
        src  = self._dec_src.text().strip()
        pwd  = self._dec_pass.text().strip()
        bind = self._bind_dec_cb.isChecked()
        backend_map = {0: "ultralytics", 1: "torch", 2: "onnx"}
        backend = backend_map.get(self._backend_sel.currentIndex(), "ultralytics")
        if not src or not pwd:
            self._dec_log.append("[ERROR] 请填写加密文件路径和密码短语"); return
        try:
            from yolov8.deployment.model_encryption import load_encrypted_model
            self._dec_log.append(f"[RUN] 内存加载中... backend={backend}")
            t0 = time.time()
            _ = load_encrypted_model(src, pwd, backend=backend, bind_machine=bind)
            self._dec_log.append(f"[OK] 内存加载成功（耗时={time.time()-t0:.2f}s，明文未落盘）")
        except Exception as e:
            self._dec_log.append(f"[ERROR] 加载失败: {e}")

    def _on_decrypt_to_file(self):
        src = self._dec_src.text().strip()
        dst = self._dec_dst.text().strip()
        pwd = self._dec_pass.text().strip()
        if not src or not dst or not pwd:
            self._dec_log.append("[ERROR] 请填写所有字段"); return
        try:
            from yolov8.deployment.model_encryption import ModelEncryption
            enc = ModelEncryption(passphrase=pwd)
            enc.decrypt_file(src, dst)
            self._dec_log.append(f"[OK] 解密完成: {dst}")
        except Exception as e:
            self._dec_log.append(f"[ERROR] 解密失败: {e}")

    def _browse(self, edit: QLineEdit, mode: str):
        if mode == "model":
            p, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "模型 (*.pt *.onnx)")
        elif mode in ("enc", "enc_r"):
            p, _ = QFileDialog.getOpenFileName(self, "选择加密文件", "", "加密模型 (*.enc)")
        elif mode == "model_save":
            p, _ = QFileDialog.getSaveFileName(self, "明文保存路径", "", "模型 (*.pt *.onnx)")
        else:
            p, _ = QFileDialog.getSaveFileName(self, "加密输出路径", "", "加密模型 (*.enc)")
        if p:
            edit.setText(p)


__all__ = ['_ModelEncryptionTab']
