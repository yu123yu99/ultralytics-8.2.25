#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
远程集群数据同步器 (Remote Sync Dialog)
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QLineEdit, QFileDialog, QTextEdit, QMessageBox, QCheckBox
)

class _SyncThread(QThread):
    log_msg = Signal(str)
    prog_update = Signal(int, int)
    
    def __init__(self, host, port, usr, cred, rpath, lpath, do_anon=False, model_p="", parent=None):
        super().__init__(parent)
        self.host = host; self.port = port
        self.usr = usr; self.cred = cred
        self.rpath = rpath; self.lpath = lpath
        self.do_anon = do_anon
        self.model_p = model_p
        
    def run(self):
        try:
            from yolov8.data.remote_sync import RemoteSyncEngine
            engine = RemoteSyncEngine(self.host, self.port, self.usr, self.cred)
            
            def _cb(trans, total):
                self.prog_update.emit(trans, total)
                
            res = engine.pull_dataset(self.rpath, self.lpath, progress_callback=_cb)
            self.log_msg.emit(f"\n✅ 同步链路正常关闭: {res['msg']}")
            
            if self.do_anon and self.model_p:
                self.log_msg.emit("🛡️ 正在启动本地隐私脱敏二次审查 (Anonymizing ROI)...")
                from yolov8.data.anonymizer import DataAnonymizer
                from yolov8.utils.model_manager import model_manager
                
                # 获取落地文件路径并简单判断是否要处理（这里假设针对本地落地目录）
                model = model_manager.get_model(self.model_p)
                anon = DataAnonymizer(target_classes=[0]) # 默认针对人脸
                anon.batch_process(self.lpath, model)
                self.log_msg.emit("✅ 脱敏清洗任务竣工。")
        except Exception as e:
            self.log_msg.emit(f"拉取发生断连错误: {str(e)}")

class RemoteSyncDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🌐 远端集群 SSH 数据同步挂载隧道")
        self.resize(550, 480)
        self.setStyleSheet(
            "QDialog{background:#111827;} QLabel{color:#E5E7EB;}"
            "QPushButton{background:#374151;color:#F3F4F6;border-radius:4px;padding:6px;}"
            "QPushButton[objectName='Primary']{background:#3B82F6;font-weight:bold;}"
            "QLineEdit{background:#1F2937;color:#F9FAFB;border:1px solid #4B5563;border-radius:3px;padding:3px;}"
            "QProgressBar{background:#111827;border-radius:4px;height:12px;}"
            "QProgressBar::chunk{background:#10B981;border-radius:4px;}"
        )
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(QLabel("【注意】本功能需要目标集群开启 SSH / SFTP 服务协议。"))
        
        self.h_edit = self._add_basic(root, "目标集群 Host:")
        self.p_edit = self._add_basic(root, "隧道端口 Port:", text="22")
        self.u_edit = self._add_basic(root, "登陆凭证 User:")
        
        h_cred = QHBoxLayout()
        h_cred.addWidget(QLabel("密码/秘钥绝对路径:"))
        self.c_edit = QLineEdit(); self.c_edit.setEchoMode(QLineEdit.EchoMode.Password)
        h_cred.addWidget(self.c_edit)
        btn_key = QPushButton("选私钥文件")
        btn_key.clicked.connect(lambda: self.c_edit.setText(QFileDialog.getOpenFileName(self, "私钥文件")[0]))
        h_cred.addWidget(btn_key)
        root.addLayout(h_cred)
        
        self.rp_edit = self._add_basic(root, "远端目标路径 (Target Path):", text="/mnt/data/v1_dataset.zip")
        
        hloc = QHBoxLayout()
        hloc.addWidget(QLabel("本地落盘文件夹 (Local Sink):"))
        self.lp_edit = QLineEdit()
        hloc.addWidget(self.lp_edit)
        btn_loc = QPushButton("浏览")
        btn_loc.clicked.connect(lambda: self.lp_edit.setText(QFileDialog.getExistingDirectory(self, "选择落地目录")))
        hloc.addWidget(btn_loc)
        root.addLayout(hloc)
        
        hanon = QHBoxLayout()
        self.anon_chk = QCheckBox("执行落地后隐私脱敏 (基于指定模型探测人脸/车牌并高斯模糊)")
        self.anon_chk.setStyleSheet("color:#10B981;")
        hanon.addWidget(self.anon_chk)
        root.addLayout(hanon)
        
        self.anon_model = self._add_basic(root, "脱敏审计模型 (Local PT/Engine):")
        self.anon_model.setPlaceholderText("留空则不执行脱敏")
        
        self.prog = QProgressBar(); self.prog.setFormat("%p% (%v KB) 隧道下载中..."); self.prog.hide()
        root.addWidget(self.prog)
        
        self.btn_run = QPushButton("🚁 建立虫洞，拉取异地集群大卷")
        self.btn_run.setObjectName("Primary")
        self.btn_run.clicked.connect(self._run)
        root.addWidget(self.btn_run)
        
        self.log_txt = QTextEdit(); self.log_txt.setReadOnly(True)
        self.log_txt.setStyleSheet("background:#080B14; color:#60A5FA; font-family:'Cascadia Code','Consolas','Courier New';")
        root.addWidget(self.log_txt)
        
    def _add_basic(self, lay, label, text=""):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        e = QLineEdit()
        if text: e.setText(text)
        row.addWidget(e)
        lay.addLayout(row)
        return e
        
    def _run(self):
        # validation
        if not self.h_edit.text() or not self.rp_edit.text() or not self.lp_edit.text():
            QMessageBox.warning(self, "缺失信息", "必填项不能为空")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        self.prog.show(); self.prog.setRange(0, 100); self.prog.setValue(0)
        
        self.log_txt.append(f"正在构建至 {self.h_edit.text()} 的隧道通讯层...")
        self.t_sync = _SyncThread(
            self.h_edit.text(), int(self.p_edit.text()), self.u_edit.text(), 
            self.c_edit.text(), self.rp_edit.text(), self.lp_edit.text(),
            do_anon=self.anon_chk.isChecked(), model_p=self.anon_model.text()
        )
        self.t_sync.log_msg.connect(self.log_txt.append)
        
        def _upd(trans, total):
            if total > 0:
                self.prog.setRange(0, total // 1024)
                self.prog.setValue(trans // 1024)
        self.t_sync.prog_update.connect(_upd)
        self.t_sync.finished.connect(lambda: self.btn_run.setEnabled(True))
        self.t_sync.start()
