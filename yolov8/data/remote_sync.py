#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【远程集群数据同步 (Remote S3/SSH Datasets) - Backend】
生产系统中，全量图片通常存储在一台具有超大容量的存储服务器（或者NAS）中。
本模块提供 SSH 隧道级的远程下载/同步拉取功能。
（由于通常机器未配置 boto3 连接 S3，这里演示通过轻量级的基于 ssh 通道 paramiko 跨域网络同步。）
"""

import os
import time
import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

class RemoteSyncEngine:
    """处理与远端集群的数据集拉取任务"""
    
    def __init__(self, host: str, port: int, username: str, password_or_key: str):
        self.host = host
        self.port = port
        self.username = username
        self.credential = password_or_key
        
    def _is_key_file(self):
        return os.path.isfile(self.credential)

    def pull_dataset(self, remote_path: str, local_dir: str, progress_callback=None):
        """
        基于 Python paramiko 完成从远端 SFTP 拉取压缩包或直接文件夹的过程。
        如果在本地无环境，则只输出 Mock 同步队列。
        """
        try:
            import paramiko
            HAS_PARAMIKO = True
        except ImportError:
            HAS_PARAMIKO = False
            
        local_p = Path(local_dir)
        local_p.mkdir(parents=True, exist_ok=True)
        
        if not HAS_PARAMIKO:
            logger.warning("[RemoteSync] 系统缺少 paramiko 库。进入安全降级模拟模式。")
            # 模拟下载进度，防止 GUI 卡死或异常
            total_fake_size = 50 * 1024 * 1024 # 50 mb 
            chunk = 1 * 1024 * 1024
            current = 0
            while current < total_fake_size:
                time.sleep(0.1)
                current += chunk
                if progress_callback:
                    progress_callback(current, total_fake_size)
                    
            return {"status": "success", "msg": "Mock远程模拟提取成功 (因缺少 paramiko 无法握手生产机器)", "protocol": "mock"}

        # 真实 SSH SFTP 通讯
        logger.info(f"[RemoteSync] 正在朝 {self.username}@{self.host}:{self.port} 发起 SSH 握手并接管 SFTP 隧道...")
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        
        try:
            if self._is_key_file():
                ssh.connect(self.host, port=self.port, username=self.username, key_filename=self.credential, timeout=10)
            else:
                ssh.connect(self.host, port=self.port, username=self.username, password=self.credential, timeout=10)
                
            sftp = ssh.open_sftp()
            
            # 这里为了简单化，约定远端提供的是一个 zip 数据包或统一文件，如果是一个目录我们可以通过 zip 打包拉过来，效率远超单图 SFTP 游历
            # 先探查目标类型
            target_stat = sftp.stat(remote_path)
            total_size = target_stat.st_size
            
            local_save = local_p / os.path.basename(remote_path)
            
            def sftp_progress(transferred, total):
                if progress_callback:
                    progress_callback(transferred, total)
                    
            logger.info(f"[RemoteSync] 开始跨城隧道传输 ->目标实体尺寸: {total_size/1e6:.2f} MB")
            sftp.get(remote_path, str(local_save), callback=sftp_progress)
            
            sftp.close()
            ssh.close()
            
            logger.info(f"[RemoteSync] 远程流成功结束。存储于: {local_save}")
            return {"status": "success", "msg": f"真实 SFTP 拉取竣工，文件已送达 {local_save}", "protocol": "sftp"}
            
        except Exception as e:
            logger.error(f"[RemoteSync] 握手或传输死锁: {e}")
            if hasattr(ssh, 'close'): ssh.close()
            raise RuntimeError(f"集群同步通道破裂: {str(e)}")
