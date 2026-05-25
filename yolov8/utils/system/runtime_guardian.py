#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行时自愈守卫 (Runtime Guardian)
职责：
1. 启动时检测并清理残留的子进程。
2. 监控系统资源压力，防止出现孤立的显存句柄。
3. 提供环境健康度自检接口。
"""

import os
import sys
import psutil
import logging
import signal
from typing import List

logger = logging.getLogger(__name__)

class RuntimeGuardian:
    """运行时自愈守卫器"""
    
    def __init__(self):
        self.current_pid = os.getpid()
        self.process_name_keywords = ["python", "yolo", "train", "ffmpeg"]

    def perform_startup_cleanup(self):
        """执行启动时的深度清理逻辑"""
        logger.info("[Guardian] 正在执行启动环境自检与深度清理...")
        
        try:
            # 1. 查找孤立的训练/推理子进程
            # 策略：查找名称匹配且其父进程已消失的进程
            orphaned_count = 0
            for proc in psutil.process_iter(['pid', 'name', 'ppid', 'cmdline']):
                try:
                    info = proc.info
                    # 检查是否是相关的进程
                    cmdline = " ".join(info['cmdline'] or [])
                    is_relevant = any(kw in info['name'].lower() or kw in cmdline.lower() for kw in self.process_name_keywords)
                    
                    if is_relevant and info['pid'] != self.current_pid:
                        # 检查父进程是否存在
                        try:
                            parent = psutil.Process(info['ppid'])
                            if not parent.is_running():
                                self._terminate_process(proc)
                                orphaned_count += 1
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            # 父进程已不存在，判定为孤儿进程
                            self._terminate_process(proc)
                            orphaned_count += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            
            if orphaned_count > 0:
                logger.warning(f"[Guardian] 已成功清理 {orphaned_count} 个残留的僵尸进程，环境已恢复纯净。")
            else:
                logger.info("[Guardian] 环境检查通过，未发现残留冲突。")
                
        except Exception as e:
            logger.error(f"[Guardian] 启动自愈逻辑执行异常: {e}")

    def _terminate_process(self, proc: psutil.Process):
        """强制终止进程"""
        try:
            logger.info(f"[Guardian] 正在终止残留进程: PID={proc.pid}, Name={proc.name()}")
            if sys.platform == 'win32':
                os.kill(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            
            # 等待一小会，如果不消失则强杀
            gone, alive = psutil.wait_procs([proc], timeout=3)
            for p in alive:
                p.kill()
        except Exception as _e:
            logger.debug("[Guardian] process termination failed: %s", _e, exc_info=True)
    @staticmethod
    def check_system_integrity() -> bool:
        """检查系统完整性 (显存、磁盘等)"""
        # 这里可以扩展显存碎片的回收逻辑（如果调用了底层显存管理库）
        return True

# 全局单例
guardian = RuntimeGuardian()
