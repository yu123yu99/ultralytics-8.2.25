#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共享内存管理器 (Shared Buffer Manager)
实现基于共享内存的图像数据零拷贝传输，消除跨进程通信开销。
"""

import numpy as np
import time
import logging
import threading
from multiprocessing import shared_memory
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

class SharedImageBuffer:
    """基于共享内存的图像缓冲区"""
    
    def __init__(self, name: str, shape: Tuple[int, int, int], dtype: np.dtype = np.uint8):
        self.name = name
        self.shape = shape
        self.dtype = dtype
        self.size = int(np.prod(shape) * np.dtype(dtype).itemsize)
        self.shm: Optional[shared_memory.SharedMemory] = None
        self.buffer: Optional[np.ndarray] = None
        self.lock = threading.RLock()

    def create(self):
        """创建共享内存块"""
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.size)
            self.buffer = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)
            return True
        except FileExistsError:
            # 如果已存在，尝试打开
            return self.attach()
        except Exception as e:
            logger.debug("[SharedBuffer] create failed: %s", e, exc_info=True)
            return False

    def attach(self):
        """附加到现有的共享内存块"""
        try:
            self.shm = shared_memory.SharedMemory(name=self.name)
            self.buffer = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)
            return True
        except Exception as e:
            logger.debug("[SharedBuffer] attach failed: %s", e, exc_info=True)
            return False

    def write(self, data: np.ndarray):
        """写入数据 (零拷贝内部视图赋值)"""
        if self.buffer is not None:
            # 这里虽然是比较，但如果是同一内存布局，可以极大减少序列化开销
            with self.lock:
                np.copyto(self.buffer, data)

    def read(self) -> Optional[np.ndarray]:
        """读取数据 (返回共享内存视图)"""
        with self.lock:
            return self.buffer

    def close(self):
        """关闭句柄"""
        if self.shm is not None:
            self.shm.close()

    def unlink(self):
        """物理销毁共享内存"""
        if self.shm is not None:
            try:
                self.shm.unlink()
            except Exception as e:
                logger.debug("[SharedBuffer] unlink failed: %s", e, exc_info=True)
            self.shm = None
