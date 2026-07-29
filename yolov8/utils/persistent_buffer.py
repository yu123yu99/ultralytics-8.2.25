#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/utils/persistent_buffer.py — 离线掉线任务持久化缓冲区

职责：
  - 提供通用的本地磁盘追加（Append）缓存支持
  - 通过 JSONL 格式存储任务队列，支持 push、read、clear、write 等原子操作
  - 避免将数据积压在内存中，在进程崩溃/断电重启后自动恢复
  - 无缝兼容类似 List 的 api (append, clear, __len__)，支持里氏替换原则
"""

import json
import logging
import threading
import time
import collections
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class PersistentBuffer:
    """磁盘文件持久化缓冲区，用于暂存工控网络掉线任务。"""

    def __init__(self, key_prefix: str, cfg: Any = None, filename: str = "buffer.jsonl") -> None:
        """
        初始化持久化缓冲区。

        Args:
            key_prefix: 配置前缀（如 "modbus" 或 "opcua"），用于在全局配置中读取对应的参数。
            cfg: 全局 Config 实例，如果为 None 则自动通过 get_config_manager 加载。
            filename: 暂存文件的文件名，如 "offline_buffer_modbus.jsonl"。
        """
        self._cfg = cfg
        self._key_prefix = key_prefix
        self._lock = threading.RLock()
        
        # 延迟导入，防止包循环引用
        from yolov8.utils.common.env_config import get_config_manager
        cm = cfg if (cfg and hasattr(cfg, "get")) else get_config_manager()

        temp_dir_str = "temp"
        if cm:
            temp_dir_str = cm.get("paths.temp", "temp")
            # 动态读取各自前缀的最大缓冲大小与刷盘参数
            self.max_size = int(cm.get(f"{key_prefix}.offline_buffer_max_size", 100))
            self.write_batch_size = int(cm.get(f"{key_prefix}.offline_buffer_batch_size", 1))
            self.flush_interval = float(cm.get(f"{key_prefix}.offline_buffer_flush_interval", 0.0))
        else:
            self.max_size = 100
            self.write_batch_size = 1
            self.flush_interval = 0.0

        self._mem_buffer: List[Dict[str, Any]] = []
        self._last_flush_time: float = time.time()
        self.file_path = Path(temp_dir_str) / filename
        self._unorganized_appends = 0

        # 双端队列用来维护强一致性的内存副本
        self._deque: collections.deque = collections.deque(maxlen=self.max_size)

        try:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            self._load_from_disk()
            logger.debug(
                f"[PersistentBuffer] 初始化完成，文件路径: {self.file_path}，"
                f"容量限制: {self.max_size}，批量写入阈值: {self.write_batch_size}，"
                f"延迟刷盘间隔: {self.flush_interval}s，当前已载入: {len(self._deque)}条"
            )
        except Exception as e:
            logger.warning(f"[PersistentBuffer] 无法创建持久化缓存目录/载入历史 '{self.file_path.parent}': {e}")

    def _load_from_disk(self) -> None:
        """从磁盘加载现存的所有任务到内存双端队列（仅在初始化时调用一次）。"""
        if not self.file_path.exists():
            return
        
        retries = 3
        for attempt in range(retries):
            try:
                self._deque.clear()
                invalid_lines = 0
                with open(self.file_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                self._deque.append(json.loads(line.strip()))
                            except json.JSONDecodeError:
                                invalid_lines += 1
                if invalid_lines:
                    logger.warning(
                        "[PersistentBuffer] Ignored %s malformed records in %s",
                        invalid_lines,
                        self.file_path,
                    )
                return
            except (IOError, PermissionError) as e:
                if attempt == retries - 1:
                    logger.error(f"[PersistentBuffer] 从磁盘载入数据失败，重试耗尽: {e}")
                    raise
                time.sleep(0.05)
            except Exception as e:
                logger.error(f"[PersistentBuffer] 从磁盘载入数据发生未知异常: {e}")
                raise

    def append(self, task: Dict[str, Any]) -> None:
        """
        向缓冲区添加一条掉线任务，如果队列已满则丢弃最旧的一条。
        优先追加到内存缓冲区，符合批量或超时条件后才触发磁盘 Flush。
        """
        with self._lock:
            # 1. 始终先更新内存双端队列
            self._deque.append(task)
            
            # 2. 追加到待 Flush 的内存暂存区
            self._mem_buffer.append(task)
            now = time.time()
            
            # 3. 检查是否满足批量大小、超时时间阈值或是否直接落盘 (batch_size <= 1)
            if (len(self._mem_buffer) >= self.write_batch_size or 
                (self.flush_interval > 0.0 and now - self._last_flush_time >= self.flush_interval) or 
                self.write_batch_size <= 1):
                self.flush()

    def flush(self) -> None:
        """
        将当前内存暂存区中的数据以追加模式写入磁盘，并根据需要对文件进行超限截断重构。
        """
        with self._lock:
            if not self._mem_buffer:
                return
            
            retries = 3
            for attempt in range(retries):
                try:
                    # 以追加模式 (append) 写入，防止高频读写放大磁盘 I/O
                    with open(self.file_path, "a", encoding="utf-8") as f:
                        for t in self._mem_buffer:
                            f.write(json.dumps(t, ensure_ascii=False) + "\n")
                    
                    self._unorganized_appends += len(self._mem_buffer)
                    self._mem_buffer.clear()
                    self._last_flush_time = time.time()
                    
                    # 当追加次数超出一定限制，进行磁盘文件重构，只保留最新的 max_size 条，防止文件无限膨胀
                    if self._unorganized_appends >= max(10, self.max_size // 2):
                        self._reorganize_disk()
                    
                    logger.debug("[PersistentBuffer] 掉线任务追加刷盘成功")
                    return
                except (IOError, PermissionError) as e:
                    if attempt == retries - 1:
                        logger.error(f"[PersistentBuffer] 掉线任务追加刷盘失败，重试耗尽: {e}")
                        raise
                    time.sleep(0.05)
                except Exception as e:
                    logger.error(f"[PersistentBuffer] 掉线任务追加刷盘时发生未知异常: {e}")
                    raise

    def _reorganize_disk(self) -> None:
        """将当前 deque 内存数据完全写回磁盘文件（覆盖写），重置未整理的追加计数。"""
        retries = 3
        for attempt in range(retries):
            try:
                with open(self.file_path, "w", encoding="utf-8") as f:
                    for t in self._deque:
                        f.write(json.dumps(t, ensure_ascii=False) + "\n")
                self._unorganized_appends = 0
                logger.debug(f"[PersistentBuffer] 磁盘文件重构截断成功，当前保存条数: {len(self._deque)}")
                return
            except (IOError, PermissionError) as e:
                if attempt == retries - 1:
                    logger.error(f"[PersistentBuffer] 重新整理磁盘文件失败，重试已耗尽: {e}")
                    raise
                time.sleep(0.05)
            except Exception as e:
                logger.error(f"[PersistentBuffer] 重新整理磁盘文件发生未知异常: {e}")
                raise

    def read_all(self) -> List[Dict[str, Any]]:
        """
        读取当前缓冲区中所有的待发送任务（包含内存和磁盘）。
        直接从内存 deque 获取，免去重复的磁盘解析开销，并保证数据强一致性。
        """
        with self._lock:
            # 保证当前 _mem_buffer 已经 flush 到磁盘了以满足原语义
            self.flush()
            return list(self._deque)

    def clear(self) -> None:
        """
        清空当前缓冲区，包括内存和磁盘暂存文件。
        """
        with self._lock:
            self._deque.clear()
            self._mem_buffer.clear()
            self._unorganized_appends = 0
            retries = 3
            for attempt in range(retries):
                try:
                    if self.file_path.exists():
                        self.file_path.unlink()
                        logger.debug("[PersistentBuffer] 掉线缓存文件已清除。")
                    return
                except (IOError, PermissionError) as e:
                    if attempt == retries - 1:
                        logger.error(f"[PersistentBuffer] 无法清空磁盘暂存文件，重试已耗尽: {e}")
                        raise
                    time.sleep(0.05)
                except Exception as e:
                    logger.error(f"[PersistentBuffer] 清空磁盘暂存文件发生未知异常: {e}")
                    raise

    def write_all(self, tasks: List[Dict[str, Any]]) -> None:
        """
        覆盖重写数据。将内存清空，并完全用传入数据重写磁盘。
        """
        with self._lock:
            self._deque.clear()
            self._deque.extend(tasks)
            self._mem_buffer.clear()
            self._reorganize_disk()

    def __len__(self) -> int:
        """返回缓存的当前条目总数。"""
        with self._lock:
            return len(self._deque)

__all__ = ["PersistentBuffer"]
