#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集群安全管理器 (Cluster Security Manager)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
提供集群通信密钥的：
  ▸ 持久化存储（SQLite）
  ▸ 生成与轮换
  ▸ IP 白名单管理
  ▸ 从机配置的 Base64 编码导出
"""

import base64
import json
import os
import secrets
import string
from typing import List, Optional

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)

# 安全等级常量
SECURITY_MODE_STANDARD = "standard"  # 仅密钥校验
SECURITY_MODE_STRICT   = "strict"    # 密钥校验 + IP 白名单


class ClusterSecurityManager:
    """
    集群安全资源的统一管理器（单例）。
    所有操作均通过 DatabaseManager 持久化到 SQLite。
    """

    _ALPHABET = string.ascii_letters + string.digits  # 密钥字符表（不含特殊字符，方便复制）
    _KEY_LENGTH = 48                                   # 默认密钥长度（bits 足够强）

    def __init__(self):
        from yolov8.utils.database import db_manager
        self._db = db_manager
        self._ensure_table()

    # ─── 数据库初始化 ──────────────────────────────────────────────
    def _ensure_table(self):
        """确保 cluster_security 表已存在"""
        try:
            conn = self._db._get_conn()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cluster_security (
                    id       INTEGER PRIMARY KEY CHECK (id = 1),
                    comm_key TEXT    NOT NULL DEFAULT '',
                    mode     TEXT    NOT NULL DEFAULT 'standard',
                    whitelist TEXT   NOT NULL DEFAULT '[]'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cluster_audit_logs (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    ip        TEXT    NOT NULL,
                    status    TEXT    NOT NULL, -- 'ALLOWED', 'BLOCKED', 'ERROR'
                    detail    TEXT
                )
            """)
            # 如果没有任何行，插入初始空行（方便 upsert）
            conn.execute("INSERT OR IGNORE INTO cluster_security (id, comm_key, mode, whitelist) VALUES (1, '', 'standard', '[]')")
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"cluster_security 表初始化失败: {e}")

    # ─── 密钥读写 ─────────────────────────────────────────────────
    def get_key(self) -> Optional[str]:
        """读取当前持久化密钥，返回 None 表示尚未设置。"""
        try:
            conn = self._db._get_conn()
            row = conn.execute("SELECT comm_key FROM cluster_security WHERE id=1").fetchone()
            conn.close()
            if row and row[0]:
                # 存储时以 Base64 轻混淆
                return base64.b64decode(row[0].encode()).decode("utf-8")
            return None
        except Exception as e:
            logger.error(f"读取密钥失败: {e}")
            return None

    def set_key(self, key: str) -> bool:
        """持久化覆盖通信密钥（以 Base64 轻混淆存储）。"""
        try:
            encoded = base64.b64encode(key.encode("utf-8")).decode("utf-8")
            conn = self._db._get_conn()
            conn.execute("UPDATE cluster_security SET comm_key=? WHERE id=1", (encoded,))
            conn.commit()
            conn.close()
            logger.info("集群通信密钥已更新")
            return True
        except Exception as e:
            logger.error(f"写入密钥失败: {e}")
            return False

    def generate_new_key(self) -> str:
        """生成一个安全随机密钥并自动持久化，返回明文密钥。"""
        key = "".join(secrets.choice(self._ALPHABET) for _ in range(self._KEY_LENGTH))
        self.set_key(key)
        return key

    # ─── 安全等级 ─────────────────────────────────────────────────
    def get_mode(self) -> str:
        """返回当前安全等级：'standard' 或 'strict'。"""
        try:
            conn = self._db._get_conn()
            row = conn.execute("SELECT mode FROM cluster_security WHERE id=1").fetchone()
            conn.close()
            return row[0] if row else SECURITY_MODE_STANDARD
        except Exception:
            return SECURITY_MODE_STANDARD

    def set_mode(self, mode: str) -> bool:
        """设置安全等级。"""
        if mode not in (SECURITY_MODE_STANDARD, SECURITY_MODE_STRICT):
            return False
        try:
            conn = self._db._get_conn()
            conn.execute("UPDATE cluster_security SET mode=? WHERE id=1", (mode,))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"设置安全等级失败: {e}")
            return False

    # ─── IP 白名单 ────────────────────────────────────────────────
    def get_whitelist(self) -> List[str]:
        """返回 IP 白名单列表。"""
        try:
            conn = self._db._get_conn()
            row = conn.execute("SELECT whitelist FROM cluster_security WHERE id=1").fetchone()
            conn.close()
            return json.loads(row[0]) if row and row[0] else []
        except Exception:
            return []

    def add_ip(self, ip: str) -> bool:
        """向白名单添加一个 IP。"""
        wl = self.get_whitelist()
        if ip in wl:
            return True
        wl.append(ip)
        return self._save_whitelist(wl)

    def remove_ip(self, ip: str) -> bool:
        """从白名单移除一个 IP。"""
        wl = self.get_whitelist()
        if ip not in wl:
            return False
        wl.remove(ip)
        return self._save_whitelist(wl)

    def _save_whitelist(self, wl: List[str]) -> bool:
        try:
            conn = self._db._get_conn()
            conn.execute("UPDATE cluster_security SET whitelist=? WHERE id=1", (json.dumps(wl),))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"保存白名单失败: {e}")
            return False

    # ─── 审计日志 ────────────────────────────────────────────────
    def log_access(self, ip: str, status: str, detail: str = ""):
        """记录一次访问尝试（线程安全）。"""
        try:
            conn = self._db._get_conn()
            conn.execute(
                "INSERT INTO cluster_audit_logs (ip, status, detail) VALUES (?, ?, ?)",
                (ip, status, detail)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"审计日志记录失败: {e}")

    def get_recent_logs(self, limit: int = 50) -> List[dict]:
        """获取最近的审计记录。"""
        try:
            conn = self._db._get_conn()
            cursor = conn.execute(
                "SELECT timestamp, ip, status, detail FROM cluster_audit_logs ORDER BY id DESC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()
            conn.close()
            return [
                {"time": r[0], "ip": r[1], "status": r[2], "detail": r[3]}
                for r in rows
            ]
        except Exception as e:
            logger.error(f"读取审计日志失败: {e}")
            return []

    # ─── 从机配置导出 ─────────────────────────────────────────────
    def export_worker_config(self) -> str:
        """
        生成从机配置的 Base64 字符串。
        从机粘贴此字符串后，可一键完成配对，无需手动输入密钥。
        格式：YOLOv8-CLUSTER::<base64 of JSON>
        """
        import socket
        cfg = {
            "key": self.get_key() or "",
            "mode": self.get_mode(),
            "master_ip": self._get_local_ip(),
        }
        raw = json.dumps(cfg, ensure_ascii=False)
        b64 = base64.b64encode(raw.encode("utf-8")).decode("utf-8")
        return f"YOLOv8-CLUSTER::{b64}"

    @staticmethod
    def import_worker_config(token: str) -> Optional[dict]:
        """
        解析导入的配对令牌，返回配置字典，失败则返回 None。
        """
        try:
            prefix = "YOLOv8-CLUSTER::"
            if not token.strip().startswith(prefix):
                return None
            b64 = token.strip()[len(prefix):]
            raw = base64.b64decode(b64.encode("utf-8")).decode("utf-8")
            return json.loads(raw)
        except Exception:
            return None

    @staticmethod
    def _get_local_ip() -> str:
        """获取本机局域网 IP。"""
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"


_cluster_security_manager: ClusterSecurityManager | None = None


def get_cluster_security_manager() -> ClusterSecurityManager:
    global _cluster_security_manager
    if _cluster_security_manager is None:
        _cluster_security_manager = ClusterSecurityManager()
    return _cluster_security_manager


class _LazyClusterSecurityManager:
    def __getattr__(self, name: str):
        return getattr(get_cluster_security_manager(), name)


# Backward-compatible lazy singleton proxy.
cluster_security_manager = _LazyClusterSecurityManager()
