#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全通信层 (Security Layer)
提供集群通信的签名与加密服务。
"""

import hmac
import hashlib
import json
import base64
import os
import uuid
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

_TRUSTED_MODEL_DIRS_ENV = "YOLO_TRUSTED_MODEL_DIRS"
_TRUSTED_MODEL_DIRS_CONFIG_KEY = "security.trusted_model_dirs"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _split_path_config(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    chunks = text.replace(";", os.pathsep).replace(",", os.pathsep).split(os.pathsep)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _resolve_trusted_root(raw_path: str, project_root: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _configured_trusted_model_roots() -> list[Path]:
    project_root = _project_root()
    raw_roots: list[str] = []
    raw_roots.extend(_split_path_config(os.environ.get(_TRUSTED_MODEL_DIRS_ENV, "")))

    try:
        from yolov8.utils.config_manager import ConfigManager

        cfg = ConfigManager("config.yaml")
        raw_roots.extend(_split_path_config(cfg.get(_TRUSTED_MODEL_DIRS_CONFIG_KEY, default=[])))
    except Exception as exc:
        logger.debug("Failed to read trusted model roots from config: %s", exc, exc_info=True)

    roots: list[Path] = []
    seen: set[str] = set()
    for raw in raw_roots:
        root = _resolve_trusted_root(raw, project_root)
        key = str(root).casefold() if os.name == "nt" else str(root)
        if key not in seen:
            roots.append(root)
            seen.add(key)
    return roots


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_trusted_model_path(filepath: str | os.PathLike[str]) -> bool:
    candidate = Path(filepath).expanduser().resolve()
    return any(_is_relative_to(candidate, root) for root in _configured_trusted_model_roots())


def is_trusted_model_path(filepath: str | os.PathLike[str]) -> bool:
    return _is_trusted_model_path(filepath)


def require_trusted_model_path(filepath: str | os.PathLike[str]) -> str:
    abs_path = os.path.abspath(filepath)
    if not _is_trusted_model_path(filepath):
        logger.critical(f"🔒 [安全阻断] 拒绝从不受信任目录反序列化模型: {abs_path}")
        raise PermissionError(f"Security Policy Violation: Untrusted model path {abs_path}")
    return abs_path


def safe_torch_load(filepath: str, map_location='cpu', weights_only: bool = True):
    """
    安全加载 PyTorch 模型权重包装器 (Anti-Pickle-Exploit)
    默认强制启用 weights_only=True。若业务组件必须关闭此选项才能载入 Custom Layers，
    本函数将审查其路径受托情况并记录高危反序列化警告。
    """
    import torch
    
    # 强制路径规范化
    abs_path = os.path.abspath(filepath)
    # 简单的受信任目录探测（仅作示范，生产可配置白名单）
    is_trusted_dir = is_trusted_model_path(filepath)
    
    if not weights_only:
        if not is_trusted_dir:
            logger.critical(f"🔒 [安全阻断] 拒绝以 weights_only=False 模式加载不受信任目录的权重: {abs_path}")
            raise PermissionError(f"Security Policy Violation: Untrusted model path {abs_path}")
        else:
            logger.warning(f"⚠️ [安全警告] 正在以反序列化兼容模式加载模型: {abs_path}。确保文件未被篡改！")
            
    try:
        return torch.load(filepath, map_location=map_location, weights_only=weights_only)
    except Exception as e:
        # 有时 Ultralytics 官方权重不带 weights_only 或由于 torch 版本不同引发异常
        logger.error(f"加载模型失败: {e}")
        raise


class SecurityLayer:
    """通信安全协议栈"""
    
    def __init__(self, cfg=None, secret_key: str = None):
        import time
        self.cfg = cfg
        # 密钥加载优先级：
        #   1. 直接传入 secret_key
        #   2. 环境变量 YOLO_CLUSTER_KEY
        #   3. 配置文件 security.cluster_key
        #   4. 数据库持久化密钥 (ClusterSecurityManager)  ← 新增
        #   5. 动态生成一次性临时密钥 (发出安全警报)
        if secret_key:
            self.key = secret_key.encode('utf-8')
        else:
            env_key = os.getenv("YOLO_CLUSTER_KEY")
            if env_key:
                self.key = env_key.encode('utf-8')
            elif self.cfg and self.cfg.get("security.cluster_key"):
                self.key = self.cfg.get("security.cluster_key").encode('utf-8')
            else:
                # 🔑 优先尝试从数据库读取持久化密钥
                db_key = None
                try:
                    from yolov8.utils.cluster_security_manager import cluster_security_manager
                    db_key = cluster_security_manager.get_key()
                except Exception as exc:
                    logger.debug("[安全] 读取持久化集群密钥失败，回退到临时密钥: %s", exc, exc_info=True)
                if db_key:
                    self.key = db_key.encode('utf-8')
                    logger.info("✅ [安全] 已从数据库加载集群通信密钥")
                else:
                    # 无持久化密钥，降级为动态临时密钥并发出警报
                    dynamic_key = uuid.uuid4().hex
                    logger.critical("⚠️ [安全警报] 未检出集群通信密钥！系统已动态生成并应用一次性临时密钥！此举将导致与其他节点无法互信握手。")
                    self.key = dynamic_key.encode('utf-8')

        # 防重放攻击缓存
        self._seen_nonces = set()
        self._last_nonce_cleanup = time.time()
        self._nonce_ttL = float(self.cfg.get("security.nonce_ttl", 30.0)) if self.cfg else 30.0

    def sign_message(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """对消息进行签名并注入防重放时间戳"""
        import time
        # 🔴 强制在 payload 级加入 timestamp
        payload = dict(data)
        if "timestamp" not in payload:
            payload["timestamp"] = time.time()
            
        payload_str = json.dumps(payload, sort_keys=True).encode('utf-8')
        signature = hmac.new(self.key, payload_str, hashlib.sha256).hexdigest()
        nonce = base64.b64encode(os.urandom(8)).decode('utf-8')
        
        return {
            "payload": payload,
            "signature": signature,
            "nonce": nonce,
            "timestamp": payload["timestamp"] # 外置冗余便于快速拒收
        }

    def verify_message(self, envelope: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """验证消息签名并解包，内置防重放攻击鉴权"""
        import time
        try:
            payload_data = envelope.get("payload")
            signature = envelope.get("signature")
            nonce = envelope.get("nonce")
            req_ts = envelope.get("timestamp") or payload_data.get("timestamp")
            
            if not payload_data or not signature or not nonce or not req_ts:
                return None
                
            # 1. 时效性校验 (绝不接收 30 秒前的过期包)
            now = time.time()
            if abs(now - req_ts) > self._nonce_ttL:
                return None
                
            # 2. Nonce 防重放校验
            if nonce in self._seen_nonces:
                return None
                
            # 3. 密码学哈希签名真伪校验
            payload_bytes = json.dumps(payload_data, sort_keys=True).encode('utf-8')
            expected_sig = hmac.new(self.key, payload_bytes, hashlib.sha256).hexdigest()
            
            if hmac.compare_digest(signature, expected_sig):
                # 验证成功，记录当前 nonce 并周期清理
                self._seen_nonces.add(nonce)
                if now - self._last_nonce_cleanup > self._nonce_ttL * 2:
                    self._seen_nonces.clear() # 依赖于外层的时效性校验，暴力清空已安全
                    self._last_nonce_cleanup = now
                return payload_data
            else:
                return None # 签名不匹配，丢弃
        except Exception as exc:
            logger.debug("[安全] 消息签名验证失败: %s", exc, exc_info=True)
            return None

_security_layer: SecurityLayer | None = None


def get_security_layer() -> SecurityLayer:
    global _security_layer
    if _security_layer is None:
        _security_layer = SecurityLayer()
    return _security_layer


class _LazySecurityLayer:
    def __getattr__(self, name: str):
        return getattr(get_security_layer(), name)


# Backward-compatible lazy singleton proxy.
security_layer = _LazySecurityLayer()
