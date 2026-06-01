#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨域推理代理 (Inference Proxy)
支持在本地过载时将推理负载转发至冗余节点。
"""

import time
import requests
import logging
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlparse
import numpy as np


logger = logging.getLogger(__name__)


def _first_config_value(config_manager: Any, *keys: str) -> Any:
    for key in keys:
        value = config_manager.get(key, None)
        if value not in (None, ""):
            return value
    return None


def _normalize_redirect_levels(levels: Iterable[str] | str) -> set[str]:
    if isinstance(levels, str):
        values = levels.replace(";", ",").split(",")
    else:
        try:
            values = list(levels)
        except TypeError:
            values = [levels]
    normalized: set[str] = set()
    for level in values:
        redirect_level = _normalize_redirect_level(level)
        if redirect_level:
            normalized.add(redirect_level)
    return normalized


def _normalize_redirect_level(level: Any) -> str:
    if level is None:
        return ""
    return str(level).strip().lower()


def _validate_remote_url(remote_url: str) -> str:
    parsed = urlparse(str(remote_url).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("remote_url must be a valid HTTP(S) URL")
    return parsed.geturl()


def _validate_timeout(timeout_sec: Any) -> float:
    try:
        timeout_value = float(timeout_sec)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("timeout_sec must be a positive number") from exc
    if not np.isfinite(timeout_value) or timeout_value <= 0.0:
        raise ValueError("timeout_sec must be a positive number")
    return timeout_value


class InferenceProxy:
    """推理请求转发代理"""
    
    def __init__(
        self,
        remote_url: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        redirect_levels: Optional[Iterable[str]] = None,
        config_manager: Any = None,
    ):
        from yolov8.utils.common.env_config import get_config_manager

        cfg = config_manager or get_config_manager()
        configured_url = remote_url or _first_config_value(
            cfg,
            "api.inference_proxy.url",
            "api.inference_proxy_url",
        )
        configured_timeout = (
            timeout_sec
            if timeout_sec is not None
            else _first_config_value(cfg, "api.inference_proxy.timeout_sec", "api.inference_proxy_timeout_sec")
        )
        configured_redirect_levels = (
            redirect_levels
            if redirect_levels is not None
            else _first_config_value(
                cfg,
                "api.inference_proxy.redirect_levels",
                "api.inference_proxy_redirect_levels",
            )
        )
        if configured_url in (None, "") or configured_timeout in (None, "") or not configured_redirect_levels:
            raise ValueError("Missing inference proxy configuration")

        self.remote_url = _validate_remote_url(str(configured_url))
        self.timeout_sec = _validate_timeout(configured_timeout)
        self.redirect_levels = _normalize_redirect_levels(configured_redirect_levels)
        if not self.redirect_levels:
            raise ValueError("redirect_levels must contain at least one risk level")
        self.is_active = True

    def forward_request(self, frame: np.ndarray, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """🔴 核心：跨域转发推理请求"""
        try:
            # 在没有物理 gRPC 环境下，使用 HTTP POST 作为高层协议封装
            # 真实场景建议使用 gRPC 以降低序列化开销
            import cv2
            ok, img_encoded = cv2.imencode('.jpg', frame)
            if not ok:
                logger.debug("Inference proxy image encoding failed")
                return None
            
            payload = {
                "metadata": meta,
                "timestamp": time.time()
            }
            
            files = {'image': img_encoded.tobytes()}
            
            # 模拟转发时延
            response = requests.post(self.remote_url, data=payload, files=files, timeout=self.timeout_sec)
            
            if response.status_code == 200:
                return response.json()
            return None
            
        except Exception as exc:
            logger.debug("Inference proxy forward failed: %s", exc, exc_info=True)
            return None

    def should_redirect(self, local_risk_level: str) -> bool:
        """根据本地风险等级判定是否需要重定向驱动"""
        return _normalize_redirect_level(local_risk_level) in self.redirect_levels
