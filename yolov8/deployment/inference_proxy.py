#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded cross-node inference forwarding for local overload fallback."""

from __future__ import annotations

import ipaddress
import json
import logging
import time
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlparse

import numpy as np
import requests

from yolov8.deployment.inference_proxy_config import (
    load_inference_proxy_limits,
)


logger = logging.getLogger(__name__)


def _first_config_value(config_manager: Any, *keys: str) -> Any:
    for key in keys:
        try:
            value = config_manager.get(key, None)
        except TypeError:
            value = config_manager.get(key, default=None)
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


def _validate_remote_url(
    remote_url: str,
    *,
    allowed_hosts: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    if not isinstance(remote_url, str):
        raise ValueError("remote_url must be a valid HTTP(S) URL")
    parsed = urlparse(remote_url.strip())
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("remote_url contains an invalid port") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
        or port == 0
    ):
        raise ValueError(
            "remote_url must be an HTTP(S) URL without credentials or fragments"
        )
    hostname = parsed.hostname.rstrip(".").lower()
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None
    if address is not None and (
        address.is_link_local or address.is_multicast or address.is_unspecified
    ):
        raise ValueError(
            "remote_url must not target link-local, multicast, or unspecified IPs"
        )
    if allowed_hosts is not None and hostname not in allowed_hosts:
        raise ValueError(f"remote_url host is not allowed by configuration: {hostname}")
    return parsed.geturl(), hostname


def _validate_timeout(timeout_sec: Any) -> float:
    if isinstance(timeout_sec, bool):
        raise ValueError("timeout_sec must be a positive number")
    try:
        timeout_value = float(timeout_sec)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("timeout_sec must be a positive number") from exc
    if not np.isfinite(timeout_value) or timeout_value <= 0.0:
        raise ValueError("timeout_sec must be a positive number")
    return timeout_value


class InferenceProxy:
    """Forward bounded image inference requests to one validated endpoint."""

    def __init__(
        self,
        remote_url: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        redirect_levels: Optional[Iterable[str]] = None,
        config_manager: Any = None,
    ) -> None:
        from yolov8.utils.common.env_config import get_config_manager

        cfg = config_manager if config_manager is not None else get_config_manager()
        configured_url = remote_url or _first_config_value(
            cfg,
            "api.inference_proxy.url",
            "api.inference_proxy_url",
        )
        configured_timeout = (
            timeout_sec
            if timeout_sec is not None
            else _first_config_value(
                cfg,
                "api.inference_proxy.timeout_sec",
                "api.inference_proxy_timeout_sec",
            )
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
        if (
            configured_url in (None, "")
            or configured_timeout in (None, "")
            or not configured_redirect_levels
        ):
            raise ValueError("Missing inference proxy configuration")

        preliminary_url, hostname = _validate_remote_url(str(configured_url))
        self._limits = load_inference_proxy_limits(
            cfg,
            remote_hostname=hostname,
        )
        self._remote_url, _ = _validate_remote_url(
            preliminary_url,
            allowed_hosts=self._limits.allowed_hosts,
        )
        self.timeout_sec = _validate_timeout(configured_timeout)
        self.redirect_levels = _normalize_redirect_levels(configured_redirect_levels)
        if not self.redirect_levels:
            raise ValueError("redirect_levels must contain at least one risk level")
        self._is_active = True

    @property
    def remote_url(self) -> str:
        return self._remote_url

    @property
    def is_active(self) -> bool:
        return self._is_active

    @is_active.setter
    def is_active(self, active: bool) -> None:
        if not isinstance(active, bool):
            raise TypeError("is_active must be a boolean")
        self._is_active = active

    def forward_request(
        self,
        frame: np.ndarray,
        meta: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Encode and forward one request without following redirects."""
        if not self.is_active:
            return None
        response = None
        try:
            _validate_remote_url(
                self._remote_url,
                allowed_hosts=self._limits.allowed_hosts,
            )
            if (
                not isinstance(frame, np.ndarray)
                or frame.size == 0
                or frame.ndim not in {2, 3}
                or frame.shape[0] * frame.shape[1] > self._limits.max_frame_pixels
            ):
                raise ValueError("frame is empty, malformed, or too large")
            if not isinstance(meta, dict):
                raise ValueError("meta must be a dictionary")
            metadata = json.dumps(
                meta,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if len(metadata) > self._limits.max_metadata_bytes:
                raise ValueError("metadata exceeds configured size limit")

            import cv2

            ok, image_encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, self._limits.jpeg_quality],
            )
            if not ok:
                logger.debug("Inference proxy image encoding failed")
                return None
            image_bytes = image_encoded.tobytes()
            if len(image_bytes) > self._limits.max_encoded_image_bytes:
                raise ValueError("encoded image exceeds configured size limit")

            payload = {
                "metadata": metadata.decode("utf-8"),
                "timestamp": f"{time.time():.6f}",
            }
            files = {
                "image": (
                    "frame.jpg",
                    image_bytes,
                    "image/jpeg",
                )
            }
            response = requests.post(
                self._remote_url,
                data=payload,
                files=files,
                timeout=self.timeout_sec,
                allow_redirects=False,
                stream=True,
            )
            if not 200 <= response.status_code < 300:
                return None
            return self._decode_response(response)
        except Exception as exc:
            logger.debug(
                "Inference proxy forward failed: %s",
                exc,
                exc_info=True,
            )
            return None
        finally:
            if response is not None:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:
                        logger.debug(
                            "Inference proxy response close failed: %s",
                            exc,
                            exc_info=True,
                        )

    def _decode_response(self, response: Any) -> Optional[Dict[str, Any]]:
        headers = getattr(response, "headers", {})
        content_length = headers.get("Content-Length") if headers else None
        if content_length:
            try:
                announced_size = int(content_length)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid response Content-Length") from exc
            if announced_size < 0 or announced_size > self._limits.max_response_bytes:
                raise ValueError("response exceeds configured size limit")

        iterator = getattr(response, "iter_content", None)
        if not callable(iterator):
            document = response.json()
            return document if isinstance(document, dict) else None

        payload = bytearray()
        for chunk in iterator(
            chunk_size=min(
                self._limits.response_chunk_bytes,
                self._limits.max_response_bytes,
            )
        ):
            if not chunk:
                continue
            payload.extend(chunk)
            if len(payload) > self._limits.max_response_bytes:
                raise ValueError("response exceeds configured size limit")
        try:
            document = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("response is not valid UTF-8 JSON") from exc
        return document if isinstance(document, dict) else None

    def set_active(self, active: bool) -> None:
        if not isinstance(active, bool):
            raise TypeError("active must be a boolean")
        self.is_active = active

    def should_redirect(self, local_risk_level: str) -> bool:
        """Return whether an active proxy handles this local risk level."""
        return self.is_active and (
            _normalize_redirect_level(local_risk_level) in self.redirect_levels
        )


__all__ = ["InferenceProxy"]
