#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model asset inventory and hot-sync helpers."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class AssetHub:
    """Manage model asset inventory and optional remote manifest sync."""

    def __init__(
        self,
        target_path: Optional[str] = None,
        logger_override: Optional[logging.Logger] = None,
        config_manager: Any = None,
    ) -> None:
        self.logger = logger_override or logger
        self.config = config_manager or self._load_config_manager()
        target_path = target_path or self._cfg_get("asset_hub.target_path", "yolov8/weights")
        self.target_path = Path(os.getcwd()) / str(target_path)
        self.manifest_path = self.target_path / "manifest.json"
        self.cloud_manifest_url = str(self._cfg_get("asset_hub.cloud_manifest_url", "") or "")
        self.request_timeout_sec = float(self._cfg_get("asset_hub.request_timeout_sec", 5.0))
        self.core_models = list(
            self._cfg_get("asset_hub.core_models", ["yolov8n.pt", "yolov8s.pt"])
        )

        self.target_path.mkdir(parents=True, exist_ok=True)

    def get_local_inventory(self) -> Dict[str, str]:
        """Return local model files mapped to sha256 hashes."""
        inventory = {}
        for file in os.listdir(self.target_path):
            if file.endswith((".pt", ".engine")):
                file_path = self.target_path / file
                inventory[file] = self._calculate_sha256(file_path)
        return inventory

    def check_for_updates(self) -> List[str]:
        """Return model names that are missing or hash-mismatched."""
        local_inv = self.get_local_inventory()
        manifest = self._load_cloud_manifest()
        if manifest is None:
            return [model for model in self.core_models if model not in local_inv]

        updates_needed = []
        for item in self._iter_manifest_models(manifest):
            name = item.get("name")
            if not name:
                continue
            expected_hash = item.get("sha256")
            local_hash = local_inv.get(name)
            if local_hash is None or (expected_hash and local_hash != expected_hash):
                updates_needed.append(name)
        return updates_needed

    def hot_sync(self, models_to_sync: List[str]) -> None:
        """Download or refresh the requested model assets through Ultralytics."""
        for model_name in models_to_sync:
            cwd = os.getcwd()
            try:
                self.logger.info("Hot-syncing model asset: %s", model_name)
                os.chdir(self.target_path)
                model = YOLO(model_name)
                del model
                self.logger.info("Model asset sync successful: %s", model_name)
            except Exception as exc:
                self.logger.error(
                    "Model asset sync failed: %s (%s)",
                    model_name,
                    exc,
                    exc_info=True,
                )
            finally:
                os.chdir(cwd)

    def _calculate_sha256(self, file_path: str | Path) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as handle:
            for byte_block in iter(lambda: handle.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _load_config_manager(self) -> Any:
        try:
            from yolov8.utils.config import get_config_manager

            return get_config_manager()
        except Exception:
            return None

    def _cfg_get(self, key: str, default: Any = None) -> Any:
        if self.config is None:
            return default
        try:
            return self.config.get(key, default)
        except TypeError:
            return self.config.get(key, default=default)
        except Exception:
            return default

    def _load_cloud_manifest(self) -> Optional[Dict[str, Any]]:
        if not self.cloud_manifest_url:
            return None
        response = requests.get(self.cloud_manifest_url, timeout=self.request_timeout_sec)
        response.raise_for_status()
        return response.json()

    def _iter_manifest_models(self, manifest: Any) -> List[Dict[str, str]]:
        if isinstance(manifest, dict):
            raw_items = manifest.get("models", manifest)
            if isinstance(raw_items, dict):
                raw_items = [
                    {"name": name, **(meta if isinstance(meta, dict) else {"sha256": meta})}
                    for name, meta in raw_items.items()
                ]
        else:
            raw_items = manifest

        if not isinstance(raw_items, list):
            return []

        models = []
        for item in raw_items:
            if isinstance(item, str):
                models.append({"name": item})
                continue
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("filename") or item.get("path") or item.get("model")
            if not name:
                continue
            models.append(
                {
                    "name": str(name),
                    "sha256": str(item.get("sha256") or item.get("hash") or item.get("checksum") or ""),
                }
            )
        return models


if __name__ == "__main__":
    hub = AssetHub()
    missing = hub.check_for_updates()
    if missing:
        hub.hot_sync(missing)
