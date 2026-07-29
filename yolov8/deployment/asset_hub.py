#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model asset inventory and transactional hot-sync helpers."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import requests
from ultralytics import YOLO

from yolov8.deployment.asset_hub_config import (
    _asset_name,
    load_asset_hub_config,
)

logger = logging.getLogger(__name__)


class AssetHubError(RuntimeError):
    """Raised when an asset manifest or synchronization transaction is invalid."""


class AssetHub:
    """Manage local model assets and an optional remote manifest."""

    def __init__(
        self,
        target_path: Optional[str] = None,
        logger_override: Optional[logging.Logger] = None,
        config_manager: Any = None,
    ) -> None:
        self.logger = logger_override or logger
        self.config = (
            config_manager
            if config_manager is not None
            else self._load_config_manager()
        )
        self._settings = load_asset_hub_config(self.config)
        selected_target = (
            target_path if target_path is not None else self._settings.target_path
        )
        self.target_path = self._prepare_target_directory(selected_target)
        self.manifest_path = self.target_path / "manifest.json"
        self.cloud_manifest_url = self._settings.cloud_manifest_url
        self.request_timeout_sec = self._settings.request_timeout_sec
        self.core_models = list(self._settings.core_models)
        self._lock = threading.RLock()
        self._manifest_hashes: Dict[str, str] = {}
        self._manifest_names: set[str] = set()
        self._manifest_loaded = False

    def get_local_inventory(self) -> Dict[str, str]:
        """Return valid local model files mapped to SHA-256 hashes."""
        inventory: Dict[str, str] = {}
        with self._lock:
            for candidate in self.target_path.iterdir():
                if (
                    candidate.is_symlink()
                    or not candidate.is_file()
                    or candidate.suffix.lower() not in self._settings.allowed_extensions
                ):
                    continue
                try:
                    if candidate.stat().st_size <= 0:
                        continue
                    inventory[candidate.name] = self._calculate_sha256(candidate)
                except OSError as exc:
                    self.logger.warning(
                        "Skipping unreadable model asset %s: %s",
                        candidate,
                        exc,
                    )
        return inventory

    def check_for_updates(self) -> List[str]:
        """Return assets that are missing or differ from the remote manifest."""
        with self._lock:
            local_inventory = self.get_local_inventory()
            manifest = self._load_cloud_manifest()
            if manifest is None:
                self._manifest_hashes = {}
                self._manifest_names = set()
                self._manifest_loaded = True
                return [
                    model for model in self.core_models if model not in local_inventory
                ]

            models = self._iter_manifest_models(manifest)
            self._remember_manifest(models)
            updates = []
            for item in models:
                name = item["name"]
                expected_hash = item["sha256"]
                local_hash = local_inventory.get(name)
                if local_hash is None or (
                    expected_hash and not hmac.compare_digest(local_hash, expected_hash)
                ):
                    updates.append(name)
            return updates

    def hot_sync(self, models_to_sync: List[str]) -> Dict[str, bool]:
        """Transactionally download assets and return per-model outcomes."""
        if isinstance(models_to_sync, (str, bytes)) or not isinstance(
            models_to_sync, (list, tuple)
        ):
            raise TypeError("models_to_sync must be a list of model names")

        outcomes: Dict[str, bool] = {}
        normalized_models = []
        for raw_name in models_to_sync:
            display_name = raw_name if isinstance(raw_name, str) else repr(raw_name)
            try:
                name = _asset_name(
                    raw_name,
                    self._settings.allowed_extensions,
                )
            except ValueError as exc:
                outcomes[display_name] = False
                self.logger.error("Invalid model asset name: %s", exc)
                continue
            if name not in normalized_models:
                normalized_models.append(name)

        with self._lock:
            if self.cloud_manifest_url and not self._manifest_loaded:
                manifest = self._load_cloud_manifest()
                if manifest is None:
                    raise AssetHubError("Configured cloud manifest is unavailable")
                self._remember_manifest(self._iter_manifest_models(manifest))

            for model_name in normalized_models:
                if self.cloud_manifest_url and model_name not in self._manifest_names:
                    outcomes[model_name] = False
                    self.logger.error(
                        "Model asset is not present in the configured manifest: %s",
                        model_name,
                    )
                    continue
                try:
                    self.logger.info(
                        "Hot-syncing model asset: %s",
                        model_name,
                    )
                    self._sync_one(
                        model_name,
                        self._manifest_hashes.get(model_name, ""),
                    )
                    outcomes[model_name] = True
                    self.logger.info(
                        "Model asset sync successful: %s",
                        model_name,
                    )
                except Exception as exc:
                    outcomes[model_name] = False
                    self.logger.error(
                        "Model asset sync failed: %s (%s)",
                        model_name,
                        exc,
                        exc_info=True,
                    )
        return outcomes

    def _sync_one(self, model_name: str, expected_hash: str) -> None:
        destination = self.target_path / model_name
        if destination.is_symlink():
            raise AssetHubError(
                f"Refusing to replace symlink model asset: {destination}"
            )
        if destination.exists() and not destination.is_file():
            raise AssetHubError(f"Model asset destination is not a file: {destination}")

        backup: Optional[Path] = None
        if destination.exists():
            backup = destination.with_name(
                f".{destination.name}.asset-backup-{uuid4().hex}"
            )
            os.replace(destination, backup)

        try:
            downloaded_model = YOLO(str(destination))
            del downloaded_model
            self._validate_downloaded_asset(destination, expected_hash)
        except Exception:
            try:
                if destination.is_symlink() or destination.is_file():
                    destination.unlink(missing_ok=True)
                if backup is not None and backup.exists():
                    os.replace(backup, destination)
            except Exception as restore_exc:
                raise AssetHubError(
                    "Asset sync failed and the previous model could not be "
                    f"restored; backup remains at {backup}"
                ) from restore_exc
            raise
        else:
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except OSError as exc:
                    self.logger.warning(
                        "Synchronized asset is valid but backup cleanup failed "
                        "for %s: %s",
                        backup,
                        exc,
                    )

    def _validate_downloaded_asset(
        self,
        path: Path,
        expected_hash: str,
    ) -> None:
        if path.is_symlink():
            raise AssetHubError(f"Downloaded model asset must not be a symlink: {path}")
        if not path.exists() or not path.is_file():
            raise AssetHubError(
                f"Downloader did not create the requested model asset: {path}"
            )
        if path.stat().st_size <= 0:
            raise AssetHubError(f"Downloaded model asset is empty: {path}")
        actual_hash = self._calculate_sha256(path)
        if expected_hash and not hmac.compare_digest(
            actual_hash,
            expected_hash,
        ):
            raise AssetHubError(
                "Downloaded model asset hash mismatch: "
                f"expected {expected_hash}, got {actual_hash}"
            )

    def _calculate_sha256(self, file_path: str | Path) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as handle:
            for byte_block in iter(
                lambda: handle.read(self._settings.hash_chunk_bytes),
                b"",
            ):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _load_config_manager(self) -> Any:
        try:
            from yolov8.utils.config import get_config_manager

            return get_config_manager()
        except Exception:
            return None

    def _load_cloud_manifest(self) -> Optional[Dict[str, Any] | List[Any]]:
        if not self.cloud_manifest_url:
            return None
        response = requests.get(
            self.cloud_manifest_url,
            timeout=self.request_timeout_sec,
            stream=True,
        )
        try:
            response.raise_for_status()
            headers = getattr(response, "headers", {})
            content_length = headers.get("Content-Length") if headers else None
            if content_length:
                try:
                    announced_size = int(content_length)
                except (TypeError, ValueError) as exc:
                    raise AssetHubError(
                        "Cloud manifest returned an invalid Content-Length"
                    ) from exc
                if announced_size > self._settings.max_manifest_bytes:
                    raise AssetHubError("Cloud manifest exceeds configured size limit")

            iterator = getattr(response, "iter_content", None)
            if not callable(iterator):
                return response.json()

            payload = bytearray()
            for chunk in iterator(
                chunk_size=min(
                    self._settings.hash_chunk_bytes,
                    self._settings.max_manifest_bytes,
                )
            ):
                if not chunk:
                    continue
                payload.extend(chunk)
                if len(payload) > self._settings.max_manifest_bytes:
                    raise AssetHubError("Cloud manifest exceeds configured size limit")
            try:
                document = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AssetHubError("Cloud manifest is not valid UTF-8 JSON") from exc
            if not isinstance(document, (dict, list)):
                raise AssetHubError("Cloud manifest must be a JSON object or array")
            return document
        except requests.RequestException as exc:
            raise AssetHubError(f"Cloud manifest request failed: {exc}") from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

    def _iter_manifest_models(self, manifest: Any) -> List[Dict[str, str]]:
        if isinstance(manifest, dict):
            raw_items = manifest.get("models", manifest)
            if isinstance(raw_items, dict):
                raw_items = [
                    {
                        "name": name,
                        **(
                            metadata
                            if isinstance(metadata, dict)
                            else {"sha256": metadata}
                        ),
                    }
                    for name, metadata in raw_items.items()
                ]
        else:
            raw_items = manifest

        if not isinstance(raw_items, list):
            raise AssetHubError("Cloud manifest models must be a list or name mapping")
        if len(raw_items) > self._settings.max_manifest_models:
            raise AssetHubError("Cloud manifest exceeds configured model count limit")

        models: List[Dict[str, str]] = []
        seen: Dict[str, str] = {}
        for index, item in enumerate(raw_items):
            if isinstance(item, str):
                raw_name = item
                raw_hash = ""
            elif isinstance(item, dict):
                raw_name = (
                    item.get("name")
                    or item.get("filename")
                    or item.get("path")
                    or item.get("model")
                )
                raw_hash = (
                    item.get("sha256") or item.get("hash") or item.get("checksum") or ""
                )
            else:
                raise AssetHubError(f"Cloud manifest item {index} has an invalid type")

            try:
                name = _asset_name(
                    raw_name,
                    self._settings.allowed_extensions,
                )
            except ValueError as exc:
                raise AssetHubError(
                    f"Cloud manifest item {index} has an invalid name"
                ) from exc
            if not isinstance(raw_hash, str):
                raise AssetHubError(f"Cloud manifest hash for {name} must be a string")
            expected_hash = raw_hash.strip().lower()
            if expected_hash and (
                len(expected_hash) != 64
                or any(
                    character not in "0123456789abcdef" for character in expected_hash
                )
            ):
                raise AssetHubError(f"Cloud manifest hash for {name} is not SHA-256")
            if name in seen:
                if seen[name] != expected_hash:
                    raise AssetHubError(
                        f"Cloud manifest contains conflicting entries for {name}"
                    )
                continue
            seen[name] = expected_hash
            models.append({"name": name, "sha256": expected_hash})
        return models

    def _remember_manifest(self, models: List[Dict[str, str]]) -> None:
        self._manifest_hashes = {
            item["name"]: item["sha256"] for item in models if item["sha256"]
        }
        self._manifest_names = {item["name"] for item in models}
        self._manifest_loaded = True

    @staticmethod
    def _prepare_target_directory(path_value: Any) -> Path:
        if isinstance(path_value, os.PathLike):
            path_value = os.fspath(path_value)
        if not isinstance(path_value, str) or not path_value.strip():
            raise ValueError("asset_hub target_path must be a non-empty path")
        candidate = Path(path_value.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        if candidate.is_symlink():
            raise ValueError("asset_hub target_path must not be a symlink")
        candidate.mkdir(parents=True, exist_ok=True)
        if not candidate.is_dir():
            raise ValueError("asset_hub target_path must be a directory")
        return candidate.resolve()


if __name__ == "__main__":
    hub = AssetHub()
    missing = hub.check_for_updates()
    if missing:
        hub.hot_sync(missing)


__all__ = ["AssetHub", "AssetHubError"]
