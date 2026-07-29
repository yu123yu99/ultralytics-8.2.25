"""Federated server checkpoint loading and atomic persistence."""

from __future__ import annotations

import copy
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.security import safe_torch_load


logger = logging.getLogger(__name__)


class FederatedCheckpointStore:
    """Preserve the input checkpoint shape while atomically replacing its state."""

    def __init__(
        self,
        path: str | Path,
        retry_settings: FilesystemRetrySettings | None = None,
    ) -> None:
        self.path = Path(path)
        self._retry_settings = retry_settings or load_filesystem_retry_settings()
        self._template: Any = None
        self._kind = ""

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._retry_settings,
        )

    def load(self) -> dict[str, torch.Tensor]:
        if not self.path.is_file():
            raise FileNotFoundError(f"全局模型文件不存在: {self.path}")

        checkpoint = safe_torch_load(self.path, map_location="cpu")
        self._template = checkpoint
        state: Any
        if isinstance(checkpoint, Mapping) and "model" in checkpoint:
            model = checkpoint["model"]
            state = model.state_dict() if hasattr(model, "state_dict") else model
            self._kind = (
                "model_wrapper_object"
                if hasattr(model, "state_dict")
                else "model_wrapper"
            )
        elif isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
            self._kind = "state_dict_wrapper"
        elif (
            isinstance(checkpoint, Mapping)
            and checkpoint
            and all(isinstance(value, torch.Tensor) for value in checkpoint.values())
        ):
            state = checkpoint
            self._kind = "bare_state"
        elif hasattr(checkpoint, "state_dict"):
            state = checkpoint.state_dict()
            self._kind = "model_object"
        else:
            raise TypeError("全局模型检查点未提供有效 state_dict")

        if not isinstance(state, Mapping) or not state:
            raise TypeError("全局模型 state_dict 必须是非空映射")
        normalized: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if not isinstance(key, str) or not key:
                raise TypeError("全局模型参数名称必须是非空字符串")
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"全局模型参数 {key} 必须是张量")
            normalized[key] = value.detach().cpu().clone()
        return normalized

    def save(
        self,
        state: Mapping[str, torch.Tensor],
        *,
        metadata: Mapping[str, Any],
    ) -> None:
        output = self._build_output(state, metadata)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            torch.save(output, temporary_path)
            self._replace(temporary_path, self.path)
            temporary_path = None
            self._template = output
        finally:
            if temporary_path is not None:
                try:
                    retry_filesystem_access_error(
                        lambda: temporary_path.unlink(missing_ok=True),
                        self._retry_settings,
                    )
                except OSError:
                    logger.warning(
                        "Failed to remove federated checkpoint temporary file %s",
                        temporary_path,
                        exc_info=True,
                    )

    def _build_output(
        self,
        state: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
    ) -> Any:
        state_copy = {key: value.detach().cpu().clone() for key, value in state.items()}
        if self._kind == "model_wrapper":
            output = dict(self._template)
            output["model"] = state_copy
            output.update(metadata)
            return output
        if self._kind == "state_dict_wrapper":
            output = dict(self._template)
            output["state_dict"] = state_copy
            output.update(metadata)
            return output
        if self._kind == "bare_state":
            return state_copy
        if self._kind == "model_wrapper_object":
            output = dict(self._template)
            model = copy.deepcopy(self._template["model"])
            model.load_state_dict(state_copy)
            output["model"] = model
            output.update(metadata)
            return output
        if self._kind == "model_object":
            model = copy.deepcopy(self._template)
            model.load_state_dict(state_copy)
            return model
        raise RuntimeError("全局模型检查点尚未加载")


__all__ = ["FederatedCheckpointStore"]
