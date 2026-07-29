#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联邦客户端本地训练、隐私更新提取和原子权重应用。"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.security import safe_torch_load


_CONFIG_PREFIX = "experimental.federated.client"
logger = logging.getLogger(__name__)


def _required_float(config: Any, name: str) -> float:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"缺少联邦客户端配置: {key}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须是有限数值") from exc
    if not np.isfinite(number):
        raise ValueError(f"{key} 必须是有限数值")
    return number


class FederatedClient:
    """对本地模型更新执行 L1 裁剪和拉普拉斯隐私扰动。"""

    def __init__(
        self,
        model_path: str,
        privacy_epsilon: float | None = None,
        *,
        config: Any = None,
        rng: Any = None,
    ) -> None:
        normalized_path = str(model_path or "").strip()
        if not normalized_path:
            raise ValueError("model_path 不能为空")
        self.model_path = normalized_path
        self._config = config if config is not None else get_config_manager()
        configured_epsilon = _required_float(
            self._config,
            "privacy_epsilon",
        )
        self.epsilon = (
            configured_epsilon if privacy_epsilon is None else float(privacy_epsilon)
        )
        self.l1_clip_norm = _required_float(self._config, "l1_clip_norm")
        self.global_learning_rate = _required_float(
            self._config,
            "global_learning_rate",
        )
        self._filesystem_retry_settings = load_filesystem_retry_settings(
            self._config
        )
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("privacy_epsilon 必须大于 0")
        if self.l1_clip_norm <= 0:
            raise ValueError("l1_clip_norm 必须大于 0")
        if self.global_learning_rate <= 0:
            raise ValueError("global_learning_rate 必须大于 0")
        self._rng = rng if rng is not None else np.random.default_rng()

    def extract_gradients(
        self,
        old_state_dict: dict[str, torch.Tensor],
        new_state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """提取浮点权重差，按全更新 L1 范数裁剪后注入拉普拉斯噪声。"""
        if not isinstance(old_state_dict, dict) or not isinstance(new_state_dict, dict):
            raise TypeError("模型状态必须是字典")
        if set(old_state_dict) != set(new_state_dict):
            missing = sorted(set(old_state_dict) ^ set(new_state_dict))
            raise ValueError(f"联邦模型状态键不一致: {missing}")

        differences: dict[str, torch.Tensor] = {}
        total_l1 = 0.0
        for key, old_value in old_state_dict.items():
            new_value = new_state_dict[key]
            if not isinstance(old_value, torch.Tensor) or not isinstance(
                new_value,
                torch.Tensor,
            ):
                raise TypeError(f"模型状态 {key} 必须是张量")
            if old_value.shape != new_value.shape:
                raise ValueError(f"模型状态 {key} 的形状不一致")
            if old_value.is_floating_point() != new_value.is_floating_point():
                raise TypeError(f"模型状态 {key} 的数值类型不一致")
            if not old_value.is_floating_point():
                continue

            difference = (
                new_value.detach().to(
                    device=old_value.device,
                    dtype=old_value.dtype,
                )
                - old_value.detach()
            )
            if not torch.isfinite(difference).all():
                raise ValueError(f"模型状态 {key} 的更新包含 NaN 或无穷值")
            differences[key] = difference
            total_l1 += float(difference.abs().sum().item())

        if not differences:
            raise ValueError("模型状态中没有可聚合的浮点参数")
        clip_scale = min(1.0, self.l1_clip_norm / total_l1) if total_l1 > 0 else 1.0
        noise_scale = self.l1_clip_norm / self.epsilon
        gradients: dict[str, torch.Tensor] = {}
        for key, difference in differences.items():
            noise = torch.as_tensor(
                self._rng.laplace(
                    0.0,
                    noise_scale,
                    size=tuple(difference.shape),
                ),
                dtype=difference.dtype,
                device=difference.device,
            )
            gradients[key] = difference * clip_scale + noise
        return gradients

    def get_model_fingerprint(self) -> str:
        """计算本地权重文件的 SHA-256 指纹。"""
        model_file = Path(self.model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"本地模型文件不存在: {model_file}")
        sha256_hash = hashlib.sha256()
        with model_file.open("rb") as stream:
            for byte_block in iter(lambda: stream.read(1024 * 1024), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def apply_global_update(
        self,
        global_gradients: dict[str, torch.Tensor],
        learning_rate: float | None = None,
    ) -> bool:
        """完整校验聚合梯度，并原子写回本地模型。"""
        rate = (
            self.global_learning_rate if learning_rate is None else float(learning_rate)
        )
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("learning_rate 必须大于 0")
        if not isinstance(global_gradients, dict) or not global_gradients:
            raise ValueError("global_gradients 必须是非空字典")

        model_file = Path(self.model_path)
        temporary_path: Path | None = None
        try:
            checkpoint = safe_torch_load(model_file, map_location="cpu")
            if isinstance(checkpoint, dict) and "model" in checkpoint:
                model_payload = checkpoint["model"]
                state_dict = (
                    model_payload.state_dict()
                    if hasattr(model_payload, "state_dict")
                    else model_payload
                )
            elif isinstance(checkpoint, dict):
                model_payload = None
                state_dict = checkpoint
            else:
                model_payload = checkpoint
                state_dict = checkpoint.state_dict()
            if not isinstance(state_dict, dict):
                raise TypeError("本地模型未提供有效 state_dict")

            updated_state = dict(state_dict)
            for key, gradient in global_gradients.items():
                if key not in state_dict:
                    raise KeyError(f"全局更新包含未知模型参数: {key}")
                target = state_dict[key]
                if not isinstance(target, torch.Tensor) or not isinstance(
                    gradient,
                    torch.Tensor,
                ):
                    raise TypeError(f"全局更新 {key} 必须对应张量参数")
                if target.shape != gradient.shape:
                    raise ValueError(f"全局更新 {key} 的形状不匹配")
                if not target.is_floating_point() or not gradient.is_floating_point():
                    raise TypeError(f"全局更新 {key} 必须是浮点张量")
                if not torch.isfinite(gradient).all():
                    raise ValueError(f"全局更新 {key} 包含 NaN 或无穷值")
                updated_state[key] = target + rate * gradient.to(
                    device=target.device,
                    dtype=target.dtype,
                )

            if isinstance(checkpoint, dict) and "model" in checkpoint:
                if hasattr(model_payload, "load_state_dict"):
                    model_payload.load_state_dict(updated_state)
                else:
                    checkpoint["model"] = updated_state
                output_payload = checkpoint
            elif isinstance(checkpoint, dict):
                output_payload = updated_state
            else:
                model_payload.load_state_dict(updated_state)
                output_payload = model_payload

            model_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                prefix=f".{model_file.name}.",
                suffix=".tmp",
                dir=model_file.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            torch.save(output_payload, temporary_path)
            retry_filesystem_access_error(
                lambda: os.replace(temporary_path, model_file),
                self._filesystem_retry_settings,
            )
            temporary_path = None
            return True
        except Exception as exc:
            logger.error("应用联邦全局更新失败: %s", exc, exc_info=True)
            return False
        finally:
            if temporary_path is not None:
                try:
                    retry_filesystem_access_error(
                        lambda: temporary_path.unlink(missing_ok=True),
                        self._filesystem_retry_settings,
                    )
                except OSError:
                    logger.warning(
                        "Failed to remove federated client temporary file %s",
                        temporary_path,
                        exc_info=True,
                    )

    def train_local_epoch(
        self,
        train_loader,
        model,
        criterion,
        optimizer,
        device="cpu",
    ):
        """执行一轮本地分类训练并返回平均损失和准确率。"""
        model.train()
        model.to(device)
        total_loss = 0.0
        correct = 0
        total = 0

        if len(train_loader) == 0:
            raise ValueError("train_loader must contain at least one batch")

        for batch_data, batch_target in train_loader:
            device_data = batch_data.to(device)
            device_target = batch_target.to(device)
            if device_target.size(0) == 0:
                raise ValueError(
                    "train_loader batches must contain at least one target",
                )

            optimizer.zero_grad()
            output = model(device_data)
            loss = criterion(output, device_target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predicted = output.max(1).indices
            total += device_target.size(0)
            correct += predicted.eq(device_target).sum().item()

        if total == 0:
            raise ValueError(
                "train_loader batches must contain at least one target",
            )
        return total_loss / len(train_loader), 100.0 * correct / total

    def prepare_update_package(
        self,
        old_state_dict: dict[str, torch.Tensor],
        new_state_dict: dict[str, torch.Tensor],
        num_samples: int,
        *,
        quality_weight: float | None = None,
        base_round: int | None = None,
    ) -> dict[str, Any]:
        """构造服务器可验证的隐私更新包。"""
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples <= 0
        ):
            raise ValueError("num_samples 必须是正整数")
        gradients = self.extract_gradients(old_state_dict, new_state_dict)
        package = {
            "gradients": gradients,
            "num_samples": num_samples,
            "fingerprint": self.get_model_fingerprint(),
            "epsilon": self.epsilon,
            "clip_norm": self.l1_clip_norm,
            "privacy_mechanism": "laplace_l1",
        }
        if quality_weight is not None:
            try:
                normalized_quality = float(quality_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError("quality_weight 必须是有限正数") from exc
            if (
                isinstance(quality_weight, bool)
                or not np.isfinite(normalized_quality)
                or normalized_quality <= 0
            ):
                raise ValueError("quality_weight 必须是有限正数")
            package["quality_weight"] = normalized_quality
        if base_round is not None:
            if (
                isinstance(base_round, bool)
                or not isinstance(base_round, int)
                or base_round < 0
            ):
                raise ValueError("base_round 必须是非负整数")
            package["base_round"] = base_round
        return package


__all__ = ["FederatedClient"]
