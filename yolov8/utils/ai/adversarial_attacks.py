"""Differentiable adversarial attacks with measurable perturbation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from yolov8.utils.ai.adversarial_config import AdversarialSettings


class AdversarialGradientError(RuntimeError):
    """Raised when a model cannot provide a usable input gradient."""


@dataclass(frozen=True)
class AttackEvidence:
    image: torch.Tensor
    attack_type: str
    epsilon: float
    iterations: int
    perturbation_linf: float
    perturbation_l2: float
    perturbation_rms: float
    gradient_linf: float
    attack_loss_before: float
    attack_loss_after: float


@dataclass(frozen=True)
class _ObjectiveTarget:
    kind: str
    indices: torch.Tensor
    labels: torch.Tensor | None = None
    channel_first: bool = True
    signs: torch.Tensor | None = None


def resolve_torch_device(value: str) -> torch.device:
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if normalized.isdigit():
        normalized = f"cuda:{normalized}"
    elif normalized == "cuda":
        normalized = "cuda:0"
    try:
        device = torch.device(normalized)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"无效的对抗测试设备: {value}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("对抗测试请求CUDA设备，但CUDA当前不可用")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(
                f"对抗测试CUDA设备索引 {index} 超出可用数量 "
                f"{torch.cuda.device_count()}"
            )
    return device


def _prediction_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        if not output.is_floating_point():
            raise AdversarialGradientError("模型预测张量不是浮点类型")
        return output
    if isinstance(output, Mapping):
        for key in ("preds", "prediction", "logits", "output"):
            if key in output:
                try:
                    return _prediction_tensor(output[key])
                except AdversarialGradientError:
                    pass
        values = output.values()
    elif isinstance(output, (list, tuple)):
        values = output
    else:
        raise AdversarialGradientError(
            f"模型输出类型不支持梯度攻击: {type(output).__name__}"
        )
    for value in values:
        try:
            return _prediction_tensor(value)
        except AdversarialGradientError:
            continue
    raise AdversarialGradientError("模型输出中没有可微浮点预测张量")


class GradientAttackEngine:
    """Run FGSM, PGD, and bounded C&W optimization against a torch model."""

    def __init__(
        self,
        model: torch.nn.Module,
        settings: AdversarialSettings,
        device: torch.device,
    ) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("梯度攻击需要 torch.nn.Module")
        self.model = model
        self.settings = settings
        self.device = device
        self.model.to(device)

    def _normalize_dynamic_inference_tensors(self) -> None:
        """Clone predictor-created inference caches into autograd-safe tensors."""

        with torch.inference_mode(False):
            for module in self.model.modules():
                for name, value in tuple(vars(module).items()):
                    if isinstance(value, torch.Tensor) and value.is_inference():
                        setattr(module, name, value.clone())

    def _build_target(self, output: Any) -> _ObjectiveTarget:
        prediction = _prediction_tensor(output).detach()
        if prediction.ndim == 2 and prediction.shape[1] > 1:
            labels = prediction.argmax(dim=1)
            return _ObjectiveTarget(
                kind="classification",
                indices=torch.empty(0, dtype=torch.long, device=prediction.device),
                labels=labels,
            )

        if prediction.ndim == 3 and min(prediction.shape[1:]) > 4:
            channel_first = prediction.shape[1] <= prediction.shape[2]
            scores = (
                prediction[:, 4:, :]
                if channel_first
                else prediction[:, :, 4:]
            )
            flat = scores.reshape(-1)
            count = min(self.settings.objective_top_k, flat.numel())
            if count <= 0:
                raise AdversarialGradientError(
                    "检测模型输出中没有可攻击的置信度通道"
                )
            indices = flat.topk(count).indices
            return _ObjectiveTarget(
                kind="detection",
                indices=indices,
                channel_first=channel_first,
            )

        flat = prediction.reshape(-1)
        count = min(self.settings.objective_top_k, flat.numel())
        if count <= 0:
            raise AdversarialGradientError("模型预测张量为空")
        indices = flat.abs().topk(count).indices
        signs = flat[indices].sign()
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return _ObjectiveTarget(
            kind="generic",
            indices=indices,
            signs=signs,
        )

    @staticmethod
    def _objective(output: Any, target: _ObjectiveTarget) -> torch.Tensor:
        prediction = _prediction_tensor(output)
        if target.kind == "classification":
            assert target.labels is not None
            loss = F.cross_entropy(prediction, target.labels)
        elif target.kind == "detection":
            scores = (
                prediction[:, 4:, :]
                if target.channel_first
                else prediction[:, :, 4:]
            )
            loss = -scores.reshape(-1)[target.indices].mean()
        else:
            assert target.signs is not None
            selected = prediction.reshape(-1)[target.indices]
            loss = -(selected * target.signs).mean()
        if loss.ndim != 0 or not loss.isfinite():
            raise AdversarialGradientError("攻击目标损失不是有限标量")
        return loss

    def _input_gradient(
        self,
        image: torch.Tensor,
        target: _ObjectiveTarget,
    ) -> tuple[torch.Tensor, float]:
        candidate = image.detach().requires_grad_(True)
        loss = self._objective(self.model(candidate), target)
        gradient = torch.autograd.grad(
            loss,
            candidate,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )[0]
        if gradient is None:
            raise AdversarialGradientError("模型没有提供输入梯度")
        if not torch.isfinite(gradient).all():
            raise AdversarialGradientError("模型输入梯度包含非有限值")
        if torch.count_nonzero(gradient).item() == 0:
            raise AdversarialGradientError("模型输入梯度全为零")
        return gradient.detach(), float(loss.detach().item())

    def _loss_value(
        self,
        image: torch.Tensor,
        target: _ObjectiveTarget,
    ) -> float:
        with torch.no_grad():
            loss = self._objective(self.model(image), target)
        return float(loss.item())

    def _fgsm(
        self,
        clean: torch.Tensor,
        target: _ObjectiveTarget,
        epsilon: float,
    ) -> tuple[torch.Tensor, float, int]:
        gradient, loss_before = self._input_gradient(clean, target)
        step_size = epsilon
        for attempt in range(1, self.settings.fgsm_max_backtracks + 2):
            adversarial = (
                clean + step_size * gradient.sign()
            ).clamp(0.0, 1.0)
            if (
                self._loss_value(adversarial, target)
                > loss_before + self.settings.minimum_objective_improvement
            ):
                return adversarial.detach(), loss_before, attempt
            step_size *= 0.5
        raise AdversarialGradientError(
            "FGSM回溯后仍未改善攻击目标"
        )

    def _pgd(
        self,
        clean: torch.Tensor,
        target: _ObjectiveTarget,
        epsilon: float,
    ) -> tuple[torch.Tensor, float, int]:
        if self.settings.pgd_random_start:
            generator = torch.Generator(device=clean.device)
            generator.manual_seed(self.settings.random_seed)
            delta = torch.empty_like(clean).uniform_(
                -epsilon,
                epsilon,
                generator=generator,
            )
            adversarial = (clean + delta).clamp(0.0, 1.0)
        else:
            adversarial = clean.clone()

        loss_before = self._loss_value(clean, target)
        best_loss = loss_before
        best_adversarial = clean.clone()
        for _ in range(self.settings.pgd_steps):
            gradient, _ = self._input_gradient(adversarial, target)
            adversarial = (
                adversarial + self.settings.pgd_step_size * gradient.sign()
            )
            delta = (adversarial - clean).clamp(-epsilon, epsilon)
            adversarial = (clean + delta).clamp(0.0, 1.0).detach()
            candidate_loss = self._loss_value(adversarial, target)
            if candidate_loss > best_loss:
                best_loss = candidate_loss
                best_adversarial = adversarial.clone()
        return best_adversarial, loss_before, self.settings.pgd_steps

    def _cw(
        self,
        clean: torch.Tensor,
        target: _ObjectiveTarget,
        epsilon: float,
    ) -> tuple[torch.Tensor, float, int]:
        delta = torch.nn.Parameter(torch.zeros_like(clean))
        optimizer = torch.optim.Adam(
            [delta],
            lr=self.settings.cw_learning_rate,
        )
        loss_before = self._loss_value(clean, target)
        best_loss = loss_before
        best_adversarial = clean.clone()
        for _ in range(self.settings.cw_steps):
            adversarial = (clean + delta).clamp(0.0, 1.0)
            attack_loss = self._objective(self.model(adversarial), target)
            l2 = delta.flatten(1).square().sum(dim=1).mean()
            objective = (
                self.settings.cw_l2_weight * l2
                - self.settings.cw_attack_weight * attack_loss
            )
            gradient = torch.autograd.grad(
                objective,
                delta,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )[0]
            if gradient is None or not torch.isfinite(gradient).all():
                raise AdversarialGradientError(
                    "C&W优化未获得有限的扰动梯度"
                )
            optimizer.zero_grad(set_to_none=True)
            delta.grad = gradient
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-epsilon, epsilon)
                projected = (clean + delta).clamp(0.0, 1.0)
                delta.copy_(projected - clean)
                candidate_loss = self._loss_value(projected, target)
                if candidate_loss > best_loss:
                    best_loss = candidate_loss
                    best_adversarial = projected.clone()
        return (
            best_adversarial,
            loss_before,
            self.settings.cw_steps,
        )

    def generate(
        self,
        image: torch.Tensor,
        attack_type: str,
        epsilon: float,
    ) -> AttackEvidence:
        if not isinstance(image, torch.Tensor):
            raise TypeError("攻击输入必须是 torch.Tensor")
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("攻击输入必须是单样本 BCHW 张量")
        if not image.is_floating_point():
            raise TypeError("攻击输入必须是浮点张量")
        clean = image.detach().to(self.device)
        if not torch.isfinite(clean).all():
            raise ValueError("攻击输入包含非有限值")
        if clean.min().item() < 0.0 or clean.max().item() > 1.0:
            raise ValueError("攻击输入必须归一化到 [0, 1]")

        was_training = self.model.training
        try:
            self._normalize_dynamic_inference_tensors()
            self.model.eval()
            with torch.no_grad():
                target = self._build_target(self.model(clean))
            initial_gradient, _ = self._input_gradient(clean, target)
            if attack_type == "fgsm":
                adversarial, loss_before, iterations = self._fgsm(
                    clean,
                    target,
                    epsilon,
                )
            elif attack_type == "pgd":
                adversarial, loss_before, iterations = self._pgd(
                    clean,
                    target,
                    epsilon,
                )
            elif attack_type == "cw":
                adversarial, loss_before, iterations = self._cw(
                    clean,
                    target,
                    epsilon,
                )
            else:
                raise ValueError(f"不支持的攻击类型: {attack_type}")
            loss_after = self._loss_value(adversarial, target)
            if (
                loss_after
                <= loss_before + self.settings.minimum_objective_improvement
            ):
                raise AdversarialGradientError(
                    f"{attack_type} 未产生可验证的攻击目标改善"
                )
        finally:
            self.model.train(was_training)

        perturbation = adversarial - clean
        return AttackEvidence(
            image=adversarial.detach(),
            attack_type=attack_type,
            epsilon=epsilon,
            iterations=iterations,
            perturbation_linf=float(perturbation.abs().max().item()),
            perturbation_l2=float(torch.linalg.vector_norm(perturbation).item()),
            perturbation_rms=float(perturbation.square().mean().sqrt().item()),
            gradient_linf=float(initial_gradient.abs().max().item()),
            attack_loss_before=loss_before,
            attack_loss_after=loss_after,
        )


__all__ = [
    "AdversarialGradientError",
    "AttackEvidence",
    "GradientAttackEngine",
    "resolve_torch_device",
]
