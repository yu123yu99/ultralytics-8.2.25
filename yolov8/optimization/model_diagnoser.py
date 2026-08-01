#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型诊断器 (model_diagnoser.py)
由性能分析智能体维护 — 严禁修改 YOLO 推理核心

职责：
  - Grad-CAM / GradCAM++ 激活热力图可视化（解释模型决策依据）
  - 前向传播 NaN/Inf 异常监控（梯度爆炸/消失阻断）
  - 逐层参数统计（权重均值、标准差、稀疏率等"体检指标"）
  - Bad-Case 挖掘：挑选低置信度/漏检样本，辅助主动学习

所有路径和阈值参数均从 ConfigManager 读取，禁止硬编码。
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.inference_config import build_inference_params

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置读取辅助
# ---------------------------------------------------------------------------

try:
    from yolov8.utils.config import ConfigManager, config as _global_config
except ImportError:
    _global_config = None
    ConfigManager = None  # type: ignore


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Grad-CAM 核心实现
# ---------------------------------------------------------------------------

class _GradCamHook:
    """
    PyTorch 前向/反向钩子，用于捕获指定层的激活图和梯度。
    设计为上下文管理器：退出时自动移除 hook，避免内存泄漏。
    """

    def __init__(self, layer: nn.Module) -> None:
        self._layer = layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fh = layer.register_forward_hook(self._save_activation)
        self._bh = layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(
        self,
        _module: nn.Module,
        _inp: Tuple,
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_in: Tuple,
        grad_out: Tuple,
    ) -> None:
        self._gradients = grad_out[0].detach()

    @property
    def activations(self) -> Optional[torch.Tensor]:
        return self._activations

    @property
    def gradients(self) -> Optional[torch.Tensor]:
        return self._gradients

    def remove(self) -> None:
        self._fh.remove()
        self._bh.remove()

    def __enter__(self) -> "_GradCamHook":
        return self

    def __exit__(self, *_) -> None:
        self.remove()


def compute_gradcam(
    activations: torch.Tensor,
    gradients: torch.Tensor,
    target_size: Tuple[int, int],
) -> np.ndarray:
    """
    根据激活图和梯度计算 Grad-CAM 热力图。

    Args:
        activations: 前向激活张量 [B, C, H, W]
        gradients:   反向梯度张量 [B, C, H, W]
        target_size: 目标输出尺寸 (width, height)

    Returns:
        归一化热力图 np.ndarray [H, W]，值域 [0, 1]
    """
    # 全局平均池化权重
    weights = gradients.mean(dim=(-1, -2), keepdim=True)  # [B, C, 1, 1]
    cam = (weights * activations).sum(dim=1, keepdim=True)  # [B, 1, H, W]
    cam = torch.relu(cam).squeeze().cpu().numpy()

    # 归一化
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    # 上采样到原图尺寸
    cam_resized = cv2.resize(cam, target_size, interpolation=cv2.INTER_LINEAR)
    return cam_resized.astype(np.float32)


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    将 Grad-CAM 热力图叠加到原始图像上，生成可视化结果。

    Args:
        image:    原始 BGR 图像 [H, W, 3]
        heatmap:  归一化热力图 [H, W]，值域 [0, 1]
        alpha:    热力图透明度（0=全透明, 1=全不透明）
        colormap: OpenCV 色彩映射

    Returns:
        叠加后的 BGR 图像 [H, W, 3]
    """
    heat_uint8 = (heatmap * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_uint8, colormap)
    overlay = cv2.addWeighted(image, 1 - alpha, colored, alpha, 0)
    return overlay


# ---------------------------------------------------------------------------
# NaN/Inf 异常监控钩子
# ---------------------------------------------------------------------------

class _NanInfMonitor:
    """
    对模型每一层的输出注册前向钩子，检测 NaN/Inf 异常。
    检测到异常时记录层名和异常类型，不中断推理流程（可选）。
    """

    def __init__(self, model: nn.Module, raise_on_error: bool = False) -> None:
        self._raise = raise_on_error
        self._hooks: List[Any] = []
        self.anomalies: List[Dict[str, str]] = []
        self._register(model)

    def _register(self, model: nn.Module) -> None:
        for name, module in model.named_modules():
            h = module.register_forward_hook(self._make_hook(name))
            self._hooks.append(h)

    def _make_hook(self, layer_name: str):
        def hook(_module, _inp, output):
            if not isinstance(output, torch.Tensor):
                return
            if torch.isnan(output).any():
                msg = f"⚠️ NaN 检测到：层={layer_name}"
                logger.warning(msg)
                self.anomalies.append({"layer": layer_name, "issue": "NaN"})
                if self._raise:
                    raise RuntimeError(msg)
            if torch.isinf(output).any():
                msg = f"⚠️ Inf 检测到：层={layer_name}"
                logger.warning(msg)
                self.anomalies.append({"layer": layer_name, "issue": "Inf"})
                if self._raise:
                    raise RuntimeError(msg)
        return hook

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __enter__(self) -> "_NanInfMonitor":
        return self

    def __exit__(self, *_) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 主诊断器类
# ---------------------------------------------------------------------------

class ModelDiagnoser:
    """
    YOLO 模型诊断器 — 解决"模型黑盒"问题。

    功能：
        1. Grad-CAM 热力图可视化
        2. 前向传播 NaN/Inf 异常监控
        3. 逐层参数体检（均值/标准差/稀疏率）
        4. Bad-Case 挖掘（低置信度样本收集）

    示例用法::

        from yolov8.optimization.model_diagnoser import ModelDiagnoser
        diagnoser = ModelDiagnoser("yolov8/weights/yolov8n.pt")

        # 热力图可视化
        heatmap_img = diagnoser.gradcam("image.jpg", target_layer="model.22")
        cv2.imwrite("heatmap.jpg", heatmap_img)

        # NaN/Inf 监控
        report = diagnoser.monitor_nan_inf("image.jpg")
        print(report)

        # 层参数体检
        stats = diagnoser.inspect_layer_stats()
    """

    def __init__(
        self,
        model_path: str,
        cfg: Optional[Any] = None,
        logger_inst: Optional[logging.Logger] = None,
        *,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        """
        初始化诊断器。

        Args:
            model_path:   YOLO 模型权重路径（.pt 文件）。
            cfg:          ConfigManager 实例（None 则读取全局配置）。
            logger_inst:  日志记录器（None 则创建默认）。
        """
        self.model_path = model_path
        self._cfg = cfg or _global_config
        self._runtime_factory = runtime_factory
        self.logger = logger_inst or logging.getLogger(__name__)

        # 从配置读取参数
        inference_params = build_inference_params(self._cfg or {})
        self.device = self._resolve_device(inference_params["device"])
        self.conf_threshold: float = float(inference_params["conf"])
        self.imgsz: int = int(inference_params["imgsz"])
        self.output_dir = Path(
            _cfg_get(self._cfg, "paths.output", default="runs") or "runs"
        ) / "diagnosis"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 延迟加载模型
        self._yolo_model: Optional[Any] = None
        self._torch_model: Optional[nn.Module] = None

        self.logger.info(
            f"[ModelDiagnoser] 初始化完成: model={model_path}, device={self.device}"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def gradcam(
        self,
        image_path: str,
        target_layer: Optional[str] = None,
        alpha: float = 0.5,
        save: bool = True,
    ) -> np.ndarray:
        """
        对单张图片执行 Grad-CAM 可视化，返回叠加热力图的 BGR 图像。

        Args:
            image_path:   输入图片路径。
            target_layer: 目标层名称（如 'model.22.cv3'）。
                          None 则自动选择最后一个卷积层。
            alpha:        热力图叠加透明度。
            save:         是否保存结果到 output_dir。

        Returns:
            热力图叠加图像 [H, W, 3]（BGR）。
        """
        self.logger.info(f"[Diagnoser] Grad-CAM: {image_path}")
        torch_model = self._get_torch_model()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"无法读取图片: {image_path}")

        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self._preprocess_image(img_rgb).to(self.device)

        # 选择目标层
        layer = self._find_target_layer(torch_model, target_layer)
        layer_name = target_layer or "auto"

        torch_model.eval()
        # 需要梯度以计算 Grad-CAM
        img_tensor.requires_grad_(True)

        with _GradCamHook(layer) as hook:
            with torch.enable_grad():
                output = torch_model(img_tensor)
                # 取最大激活的目标类别得分作为反向传播目标
                score = self._extract_target_score(output)
                if score is not None:
                    torch_model.zero_grad()
                    score.backward(retain_graph=True)

            if hook.activations is None or hook.gradients is None:
                self.logger.warning("[Diagnoser] 未能捕获激活/梯度，返回原图")
                return img_bgr

            heatmap = compute_gradcam(
                hook.activations, hook.gradients, target_size=(w, h)
            )

        result = overlay_heatmap(img_bgr, heatmap, alpha=alpha)

        if save:
            stem = Path(image_path).stem
            out_path = self.output_dir / f"gradcam_{stem}_{layer_name}.jpg"
            cv2.imwrite(str(out_path), result)
            self.logger.info(f"[Diagnoser] Grad-CAM 已保存: {out_path}")

        return result

    def monitor_nan_inf(
        self,
        image_path: str,
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        """
        对单张图片做前向推理，并检测每一层是否产生 NaN/Inf。

        Args:
            image_path:     输入图片路径。
            raise_on_error: True 则检测到异常立即抛出 RuntimeError。

        Returns:
            诊断报告字典::

                {
                    "status": "ok" | "anomaly_detected",
                    "anomalies": [{"layer": str, "issue": "NaN"|"Inf"}, ...],
                    "total_layers_checked": int,
                }
        """
        self.logger.info(f"[Diagnoser] NaN/Inf 监控: {image_path}")
        torch_model = self._get_torch_model()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"无法读取图片: {image_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self._preprocess_image(img_rgb).to(self.device)

        total_layers = sum(1 for _ in torch_model.modules())

        with _NanInfMonitor(torch_model, raise_on_error=raise_on_error) as monitor:
            with torch.no_grad():
                try:
                    torch_model(img_tensor)
                except RuntimeError as e:
                    if raise_on_error:
                        raise
                    self.logger.error(f"[Diagnoser] 推理中断: {e}")

        status = "ok" if not monitor.anomalies else "anomaly_detected"
        report = {
            "status": status,
            "anomalies": monitor.anomalies,
            "total_layers_checked": total_layers,
        }
        self.logger.info(
            f"[Diagnoser] NaN/Inf 监控完成: status={status}, "
            f"anomalies={len(monitor.anomalies)}"
        )
        return report

    def inspect_layer_stats(self) -> List[Dict[str, Any]]:
        """
        对模型所有含权重的层做统计体检（均值/标准差/稀疏率/参数量）。

        Returns:
            列表，每项为一层的统计字典::

                [
                    {
                        "layer": str,
                        "type": str,
                        "params": int,
                        "weight_mean": float,
                        "weight_std": float,
                        "sparsity": float,  # 接近0的参数比例
                    },
                    ...
                ]
        """
        self.logger.info("[Diagnoser] 开始层参数体检...")
        torch_model = self._get_torch_model()
        stats: List[Dict[str, Any]] = []

        for name, module in torch_model.named_modules():
            if not hasattr(module, "weight") or module.weight is None:
                continue
            w = module.weight.data.float()
            total = w.numel()
            sparsity = (w.abs() < 1e-6).float().mean().item()
            stats.append({
                "layer": name or "root",
                "type": type(module).__name__,
                "params": total,
                "weight_mean": float(w.mean()),
                "weight_std": float(w.std()),
                "sparsity": float(sparsity),
            })

        self.logger.info(f"[Diagnoser] 已检查 {len(stats)} 个含权重层")
        return stats

    def mine_bad_cases(
        self,
        image_paths: List[str],
        conf_threshold: Optional[float] = None,
        save: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        在给定图片列表中挖掘置信度低于阈值的 Bad-Case 样本。

        Args:
            image_paths:    待筛查的图片路径列表。
            conf_threshold: 置信度阈值（None 则使用配置值）。
            save:           True 则将 Bad-Case 列表输出到 output_dir/bad_cases.txt。

        Returns:
            Bad-Case 列表，每项包含 {image, max_conf, num_detections}。
        """
        threshold = conf_threshold if conf_threshold is not None else self.conf_threshold
        self.logger.info(
            f"[Diagnoser] Bad-Case 挖掘: 共 {len(image_paths)} 张, "
            f"conf_threshold={threshold}"
        )
        yolo = self._get_yolo_model()
        bad_cases: List[Dict[str, Any]] = []

        for img_path in image_paths:
            try:
                results = yolo(img_path, verbose=False)
                r = results[0]
                boxes = r.boxes
                if boxes is None or len(boxes) == 0:
                    bad_cases.append({
                        "image": img_path,
                        "max_conf": 0.0,
                        "num_detections": 0,
                        "reason": "no_detection",
                    })
                    continue
                max_conf = float(boxes.conf.max())
                if max_conf < threshold:
                    bad_cases.append({
                        "image": img_path,
                        "max_conf": max_conf,
                        "num_detections": len(boxes),
                        "reason": "low_confidence",
                    })
            except Exception as exc:
                self.logger.warning(f"[Diagnoser] Bad-Case 检测失败: {img_path} — {exc}")

        self.logger.info(f"[Diagnoser] 发现 {len(bad_cases)} 个 Bad-Case")

        if save and bad_cases:
            out_file = self.output_dir / "bad_cases.txt"
            lines = [
                f"{bc['image']}\tmax_conf={bc['max_conf']:.3f}\t"
                f"dets={bc['num_detections']}\treason={bc['reason']}"
                for bc in bad_cases
            ]
            out_file.write_text("\n".join(lines), encoding="utf-8")
            self.logger.info(f"[Diagnoser] Bad-Case 列表已保存: {out_file}")

        return bad_cases

    # ------------------------------------------------------------------
    # 私有工具方法
    # ------------------------------------------------------------------

    def _resolve_device(self, device_str: str) -> str:
        if device_str == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return device_str

    def _get_yolo_model(self) -> Any:
        """延迟加载 YOLO 模型（用于推理接口）。"""
        if self._yolo_model is None:
            self._yolo_model = load_raw_inference_runtime(
                self.model_path,
                self._cfg,
                device=self.device,
                runtime_factory=self._runtime_factory,
            )
            self.logger.info(f"[Diagnoser] YOLO 模型已加载: {self.model_path}")
        return self._yolo_model

    def _get_torch_model(self) -> nn.Module:
        """延迟获取底层 PyTorch nn.Module，并移至目标设备。"""
        if self._torch_model is None:
            yolo = self._get_yolo_model()
            try:
                model_wrapper = getattr(yolo, "model", None)
                nested_model = getattr(model_wrapper, "model", None)
                torch_model = (
                    nested_model
                    if isinstance(nested_model, nn.Module)
                    else model_wrapper
                )
                if not isinstance(torch_model, nn.Module):
                    raise TypeError("诊断模型没有公开 PyTorch nn.Module")
                self._torch_model = torch_model.to(self.device)
                self._torch_model.eval()
            except Exception:
                self.close()
                raise
        return self._torch_model

    def close(self) -> None:
        """释放诊断器持有的推理运行时。"""

        runtime = self._yolo_model
        self._yolo_model = None
        self._torch_model = None
        close = getattr(runtime, "close", None) or getattr(
            runtime,
            "release",
            None,
        )
        if callable(close):
            close()

    release = close

    def __enter__(self) -> "ModelDiagnoser":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _preprocess_image(self, img_rgb: np.ndarray) -> torch.Tensor:
        """将 HxWx3 uint8 RGB 图像转换为归一化的模型输入张量。"""
        imgsz: int = self.imgsz
        img_resized = cv2.resize(img_rgb, (imgsz, imgsz))
        img_float = img_resized.astype(np.float32) / 255.0
        # HWC -> CHW -> BCHW
        tensor = torch.from_numpy(img_float).permute(2, 0, 1).unsqueeze(0)
        return tensor

    def _find_target_layer(
        self,
        model: nn.Module,
        layer_name: Optional[str],
    ) -> nn.Module:
        """
        按名称查找目标层；未指定时自动选取最后一个卷积层。
        """
        if layer_name is not None:
            # 按点分路径逐层查找
            parts = layer_name.split(".")
            cur: Any = model
            try:
                for part in parts:
                    if part.isdigit():
                        cur = cur[int(part)]
                    else:
                        cur = getattr(cur, part)
                if isinstance(cur, nn.Module):
                    return cur
            except (AttributeError, IndexError, TypeError):
                pass
            self.logger.warning(
                f"[Diagnoser] 层 '{layer_name}' 未找到，回退到自动选择"
            )

        # 自动选最后一个 Conv2d
        last_conv: Optional[nn.Module] = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is not None:
            return last_conv

        # 终极回退：返回模型本身
        warnings.warn(
            "[ModelDiagnoser] 未能找到合适的卷积层，Grad-CAM 质量可能较低",
            UserWarning,
            stacklevel=4,
        )
        return model

    @staticmethod
    def _extract_target_score(output: Any) -> Optional[torch.Tensor]:
        """
        从模型原始输出提取可反向传播的目标分数。
        YOLO 的输出格式多样，此处做安全的鸭子类型提取。
        """
        try:
            # YOLOv8 内部 backbone 输出可能是 Tensor 或 tuple/list
            if isinstance(output, torch.Tensor):
                return output.max()
            if isinstance(output, (list, tuple)):
                for item in output:
                    if isinstance(item, torch.Tensor):
                        return item.max()
        except Exception as exc:
            logging.getLogger(__name__).debug("Unable to extract target score from model output: %s", exc)
        return None
