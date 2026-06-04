"""yolov8/vision/depth_learning/depth_estimator.py — 由3D视觉智能体维护"""
from __future__ import annotations

import logging
import os
import pathlib
import shutil
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

# ── 工业级隔离：强制 PyTorch Hub 缓存落在项目内部 ─────────────────────────────
# 计算项目根目录（本文件在 yolov8/vision/depth_learning/ 下）
_THIS_FILE  = pathlib.Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[3]          # project root
_HUB_DIR = _PROJECT_ROOT / "yolov8" / "weights" / "hub"


def _ensure_hub_dir_isolated() -> None:
    """
    将 PyTorch Hub 的缓存目录劫持到项目专属文件夹内。
    同时自动迁移 ~/.cache/torch/hub/ 中已有的 MiDaS 缓存，
    避免重复下载。
    """
    import torch

    _HUB_DIR.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(_HUB_DIR))
    logger.debug(f"[DepthEstimator] PyTorch Hub 缓存已重定向 → {_HUB_DIR}")

    # 自动迁移：防止因 C 盘已有缓存而再次下载
    default_cache = pathlib.Path.home() / ".cache" / "torch" / "hub"
    if default_cache.exists():
        for item in default_cache.iterdir():
            dst = _HUB_DIR / item.name
            if not dst.exists():
                try:
                    if item.is_dir():
                        shutil.copytree(str(item), str(dst))
                    else:
                        shutil.copy2(str(item), str(dst))
                    logger.info(
                        f"[DepthEstimator] 已将缓存迁移至项目目录: {item.name}"
                    )
                except Exception as exc:
                    logger.debug(f"[DepthEstimator] 缓存迁移跳过 {item.name}: {exc}")


class DepthEstimator:
    """单目深度估计封装，支持多种后端模型
TensorRT engine > ONNX Runtime > PyTorch Hub 三级自动化降级。
    """

    # 全局类变量，作为单例缓存、防止每帧重复加载
    _global_model      = None    # PyTorch model
    _global_transform  = None    # PyTorch transform
    _global_ort_sess   = None    # ONNX Runtime session
    _global_model_name = None
    _global_backend    = "torch" # "engine" | "onnx" | "torch"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.model_name   = cfg.get("vision.depth.model", "midas")
        self.model_path   = cfg.get("vision.depth.model_path")
        self.device       = cfg.get("vision.depth.device", "cuda")
        self.output_scale = cfg.get("vision.depth.output_scale", 1.0)

    def load(self) -> None:
        """加载深度估计模型。
        自动探测本地并优先使用： TensorRT engine > ONNX Runtime > PyTorch Hub。
        """
        if DepthEstimator._global_model_name == self.model_name:
            return

        from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter
        backend = DepthModelExporter.detect_best_backend("midas_small")
        logger.info(f"[DepthEstimator] 探测到最优后端: {backend}")

        if backend == "engine":
            self._load_tensorrt()
        elif backend == "onnx":
            self._load_onnx()
        else:
            self._load_torch()

    def _load_torch(self) -> None:
        """PyTorch Hub 装载（降级选项）。"""
        try:
            import torch
            _ensure_hub_dir_isolated()
            model = torch.hub.load(
                "intel-isl/MiDaS", "MiDaS_small",
                pretrained=True, trust_repo=True,
            ).to(self.device).eval()
            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", trust_repo=True
            )
            DepthEstimator._global_model      = model
            DepthEstimator._global_transform  = midas_transforms.small_transform
            DepthEstimator._global_model_name = self.model_name
            DepthEstimator._global_backend    = "torch"
            logger.info(f"[DepthEstimator] 已加载 PyTorch 后端 (hub 缓存 → {_HUB_DIR})")
        except Exception as e:
            logger.error(f"[DepthEstimator] PyTorch 加载失败: {e}", exc_info=True)

    def _load_onnx(self) -> None:
        """ONNX Runtime 装载。"""
        try:
            from yolov8.vision.depth_learning.depth_exporter import DepthModelExporter, _EXPORT_DIR
            onnx_path = _EXPORT_DIR / "midas_small.onnx"
            exporter  = DepthModelExporter()
            sess = exporter.load_onnx_session(onnx_path)
            # 同时保留 PyTorch Transform（预处理与后处理依然使用原版本逻辑）
            import torch
            _ensure_hub_dir_isolated()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            DepthEstimator._global_ort_sess   = sess
            DepthEstimator._global_transform  = midas_transforms.small_transform
            DepthEstimator._global_model_name = self.model_name
            DepthEstimator._global_backend    = "onnx"
            logger.info("[DepthEstimator] 已加载 ONNX Runtime 后端")
        except Exception as e:
            logger.error(f"[DepthEstimator] ONNX 加载失败，回退至 PyTorch: {e}")
            self._load_torch()

    def _load_tensorrt(self) -> None:
        """TensorRT 引擎装载，利用 PyTorch CUDA 指针实现 0-copy 高速推理。"""
        try:
            import tensorrt as trt
            import torch
            from yolov8.vision.depth_learning.depth_exporter import _EXPORT_DIR
            
            engine_path = pathlib.Path(self.model_path) if self.model_path else _EXPORT_DIR / "midas_small.engine"
            if not engine_path.exists():
                raise FileNotFoundError(f"TensorRT Engine file not found at {engine_path}")
            
            logger.info(f"[DepthEstimator] 正在载入 TensorRT Engine: {engine_path}")
            self.trt_logger = trt.Logger(trt.Logger.WARNING)
            
            # 使用官方 API 反序列化引擎
            with open(str(engine_path), "rb") as f:
                self.runtime = trt.Runtime(self.trt_logger)
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
                self.context = self.engine.create_execution_context()
                
            DepthEstimator._global_model = self
            DepthEstimator._global_backend = "engine"
            
            _ensure_hub_dir_isolated()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            DepthEstimator._global_transform = midas_transforms.small_transform
            logger.info("[DepthEstimator] TensorRT 后端装载成功 (已打通 0-copy 显存绑定)")
        except Exception as e:
            logger.warning(f"[DepthEstimator] TensorRT 载入失败，自动降级至 ONNX 后端: {e}")
            self._load_onnx()

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """
        对单帧 BGR 图像进行深度估计。
        自动根据 _global_backend 选择 PyTorch / ONNX Runtime 推理路径。
        返回：与原图同分辨率的深度图（float32，相对深度值）
        """
        image_array = self._coerce_input_image(image)
        if image_array is None:
            return self._empty_depth_for_image(image)

        if DepthEstimator._global_model_name is None:
            self.load()

        if DepthEstimator._global_transform is None:
            return self._empty_depth_for_image(image_array)

        import cv2
        import torch

        try:
            img_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            input_batch = DepthEstimator._global_transform(img_rgb)  # Tensor

            if DepthEstimator._global_backend == "engine":
                # TensorRT 0-copy 显存推理路径
                input_tensor = input_batch.unsqueeze(0).to(self.device).contiguous()
                
                # 获取引擎的输入和输出张量大小
                try:
                    out_shape = self.engine.get_binding_shape(1)
                except Exception:
                    try:
                        out_shape = self.engine.get_tensor_shape(self.engine.get_tensor_name(1))
                    except Exception:
                        out_shape = (1, 384, 384)
                
                # 分配 PyTorch 显存作为输出
                output_tensor = torch.empty(out_shape, dtype=torch.float32, device=self.device)
                
                # 绑定指针并执行推理
                bindings = [int(input_tensor.data_ptr()), int(output_tensor.data_ptr())]
                self.context.execute_v2(bindings)
                
                prediction = output_tensor.squeeze()
            elif DepthEstimator._global_backend == "onnx" and DepthEstimator._global_ort_sess is not None:
                # ONNX Runtime 推理路径
                ort_input = input_batch.unsqueeze(0).numpy() if input_batch.dim() == 3 else input_batch.numpy()
                ort_out = DepthEstimator._global_ort_sess.run(None, {"input": ort_input})
                prediction = torch.tensor(ort_out[0]).squeeze()
            else:
                # PyTorch 推理路径
                if DepthEstimator._global_model is None:
                    return self._empty_depth_for_image(image_array)
                if DepthEstimator._global_model == self:
                    self._load_torch()
                input_batch = input_batch.to(self.device)
                with torch.no_grad():
                    prediction = DepthEstimator._global_model(input_batch)

            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(0).unsqueeze(0) if prediction.dim() == 2
                else prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

            return prediction.cpu().numpy().astype(np.float32)
        except Exception as e:
            logger.error(f"[DepthEstimator] 深度估计失败: {e}", exc_info=True)
            return self._empty_depth_for_image(image_array)

    @staticmethod
    def _finite_float(value, default: float) -> float:
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            return default
        return number if np.isfinite(number) else default

    @staticmethod
    def _coerce_input_image(image: np.ndarray):
        try:
            image_array = np.asarray(image)
        except (TypeError, ValueError):
            return None
        if image_array.ndim < 2 or image_array.shape[0] <= 0 or image_array.shape[1] <= 0:
            return None
        if image_array.ndim == 2:
            return np.repeat(image_array[:, :, None], 3, axis=2)
        if image_array.ndim == 3 and image_array.shape[2] >= 3:
            return image_array[:, :, :3]
        return None

    @staticmethod
    def _empty_depth_for_image(image: np.ndarray) -> np.ndarray:
        try:
            image_array = np.asarray(image)
        except (TypeError, ValueError):
            return np.zeros((0, 0), dtype=np.float32)
        if image_array.ndim < 2 or image_array.shape[0] <= 0 or image_array.shape[1] <= 0:
            return np.zeros((0, 0), dtype=np.float32)
        return np.zeros((image_array.shape[0], image_array.shape[1]), dtype=np.float32)

    @staticmethod
    def _empty_depth_stats() -> Dict:
        return {"min_depth": 0.0, "max_depth": 0.0, "mean_depth": 0.0}

    @staticmethod
    def _sanitize_bbox(bbox: list, width: int, height: int):
        try:
            bbox_len = len(bbox)
        except TypeError:
            return None
        if bbox_len < 4:
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except (OverflowError, TypeError, ValueError):
            return None
        if not np.all(np.isfinite([x1, y1, x2, y2])):
            return None

        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        left = max(0, min(int(np.floor(left)), width))
        right = max(0, min(int(np.ceil(right)), width))
        top = max(0, min(int(np.floor(top)), height))
        bottom = max(0, min(int(np.ceil(bottom)), height))

        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def get_depth_at_bbox(self, depth_map: np.ndarray, bbox: list) -> Dict:
        """
        从深度图中提取检测框区域的深度统计信息。
        输入：bbox = [x1, y1, x2, y2] 像素坐标
        返回：{"min_depth": float, "max_depth": float, "mean_depth": float}（米）
        """
        try:
            depth_values = np.asarray(depth_map, dtype=np.float32)
        except (TypeError, ValueError):
            return self._empty_depth_stats()
        if depth_values.ndim < 2:
            return self._empty_depth_stats()

        h, w = depth_values.shape[:2]
        sanitized = self._sanitize_bbox(bbox, w, h)
        if sanitized is None:
            return self._empty_depth_stats()
        x1, y1, x2, y2 = sanitized
        # 边界约束以免索引越界
        roi = depth_values[y1:y2, x1:x2]
        # 过滤掉非有限值（inf, nan 等）
        valid_roi = roi[np.isfinite(roi) & (roi > 0.0)]
        if valid_roi.size == 0:
            return self._empty_depth_stats()
            
        scale = self._finite_float(self.output_scale, 1.0)
        return {
            "min_depth":  float(valid_roi.min()  * scale),
            "max_depth":  float(valid_roi.max()  * scale),
            "mean_depth": float(valid_roi.mean() * scale),
        }
