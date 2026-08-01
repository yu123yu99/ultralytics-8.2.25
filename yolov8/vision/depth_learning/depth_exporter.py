#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/vision/depth_learning/depth_exporter.py — MiDaS 深度模型 ONNX/TensorRT 导出

职责：
  - 将已加载到内存的 MiDaS PyTorch 模型导出为 ONNX 格式
  - 可选：使用 TensorRT（tensorrt 包，可选依赖）将 ONNX 编译为 .engine
  - DepthEstimator 在 load() 时自动探测本地是否有 .onnx / .engine，优先使用
  - 支持进度回调（供 GUI 进度条使用）

严禁在此模块引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import logging
import math
import os
import pathlib
from typing import Callable, Optional, Tuple
from uuid import uuid4

logger = logging.getLogger(__name__)

# 默认导出目录（与权重文件同级）
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_EXPORT_DIR = _THIS_DIR.parent.parent.parent / "weights" / "depth"


def _coerce_input_size(input_size: Tuple[int, int]) -> Tuple[int, int]:
    try:
        h, w = input_size
        h = int(h)
        w = int(w)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "input_size must be a two-item positive integer tuple"
        ) from exc
    if h <= 0 or w <= 0:
        raise ValueError("input_size must contain positive dimensions")
    return h, w


def _safe_model_name(model_name: str, default: str = "midas_small") -> str:
    name = str(model_name or "").strip()
    if not name:
        name = default
    safe_name = pathlib.Path(name).stem
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("model_name must resolve to a valid file stem")
    return safe_name


def _positive_int(value, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, number)


def _positive_float(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(0.001, number)


class DepthModelExporter:
    """
    MiDaS 深度模型导出器。

    使用示例::

        exporter = DepthModelExporter()

        # 导出 ONNX
        onnx_path = exporter.export_onnx(model, input_size=(384, 384))

        # 可选：ONNX → TensorRT
        engine_path = exporter.export_tensorrt(onnx_path)
    """

    def __init__(
        self,
        export_dir: Optional[str] = None,
        progress_cb: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        """
        Args:
            export_dir:   导出文件存放目录，默认 weights/depth/
            progress_cb:  进度回调 (message: str, percent: int)
        """
        self._export_dir = (
            pathlib.Path(export_dir) if export_dir else _EXPORT_DIR
        )
        self._export_dir.mkdir(parents=True, exist_ok=True)
        self._progress_cb = progress_cb or (lambda m, p: None)

    def _notify_progress(self, message: str, percent: int) -> None:
        try:
            self._progress_cb(message, int(percent))
        except Exception as exc:
            logger.debug(
                "[DepthExporter] progress callback failed: %s",
                exc,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # ONNX 导出
    # ------------------------------------------------------------------

    def export_onnx(
        self,
        model,
        input_size: Tuple[int, int] = (384, 384),
        model_name: str = "midas_small",
        opset: int = 12,
    ) -> pathlib.Path:
        """
        将 PyTorch MiDaS 模型导出为 ONNX 格式。

        Args:
            model:       已加载的 torch.nn.Module
            input_size:  (H, W) 固定输入分辨率
            model_name:  导出文件的基础名
            opset:       ONNX opset 版本（推荐 12）

        Returns:
            导出的 .onnx 文件路径
        """
        h, w = _coerce_input_size(input_size)
        safe_name = _safe_model_name(model_name)
        opset = _positive_int(opset, 12)

        import torch

        onnx_path = self._export_dir / f"{safe_name}.onnx"
        staged_onnx_path = self._export_dir / (
            f".{safe_name}.staging-{uuid4().hex}.onnx"
        )
        self._notify_progress("准备导出 ONNX…", 5)

        dummy_input = torch.zeros(1, 3, h, w)
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration):
            device = "cpu"
        dummy_input = dummy_input.to(device)

        model.eval()
        self._notify_progress("正在运行 torch.onnx.export…", 20)

        try:
            torch.onnx.export(
                model,
                dummy_input,
                str(staged_onnx_path),
                opset_version=opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input":  {0: "batch"},
                    "output": {0: "batch"},
                },
                do_constant_folding=True,
            )
            if (
                not staged_onnx_path.is_file()
                or staged_onnx_path.stat().st_size <= 0
            ):
                raise RuntimeError("ONNX 导出未生成有效文件")
            os.replace(staged_onnx_path, onnx_path)
        finally:
            staged_onnx_path.unlink(missing_ok=True)

        self._notify_progress(f"✅ ONNX 导出完成 → {onnx_path.name}", 60)
        logger.info(f"[DepthExporter] ONNX 导出完成: {onnx_path}")
        return onnx_path

    # ------------------------------------------------------------------
    # ONNX Runtime 推理后端
    # ------------------------------------------------------------------

    def load_onnx_session(self, onnx_path: pathlib.Path):
        """
        加载 ONNX Runtime 推理 Session，优先使用 CUDAExecutionProvider。

        Returns:
            onnxruntime.InferenceSession
        """
        onnx_path = pathlib.Path(onnx_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

        try:
            from yolov8.utils.system.onnxruntime_runtime import (
                prepare_onnxruntime_cuda_dependencies,
            )

            prepare_onnxruntime_cuda_dependencies()
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime 未安装，请运行：pip install onnxruntime-gpu"
            ) from exc

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available_providers = getattr(
            ort, "get_available_providers", lambda: providers
        )()
        providers = [
            provider
            for provider in providers
            if provider in available_providers
        ]
        if not providers:
            providers = ["CPUExecutionProvider"]

        session = ort.InferenceSession(str(onnx_path), providers=providers)
        loaded_providers = session.get_providers()
        active_provider = (
            loaded_providers[0] if loaded_providers else "unknown"
        )
        logger.info(
            f"[DepthExporter] ONNX Runtime Session 已加载: {onnx_path.name} "
            f"(provider={active_provider})"
        )
        return session

    # ------------------------------------------------------------------
    # TensorRT 编译（可选依赖）
    # ------------------------------------------------------------------

    def export_tensorrt(
        self,
        onnx_path: pathlib.Path,
        fp16: bool = True,
        workspace_gb: int = 2,
    ) -> Optional[pathlib.Path]:
        """
        将 ONNX 编译为 TensorRT .engine 文件。

        需要已安装 tensorrt 包（`pip install tensorrt`）且 CUDA 可用。

        Args:
            onnx_path:    已导出的 .onnx 文件路径
            fp16:         是否启用 FP16 半精度加速
            workspace_gb: TRT Builder 最大 workspace 大小（GB）

        Returns:
            .engine 文件路径（若失败则返回 None）
        """
        onnx_path = pathlib.Path(onnx_path)
        workspace_gb = _positive_float(workspace_gb, 2.0)
        engine_path = onnx_path.with_suffix(".engine")
        staged_engine_path = engine_path.with_name(
            f".{engine_path.stem}.staging-{uuid4().hex}.engine"
        )
        if not onnx_path.is_file():
            msg = f"ONNX file not found: {onnx_path}"
            logger.warning(f"[DepthExporter] {msg}")
            self._notify_progress(f"⚠️ {msg}", 100)
            return None

        self._notify_progress("检测 TensorRT 环境…", 62)

        try:
            import tensorrt as trt
        except ImportError:
            msg = "tensorrt 未安装，跳过 TRT 编译（可用 onnxruntime 推理）"
            logger.warning(f"[DepthExporter] {msg}")
            self._notify_progress(f"⚠️ {msg}", 100)
            return None

        self._notify_progress("正在编译 TensorRT engine（首次较慢）…", 65)
        logger.info(f"[DepthExporter] 开始 TRT 编译: {onnx_path}")

        try:
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(TRT_LOGGER)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, TRT_LOGGER)

            with open(str(onnx_path), "rb") as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        logger.error(parser.get_error(i))
                    raise RuntimeError("ONNX 解析失败")

            config = builder.create_builder_config()
            config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30))
            )
            if fp16 and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("[DepthExporter] 启用 FP16 加速")

            self._notify_progress("正在序列化 engine…", 85)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("engine 序列化失败")

            with open(str(staged_engine_path), "wb") as f:
                f.write(serialized)
                f.flush()
                os.fsync(f.fileno())
            if staged_engine_path.stat().st_size <= 0:
                raise RuntimeError("engine 序列化结果为空")
            os.replace(staged_engine_path, engine_path)

            self._notify_progress(
                f"✅ TensorRT engine 编译完成 → {engine_path.name}", 100
            )
            logger.info(f"[DepthExporter] TRT engine 完成: {engine_path}")
            return engine_path
        except Exception as exc:
            logger.error(f"[DepthExporter] TRT 编译失败: {exc}")
            self._notify_progress(f"❌ TRT 编译失败: {exc}", 100)
            return None
        finally:
            staged_engine_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 自动探测最优后端
    # ------------------------------------------------------------------

    @classmethod
    def detect_best_backend(cls, model_name: str = "midas_small") -> str:
        """
        探测本地权重目录中存在的最优推理后端。

        Returns:
            "engine" | "onnx" | "torch"
        """
        base = _EXPORT_DIR / _safe_model_name(model_name)
        if (base.with_suffix(".engine")).exists():
            return "engine"
        if (base.with_suffix(".onnx")).exists():
            return "onnx"
        return "torch"


__all__ = ["DepthModelExporter"]
