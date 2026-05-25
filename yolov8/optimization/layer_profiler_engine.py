#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逐层推理耗时分析引擎
使用 PyTorch forward-hook 无侵入地采集每个子模块的延迟、参数量与输出尺寸。
线程安全：通过 QThread 包装供 GUI 调用。
"""

import time
from pathlib import Path
from typing import Any, Dict, List

from PySide6.QtCore import QThread, Signal

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────────
class LayerStat:
    """单层统计信息"""
    __slots__ = ("name", "type_name", "params", "latency_ms", "output_shape")

    def __init__(self, name: str, type_name: str, params: int,
                 latency_ms: float, output_shape: str):
        self.name = name
        self.type_name = type_name
        self.params = params
        self.latency_ms = latency_ms
        self.output_shape = output_shape


# ─────────────────────────────────────────────────────────────────
# 核心分析逻辑
# ─────────────────────────────────────────────────────────────────
def _count_params(module) -> int:
    """统计模块参数量（不含子模块）"""
    return sum(p.numel() for p in module.parameters(recurse=False))


def profile_model(model_path: str, input_size: tuple = (1, 3, 640, 640),
                  warmup: int = 2, repeat: int = 10,
                  device_str: str = "cpu") -> List[LayerStat]:
    """
    对指定模型执行逐层耗时 profile。
    :param model_path:  .pt 文件路径
    :param input_size:  输入 tensor 形状 (B,C,H,W)
    :param warmup:      预热次数（不计入统计）
    :param repeat:      正式采样次数（取均值）
    :param device_str:  'cpu' 或 'cuda'
    :return:            List[LayerStat]，按延迟降序排列
    """
    import torch
    from yolov8.utils.security import safe_torch_load

    device = torch.device(device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu")
    logger.info(f"[Profiler] 加载模型: {model_path}, device={device}")

    ckpt = safe_torch_load(model_path, map_location=device, weights_only=False)

    # ── 兼容多种 .pt 文件格式 ──────────────────────────────────────
    if isinstance(ckpt, dict):
        # 训练产生的 checkpoint: {'model': ..., 'ema': ..., 'epoch': ...}
        model = ckpt.get("ema") or ckpt.get("model")
        if model is None:
            raise ValueError("checkpoint 字典中未找到 'model' 或 'ema' 键，无法提取模型！")
        model = model.float() if hasattr(model, "float") else model
    else:
        # 可能是完整的包装对象 (如从 ultralytics 库直接 save 的)
        model = ckpt

    # ── 提取具有 forward 路由能力的 DetectionModel ────────────────────
    # 注意：不要无限剥破 .model 属性，因为 DetectionModel.model 是一个 Sequential，
    # 而 DetectionModel.forward(self, x) 负责处理复杂的残差/拼接路由。
    # 这里的目标是拿到最上层拥有自定义 forward 的 nn.Module。
    
    # 情况 A: 如果是 ultralytics.models.yolo.model.Model 包装类
    if hasattr(model, "model") and not isinstance(model, torch.nn.Module):
         model = model.model
    
    # 情况 B: 如果是其他带有 .model 属性但本身不是 DetectionModel 的包装类
    # 这里我们做一个判断：如果 model 本身已经是 DetectionModel 或具备 forward 逻辑，就不要再进去了
    # 为了保险，我们只在模型不是 nn.Module 或者虽然是但类型名包含 'Wrapper' 之类的时候进一步剥离
    
    if not hasattr(model, "forward") or not hasattr(model, "eval"):
        raise TypeError(f"无法从 .pt 文件中提取有效的 nn.Module，得到的对象类型为: {type(model)}")

    model.eval().to(device)



    # ── 注册 hook
    _timing: Dict[str, List[float]] = {}
    _shapes: Dict[str, str] = {}
    _hooks = []

    for name, module in model.named_modules():
        if name == "":                   # 跳过根模块
            continue

        def _make_pre(n):
            def _pre(m, inp):
                if device.type == "cuda":
                    import torch
                    torch.cuda.synchronize()
                _timing.setdefault(n, []).append(-time.perf_counter())
            return _pre

        def _make_post(n):
            def _post(m, inp, out):
                if device.type == "cuda":
                    import torch
                    torch.cuda.synchronize()
                t = _timing[n]
                t[-1] += time.perf_counter()
                # 记录输出形状
                try:
                    if hasattr(out, "shape"):
                        _shapes[n] = str(tuple(out.shape))
                    elif isinstance(out, (list, tuple)) and len(out) > 0 and hasattr(out[0], "shape"):
                        _shapes[n] = str(tuple(out[0].shape))
                    else:
                        _shapes[n] = "N/A"
                except Exception:
                    _shapes[n] = "N/A"
            return _post

        _hooks.append(module.register_forward_pre_hook(_make_pre(name)))
        _hooks.append(module.register_forward_hook(_make_post(name)))

    # ── 构造 dummy input
    import torch
    dummy = torch.zeros(*input_size).to(device)

    try:
        # 预热
        for _ in range(warmup):
            with torch.no_grad():
                model(dummy)
        _timing.clear()

        # 正式采样
        for _ in range(repeat):
            with torch.no_grad():
                model(dummy)
    finally:
        for h in _hooks:
            h.remove()

    # ── 汇总
    results: List[LayerStat] = []
    for name, module in model.named_modules():
        if name == "" or name not in _timing:
            continue
        times = _timing[name]
        avg_ms = (sum(times) / len(times)) * 1000.0
        results.append(LayerStat(
            name=name,
            type_name=type(module).__name__,
            params=_count_params(module),
            latency_ms=avg_ms,
            output_shape=_shapes.get(name, "N/A"),
        ))

    results.sort(key=lambda x: x.latency_ms, reverse=True)
    logger.info(f"[Profiler] 完成，共分析 {len(results)} 层")
    return results


# ─────────────────────────────────────────────────────────────────
# QThread 包装
# ─────────────────────────────────────────────────────────────────
class ProfilerThread(QThread):
    """后台运行 profile_model，完成后通过信号回传结果"""

    finished = Signal(list)       # List[LayerStat]
    log_msg  = Signal(str)
    error    = Signal(str)

    def __init__(self, model_path: str, input_size: tuple,
                 warmup: int, repeat: int, device_str: str, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.input_size = input_size
        self.warmup     = warmup
        self.repeat     = repeat
        self.device_str = device_str

    def run(self):
        try:
            self.log_msg.emit(f"开始分析: {Path(self.model_path).name}")
            self.log_msg.emit(f"输入尺寸: {self.input_size}  设备: {self.device_str}")
            stats = profile_model(
                model_path=self.model_path,
                input_size=self.input_size,
                warmup=self.warmup,
                repeat=self.repeat,
                device_str=self.device_str,
            )
            self.log_msg.emit(f"分析完成！共 {len(stats)} 层。")
            self.finished.emit(stats)
        except Exception as e:
            logger.error(f"[Profiler] 分析失败: {e}", exc_info=True)
            self.error.emit(str(e))
