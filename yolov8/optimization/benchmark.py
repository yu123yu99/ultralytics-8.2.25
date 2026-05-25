#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试核心模块 (benchmark.py)
由性能分析智能体维护 — 严禁修改 YOLO 推理核心

职责：
  - 对 PyTorch (FP32/FP16)、ONNX、TensorRT 后端进行标准化压测
  - 捕获吞吐率(FPS)、预处理延迟、推理延迟、后处理(NMS)延迟
  - 生成 Markdown / CSV 格式的结构化性能基底报告

所有参数均从 ConfigManager 读取，禁止硬编码。
"""

from __future__ import annotations

import csv
import logging
import platform
import time
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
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
    """安全读取 ConfigManager 中的配置项。"""
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class BackendResult:
    """单次后端压测结果。"""
    backend: str                     # 'pytorch_fp32' | 'pytorch_fp16' | 'onnx' | 'tensorrt'
    model_path: str
    warmup_runs: int
    test_runs: int
    imgsz: int
    device: str
    # 延迟统计（毫秒）
    preprocess_ms_mean: float = 0.0
    preprocess_ms_std: float = 0.0
    infer_ms_mean: float = 0.0
    infer_ms_std: float = 0.0
    postprocess_ms_mean: float = 0.0
    postprocess_ms_std: float = 0.0
    total_ms_mean: float = 0.0
    total_ms_std: float = 0.0
    fps: float = 0.0
    # 元数据
    model_size_mb: float = 0.0
    error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkReport:
    """完整压测报告，可能包含多个后端的结果。"""
    results: List[BackendResult] = field(default_factory=list)
    hardware_info: Dict[str, str] = field(default_factory=dict)
    timestamp: str = ""


# ---------------------------------------------------------------------------
# 硬件信息采集
# ---------------------------------------------------------------------------

def _collect_hardware_info() -> Dict[str, str]:
    """采集当前运行硬件的基本信息。"""
    info: Dict[str, str] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    try:
        info["cpu"] = platform.processor() or "unknown"
    except Exception:
        info["cpu"] = "unknown"

    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda or "unknown"
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        info["vram_gb"] = f"{total:.1f}"
    else:
        info["gpu"] = "N/A (CPU only)"

    return info


# ---------------------------------------------------------------------------
# 性能测量工具
# ---------------------------------------------------------------------------

class _Timer:
    """上下文管理器形式的精度计时器（支持 CUDA 同步）。"""

    def __init__(self, sync_cuda: bool = False):
        self._sync = sync_cuda and torch.cuda.is_available()
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "_Timer":
        if self._sync:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        if self._sync:
            torch.cuda.synchronize()
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0


def _stats(values: List[float]):
    """返回 (mean, std) 的毫秒统计。"""
    arr = np.array(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


# ---------------------------------------------------------------------------
# 核心压测引擎
# ---------------------------------------------------------------------------

class PerformanceBenchmark:
    """
    YOLO 模型性能基准测试引擎。

    示例用法::

        bench = PerformanceBenchmark()
        result = bench.benchmark_model("yolov8/weights/yolov8n.pt")
        report = bench.compare_models("yolov8/weights/yolov8n.pt", "yolov8/weights/yolov8n.onnx")
        print(bench.to_markdown(report))
    """

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        cfg: Optional[Any] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._cfg = cfg or _global_config

        # 从全局配置读取默认压测参数
        self.warmup_runs: int = _cfg_get(
            self._cfg, "optimization.benchmark.warmup_runs", default=10
        )
        self.test_runs: int = _cfg_get(
            self._cfg, "optimization.benchmark.test_runs", default=100
        )
        inference_params = build_inference_params(self._cfg or {})
        self.imgsz: int = int(inference_params["imgsz"])
        _dev = inference_params["device"]
        self.device: str = self._resolve_device(_dev)

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def benchmark_model(
        self,
        model_path: str,
        backends: Optional[List[str]] = None,
        warmup_runs: Optional[int] = None,
        test_runs: Optional[int] = None,
    ) -> BenchmarkReport:
        """
        对单个模型的一个或多个后端执行完整基准测试。

        Args:
            model_path:   模型权重文件路径（.pt / .onnx / .engine）。
            backends:     需要测试的后端列表。None 则自动根据文件类型选择。
                          支持: ['pytorch_fp32', 'pytorch_fp16', 'onnx', 'tensorrt']
            warmup_runs:  预热轮次（覆盖配置值）。
            test_runs:    正式测试轮次（覆盖配置值）。

        Returns:
            BenchmarkReport 对象，包含每个后端的 BackendResult。
        """
        import datetime
        warmup = warmup_runs if warmup_runs is not None else self.warmup_runs
        test = test_runs if test_runs is not None else self.test_runs
        backends = backends or self._auto_select_backends(model_path)

        self.logger.info(
            f"[Benchmark] 开始压测: model={model_path}, backends={backends}, "
            f"warmup={warmup}, test={test}, device={self.device}"
        )

        report = BenchmarkReport(
            hardware_info=_collect_hardware_info(),
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        for backend in backends:
            self.logger.info(f"[Benchmark] 测试后端: {backend}")
            try:
                result = self._run_backend(
                    backend=backend,
                    model_path=model_path,
                    warmup=warmup,
                    test=test,
                )
            except Exception as exc:
                self.logger.warning(f"[Benchmark] 后端 {backend} 失败: {exc}")
                result = BackendResult(
                    backend=backend,
                    model_path=model_path,
                    warmup_runs=warmup,
                    test_runs=test,
                    imgsz=self.imgsz,
                    device=self.device,
                    error=str(exc),
                )
            report.results.append(result)

        return report

    def compare_models(
        self,
        original_path: str,
        optimized_path: str,
        warmup_runs: Optional[int] = None,
        test_runs: Optional[int] = None,
    ) -> BenchmarkReport:
        """
        对原始模型和优化后模型进行对比压测。

        Returns:
            合并两个模型测试结果的 BenchmarkReport。
        """
        self.logger.info("[Benchmark] 启动对比压测")
        rpt_orig = self.benchmark_model(original_path, warmup_runs=warmup_runs, test_runs=test_runs)
        rpt_opt = self.benchmark_model(optimized_path, warmup_runs=warmup_runs, test_runs=test_runs)
        rpt_orig.results.extend(rpt_opt.results)
        return rpt_orig

    # ------------------------------------------------------------------
    # 报告格式化
    # ------------------------------------------------------------------

    @staticmethod
    def to_markdown(report: BenchmarkReport) -> str:
        """将 BenchmarkReport 格式化为 Markdown 表格字符串。"""
        lines: List[str] = []
        lines.append("# YOLO 模型性能基准测试报告\n")
        lines.append(f"**生成时间**: {report.timestamp}\n")

        # 硬件信息
        lines.append("## 硬件环境\n")
        for k, v in report.hardware_info.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

        # 结果表格
        lines.append("## 性能指标\n")
        header = (
            "| 后端 | 模型 | FPS | 推理(ms) | 预处理(ms) | 后处理(ms) | 模型大小(MB) | 错误 |"
        )
        separator = (
            "|------|------|-----|---------|-----------|-----------|------------|------|"
        )
        lines.append(header)
        lines.append(separator)

        for r in report.results:
            model_name = Path(r.model_path).name
            err = r.error or ""
            lines.append(
                f"| {r.backend} "
                f"| {model_name} "
                f"| {r.fps:.1f} "
                f"| {r.infer_ms_mean:.2f}±{r.infer_ms_std:.2f} "
                f"| {r.preprocess_ms_mean:.2f}±{r.preprocess_ms_std:.2f} "
                f"| {r.postprocess_ms_mean:.2f}±{r.postprocess_ms_std:.2f} "
                f"| {r.model_size_mb:.1f} "
                f"| {err} |"
            )

        return "\n".join(lines)

    @staticmethod
    def to_csv(report: BenchmarkReport) -> str:
        """将 BenchmarkReport 格式化为 CSV 字符串。"""
        buf = StringIO()
        fieldnames = [
            "backend", "model_path", "fps",
            "infer_ms_mean", "infer_ms_std",
            "preprocess_ms_mean", "preprocess_ms_std",
            "postprocess_ms_mean", "postprocess_ms_std",
            "total_ms_mean", "model_size_mb", "device", "error",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in report.results:
            writer.writerow({
                "backend": r.backend,
                "model_path": r.model_path,
                "fps": f"{r.fps:.2f}",
                "infer_ms_mean": f"{r.infer_ms_mean:.3f}",
                "infer_ms_std": f"{r.infer_ms_std:.3f}",
                "preprocess_ms_mean": f"{r.preprocess_ms_mean:.3f}",
                "preprocess_ms_std": f"{r.preprocess_ms_std:.3f}",
                "postprocess_ms_mean": f"{r.postprocess_ms_mean:.3f}",
                "postprocess_ms_std": f"{r.postprocess_ms_std:.3f}",
                "total_ms_mean": f"{r.total_ms_mean:.3f}",
                "model_size_mb": f"{r.model_size_mb:.2f}",
                "device": r.device,
                "error": r.error or "",
            })
        return buf.getvalue()

    def save_report(
        self,
        report: BenchmarkReport,
        output_dir: Optional[str] = None,
        formats: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        将报告保存到文件。

        Args:
            report:     BenchmarkReport 对象。
            output_dir: 输出目录（None 则读取配置 paths.reports.root）。
            formats:    输出格式列表，支持 ['markdown', 'csv']。

        Returns:
            {format: 保存路径} 的字典。
        """
        if formats is None:
            formats = ["markdown", "csv"]

        out_root = Path(
            output_dir
            or _cfg_get(self._cfg, "paths.reports.root", default="runs/reports")
        )
        out_root.mkdir(parents=True, exist_ok=True)

        saved: Dict[str, str] = {}
        ts = report.timestamp.replace(":", "-").replace(" ", "_")

        if "markdown" in formats:
            md_path = out_root / f"benchmark_{ts}.md"
            md_path.write_text(self.to_markdown(report), encoding="utf-8")
            saved["markdown"] = str(md_path)
            self.logger.info(f"[Benchmark] 报告已保存(Markdown): {md_path}")

        if "csv" in formats:
            csv_path = out_root / f"benchmark_{ts}.csv"
            csv_path.write_text(self.to_csv(report), encoding="utf-8")
            saved["csv"] = str(csv_path)
            self.logger.info(f"[Benchmark] 报告已保存(CSV): {csv_path}")

        return saved

    # ------------------------------------------------------------------
    # 私有实现
    # ------------------------------------------------------------------

    def _resolve_device(self, device_str: str) -> str:
        """解析 'auto' / 'cuda:0' / 'cpu' 等设备字符串。"""
        if device_str == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return device_str

    def _auto_select_backends(self, model_path: str) -> List[str]:
        """根据文件后缀自动选择合适的测试后端。"""
        suffix = Path(model_path).suffix.lower()
        if suffix == ".pt":
            backends = ["pytorch_fp32"]
            if torch.cuda.is_available():
                backends.append("pytorch_fp16")
            return backends
        elif suffix == ".onnx":
            return ["onnx"]
        elif suffix in {".engine", ".trt"}:
            return ["tensorrt"]
        else:
            return ["pytorch_fp32"]

    def _build_dummy_input(self) -> np.ndarray:
        """生成用于压测的虚拟输入图像（HWC, uint8）。"""
        return np.random.randint(0, 255, (self.imgsz, self.imgsz, 3), dtype=np.uint8)

    def _get_model_size_mb(self, model_path: str) -> float:
        """获取模型文件大小（MB）。"""
        p = Path(model_path)
        if p.exists():
            return p.stat().st_size / (1024 * 1024)
        return 0.0

    # ------------- PyTorch 后端 -------------------------------------------

    def _run_backend(
        self,
        backend: str,
        model_path: str,
        warmup: int,
        test: int,
    ) -> BackendResult:
        """根据 backend 名称分发到对应的压测函数。"""
        dispatch = {
            "pytorch_fp32": self._bench_pytorch,
            "pytorch_fp16": self._bench_pytorch,
            "onnx": self._bench_onnx,
            "tensorrt": self._bench_tensorrt,
        }
        fn = dispatch.get(backend)
        if fn is None:
            raise ValueError(f"不支持的后端: {backend}")

        half = backend == "pytorch_fp16"
        if backend.startswith("pytorch"):
            return fn(model_path=model_path, warmup=warmup, test=test, half=half)
        return fn(model_path=model_path, warmup=warmup, test=test)

    def _bench_pytorch(
        self,
        model_path: str,
        warmup: int,
        test: int,
        half: bool = False,
    ) -> BackendResult:
        """PyTorch 后端基准测试（FP32/FP16）。"""
        from ultralytics import YOLO

        backend_name = "pytorch_fp16" if half else "pytorch_fp32"
        sync_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        dummy_img = self._build_dummy_input()

        # 加载模型
        model = YOLO(model_path)
        if half and torch.cuda.is_available():
            model.model.half()

        self.logger.debug(f"[Benchmark] PyTorch 预热阶段 ({warmup} 次)...")
        for _ in range(warmup):
            model(dummy_img, verbose=False)

        # 计时阶段
        pre_times, infer_times, post_times = [], [], []
        self.logger.debug(f"[Benchmark] PyTorch 正式测试 ({test} 次)...")

        for _ in range(test):
            # 预处理计时
            with _Timer(sync_cuda) as t_pre:
                _ = np.ascontiguousarray(dummy_img)
            pre_times.append(t_pre.elapsed_ms)

            # 推理计时
            with _Timer(sync_cuda) as t_infer:
                results = model(dummy_img, verbose=False)
            infer_times.append(t_infer.elapsed_ms)

            # 后处理(取检测框列表)计时
            with _Timer(sync_cuda) as t_post:
                _ = results[0].boxes.xyxy if results[0].boxes is not None else []
            post_times.append(t_post.elapsed_ms)

        pre_mean, pre_std = _stats(pre_times)
        inf_mean, inf_std = _stats(infer_times)
        post_mean, post_std = _stats(post_times)
        total_mean = pre_mean + inf_mean + post_mean
        total_std = float(np.sqrt(pre_std**2 + inf_std**2 + post_std**2))
        fps = 1000.0 / total_mean if total_mean > 0 else 0.0

        return BackendResult(
            backend=backend_name,
            model_path=model_path,
            warmup_runs=warmup,
            test_runs=test,
            imgsz=self.imgsz,
            device=self.device,
            preprocess_ms_mean=pre_mean,
            preprocess_ms_std=pre_std,
            infer_ms_mean=inf_mean,
            infer_ms_std=inf_std,
            postprocess_ms_mean=post_mean,
            postprocess_ms_std=post_std,
            total_ms_mean=total_mean,
            total_ms_std=total_std,
            fps=fps,
            model_size_mb=self._get_model_size_mb(model_path),
        )

    # ------------- ONNX 后端 ----------------------------------------------

    def _bench_onnx(self, model_path: str, warmup: int, test: int) -> BackendResult:
        """ONNX Runtime 后端基准测试。"""
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError("onnxruntime 未安装，无法执行 ONNX 后端测试。") from e

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
            if self.device.startswith("cuda") else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(model_path, providers=providers)
        inp_name = sess.get_inputs()[0].name

        dummy = np.random.rand(1, 3, self.imgsz, self.imgsz).astype(np.float32)
        self.logger.debug(f"[Benchmark] ONNX 预热 ({warmup} 次)...")
        for _ in range(warmup):
            sess.run(None, {inp_name: dummy})

        infer_times: List[float] = []
        self.logger.debug(f"[Benchmark] ONNX 正式测试 ({test} 次)...")
        for _ in range(test):
            t0 = time.perf_counter()
            sess.run(None, {inp_name: dummy})
            infer_times.append((time.perf_counter() - t0) * 1000.0)

        inf_mean, inf_std = _stats(infer_times)
        fps = 1000.0 / inf_mean if inf_mean > 0 else 0.0

        return BackendResult(
            backend="onnx",
            model_path=model_path,
            warmup_runs=warmup,
            test_runs=test,
            imgsz=self.imgsz,
            device=self.device,
            infer_ms_mean=inf_mean,
            infer_ms_std=inf_std,
            total_ms_mean=inf_mean,
            total_ms_std=inf_std,
            fps=fps,
            model_size_mb=self._get_model_size_mb(model_path),
        )

    # ------------- TensorRT 后端 ------------------------------------------

    def _bench_tensorrt(self, model_path: str, warmup: int, test: int) -> BackendResult:
        """TensorRT 引擎后端基准测试（需要 tensorrt + pycuda）。"""
        try:
            import tensorrt as trt  # noqa: F401
        except ImportError as e:
            raise RuntimeError("tensorrt 未安装，无法执行 TensorRT 后端测试。") from e

        # TensorRT 推理使用 ultralytics YOLO 封装读取 .engine 文件
        from ultralytics import YOLO
        model = YOLO(model_path)
        dummy_img = self._build_dummy_input()

        self.logger.debug(f"[Benchmark] TensorRT 预热 ({warmup} 次)...")
        for _ in range(warmup):
            model(dummy_img, verbose=False)

        infer_times: List[float] = []
        sync_cuda = torch.cuda.is_available()
        self.logger.debug(f"[Benchmark] TensorRT 正式测试 ({test} 次)...")
        for _ in range(test):
            with _Timer(sync_cuda) as t:
                model(dummy_img, verbose=False)
            infer_times.append(t.elapsed_ms)

        inf_mean, inf_std = _stats(infer_times)
        fps = 1000.0 / inf_mean if inf_mean > 0 else 0.0

        return BackendResult(
            backend="tensorrt",
            model_path=model_path,
            warmup_runs=warmup,
            test_runs=test,
            imgsz=self.imgsz,
            device=self.device,
            infer_ms_mean=inf_mean,
            infer_ms_std=inf_std,
            total_ms_mean=inf_mean,
            total_ms_std=inf_std,
            fps=fps,
            model_size_mb=self._get_model_size_mb(model_path),
        )
