#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心组件抽象接口定义 (Core Interfaces)

架构约定（2026-02-20）：
  - 所有训练器、推理器、导出器必须继承并实现本文件中的对应抽象基类。
  - 调用方只应依赖抽象接口，而非具体实现，以实现高内聚低耦合。
  - 新增核心组件时，先在此处定义接口，再在 core/ 对应模块中实现。
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional


# =============================================================================
# 训练器抽象接口
# =============================================================================

class AbstractTrainer(ABC):
    """
    训练器抽象基类。

    所有训练实现（标准训练、知识蒸馏、增量训练等）均须继承此类。
    """

    @abstractmethod
    def setup(self, config: Any) -> None:
        """
        根据配置初始化训练环境（设备、数据集、检查点目录等）。

        Args:
            config: ConfigManager 实例，通过 config.get(key) 读取参数。
        """

    @abstractmethod
    def train(self, **kwargs) -> Any:
        """
        执行训练主循环。

        Returns:
            训练结果对象（如 ultralytics Results）。
        """

    @abstractmethod
    def resume(self, checkpoint_path: str) -> None:
        """
        从检查点恢复训练。

        Args:
            checkpoint_path: 检查点文件的绝对路径。
        """

    @abstractmethod
    def stop(self) -> None:
        """安全终止训练，确保检查点已保存。"""


# =============================================================================
# 推理器抽象接口
# =============================================================================

class AbstractPredictor(ABC):
    """
    推理器抽象基类。

    所有推理实现（图像、视频、摄像头、批量等）均须继承此类。
    """

    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """
        加载推理模型权重。

        Args:
            model_path: 权重文件路径（.pt / .onnx / .engine）。
        """

    @abstractmethod
    def predict(self, source: Any, **kwargs) -> Any:
        """
        执行推理。

        Args:
            source: 输入源（图像路径、视频路径、摄像头 ID、numpy 数组等）。
            **kwargs: 额外的推理参数（conf、iou 等），优先级高于 config.yaml。

        Returns:
            推理结果对象。
        """

    @abstractmethod
    def release(self) -> None:
        """释放模型占用的 GPU / CPU 资源。"""


# =============================================================================
# 导出器抽象接口
# =============================================================================

class AbstractExporter(ABC):
    """
    模型导出器抽象基类。

    所有导出格式（ONNX、TensorRT、CoreML 等）均须继承此类。
    """

    @abstractmethod
    def export(
        self,
        model_path: str,
        output_dir: str,
        format: str,
        **kwargs,
    ) -> Path:
        """
        将 .pt 模型导出为指定格式。

        Args:
            model_path:  源权重路径。
            output_dir:  导出文件存放目录。
            format:      导出格式，例如 "onnx" | "engine" | "coreml"。
            **kwargs:    格式专属参数（opset、fp16、workspace 等），
                         优先级高于 config.yaml 中的默认值。

        Returns:
            导出后文件的绝对路径。
        """
        ...

    @abstractmethod
    def validate_output(self, exported_path: Path) -> bool:
        """
        验证导出文件的完整性和可运行性。

        Args:
            exported_path: export() 返回的导出文件路径。

        Returns:
            True 表示验证通过，False 表示验证失败。
        """
        ...


# =============================================================================
# 评估器抽象接口
# =============================================================================

class AbstractEvaluator(ABC):
    """
    模型评估器抽象基类。

    负责在验证集上计算 mAP、Precision、Recall 等指标。
    """

    @abstractmethod
    def evaluate(
        self,
        model_path: str,
        data_config: str,
        **kwargs,
    ) -> Dict[str, float]:
        """
        执行模型评估。

        Args:
            model_path:  权重文件路径。
            data_config: 数据集 YAML 文件路径。
            **kwargs:    额外参数（imgsz、batch、conf、iou 等）。

        Returns:
            指标字典，例如 {"mAP50": 0.85, "mAP50-95": 0.62, ...}。
        """
        ...

    @abstractmethod
    def save_report(self, metrics: Dict[str, float], output_path: str) -> None:
        """
        将评估结果持久化为报告文件。

        Args:
            metrics:     evaluate() 返回的指标字典。
            output_path: 报告文件路径。
        """
        ...


# =============================================================================
# 导出公共 API
# =============================================================================

__all__ = [
    "AbstractTrainer",
    "AbstractPredictor",
    "AbstractExporter",
    "AbstractEvaluator",
    "AbstractDataLoader",
]


# =============================================================================
# 数据加载器抽象接口 (Data Pipeline Engineer, 2026-02-20)
# =============================================================================

from typing import Iterator  # noqa: E402 (必须在此处补充导入)


class AbstractDataLoader(ABC):
    """
    数据加载器抽象基类（迭代器协议）。

    所有数据源（图片目录、视频文件、摄像头流）均须继承此类，
    并保证 __next__ 产出以下稳定帧字典结构：
    {
        "frame_id":  int,          # 帧序号，从 0 开始
        "source":    str,          # 来源路径或 'camera:<device_id>'
        "raw":       np.ndarray,   # BGR 原始图像（HWC, uint8）
        "timestamp": float,        # Unix 时间戳（秒）
    }

    约束：
    - 禁止在此层引入任何模型推理或训练逻辑。
    - 所有参数（路径、尺寸等）均须通过 ConfigManager 从 config.yaml 读取。
    """

    @abstractmethod
    def __iter__(self) -> "Iterator[dict]":
        """返回迭代器自身。"""
        ...

    @abstractmethod
    def __next__(self) -> "dict":
        """
        产出下一帧。

        Returns:
            帧字典 {frame_id, source, raw, timestamp}。

        Raises:
            StopIteration: 数据源耗尽时。
        """
        ...

    @abstractmethod
    def __len__(self) -> int:
        """
        返回数据源的总帧数。
        对于无限流（摄像头），返回 -1。
        """
        ...

    @abstractmethod
    def release(self) -> None:
        """
        释放底层资源（文件句柄、VideoCapture 对象等）。
        必须在使用完成后调用，建议配合 with 语句使用。
        """
        ...

    def __enter__(self) -> "AbstractDataLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.release()
        return False

