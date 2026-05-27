#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置 Schema 定义
使用 Pydantic 进行配置验证
"""

from typing import Optional, Dict, Any, List, Union
from pydantic import BaseModel, Field, field_validator
from pathlib import Path


class PathsConfig(BaseModel):
    """路径配置"""

    dataset: str = Field(default="data", description="数据集根目录")
    train: str = Field(default="data/images/train", description="训练集路径")
    val: str = Field(default="data/images/val", description="验证集路径")
    test: str = Field(default="data/images/test", description="测试集路径")
    data_config: str = Field(default="data.yaml", description="数据配置文件")
    output: str = Field(default="runs/detect", description="输出目录")
    images: str = Field(default="data/images", description="图像目录")
    videos: str = Field(default="data/videos", description="视频目录")
    temp: str = Field(default="temp", description="临时目录")


    model_config = {"extra": "allow", "validate_assignment": True}


class ModelConfig(BaseModel):
    """模型配置"""

    type: str = Field(default="yolov8/weights/yolov8n.pt", description="模型类型")
    path: str = Field(default="yolov8/weights/yolov8n.pt", description="模型路径")
    device: str = Field(default="auto", description="设备类型")
    imgsz: int = Field(default=640, ge=32, le=1280, description="图像尺寸")
    # ✅ 专家级优化：自动导出配置
    auto_export: bool = Field(default=False, description="是否在启动时自动导出优化格式")
    export_format: str = Field(default="engine", description="目标导出格式 (engine, openvino, onnx)")
    export_half: bool = Field(default=True, description="导出时是否使用半精度")
    export_int8: bool = Field(default=False, description="是否进行 INT8 量化")
    
    # ✅ 极致优化：LRU 缓存管理
    cache_size: int = Field(default=3, ge=1, le=10, description="显存 LRU 权重缓存大小")

    model_config = {
        "extra": "allow",
        "validate_assignment": True
    }


class TrainingConfig(BaseModel):
    """训练配置"""

    epochs: int = Field(default=200, ge=1, le=1000, description="训练轮数")
    batch_size: int = Field(default=16, ge=1, le=256, description="批次大小")
    workers: int = Field(default=8, ge=0, le=32, description="数据加载线程数")
    optimizer: str = Field(default="SGD", description="优化器")
    lr0: float = Field(default=0.001, gt=0, lt=1, description="初始学习率")
    amp: bool = Field(default=True, description="混合精度训练")
    resume: Optional[Union[bool, str]] = Field(default=None, description="恢复训练")
    name: str = Field(default="train", description="实验名称")
    pre_check_dataset: bool = Field(default=True, description="训练前检查数据集")
    auto_fix_dataset: bool = Field(default=False, description="自动修复数据集问题")
    continue_on_quality_issues: bool = Field(default=False, description="质量问题时继续训练")

    @field_validator("batch_size")
    @classmethod
    def validate_batch(cls, v: int) -> int:
        """验证批次大小制造"""
        if v > 128:
            import warnings

            warnings.warn(f"批次大小 {v} 较大，可能导致内存不足")
        return v


    model_config = {"extra": "allow", "validate_assignment": True}


class PredictionConfig(BaseModel):
    """预测配置"""

    conf: float = Field(default=0.25, ge=0, le=1, description="置信度阈值")
    iou: float = Field(default=0.7, ge=0, le=1, description="IOU 阈值")
    max_det: int = Field(default=300, ge=1, le=1000, description="最大检测数")
    save: bool = Field(default=True, description="保存结果")


    model_config = {"extra": "allow", "validate_assignment": True}


class VideoConfig(BaseModel):
    """视频配置"""

    default_source: str = Field(default="0", description="默认视频源")
    webcam_fps: float = Field(default=30.0, gt=0, le=120, description="摄像头帧率")
    conf: float = Field(default=0.25, ge=0, le=1, description="置信度阈值")
    iou: float = Field(default=0.7, ge=0, le=1, description="IOU 阈值")


    model_config = {"extra": "allow", "validate_assignment": True}


class WebcamConfig(BaseModel):
    """摄像头配置"""

    device_id: int = Field(default=0, ge=0, description="摄像头设备ID")
    show_result: bool = Field(default=True, description="显示结果")
    save_screenshot: bool = Field(default=True, description="保存截图")
    screenshot_dir: str = Field(default="temp/webcam_screenshots", description="截图目录")


    model_config = {"extra": "allow", "validate_assignment": True}


class TTSConfig(BaseModel):
    """TTS 配置"""

    enabled: bool = Field(default=False, description="启用 TTS")
    engine: str = Field(default="auto", description="TTS 引擎")
    cooldown: float = Field(default=2.0, ge=0, description="冷却时间")
    min_confidence: float = Field(default=0.5, ge=0, le=1, description="最小置信度")


    model_config = {"extra": "allow", "validate_assignment": True}


class ClusterConfig(BaseModel):
    """分布式集群配置"""
    enabled: bool = Field(default=False, description="是否启用集群模式")
    node_name: str = Field(default="node-auto", description="节点名称")
    port: int = Field(default=50051, ge=1024, le=65535, description="集群通信端口")
    task_bind_host: str = Field(default="0.0.0.0", description="TCP 任务分发监听地址")
    task_port: int = Field(default=57422, ge=1024, le=65535, description="TCP 任务分发端口")
    discovery_enabled: bool = Field(default=True, description="是否启用自动发现")
    offload_threshold: float = Field(default=0.95, ge=0.5, le=1.0, description="触发任务卸载的负载阈值")

    model_config = {"extra": "allow", "validate_assignment": True}


class VLMConfig(BaseModel):
    """VLM 高级配置"""
    enabled: bool = Field(default=True, description="是否启用 VLM")
    backend: str = Field(default="auto", description="后端类型 (auto, minicpm, openai, gemini, claude)")
    model_path: Optional[str] = Field(default=None, description="本地模型路径")
    precision: str = Field(default="fp16", description="推理精度 (fp16, int8, int4)")
    batch_timeout: float = Field(default=0.1, ge=0.01, le=1.0, description="Batch 聚合超时(秒)")
    max_batch_size: int = Field(default=8, ge=1, le=32, description="最大 Batch 大小")
    complexity_threshold: float = Field(default=0.7, ge=0, le=1, description="端云切换复杂度阈值")

    model_config = {"extra": "allow", "validate_assignment": True}


class VisualizationConfig(BaseModel):
    """可视化配置"""

    enabled: bool = Field(default=True, description="启用可视化")
    show_panel: bool = Field(default=True, description="显示面板")
    show_count: bool = Field(default=True, description="显示计数")
    panel_alpha: float = Field(default=0.85, ge=0, le=1, description="面板透明度")
    font_scale: float = Field(default=1.0, gt=0, le=3, description="字体缩放")
    
    # ✅ 极致优化：UI 渲染节流设置
    ui_throttling: Dict[str, float] = Field(
        default_factory=lambda: {"high": 0.016, "medium": 0.1, "low": 0.5},
        description="不同优先级的更新时间间隔(秒)"
    )


    model_config = {"extra": "allow", "validate_assignment": True}


class YOLOConfig(BaseModel):
    """YOLOv8 完整配置"""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    webcam: WebcamConfig = Field(default_factory=WebcamConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    cluster: ClusterConfig = Field(default_factory=ClusterConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)

    model_config = {
        "extra": "allow",
        "validate_assignment": True
    }

    def validate(self) -> List[str]:
        """
        验证配置完整性

        Returns:
            错误列表
        """
        errors = []

        # 验证路径存在性
        critical_paths = [
            ("model.path", self.model.path),
        ]

        for name, path in critical_paths:
            if not Path(path).exists():
                errors.append(f"{name}: 文件不存在 - {path}")

        # 验证设备配置
        # ✅ 性能优化：使用set替代list
        if self.model.device not in {"auto", "cpu", "cuda", "mps"}:
            if not self.model.device.startswith("cuda:"):
                errors.append(f"model.device: 无效的设备类型 - {self.model.device}")

        return errors

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值（支持点号分隔的键）

        Args:
            key: 配置键（如 'training.epochs'）
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self

        try:
            for k in keys:
                if hasattr(value, k):
                    value = getattr(value, k)
                else:
                    return default
            return value
        except (AttributeError, KeyError):
            return default

    def set(self, key: str, value: Any):
        """
        设置配置值（支持点号分隔的键）

        Args:
            key: 配置键
            value: 配置值
        """
        keys = key.split(".")
        obj = self

        for k in keys[:-1]:
            if hasattr(obj, k):
                obj = getattr(obj, k)
            else:
                raise KeyError(f"配置键不存在: {k}")

        setattr(obj, keys[-1], value)


def load_config_with_validation(config_path: str = "yolov8/config.yaml") -> YOLOConfig:
    """
    加载并验证配置

    Args:
        config_path: 配置文件路径

    Returns:
        验证后的配置对象

    Raises:
        ValueError: 配置验证失败
    """
    import yaml
    import os

    # 加载 YAML 配置
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        yaml_config = yaml.safe_load(f)

    # 环境变量覆盖
    yaml_config = _apply_env_overrides(yaml_config)

    # 创建配置对象
    try:
        config = YOLOConfig(**yaml_config)
    except Exception as e:
        raise ValueError(f"配置解析失败: {e}")

    # 验证配置
    errors = config.validate()
    if errors:
        error_msg = "\n".join(errors)
        raise ValueError(f"配置验证失败:\n{error_msg}")

    return config

def validate_config(config_dict: dict) -> bool:
    """
    提供全局验证接口 (Architect 验收标准)
    """
    config = YOLOConfig(**config_dict)
    errors = config.validate()
    if errors:
        return False
    return True


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    应用环境变量覆盖

    环境变量格式: YOLO_<SECTION>_<KEY>
    例如: YOLO_TRAINING_EPOCHS=100

    Args:
        config: 原始配置字典

    Returns:
        应用环境变量后的配置
    """
    import os

    for env_key, env_value in os.environ.items():
        if not env_key.startswith("YOLO_"):
            continue

        # 解析环境变量
        parts = env_key[5:].lower().split("_")
        if len(parts) < 2:
            continue

        section = parts[0]
        key = "_".join(parts[1:])

        # 应用覆盖
        if section in config:
            # 类型转换
            if env_value.lower() in ["true", "false"]:
                env_value = env_value.lower() == "true"
            elif env_value.isdigit():
                env_value = int(env_value)
            elif env_value.replace(".", "", 1).isdigit():
                env_value = float(env_value)

            config[section][key] = env_value

    return config
