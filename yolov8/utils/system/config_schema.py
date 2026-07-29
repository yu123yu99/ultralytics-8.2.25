#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置 Schema 定义
使用 Pydantic 进行配置验证
"""

from typing import Optional, Dict, Any, List, Literal, Union
from pydantic import BaseModel, Field, field_validator
from pathlib import Path

from yolov8.utils.inference_config import DEFAULT_MODEL_PATH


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

    type: str = Field(default=DEFAULT_MODEL_PATH, description="模型类型")
    path: str = Field(default=DEFAULT_MODEL_PATH, description="模型路径")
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

            warnings.warn(f"批次大小 {v} 较大，可能导致内存不足", stacklevel=3)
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
    task_bind_host: str = Field(
        default="0.0.0.0",  # noqa: S104 - cluster is opt-in and authenticated
        description="TCP 任务分发监听地址",
    )
    task_port: int = Field(default=57422, ge=1024, le=65535, description="TCP 任务分发端口")
    consistency_secret_env: str = Field(
        default="YOLOV8_CLUSTER_SECRET",
        min_length=1,
        description="集群一致性 HMAC 密钥的环境变量名",
    )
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


class OCRPluginConfig(BaseModel):
    """OCR 插件配置"""

    enabled: bool = Field(default=False, description="启用 OCR 插件")
    lang: str = Field(default="ch", description="识别语言")
    use_angle_cls: bool = Field(default=True, description="启用文字方向分类")
    use_gpu: bool = Field(default=True, description="是否使用 GPU")
    fallback_mode: Literal["vlm", "mock"] = Field(
        default="vlm", description="降级模式 (vlm, mock)"
    )
    roi_classes: List[str] = Field(default_factory=list, description="需要 OCR 的 YOLO 类别")
    conf_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="置信度阈值")
    vlm_prompt: str = Field(
        default=(
            "Extract and output any characters, codes, numbers or text visible "
            "in this image region directly, without adding any conversational filler."
        ),
        description="VLM 降级识别提示词",
    )
    vlm_confidence: float = Field(
        default=0.9,
        strict=True,
        ge=0.0,
        le=1.0,
        description="VLM 降级结果置信度",
    )

    @field_validator("vlm_prompt")
    @classmethod
    def validate_vlm_prompt(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("VLM OCR prompt must not be empty")
        return normalized

    model_config = {"extra": "allow", "validate_assignment": True}


class AnomalyDetectorPluginConfig(BaseModel):
    """无监督异常检测插件配置"""

    enabled: bool = Field(default=False, description="启用无监督异常检测插件")
    backend: str = Field(default="statistical", description="异常检测后端 (statistical, vlm, model, mock)")
    roi_classes: List[str] = Field(default_factory=list, description="需要异常检测的特定 ROI 类别（为空则对整图进行检测）")
    anomaly_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="异常判定阈值")
    vlm_prompt: str = Field(
        default="请仔细观察此工业工件图像，是否存在划痕、污迹、裂纹、凹坑、变形等物理表面缺陷或装配缺陷？只回答'是'或'否'。",
        description="VLM 后端的提示词"
    )
    statistical_method: str = Field(default="contrast", description="统计学方法的类型 (contrast, edge)")
    model_path: str = Field(default="", description="外部无监督模型路径（ONNX/PT，当 backend 为 model 时使用）")

    model_config = {"extra": "allow", "validate_assignment": True}


class OPCUAHandshakeConfig(BaseModel):
    """OPC-UA 双向握手配置"""

    enabled: bool = Field(default=False, description="是否启用双向握手")
    trigger_node: str = Field(default="ns=2;s=Handshake_Trigger", description="触发检测的PLC节点ID")
    done_node: str = Field(default="ns=2;s=Handshake_Done", description="通知PLC检测完成的AI节点ID")
    result_node: str = Field(default="ns=2;s=Handshake_Result", description="存放检测结果的AI节点ID")


class OPCUAGatewayConfig(BaseModel):
    """OPC-UA 全局配置"""

    reconnect_sec: float = Field(default=5.0)
    reconnect_max_sec: float = 60.0
    reconnect_exp_base: float = 2.0
    reconnect_jitter_ratio: float = 0.2
    reconnect_check_interval_sec: float = 2.0
    queue_timeout_sec: float = 1.0
    retry_delay_sec: float = 0.05
    offline_buffer_batch_size: int = 1
    offline_buffer_flush_interval: float = 0.0
    endpoint: str = Field(default="opc.tcp://localhost:4840")
    namespace: str = Field(default="urn:free:opcua:server")
    heartbeat_node: str = Field(default="", description="心跳节点")
    heartbeat_interval_sec: float = Field(default=5.0)
    handshake: OPCUAHandshakeConfig = Field(default_factory=OPCUAHandshakeConfig)

    model_config = {"extra": "allow", "validate_assignment": True}


class AutoFinetuneConfig(BaseModel):
    """数据飞轮无人值守增量微调执行器配置"""

    enabled: bool = Field(default=False, description="是否启用无人值守增量微调")
    execution_hour: int = Field(default=2, description="执行小时（24小时制，默认凌晨2点）")
    check_interval_sec: int = Field(default=60, description="轮询检测时间间隔（秒）")
    max_gpu_util: float = Field(default=20.0, description="允许触发微调的最大GPU使用率")
    epochs: int = Field(default=5, description="增量微调 Epoch 数")
    batch_size: int = Field(default=8, description="Batch Size")
    imgsz: int = Field(default=640, description="输入图像尺寸")
    test_mode: bool = Field(default=False, description="测试模式（无视时间与负载轮询即触发）")

    model_config = {"extra": "allow", "validate_assignment": True}


class AlertConfig(BaseModel):
    """告警规则运行配置"""

    rules_file: str = Field(default="yolov8/config/alert_rules.json")
    serial_port: str = Field(default="")
    serial_baud: int = Field(default=9600)
    serial_timeout_sec: float = Field(default=1.0)
    webhook_timeout_sec: float = Field(default=3.0)

    model_config = {"extra": "allow", "validate_assignment": True}


class AuditConfig(BaseModel):
    """审计日志运行配置"""

    db_path: str = Field(default="data/audit.db", min_length=1)
    sqlite_timeout_sec: float = Field(default=5.0, gt=0)
    queue_get_timeout_sec: float = Field(default=0.5, gt=0)
    batch_size: int = Field(default=50, ge=1)
    flush_interval_sec: float = Field(default=0.5, gt=0)
    writer_join_timeout_sec: float = Field(default=5.0, gt=0)
    queue_maxsize: int = Field(default=10000, ge=1)
    alert_enqueue_timeout_sec: float = Field(default=0.25, ge=0)
    clip_error_max_chars: int = Field(default=1000, ge=1)
    write_retry_attempts: int = Field(default=3, ge=0)
    write_retry_initial_delay_sec: float = Field(default=0.05, ge=0)
    write_retry_backoff: float = Field(default=2.0, ge=1.0)
    write_retry_max_delay_sec: float = Field(default=1.0, gt=0)
    alert_query_limit: int = Field(default=1000, ge=1)
    detection_query_limit: int = Field(default=5000, ge=1)
    protocol_query_limit: int = Field(default=2000, ge=1)
    ops_query_limit: int = Field(default=2000, ge=1)

    model_config = {"extra": "allow", "validate_assignment": True}


class NotificationWebhookConfig(BaseModel):
    """Webhook 通知通道配置。"""

    enabled: bool = Field(default=False)
    webhook_url: str = Field(default="")

    model_config = {"extra": "allow", "validate_assignment": True}


class NotificationDingTalkConfig(NotificationWebhookConfig):
    """钉钉通知通道配置。"""

    at_mobiles: str = Field(default="")


class NotificationSMTPConfig(BaseModel):
    """SMTP 通知通道配置。"""

    enabled: bool = Field(default=False)
    host: str = Field(default="")
    port: int = Field(default=465, ge=1, le=65535)
    username: str = Field(default="")
    password: str = Field(default="")
    to: str = Field(default="")
    subject: str = Field(default="【工业AI】安全报警通知", min_length=1)
    security: str = Field(default="ssl", pattern="^(ssl|starttls|plain)$")
    auth_enabled: bool = Field(default=True)
    verify_tls: bool = Field(default=True)
    timeout_sec: float = Field(default=15.0, gt=0)

    model_config = {"extra": "allow", "validate_assignment": True}


class NotificationConfig(BaseModel):
    """通知投递队列、节流和通道配置。"""

    cooldown_min: float = Field(default=5.0, ge=0)
    timeout_sec: float = Field(default=10.0, gt=0)
    worker_count: int = Field(default=4, ge=1)
    queue_maxsize: int = Field(default=256, ge=1)
    enqueue_timeout_sec: float = Field(default=0.1, ge=0)
    shutdown_timeout_sec: float = Field(default=20.0, gt=0)
    template: str = Field(default="")
    wxwork: NotificationWebhookConfig = Field(default_factory=NotificationWebhookConfig)
    dingtalk: NotificationDingTalkConfig = Field(default_factory=NotificationDingTalkConfig)
    smtp: NotificationSMTPConfig = Field(default_factory=NotificationSMTPConfig)

    model_config = {"extra": "allow", "validate_assignment": True}


class BlackboxVLMReportConfig(BaseModel):
    """视觉黑盒 VLM 复盘报告配置"""

    enabled: bool = Field(default=True)
    backend: str = Field(default="mock")
    timeout_sec: float = Field(default=5.0)

    model_config = {"extra": "allow", "validate_assignment": True}


class BlackboxConfig(BaseModel):
    """视觉黑盒运行配置"""

    capacity: int = Field(default=300)
    output_dir: str = Field(default="runs/blackbox_records")
    max_files: int = Field(default=50)
    max_size_mb: float = Field(default=500.0)
    jpeg_quality: int = Field(default=80)
    fps: float = Field(default=20.0)
    vlm_report: BlackboxVLMReportConfig = Field(default_factory=BlackboxVLMReportConfig)

    model_config = {"extra": "allow", "validate_assignment": True}


class WatchdogConfig(BaseModel):
    """系统级看门狗守护配置"""

    enabled: bool = Field(default=False, description="是否启用看门狗")
    check_interval_sec: float = Field(default=10.0, description="健康检查间隔秒数")
    health_url: str = Field(default="http://127.0.0.1:8000/health", description="健康检查URL")
    max_failures: int = Field(default=3, description="最大允许连续失败次数")
    timeout_sec: float = Field(default=5.0, description="请求超时时间秒数")
    restart_command: str = Field(default="", description="自定义重启命令，为空时自动解析拉起")

    model_config = {"extra": "allow", "validate_assignment": True}


class OnlineCalibrationConfig(BaseModel):
    """在线相机外参自校准配置"""

    enabled: bool = Field(default=False, description="是否启用相机外参在线自校准")
    calibration_interval_frames: int = Field(default=100, description="自校准的帧率间隔，避免每帧都算消耗算力")
    min_depth_m: float = Field(default=0.5, description="有效平面拟合的最小深度（米）")
    max_depth_m: float = Field(default=10.0, description="有效平面拟合的最大深度（米）")
    smoothing_alpha: float = Field(default=0.1, description="新外参更新时的平滑滤波指数系数（指数移动平均 EMA）")

    model_config = {"extra": "allow", "validate_assignment": True}


class PluginsConfig(BaseModel):
    """插件全局配置"""

    ocr: OCRPluginConfig = Field(default_factory=OCRPluginConfig)
    anomaly_detector: AnomalyDetectorPluginConfig = Field(default_factory=AnomalyDetectorPluginConfig)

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
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    opcua: OPCUAGatewayConfig = Field(default_factory=OPCUAGatewayConfig)
    auto_finetune: AutoFinetuneConfig = Field(default_factory=AutoFinetuneConfig)
    alert: AlertConfig = Field(default_factory=AlertConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    notification: NotificationConfig = Field(default_factory=NotificationConfig)
    blackbox: BlackboxConfig = Field(default_factory=BlackboxConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    online_calibration: OnlineCalibrationConfig = Field(default_factory=OnlineCalibrationConfig)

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
        raise ValueError(f"配置解析失败: {e}") from e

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


def _parse_env_override_value(value: str) -> str | bool | int | float:
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if text and text.lstrip("+-").isdigit():
        return int(text)
    if any(marker in lowered for marker in (".", "e")):
        try:
            return float(text)
        except ValueError:
            pass
    return text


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
        section_config = config.get(section)
        if isinstance(section_config, dict):
            section_config[key] = _parse_env_override_value(env_value)

    return config
