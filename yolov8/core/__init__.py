"""
核心功能模块
包括训练、预测、评估等核心功能

架构约定（2026-02-20）：
  - 所有核心组件（训练器、推理器、导出器）必须实现 interfaces.py 中定义的抽象基类。
  - 新增组件时先在 interfaces.py 中定义接口，再在对应模块中实现。
"""
from importlib import import_module
from typing import Any

# 核心抽象接口（公共 API）
from yolov8.core.interfaces import (
    AbstractTrainer,
    AbstractPredictor,
    AbstractExporter,
    AbstractEvaluator,
)

__all__ = [
    "AbstractTrainer",
    "AbstractPredictor",
    "AbstractExporter",
    "AbstractEvaluator",
    "predict",
    # 2026-04-10 新增
    "VLMRuleEngine",
    "VLMRule",
    "VLMEvalResult",
    "SyntheticAugmentor",
    "AugmentResult",
    # 2026-04-10 第二批
    "HardwareWatchdog",
    "ThermalState",
    "ModelSizeHint",
    "TwinWebSocketStreamer",
    "CameraCalibration",
]

# 模块映射表 (支持目录重构后的向后兼容)
# 格式: '旧名称（不含 yolov8.core. 前缀）': '新完整路径'
_MODULE_REMAP = {
    "predict":                    "yolov8.core.predict",
    # ── 原有：实验性功能 ─────────────────────────────────────────────
    'federated_client':          'yolov8.core.experimental.federated.federated_client',
    'self_healing':              'yolov8.core.experimental.self_healing.self_healing',
    'self_healing_kernel':       'yolov8.core.experimental.self_healing.self_healing_kernel',
    'agent_coordinator':         'yolov8.core.experimental.agent_coordinator',
    'embodied_unified_commander':'yolov8.core.experimental.embodied_unified_commander',

    # ── 安全逻辑（Security）──────────────────────────────────────────
    'logical_shield':            'yolov8.core.security.logical_shield',
    'audit_engine':              'yolov8.core.security.audit_engine',
    'audit_ledger':              'yolov8.core.security.audit_ledger',
    'consistency_guard':         'yolov8.core.security.consistency_guard',
    'logic_vulnerability_scanner':'yolov8.core.security.logic_vulnerability_scanner',
    'governance_hub':            'yolov8.core.security.governance_hub',

    # ── 2026-02-20 本次迁移到 experimental/ 的模块 ─────────────────
    # 内核 / 低层硬件抽象
    'edge_federated_kernel':     'yolov8.core.experimental.edge_federated_kernel',
    'elastic_node_sync_kernel':  'yolov8.core.experimental.elastic_node_sync_kernel',
    'fusion_ops_kernel':         'yolov8.core.experimental.fusion_ops_kernel',
    'heterogeneous_compute_kernel':'yolov8.core.experimental.heterogeneous_compute_kernel',

    # 编排 / 调度
    'cluster_manager':           'yolov8.core.experimental.cluster_manager',
    'compute_orchestrator':      'yolov8.core.experimental.compute_orchestrator',
    'compute_router':            'yolov8.core.experimental.compute_router',
    'delivery_orchestrator':     'yolov8.core.experimental.delivery_orchestrator',
    'dispatcher':                'yolov8.core.experimental.dispatcher',
    'environment_optimizer':     'yolov8.core.experimental.environment_optimizer',
    'hpo_coordinator':           'yolov8.core.experimental.hpo_coordinator',
    'intervention_engine':       'yolov8.core.experimental.intervention_engine',
    'policy_optimizer':          'yolov8.core.experimental.policy_optimizer',
    'resource_arbiter':          'yolov8.core.experimental.resource_arbiter',
    'synergy_controller':        'yolov8.core.experimental.synergy_controller',
    'system_orchestrator':       'yolov8.core.experimental.system_orchestrator',
    'trainer_manager':           'yolov8.core.experimental.trainer_manager',

    # 分布式 / 联邦
    'distributed_gradient_accumulation':'yolov8.core.experimental.distributed_gradient_accumulation',
    'distributed_inference_manager':    'yolov8.core.experimental.distributed_inference_manager',
    'hot_mirror_manager':        'yolov8.core.experimental.hot_mirror_manager',
    'twin_sync_engine':          'yolov8.core.experimental.twin_sync_engine',

    # 数据 / 图形处理
    'cross_view_aligner':        'yolov8.core.experimental.cross_view_aligner',
    'data_sampler':              'yolov8.core.experimental.data_sampler',
    'graph_extractor':           'yolov8.core.experimental.graph_extractor',
    'knowledge_graph':           'yolov8.core.experimental.knowledge_graph',
    'logic_similarity_aligner':  'yolov8.core.experimental.logic_similarity_aligner',
    'multi_view_aligner':        'yolov8.core.experimental.multi_view_aligner',
    'spatiotemporal_logic_aggregator':'yolov8.core.experimental.spatiotemporal_logic_aggregator',

    # 训练变体
    'batch_optimizer_helper':    'yolov8.core.experimental.batch_optimizer_helper',
    'private_trainer':           'yolov8.core.experimental.private_trainer',
    'specialized_trainer':       'yolov8.core.specialized_trainer',

    # 推理与导出辅助
    'auto_exporter':             'yolov8.core.auto_exporter',
    'predict_export':            'yolov8.core.experimental.predict_export',
    'predict_stats':             'yolov8.core.experimental.predict_stats',
    'video_detector_api':        'yolov8.core.experimental.video_detector_api',
    'video_detector_cli':        'yolov8.core.experimental.video_detector_cli',
    'video_detector_engine':     'yolov8.core.experimental.video_detector_engine',
    'video_detector_stream':     'yolov8.core.experimental.video_detector_stream',

    # 工作流辅助
    'workflow_steps':            'yolov8.core.experimental.workflow_steps',
    'workflow_utils':            'yolov8.core.experimental.workflow_utils',
}

_ATTRIBUTE_REMAP = {
    "VLMRuleEngine": ("yolov8.core.vlm_rule_engine", "VLMRuleEngine"),
    "VLMRule": ("yolov8.core.vlm_rule_engine", "VLMRule"),
    "VLMEvalResult": ("yolov8.core.vlm_rule_engine", "VLMEvalResult"),
    "SyntheticAugmentor": ("yolov8.core.synthetic_augmentor", "SyntheticAugmentor"),
    "AugmentResult": ("yolov8.core.synthetic_augmentor", "AugmentResult"),
    "HardwareWatchdog": ("yolov8.core.hardware_watchdog", "HardwareWatchdog"),
    "ThermalState": ("yolov8.core.hardware_watchdog", "ThermalState"),
    "ModelSizeHint": ("yolov8.core.hardware_watchdog", "ModelSizeHint"),
    "TwinWebSocketStreamer": ("yolov8.core.twin_websocket_streamer", "TwinWebSocketStreamer"),
    "CameraCalibration": ("yolov8.core.twin_websocket_streamer", "CameraCalibration"),
}

def __getattr__(name: str) -> Any:
    """属性动态加载，确保重构后的向后兼容性"""
    if name in _MODULE_REMAP:
        return import_module(_MODULE_REMAP[name])
    if name in _ATTRIBUTE_REMAP:
        module_path, attr_name = _ATTRIBUTE_REMAP[name]
        return getattr(import_module(module_path), attr_name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
