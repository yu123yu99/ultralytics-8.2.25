"""Command palette target registry for MainWindow."""

from __future__ import annotations

from yolov8.gui.main_window.quick_actions import iter_quick_action_command_targets
from yolov8.gui.widgets.nav_bar import NavBar

EXTRA_COMMAND_TARGETS: tuple[tuple[str, str, str, str], ...] = (
    ("dataset_mix", "数据集混合", "数据集 & AI", "混合 合并 mix"),
    ("export", "模型导出", "模型交付中心", "onnx paddle tensorrt"),
    ("prune", "模型剪枝", "模型交付中心", "剪枝 稀疏"),
    ("quantize", "模型量化", "模型交付中心", "int8 量化"),
    ("compress", "联合压缩", "模型交付中心", "压缩"),
    ("deploy", "边缘部署", "模型交付中心", "部署 edge"),
    ("validate", "模型验证", "模型评估中心", "评估 验证 val"),
    ("compare", "多模型对比", "模型评估中心", "compare ab"),
    ("profiler", "性能分析", "模型评估中心", "profile 性能"),
    ("multicam", "多路摄像头", "感知接入中心", "camera 摄像头"),
    ("rtsp_manager", "RTSP 流调度", "感知接入中心", "rtsp 视频流"),
    ("calibration", "相机标定", "感知接入中心", "calibration 标定"),
    ("radar_3d", "3D 雷达看板", "感知接入中心", "radar 雷达"),
    ("map_fusion", "CAD 地图融合", "感知接入中心", "map cad 地图"),
    ("protocol_hub", "工业协议中枢", "感知接入中心", "modbus mqtt opc"),
    ("ops_governance_center", "治理总控", "运维治理中心", "治理 总控"),
    ("ops_closed_loop", "运维闭环", "运维治理中心", "闭环 工单"),
    ("ops_config_approval", "配置审批", "运维治理中心", "审批 配置"),
    ("ops_inbox", "消息收件箱", "运维治理中心", "inbox 消息"),
    ("ops_policy_orchestration", "策略编排", "运维治理中心", "策略 编排"),
    ("ops_policy_delivery_center", "策略运营", "运维治理中心", "策略 运营"),
    ("ops_periodic_report_center", "周报月报", "运维治理中心", "报告 周报 月报"),
    ("multi_site_registry", "站点协同", "多站点运维中心", "站点 注册"),
    ("multi_site_batch", "批量任务", "多站点运维中心", "批量"),
    ("multi_site_batch_report", "批量报告", "多站点运维中心", "报告"),
    ("multi_site_health", "健康趋势", "多站点运维中心", "健康 趋势"),
    ("multi_site_topology", "运维拓扑", "多站点运维中心", "拓扑"),
    ("multi_site_effect_compare", "效果对比", "多站点运维中心", "效果 对比"),
    ("camera_health_history", "摄像头健康", "多站点运维中心", "摄像头 健康"),
    ("field_acceptance_score", "验收评分", "多站点运维中心", "验收 评分"),
    ("industrial_safety", "工业安全", "安全审计中心", "安全 工业"),
    ("security_hub", "安全审计", "安全审计中心", "security 审计"),
    ("audit_log", "巡检日志", "安全审计中心", "日志 巡检"),
    ("alert_rule", "报警联动", "安全审计中心", "报警 alert"),
    ("notification_hub", "消息推送", "安全审计中心", "通知 推送"),
    ("api", "API 服务器", "系统运维中心", "api server"),
    ("mlops", "自治 MLOps", "系统运维中心", "mlops"),
    ("cluster", "集群管理", "系统运维中心", "cluster 集群"),
    ("acceptance_report_center", "验收报告", "系统运维中心", "验收 报告"),
    ("plugins", "插件管理", "插件生态中心", "plugin 插件"),
    ("market", "插件市场", "插件生态中心", "market 市场"),
)


def build_command_palette_entries(
    extra_targets: tuple[tuple[str, str, str, str], ...] = EXTRA_COMMAND_TARGETS,
) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(page_id: str, label: str, group: str, keywords: str = "") -> None:
        if page_id in seen:
            return
        seen.add(page_id)
        entries.append({
            "page_id": page_id,
            "label": label,
            "group": group,
            "keywords": keywords,
        })

    for group, _expanded, items in NavBar._SECTIONS:
        for page_id, label, _icon in items:
            add(page_id, label, group, group)

    for page_id, label, group, keywords in iter_quick_action_command_targets():
        add(page_id, label, group, keywords)

    for page_id, label, group, keywords in extra_targets:
        add(page_id, label, group, keywords)
    return entries


__all__ = ["EXTRA_COMMAND_TARGETS", "build_command_palette_entries"]
