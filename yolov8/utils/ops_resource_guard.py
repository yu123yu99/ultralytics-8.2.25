"""Training and validation resource guard checks."""

from __future__ import annotations

import shutil
from pathlib import Path

from yolov8.utils.ops_feature_hub_compat_common import _get_project_root, _now_text
from yolov8.utils.ops_feature_hub_records import ResourceGuardResult

__all__ = ["check_training_resource_guard"]


def check_training_resource_guard(
    *,
    project_root: str | Path | None = None,
    min_disk_gb: float = 2.0,
    min_gpu_free_mb: float = 512.0,
) -> ResourceGuardResult:
    root = _get_project_root(project_root)
    issues: list[str] = []
    suggestions: list[str] = []
    disk_free_gb = shutil.disk_usage(root).free / (1024 ** 3)
    if disk_free_gb < min_disk_gb:
        issues.append(f"磁盘剩余 {disk_free_gb:.1f} GB，低于训练/验证保护阈值 {min_disk_gb:.1f} GB。")
        suggestions.append("请先清理 runs、日志、旧交付包或迁移历史数据后再执行训练/验证。")

    cpu_percent = 0.0
    memory_percent = 0.0
    try:
        import psutil

        cpu_percent = float(psutil.cpu_percent(interval=0.0))
        memory_percent = float(psutil.virtual_memory().percent)
        if cpu_percent > 95:
            issues.append(f"CPU 当前占用 {cpu_percent:.0f}%，建议延后排程。")
        if memory_percent > 92:
            issues.append(f"内存当前占用 {memory_percent:.0f}%，建议关闭其他任务或延后排程。")
    except Exception:
        suggestions.append("未安装 psutil，已跳过 CPU/内存保护检查。")

    cuda_available = False
    gpu_free_mb = 0.0
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            gpu_free_mb = free_bytes / (1024 ** 2)
            if gpu_free_mb < min_gpu_free_mb:
                issues.append(f"CUDA 显存剩余 {gpu_free_mb:.0f} MB，低于保护阈值 {min_gpu_free_mb:.0f} MB。")
                suggestions.append("建议等待推理负载下降，或降低 batch/imgsz 后再执行训练/验证。")
        else:
            suggestions.append("未检测到 CUDA，将按 CPU 可用性执行保护判断。")
    except Exception:
        suggestions.append("无法读取 CUDA 显存状态，建议先执行一次实机自检。")

    if not issues:
        suggestions.append("资源保护检查通过，可继续执行训练/验证。")
    return ResourceGuardResult(
        checked_at=_now_text(),
        allowed=not issues,
        disk_free_gb=round(disk_free_gb, 2),
        cuda_available=cuda_available,
        gpu_free_mb=round(gpu_free_mb, 1),
        cpu_percent=round(cpu_percent, 1),
        memory_percent=round(memory_percent, 1),
        issues=issues,
        suggestions=suggestions,
    )
