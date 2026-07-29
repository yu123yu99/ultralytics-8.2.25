"""Validation report center helpers."""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.common.staged_artifact_transaction import StagedArtifactTransaction
from yolov8.utils.model_artifacts import (
    ModelValidationRecord,
    list_unified_models,
    normalize_model_task_type,
    rank_model_validation_records,
    resolve_project_path,
    to_unified_relative_path,
    validation_record_primary_metric_value,
)
from yolov8.utils.ops_feature_hub_records import ValidationReportBundle, ValidationReportRecord
from yolov8.utils.ops_report_writers import _html_from_markdown, _write_pdf_report
from yolov8.utils.yolo_family_adapter import build_validation_metric_cards, task_type_to_label


logger = logging.getLogger(__name__)

__all__ = [
    "resolve_validation_report_dir",
    "generate_validation_report_bundle",
    "list_validation_report_records",
    "build_validation_report_preview",
    "export_validation_report_digest",
]


def _get_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    return get_path_helper().project_root.resolve()


def _now_text(checked_at: datetime | None = None) -> str:
    return (checked_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _to_float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _parse_time(text: str) -> datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(str(text or ""), fmt)
        except ValueError:
            continue
    return None


def _record_metric_label(record: ModelValidationRecord | None) -> str:
    if record is None:
        return "主指标"
    return str(record.primary_metric_label or "mAP50")


def _extract_class_metrics(metrics: dict[str, Any]) -> list[tuple[str, float]]:
    raw = (
        metrics.get("per_class")
        or metrics.get("class_metrics")
        or metrics.get("classes")
        or metrics.get("class_results")
        or {}
    )
    items: list[tuple[str, float]] = []
    if isinstance(raw, dict):
        iterator = raw.items()
    elif isinstance(raw, list):
        iterator = []
        for item in raw:
            if isinstance(item, dict):
                name = item.get("name", item.get("class", item.get("label", "")))
                iterator.append((name, item))
    else:
        iterator = []

    for name, value in iterator:
        if isinstance(value, dict):
            score = _to_float(
                value.get("mAP50", value.get("map50", value.get("precision", value.get("Precision", 0.0))))
            )
        else:
            score = _to_float(value)
        items.append((str(name), score))
    return [item for item in items if item[0]]


def _validation_metric_lines(metrics: dict[str, Any]) -> list[str]:
    return [
        f"- {label}：{float(value):.4f}"
        for label, value in build_validation_metric_cards(metrics, metrics.get("task_type"))
        if value is not None
    ]


def resolve_validation_report_dir(
    *,
    project_root: str | Path | None = None,
) -> Path:
    """返回验证报告中心目录。"""
    return _get_project_root(project_root) / "runs" / "reports" / "validation"


def _resolve_report_sidecar_path(
    base_dir: Path,
    value: str | Path | None,
    suffix: str,
    *,
    fallback_stem: str = "report",
) -> str:
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        return str(path)
    return str((base_dir / f"{fallback_stem}{suffix}").resolve())


_REPORT_SUFFIXES = {
    "markdown": ".md",
    "html": ".html",
    "pdf": ".pdf",
    "json": ".json",
}
_REPORT_FALLBACK_TIME = datetime(1970, 1, 1)


def _safe_unlink(
    path: Path,
    retry_settings: FilesystemRetrySettings | None = None,
) -> None:
    settings = retry_settings or load_filesystem_retry_settings()
    try:
        retry_filesystem_access_error(
            lambda: path.unlink(missing_ok=True),
            settings,
        )
    except OSError:
        logger.warning("Failed to remove validation report artifact %s", path, exc_info=True)


def _temporary_sibling(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{uuid4().hex}.tmp{path.suffix}")


def _reserve_report_paths(
    report_dir: Path,
    base_stem: str,
    retry_settings: FilesystemRetrySettings | None = None,
) -> tuple[dict[str, Path], Path]:
    """Atomically reserve a non-conflicting report stem for this process."""
    settings = retry_settings or load_filesystem_retry_settings()
    sequence = 1
    while True:
        stem = base_stem if sequence == 1 else f"{base_stem}_{sequence}"
        paths = {name: report_dir / f"{stem}{suffix}" for name, suffix in _REPORT_SUFFIXES.items()}
        reservation = report_dir / f".{stem}.lock"
        if any(path.exists() for path in paths.values()):
            sequence += 1
            continue
        try:
            retry_filesystem_access_error(
                lambda: reservation.touch(exist_ok=False),
                settings,
            )
        except FileExistsError:
            sequence += 1
            continue
        if any(path.exists() for path in paths.values()):
            _safe_unlink(reservation, settings)
            sequence += 1
            continue
        return paths, reservation


def _publish_validation_artifacts(
    paths: dict[str, Path],
    *,
    markdown_text: str,
    html_text: str,
    pdf_title: str,
    pdf_lines: list[str],
    json_text: str,
    retry_settings: FilesystemRetrySettings | None = None,
) -> None:
    """Publish a complete report bundle, leaving no visible partial bundle on failure."""
    settings = retry_settings or load_filesystem_retry_settings()
    temporary = {name: _temporary_sibling(path) for name, path in paths.items()}
    try:
        retry_filesystem_access_error(
            lambda: temporary["markdown"].write_text(markdown_text, encoding="utf-8"),
            settings,
        )
        retry_filesystem_access_error(
            lambda: temporary["html"].write_text(html_text, encoding="utf-8"),
            settings,
        )
        retry_filesystem_access_error(
            lambda: _write_pdf_report(temporary["pdf"], pdf_title, pdf_lines),
            settings,
        )
        retry_filesystem_access_error(
            lambda: temporary["json"].write_text(json_text, encoding="utf-8"),
            settings,
        )

        if any(path.exists() for path in paths.values()):
            raise FileExistsError("验证报告目标文件在发布前已被其他进程占用")
        # JSON is the report-center index entry, so publish it only after every sidecar exists.
        StagedArtifactTransaction(settings, logger=logger).commit(
            (temporary[name], paths[name])
            for name in ("markdown", "html", "pdf", "json")
        )
    finally:
        for path in temporary.values():
            _safe_unlink(path, settings)


def _atomic_write_text(
    path: Path,
    text: str,
    retry_settings: FilesystemRetrySettings | None = None,
) -> None:
    settings = retry_settings or load_filesystem_retry_settings()
    temporary = _temporary_sibling(path)
    try:
        retry_filesystem_access_error(
            lambda: temporary.write_text(text, encoding="utf-8"),
            settings,
        )
        StagedArtifactTransaction(settings, logger=logger).commit([(temporary, path)])
    finally:
        _safe_unlink(temporary, settings)


def _next_available_path(path: Path) -> Path:
    if not path.exists():
        return path
    sequence = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{sequence}{path.suffix}")
        if not candidate.exists():
            return candidate
        sequence += 1


def _safe_report_timestamp(path: Path) -> datetime:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except (OSError, OverflowError, ValueError):
        return _REPORT_FALLBACK_TIME



def generate_validation_report_bundle(
    model_path: str | Path,
    dataset_path: str | Path,
    metrics: dict[str, Any],
    *,
    output_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    checked_at: datetime | None = None,
) -> ValidationReportBundle:
    """Generate Markdown/HTML/PDF/JSON validation report artifacts."""
    root = _get_project_root(project_root)
    ts = checked_at or datetime.now()
    report_dir = Path(output_dir) if output_dir else resolve_validation_report_dir(project_root=root)
    report_dir.mkdir(parents=True, exist_ok=True)
    retry_settings = load_filesystem_retry_settings()

    try:
        rel_model = to_unified_relative_path(resolve_project_path(model_path, root), root)
    except Exception:
        rel_model = str(model_path or "")
    dataset_text = str(dataset_path or "-")
    records = list_unified_models(None, project_root=root)
    selected = next((item for item in records if item.relative_path == rel_model), None)
    ranked = rank_model_validation_records(records)
    history = selected.validation_history if selected else []

    task_type = normalize_model_task_type(metrics.get("task_type")) or (selected.task_type if selected is not None else "")
    task_label = task_type_to_label(task_type) if task_type else "通用任务"
    title = f"模型验证报告（{task_label}）"
    metric_lines = _validation_metric_lines(metrics)
    if not metric_lines:
        metric_lines = ["- 暂无可展示指标"]

    trend_metric_label = _record_metric_label(history[0] if history else (selected.best_validation if selected else None))
    trend_lines = [
        f"| 时间 | 数据集 | {trend_metric_label} |",
        "| --- | --- | ---: |",
    ]
    for item in history[:10]:
        trend_lines.append(
            f"| {item.checked_at} | {item.dataset_path or '-'} | {validation_record_primary_metric_value(item):.4f} |"
        )
    if len(trend_lines) == 2:
        trend_lines.append("| 暂无历史 | - | - |")

    compare_candidates = [item for item in ranked if not task_type or not item.task_type or item.task_type == task_type]
    compare_label = _record_metric_label(selected.best_validation if selected else None)
    compare_lines = [
        f"| 排名 | 模型 | {compare_label} | 最佳数据集 |",
        "| ---: | --- | ---: | --- |",
    ]
    for idx, item in enumerate(compare_candidates[:8], start=1):
        best = item.best_validation
        compare_lines.append(
            f"| {idx} | {item.name} | {(validation_record_primary_metric_value(best) if best else 0.0):.4f} | {(best.dataset_path if best else '-')} |"
        )
    if len(compare_lines) == 2:
        compare_lines.append("| - | 暂无对比模型 | - | - |")

    class_items = _extract_class_metrics(metrics)
    class_lines: list[str] = []
    if class_items:
        best_class = max(class_items, key=lambda item: item[1])
        worst_class = min(class_items, key=lambda item: item[1])
        class_lines.extend(
            [
                f"- 最佳类别：{best_class[0]}（{best_class[1]:.4f}）",
                f"- 最弱类别：{worst_class[0]}（{worst_class[1]:.4f}）",
            ]
        )
    else:
        class_lines.append("- 当前任务没有可用的分类级别指标")

    primary_metric_label = str(metrics.get("primary_metric_label") or compare_label or "主指标")
    suggestion_lines = [
        "- 建议结合当前数据集和现场任务一起评估结果。",
        f"- 当前重点关注指标为 {primary_metric_label}，可结合历史趋势继续优化。",
    ]
    if task_type == "detect":
        suggestion_lines.extend(
            [
                "- 重点关注 Precision / Recall 的平衡。",
                "- 如需上线，可继续结合 mAP50 与 mAP50-95 评估泛化能力。",
            ]
        )
    elif task_type == "classify":
        suggestion_lines.extend(
            [
                "- 重点关注 Top1 与 Top5 的一致性变化。",
                "- 如类别分布不均衡，建议结合混淆类别继续补样。",
            ]
        )
    elif task_type in {"segment", "pose", "obb"}:
        suggestion_lines.append("- 建议继续结合任务可视化结果与主指标一起复核。")
    else:
        suggestion_lines.append("- 建议结合现场样例继续做人工复核。")

    md_text = "\n".join(
        [
            f"# {title}",
            "",
            f"- 报告时间：{ts.strftime('%Y-%m-%d %H:%M:%S')}",
            f"- 模型：{rel_model}",
            f"- 数据集：{dataset_text}",
            f"- 任务：{task_label}",
            "",
            "## 指标摘要",
            *metric_lines,
            "",
            "## 指标趋势",
            *trend_lines,
            "",
            "## 模型对比",
            *compare_lines,
            "",
            "## 类别观察",
            *class_lines,
            "",
            "## 建议",
            *suggestion_lines,
            "",
        ]
    ).rstrip() + "\n"

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(rel_model or "report").stem).strip("_") or "report"
    stamp = ts.strftime("%Y%m%d_%H%M%S")
    paths, reservation = _reserve_report_paths(
        report_dir,
        f"{safe_name}_{stamp}",
        retry_settings,
    )
    try:
        payload = {
            "generated_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "model_path": rel_model,
            "dataset_path": dataset_text,
            "metrics": dict(metrics or {}),
            "markdown_path": str(paths["markdown"].resolve()),
            "html_path": str(paths["html"].resolve()),
            "pdf_path": str(paths["pdf"].resolve()),
            "json_path": str(paths["json"].resolve()),
            "title": title,
        }
        _publish_validation_artifacts(
            paths,
            markdown_text=md_text,
            html_text=_html_from_markdown(md_text, title),
            pdf_title=title,
            pdf_lines=[
                f"模型：{rel_model}",
                f"数据集：{dataset_text}",
                f"任务：{task_label}",
                *metric_lines,
                *class_lines,
                *suggestion_lines,
            ],
            json_text=json.dumps(payload, ensure_ascii=False, indent=2),
            retry_settings=retry_settings,
        )
    finally:
        _safe_unlink(reservation, retry_settings)
    return ValidationReportBundle(
        output_dir=str(report_dir.resolve()),
        markdown_path=str(paths["markdown"].resolve()),
        html_path=str(paths["html"].resolve()),
        pdf_path=str(paths["pdf"].resolve()),
        json_path=str(paths["json"].resolve()),
    )


def list_validation_report_records(
    *,
    project_root: str | Path | None = None,
    report_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[ValidationReportRecord]:
    """读取验证报告中心，按时间倒序返回报告记录。"""
    directory = Path(report_dir) if report_dir else resolve_validation_report_dir(project_root=project_root)
    if not directory.is_dir():
        return []

    records: list[ValidationReportRecord] = []
    for json_path in sorted(directory.glob("*.json")):
        try:
            payload = _read_json(json_path, {})
            if not isinstance(payload, dict) or not payload:
                continue
            metrics = payload.get("metrics")
            if not isinstance(metrics, dict):
                metrics = {}
            records.append(
                ValidationReportRecord(
                    generated_at=str(payload.get("generated_at") or _now_text(_safe_report_timestamp(json_path))),
                    title=str(payload.get("title") or "模型验证报告"),
                    model_path=str(payload.get("model_path") or ""),
                    dataset_path=str(payload.get("dataset_path") or ""),
                    metrics=metrics,
                    markdown_path=_resolve_report_sidecar_path(
                        json_path.parent,
                        payload.get("markdown_path"),
                        ".md",
                        fallback_stem=json_path.stem,
                    ),
                    html_path=_resolve_report_sidecar_path(
                        json_path.parent,
                        payload.get("html_path"),
                        ".html",
                        fallback_stem=json_path.stem,
                    ),
                    pdf_path=_resolve_report_sidecar_path(
                        json_path.parent,
                        payload.get("pdf_path"),
                        ".pdf",
                        fallback_stem=json_path.stem,
                    ),
                    json_path=str(json_path.resolve()),
                )
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            continue

    records.sort(
        key=lambda item: (
            _parse_time(item.generated_at) or _safe_report_timestamp(Path(item.json_path)),
            Path(item.model_path).name.lower(),
        ),
        reverse=True,
    )
    return records[:limit] if limit and limit > 0 else records



def build_validation_report_preview(record: ValidationReportRecord) -> str:
    """Build a compact text preview for the validation report center."""
    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    task_label = task_type_to_label(metrics.get("task_type")) if metrics else "通用任务"

    lines = [
        record.title or f"模型验证报告（{task_label}）",
        "",
        f"报告时间：{record.generated_at or '-'}",
        f"模型：{record.model_path or '-'}",
        f"数据集：{record.dataset_path or '-'}",
        f"任务：{task_label}",
        "",
        "指标摘要",
        *_validation_metric_lines(metrics),
        "",
        "导出文件",
    ]
    for label, path_text in (("Markdown", record.markdown_path), ("HTML", record.html_path), ("PDF", record.pdf_path)):
        path = Path(path_text) if path_text else None
        state = "已生成" if path and path.is_file() else "缺失"
        lines.append(f"- {label}：{state} | {(path.name if path else '-')}")

    md_path = Path(record.markdown_path) if record.markdown_path else None
    if md_path and md_path.is_file():
        try:
            summary_lines = [
                line.strip()
                for line in md_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeError) as exc:
            lines.extend(["", "Markdown 摘要", f"Markdown 摘要读取失败：{exc}"])
        else:
            if summary_lines:
                lines.extend(["", "Markdown 摘要"])
                lines.extend(summary_lines[1:13])
    else:
        lines.extend(["", "Markdown 摘要", "当前 Markdown 报告文件不存在。"])
    return "\n".join(lines)


def export_validation_report_digest(
    records: list[ValidationReportRecord],
    *,
    output_path: str | Path | None = None,
    project_root: str | Path | None = None,
    title: str = "验证报告中心筛选摘要",
) -> Path:
    """Export a filtered validation report digest in Markdown."""
    root = _get_project_root(project_root)
    if output_path:
        target = Path(output_path)
    else:
        target = _next_available_path(
            resolve_validation_report_dir(project_root=root)
            / f"validation_digest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        )
    lines = [
        f"# {title}",
        "",
        f"- 生成时间：{_now_text()}",
        f"- 报告数量：{len(records)}",
        "",
    ]
    if not records:
        lines.append("当前筛选条件下没有可导出的验证报告。")
    for idx, record in enumerate(records, start=1):
        metrics = record.metrics or {}
        task_label = task_type_to_label(metrics.get("task_type")) if metrics else "通用任务"
        lines.extend(
            [
                f"## {idx}. {Path(record.model_path).name or '未命名模型'}",
                f"- 报告时间：{record.generated_at or '-'}",
                f"- 模型：{record.model_path or '-'}",
                f"- 数据集：{record.dataset_path or '-'}",
                f"- 任务：{task_label}",
                *_validation_metric_lines(metrics),
                f"- HTML：{record.html_path or '-'}",
                f"- PDF：{record.pdf_path or '-'}",
                "",
            ]
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(target, "\n".join(lines).rstrip() + "\n")
    return target
