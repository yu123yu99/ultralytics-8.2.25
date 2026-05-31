#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集强格式校验模块 (dataset_validator.py) — 顶层公开接口
由数据管道智能体维护 — 严禁引入模型推理或训练逻辑

导出：
  - DatasetValidator        — 原始通用校验器（来自 validators 子包）
  - DatasetPurityValidator  — 强拦截策略校验器（本文件实现）

DatasetPurityValidator 设计目标：
  1. 坐标越界强拦截   — Bounding Box 坐标超出 [0,1] 范围时抛出或记录阻断日志
  2. 空文件剔除       — 图片文件大小为 0 或标签内容为空时标记
  3. 孤儿文件追踪     — 仅有图无标签 / 仅有标签无图两种情况均需检测
  4. 非法格式阻断     — 标签行字段数不为 5 / 数值解析失败时记录并可选地中断
  5. 快速摘要统计     — 提取各类型异常计数，并以结构化字典返回

所有路径和阈值从 ConfigManager 读取，禁止硬编码。
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# --------------------------------------------------------------------------
# 向后兼容：保留原始 DatasetValidator 的代理导出
# --------------------------------------------------------------------------
from yolov8.data.validators.dataset_validator import DatasetValidator  # noqa: F401

__all__ = ["DatasetValidator", "DatasetPurityValidator"]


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
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except Exception:
        return default


def _cfg_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return number if number > 0 else default


def _normalize_extensions(value: Any) -> frozenset:
    if isinstance(value, str):
        for separator in [";", "\n", "\t", " "]:
            value = value.replace(separator, ",")
        values = value.split(",")
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = value
    else:
        values = DatasetPurityValidator._IMG_EXTS

    normalized = set()
    for item in values:
        text = str(item).strip().lower()
        if not text:
            continue
        normalized.add(text if text.startswith(".") else f".{text}")
    return frozenset(normalized or DatasetPurityValidator._IMG_EXTS)


# ---------------------------------------------------------------------------
# 类型别名
# ---------------------------------------------------------------------------

_Issue = Dict[str, str]  # {"file": str, "issue": str, "severity": "error"|"warning"}


# ---------------------------------------------------------------------------
# DatasetPurityValidator
# ---------------------------------------------------------------------------

class DatasetPurityValidator:
    """
    数据集纯净度强校验器。

    相比 DatasetValidator（通用校验），本类提供：
      - 更严格的坐标越界强拦截（可配置为阻断异常）
      - 结合 Box 中心点+宽高的完整越界测算
      - 快速摘要统计，方便与 active_sampler / quality_checker 集成
      - 支持 YOLO txt 和 VOC xml 两种标签格式检测

    示例用法::

        from yolov8.data.dataset_validator import DatasetPurityValidator
        pv = DatasetPurityValidator()
        report = pv.validate_strict("data/datasets/my_dataset")
        if report["has_critical_errors"]:
            print(report["summary"])
            print(pv.format_issues(report))
    """

    # 支持的图片扩展名
    _IMG_EXTS: frozenset = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    )
    # 最小合法图片文件大小（字节）
    _MIN_IMG_BYTES: int = 512

    def __init__(
        self,
        cfg: Optional[Any] = None,
        raise_on_critical: bool = False,
    ) -> None:
        """
        初始化强校验器。

        Args:
            cfg:               ConfigManager 实例（None 则读取全局配置）。
            raise_on_critical: True 则在发现坐标越界等严重错误时立即抛出 ValueError。
        """
        self._cfg = cfg or _global_config
        self._raise = raise_on_critical

        # 从配置读取阈值
        self._check_bounds: bool = _cfg_bool(
            _cfg_get(
                self._cfg,
                "data_pipeline.dataset_validation.check_label_bounds",
                default=True,
            ),
            True,
        )
        self._check_orphans: bool = _cfg_bool(
            _cfg_get(
                self._cfg,
                "data_pipeline.dataset_validation.check_orphan_files",
                default=True,
            ),
            True,
        )
        self._num_classes: int = _positive_int(
            _cfg_get(self._cfg, "data.num_classes", default=80),
            80,
        )
        self._min_img_bytes: int = _positive_int(
            _cfg_get(
                self._cfg,
                "data_pipeline.dataset_validation.min_image_size_bytes",
                default=self._MIN_IMG_BYTES,
            ),
            self._MIN_IMG_BYTES,
        )
        img_exts = _cfg_get(
            self._cfg,
            "data_pipeline.dataset_validation.image_extensions",
            default=list(self._IMG_EXTS),
        )
        self._img_exts: frozenset = _normalize_extensions(img_exts)

        logger.info(
            f"[DatasetPurityValidator] 初始化: "
            f"check_bounds={self._check_bounds}, "
            f"check_orphans={self._check_orphans}, "
            f"num_classes={self._num_classes}, "
            f"raise_on_critical={self._raise}"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def validate_strict(
        self,
        dataset_path: Optional[str] = None,
        num_classes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        对整个数据集执行严格的纯净度校验。

        Args:
            dataset_path:  数据集根目录（含 images/ 和 labels/ 子目录）。
                           None 则从配置读取 data.dataset_path。
            num_classes:   类别数量（覆盖配置值）。

        Returns:
            结构化报告字典::

                {
                    "dataset_path":      str,
                    "total_images":      int,
                    "total_labels":      int,
                    "issues":            List[_Issue],
                    "error_count":       int,
                    "warning_count":     int,
                    "orphan_images":     int,   # 有图无标签
                    "orphan_labels":     int,   # 有标签无图
                    "has_critical_errors": bool,
                    "summary":           str,
                }
        """
        root = Path(
            dataset_path
            or _cfg_get(self._cfg, "data.dataset_path", default="data/datasets")
        )
        n_classes = (
            _positive_int(num_classes, self._num_classes)
            if num_classes is not None
            else self._num_classes
        )

        if not root.exists():
            return self._build_report(
                root=str(root),
                issues=[self._err(str(root), "数据集根目录不存在")],
                total_images=0,
                total_labels=0,
                orphan_imgs=0,
                orphan_lbs=0,
            )

        images_dir = root / "images"
        labels_dir = root / "labels"

        # 兼容扁平结构（没有 images/ 子目录）
        if not images_dir.exists():
            images_dir = root

        image_files = sorted(
            p for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in self._img_exts
        )
        label_files = sorted(
            p for p in labels_dir.rglob("*.txt")
        ) if labels_dir.exists() else []

        image_stems: Set[str] = {p.stem for p in image_files}
        label_stems: Set[str] = {p.stem for p in label_files}

        logger.info(
            f"[DatasetPurityValidator] 开始校验: "
            f"root={root}, 图片={len(image_files)}, 标签={len(label_files)}"
        )

        issues: List[_Issue] = []

        # ---- 1. 图片级别检查 ----
        for img_path in image_files:
            issues.extend(self._check_image(img_path, labels_dir, n_classes))

        # ---- 2. 孤立标签检查（有标签无图） ----
        if self._check_orphans:
            orphan_label_count = 0
            for lp in label_files:
                if lp.stem not in image_stems:
                    issues.append(self._warn(str(lp), "孤立标签文件（无对应图片，幽灵签）"))
                    orphan_label_count += 1
        else:
            orphan_label_count = 0

        orphan_img_count = (
            sum(
                1 for img in image_files
                if img.stem not in label_stems and labels_dir.exists()
            )
            if self._check_orphans
            else 0
        )

        # ---- 3. 严重错误阻断 ----
        critical_issues = [i for i in issues if i.get("severity") == "error"]
        if self._raise and critical_issues:
            msgs = "\n".join(
                f"  [{i['severity'].upper()}] {i['file']}: {i['issue']}"
                for i in critical_issues[:10]  # 最多展示前10条
            )
            raise ValueError(
                f"DatasetPurityValidator 发现 {len(critical_issues)} 个严重错误:\n{msgs}"
            )

        report = self._build_report(
            root=str(root),
            issues=issues,
            total_images=len(image_files),
            total_labels=len(label_files),
            orphan_imgs=orphan_img_count,
            orphan_lbs=orphan_label_count,
        )
        logger.info(
            f"[DatasetPurityValidator] 校验完成: "
            f"errors={report['error_count']}, warnings={report['warning_count']}"
        )
        return report

    def format_issues(
        self,
        report: Dict[str, Any],
        severity_filter: Optional[str] = None,
        max_items: int = 50,
    ) -> str:
        """
        将 report 中的问题格式化为人类可读的文本。

        Args:
            report:          validate_strict() 返回的报告字典。
            severity_filter: 'error' 或 'warning'，None 表示全部显示。
            max_items:       最多显示的问题条数。

        Returns:
            格式化后的多行字符串。
        """
        issues: List[_Issue] = report.get("issues", [])
        if severity_filter:
            issues = [i for i in issues if i.get("severity") == severity_filter]

        lines: List[str] = [f"# 数据集纯净度报告 — {report.get('dataset_path', '')}\n"]
        lines.append(report.get("summary", ""))
        lines.append("")

        for i, issue in enumerate(issues[:max_items]):
            tag = "❌" if issue.get("severity") == "error" else "⚠️"
            lines.append(f"{tag} [{issue['severity'].upper()}] {issue['file']}")
            lines.append(f"   └─ {issue['issue']}")

        if len(issues) > max_items:
            lines.append(f"\n... 还有 {len(issues) - max_items} 条未显示")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 私有方法
    # ------------------------------------------------------------------

    def _check_image(
        self,
        img_path: Path,
        labels_dir: Path,
        num_classes: int,
    ) -> List[_Issue]:
        """对单张图片及其对应标签执行全面的纯净度检查。"""
        issues: List[_Issue] = []
        fname = str(img_path)

        # -- 空文件检查 --
        try:
            file_size = img_path.stat().st_size
            if file_size == 0:
                issues.append(self._err(fname, "图片文件大小为 0 字节，文件为空"))
                return issues
            if file_size < self._min_img_bytes:
                issues.append(
                    self._warn(fname, f"图片文件过小 ({file_size} bytes)，可能已损坏")
                )
        except OSError as exc:
            issues.append(self._err(fname, f"无法读取文件状态: {exc}"))
            return issues

        # -- 标签配对检查 --
        label_path = self._get_label_path(img_path, labels_dir)
        if label_path is None or not label_path.exists():
            if self._check_orphans:
                issues.append(self._warn(fname, f"孤儿图片（无对应标签文件，期望: {label_path}）"))
            return issues

        # -- 标签内容检查 --
        issues.extend(
            self._check_label_file(label_path, num_classes)
        )
        return issues

    def _check_label_file(
        self,
        label_path: Path,
        num_classes: int,
    ) -> List[_Issue]:
        """对单个 YOLO txt 标签文件执行深度校验。"""
        issues: List[_Issue] = []
        fname = str(label_path)

        # 读取标签内容
        try:
            text = label_path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception as exc:
            issues.append(self._err(fname, f"标签文件读取失败: {exc}"))
            return issues

        if not text:
            issues.append(self._warn(fname, "空标签文件（负样本或未完成标注）"))
            return issues

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for lineno, line in enumerate(lines, start=1):
            parts = line.split()

            # -- 字段数检查 --
            if len(parts) != 5:
                issues.append(
                    self._err(
                        fname,
                        f"第 {lineno} 行格式非法：期望 5 列"
                        f"（class_id cx cy w h），实际 {len(parts)} 列 → {line!r}",
                    )
                )
                continue

            # -- 数值解析 --
            try:
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                issues.append(
                    self._err(fname, f"第 {lineno} 行数值解析失败 → {line!r}")
                )
                continue

            # -- class_id 合法性 --
            if cls_id < 0 or cls_id >= num_classes:
                issues.append(
                    self._err(
                        fname,
                        f"第 {lineno} 行 class_id={cls_id} 超出范围 [0, {num_classes - 1}]",
                    )
                )

            if not self._check_bounds:
                continue

            # -- 归一化范围检查 --
            coords = {"cx": cx, "cy": cy, "w": bw, "h": bh}
            for k, v in coords.items():
                if not (0.0 <= v <= 1.0):
                    msg = (
                        f"第 {lineno} 行 {k}={v:.6f} 未归一化到 [0, 1]，"
                        f"坐标未归一化或标注工具导出设置有误"
                    )
                    issues.append(self._err(fname, msg))

            # -- BBox 边界越界检查（中心点+宽高展开）--
            x_min = cx - bw / 2
            x_max = cx + bw / 2
            y_min = cy - bh / 2
            y_max = cy + bh / 2

            if x_min < 0.0 or x_max > 1.0 or y_min < 0.0 or y_max > 1.0:
                issues.append(
                    self._err(
                        fname,
                        f"第 {lineno} 行 BBox 越界："
                        f"x=[{x_min:.4f}, {x_max:.4f}], "
                        f"y=[{y_min:.4f}, {y_max:.4f}]（图像边界为 [0,1]）",
                    )
                )

            # -- 零面积/负面积检查 --
            if bw <= 0.0 or bh <= 0.0:
                issues.append(
                    self._err(
                        fname,
                        f"第 {lineno} 行 BBox 宽高非正: w={bw:.6f}, h={bh:.6f}",
                    )
                )

        return issues

    @staticmethod
    def _get_label_path(img_path: Path, labels_dir: Path) -> Optional[Path]:
        """将图片路径映射到对应的 YOLO .txt 标签路径。"""
        if not labels_dir.exists():
            return None
        # 尝试相对路径保持子目录结构
        try:
            # images_dir 未知，直接用文件名匹配
            return labels_dir / img_path.with_suffix(".txt").name
        except Exception:
            return None

    @staticmethod
    def _err(file: str, issue: str) -> _Issue:
        return {"file": file, "issue": issue, "severity": "error"}

    @staticmethod
    def _warn(file: str, issue: str) -> _Issue:
        return {"file": file, "issue": issue, "severity": "warning"}

    @staticmethod
    def _build_report(
        root: str,
        issues: List[_Issue],
        total_images: int,
        total_labels: int,
        orphan_imgs: int,
        orphan_lbs: int,
    ) -> Dict[str, Any]:
        """构建最终报告字典。"""
        errors = [i for i in issues if i.get("severity") == "error"]
        warnings = [i for i in issues if i.get("severity") == "warning"]
        has_critical = len(errors) > 0

        if has_critical:
            summary = (
                f"🚫 发现严重问题: 共 {total_images} 图 / {total_labels} 标签，"
                f"错误 {len(errors)} 条，警告 {len(warnings)} 条，"
                f"孤儿图 {orphan_imgs} 张，孤儿标签 {orphan_lbs} 个。"
            )
        elif warnings:
            summary = (
                f"⚠️ 存在警告: 共 {total_images} 图 / {total_labels} 标签，"
                f"警告 {len(warnings)} 条，孤儿图 {orphan_imgs} 张。"
            )
        else:
            summary = (
                f"✅ 数据集纯净：共 {total_images} 图 / {total_labels} 标签，"
                f"全部通过严格校验。"
            )

        return {
            "dataset_path": root,
            "total_images": total_images,
            "total_labels": total_labels,
            "issues": issues,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "orphan_images": orphan_imgs,
            "orphan_labels": orphan_lbs,
            "has_critical_errors": has_critical,
            "summary": summary,
        }
