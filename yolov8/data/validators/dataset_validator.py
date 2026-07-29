#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 格式数据集校验器 (Dataset Validator)
由数据管道智能体维护 — 2026-02-21

DatasetValidator 对 YOLO 格式数据集执行系统性完整性校验，
涵盖图片可读性、标签文件配对、坐标合法性、类别 ID 合法性等。

约束：
  - 只读取文件，不修改任何原始数据
  - 所有路径和参数从 ConfigManager 读取
  - 禁止引入推理或训练逻辑
"""

import logging
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from yolov8.utils.config import ConfigManager
from yolov8.utils.data.image_extensions import get_configured_image_extensions

logger = logging.getLogger(__name__)

# 校验结果项类型
_IssueItem = Dict[str, str]  # {"file": str, "issue": str}


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        if key in config:
            return config[key]
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return current
    getter = getattr(config, "get", None)
    if not callable(getter):
        return default
    try:
        return getter(key, default=default)
    except TypeError:
        return getter(key, default)


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number) or not number.is_integer():
        return default
    integer = int(number)
    return integer if integer > 0 else default


def _cfg_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            return default
        return bool(number) if math.isfinite(number) else default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _iter_issue_items(report: Dict[str, Any], section: str) -> List[_IssueItem]:
    items = report.get(section, [])
    if not isinstance(items, (list, tuple)):
        return []

    normalized: List[_IssueItem] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "file": str(item.get("file") or "<unknown>"),
                "issue": str(item.get("issue") or ""),
            }
        )
    return normalized


def _sample_key(path: Path, root: Path) -> str:
    """Return a case-insensitive relative stem for image/label pairing."""

    return path.relative_to(root).with_suffix("").as_posix().casefold()


def _decode_image(path: Path) -> np.ndarray | None:
    """Decode an image without relying on OpenCV's Windows Unicode path support."""

    try:
        payload = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if payload.size == 0:
        return None
    try:
        return cv2.imdecode(payload, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class DatasetValidator:
    """
    YOLO 格式数据集校验器。

    示例用法::

        from yolov8.utils.config import get_config
        from yolov8.data.validators.dataset_validator import DatasetValidator

        cfg = get_config()
        validator = DatasetValidator(cfg)
        report = validator.validate(dataset_path="data/datasets/my_dataset")
        suggestions = validator.fix_suggestions(report)
    """

    def __init__(self, cfg: ConfigManager | Mapping[str, Any] | None = None) -> None:
        """
        初始化校验器，从配置读取参数。

        Args:
            cfg: ConfigManager 实例。
        """
        if cfg is None:
            from yolov8.utils.config import get_config_manager

            cfg = get_config_manager()
        self.cfg = cfg
        self._check_label_bounds: bool = _cfg_bool(
            _cfg_get(cfg, "data_pipeline.dataset_validation.check_label_bounds", True),
            True,
        )
        self._check_empty_images: bool = _cfg_bool(
            _cfg_get(cfg, "data_pipeline.dataset_validation.check_empty_images", True),
            True,
        )
        self._check_orphans: bool = _cfg_bool(
            _cfg_get(cfg, "data_pipeline.dataset_validation.check_orphan_files", True),
            True,
        )
        self._max_workers: int = _positive_int(
            _cfg_get(cfg, "data_pipeline.dataset_validation.max_workers", 4),
            4,
        )
        self._img_exts: set = set(get_configured_image_extensions(cfg))
        self._min_image_size_bytes: int = _positive_int(
            _cfg_get(
                cfg,
                "data_pipeline.dataset_validation.min_image_size_bytes",
                1024,
            ),
            1024,
        )
        logger.info(
            f"[DatasetValidator] 初始化完成: "
            f"check_bounds={self._check_label_bounds}, "
            f"check_orphans={self._check_orphans}, "
            f"workers={self._max_workers}"
        )

    # -------------------------------------------------------------------------
    # 公开 API
    # -------------------------------------------------------------------------

    def validate(
        self,
        dataset_path: Optional[str] = None,
        num_classes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        执行全量校验，返回结构化报告。

        Args:
            dataset_path: 数据集根目录（包含 images/ 和 labels/ 子目录）。
                          如果为 None，从 config 读取 data.dataset_path。
            num_classes:  类别数量，用于校验 class_id 合法性。
                          如果为 None，从 config 读取 data.num_classes（默认 80）。

        Returns:
            结构化报告字典::

                {
                    "total_images":  int,
                    "errors":        [{"file": str, "issue": str}, ...],
                    "warnings":      [{"file": str, "issue": str}, ...],
                    "infos":         [{"file": str, "issue": str}, ...],
                    "size_stats":    {"widths": list, "heights": list},
                    "summary":       str,
                }
        """
        # 解析参数
        root = Path(
            dataset_path or _cfg_get(self.cfg, "data.dataset_path", "data/datasets")
        )
        n_classes = _positive_int(
            num_classes if num_classes is not None
            else _cfg_get(self.cfg, "data.num_classes", 80),
            80,
        )

        errors:   List[_IssueItem] = []
        warnings: List[_IssueItem] = []
        infos:    List[_IssueItem] = []

        if not root.is_dir():
            return self._build_report(
                total=0,
                errors=[{"file": str(root), "issue": "数据集根目录不存在或不是目录"}],
                warnings=[], infos=[], size_stats={"widths": [], "heights": []},
            )

        # 收集图片列表
        images_dir  = root / "images"
        labels_dir  = root / "labels"

        if images_dir.exists() and not images_dir.is_dir():
            return self._build_report(
                total=0,
                errors=[{"file": str(images_dir), "issue": "images 路径不是目录"}],
                warnings=[],
                infos=[],
                size_stats={"widths": [], "heights": []},
            )
        if not images_dir.exists():
            # 尝试直接用 root 作为图片目录（扁平结构）
            images_dir = root
        if labels_dir.exists() and not labels_dir.is_dir():
            return self._build_report(
                total=0,
                errors=[{"file": str(labels_dir), "issue": "labels 路径不是目录"}],
                warnings=[],
                infos=[],
                size_stats={"widths": [], "heights": []},
            )

        image_files = sorted(
            p for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in self._img_exts
        )

        total = len(image_files)
        logger.info(f"[DatasetValidator] 开始校验: root={root}, 图片数={total}")
        if total == 0:
            errors.append({"file": str(images_dir), "issue": "未找到受支持的图片文件"})

        # 尺寸统计
        size_stats: Dict[str, list] = {"widths": [], "heights": []}

        # 并行校验
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(
                    self._validate_single,
                    img_path, images_dir, labels_dir, n_classes
                ): img_path
                for img_path in image_files
            }
            for future in as_completed(futures):  # pragma: no branch
                img_path = futures[future]
                try:
                    item_errors, item_warnings, item_infos, w, h = future.result()
                    errors.extend(item_errors)
                    warnings.extend(item_warnings)
                    infos.extend(item_infos)
                    if w and h:
                        size_stats["widths"].append(w)
                        size_stats["heights"].append(h)
                except Exception as exc:
                    errors.append({
                        "file":  str(img_path),
                        "issue": f"校验过程异常: {exc}",
                    })

        # 孤立标签检查（有标签但没有对应图片）
        if self._check_orphans and labels_dir.exists():
            image_keys = {_sample_key(path, images_dir) for path in image_files}
            label_files = sorted(p for p in labels_dir.rglob("*.txt"))
            for lf in label_files:
                if _sample_key(lf, labels_dir) not in image_keys:
                    warnings.append({
                        "file":  str(lf),
                        "issue": "孤立标签文件（无对应图片）",
                    })

        report = self._build_report(
            total=total,
            errors=errors,
            warnings=warnings,
            infos=infos,
            size_stats=size_stats,
        )
        logger.info(
            f"[DatasetValidator] 校验完成: "
            f"errors={len(errors)}, warnings={len(warnings)}, infos={len(infos)}"
        )
        return report

    def fix_suggestions(self, report: Dict[str, Any]) -> List[str]:
        """
        根据校验报告生成修复建议列表（不自动修改文件）。

        Args:
            report: validate() 返回的报告字典。

        Returns:
            修复建议字符串列表。
        """
        suggestions: List[str] = []

        if not isinstance(report, dict):
            return ["[WARN] Invalid validation report format; run validate() again."]

        for err in _iter_issue_items(report, "errors"):
            issue = err.get("issue", "")
            f = err.get("file", "<unknown>")
            if "无法读取" in issue or "cv2.imread" in issue:
                suggestions.append(f"[建议] 删除或替换损坏图片: {f}")
            elif "标签文件缺失" in issue:
                suggestions.append(
                    f"[建议] 为以下图片创建空标签或标注: {f}"
                )
            elif "坐标越界" in issue or "坐标未归一化" in issue:
                suggestions.append(
                    f"[建议] 检查标注工具导出设置，确保坐标已归一化到 [0,1]: {f}"
                )
            elif "class_id" in issue:
                suggestions.append(
                    f"[建议] 检查类别映射配置，确保 class_id 在 [0, num_classes-1] 范围内: {f}"
                )
            elif "标签格式非法" in issue:
                suggestions.append(
                    f"[建议] 重新导出标注或手动修复标签文件（每行格式: class_id cx cy w h）: {f}"
                )

        for warn in _iter_issue_items(report, "warnings"):
            issue = warn.get("issue", "")
            f = warn.get("file", "<unknown>")
            if "文件过小" in issue:
                suggestions.append(f"[建议] 检查图片完整性（可能截断）: {f}")
            elif "空标签" in issue:
                suggestions.append(f"[建议] 确认是否为负样本（无目标图片）: {f}")
            elif "孤立标签" in issue:
                suggestions.append(f"[建议] 删除无对应图片的孤立标签文件: {f}")

        if not suggestions:
            suggestions.append("[OK] 数据集通过所有检查，无需修复。")

        return suggestions

    # -------------------------------------------------------------------------
    # 私有方法
    # -------------------------------------------------------------------------

    def _validate_single(
        self,
        img_path: Path,
        images_dir: Path,
        labels_dir: Path,
        num_classes: int,
    ) -> Tuple[List[_IssueItem], List[_IssueItem], List[_IssueItem], Optional[int], Optional[int]]:
        """
        校验单张图片及其对应标签。

        Returns:
            (errors, warnings, infos, width, height)
        """
        errors:   List[_IssueItem] = []
        warnings: List[_IssueItem] = []
        infos:    List[_IssueItem] = []
        fname = str(img_path)
        w = h = None

        # --- 1. 图片文件大小检查 ---
        try:
            size_bytes = img_path.stat().st_size
            if size_bytes < self._min_image_size_bytes:
                warnings.append({
                    "file":  fname,
                    "issue": f"图片文件过小 ({size_bytes} bytes < {self._min_image_size_bytes} bytes)，可能已损坏",
                })
        except OSError:
            pass

        # --- 2. 图片可读性检查 ---
        if self._check_empty_images:
            frame = _decode_image(img_path)
            if frame is None:
                errors.append({"file": fname, "issue": "图片无法读取（cv2.imread 返回 None）"})
                return errors, warnings, infos, None, None
            h, w = frame.shape[:2]
            infos.append({"file": fname, "issue": f"尺寸: {w}x{h}"})

        # --- 3. 标签文件配对检查 ---
        rel_path = img_path.relative_to(images_dir) if img_path.is_relative_to(images_dir) else Path(img_path.name)
        label_path = labels_dir / rel_path.with_suffix(".txt")

        if not label_path.exists():
            if self._check_orphans:
                errors.append({
                    "file":  fname,
                    "issue": f"标签文件缺失: {label_path}",
                })
            return errors, warnings, infos, w, h

        # --- 4. 空标签文件检查 ---
        try:
            text = label_path.read_text(encoding="utf-8").strip()
        except Exception as e:
            errors.append({"file": str(label_path), "issue": f"标签文件读取失败: {e}"})
            return errors, warnings, infos, w, h

        if not text:
            warnings.append({
                "file":  str(label_path),
                "issue": "空标签文件（负样本或未标注）",
            })
            return errors, warnings, infos, w, h

        # --- 5. 标签格式与坐标校验 ---
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for lineno, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                errors.append({
                    "file":  str(label_path),
                    "issue": f"第 {lineno} 行格式非法（期望 5 个字段，实际 {len(parts)} 个）: {line!r}",
                })
                continue

            try:
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                errors.append({
                    "file":  str(label_path),
                    "issue": f"第 {lineno} 行数值解析失败: {line!r}",
                })
                continue

            if not all(math.isfinite(value) for value in (cx, cy, bw, bh)):
                errors.append({
                    "file": str(label_path),
                    "issue": f"第 {lineno} 行坐标必须是有限数值: {line!r}",
                })
                continue

            # 类别 ID 合法性
            if cls_id < 0 or cls_id >= num_classes:
                errors.append({
                    "file":  str(label_path),
                    "issue": (
                        f"第 {lineno} 行 class_id={cls_id} 超出范围 "
                        f"[0, {num_classes - 1}]"
                    ),
                })

            # 坐标归一化检查
            if self._check_label_bounds:
                if bw <= 0.0 or bh <= 0.0:
                    errors.append({
                        "file": str(label_path),
                        "issue": (
                            f"第 {lineno} 行边界框宽高必须为正数: "
                            f"w={bw}, h={bh}"
                        ),
                    })
                    continue
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
                        and 0.0 <= bw <= 1.0 and 0.0 <= bh <= 1.0):
                    errors.append({
                        "file":  str(label_path),
                        "issue": (
                            f"第 {lineno} 行坐标未归一化到 [0,1]: "
                            f"cx={cx}, cy={cy}, w={bw}, h={bh}"
                        ),
                    })
                    continue

                # 边界框越界检查
                x_min = cx - bw / 2
                x_max = cx + bw / 2
                y_min = cy - bh / 2
                y_max = cy + bh / 2
                if x_min < 0 or x_max > 1 or y_min < 0 or y_max > 1:
                    errors.append({
                        "file":  str(label_path),
                        "issue": (
                            f"第 {lineno} 行坐标越界: "
                            f"x=[{x_min:.3f},{x_max:.3f}], y=[{y_min:.3f},{y_max:.3f}]"
                        ),
                    })

        return errors, warnings, infos, w, h

    @staticmethod
    def _build_report(
        total: int,
        errors: List[_IssueItem],
        warnings: List[_IssueItem],
        infos: List[_IssueItem],
        size_stats: Dict[str, list],
    ) -> Dict[str, Any]:
        """构建最终报告字典。"""
        n_errors   = len(errors)
        n_warnings = len(warnings)

        if n_errors == 0 and n_warnings == 0:
            summary = f"✅ 全部通过：共校验 {total} 张图片，无错误，无警告。"
        else:
            summary = (
                f"⚠️ 校验完成：共 {total} 张图片，"
                f"错误 {n_errors} 条，警告 {n_warnings} 条。"
            )

        return {
            "total_images": total,
            "errors":       errors,
            "warnings":     warnings,
            "infos":        infos,
            "size_stats":   size_stats,
            "summary":      summary,
        }
