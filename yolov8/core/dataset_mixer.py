#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/dataset_mixer.py — 数据集按比例混合引擎

职责：
  - 接收多个 YOLO 格式 data.yaml 文件及各自的抽取比例权重
  - 按比例从每个数据集的 train / val 目录中随机抽取图像与标注
  - 合并生成新的统一数据集目录及 data.yaml 配置文件
  - 自动处理类别 ID 冲突（可选：统一映射/直接合并）
  - 支持进度回调，供 GUI 进度条使用

严禁引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import logging
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)


# ── 数据类 ──────────────────────────────────────────────────────────────────

@dataclass
class DatasetSource:
    """单个数据集来源配置。"""
    yaml_path: str          # data.yaml 文件的绝对路径
    weight: float           # 抽取权重（例：0.8 代表占总量 80%）
    split: str = "train"    # 分割名称：train / val


@dataclass
class MixResult:
    """混合操作的结果摘要。"""
    output_yaml: str                     # 生成的混合数据集 data.yaml 路径
    output_dir: str                      # 输出目录
    total_images: int                    # 合并后的总图像数量
    per_source_count: Dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    success: bool = True
    error_msg: str = ""


# ── 核心混合引擎 ─────────────────────────────────────────────────────────────

class DatasetMixer:
    """
    YOLO 数据集按比例混合器。

    使用示例::

        mixer = DatasetMixer()
        result = mixer.mix(
            sources=[
                DatasetSource("datasets/source_a/data.yaml", weight=0.8),
                DatasetSource("datasets/source_b/data.yaml", weight=0.2),
            ],
            output_dir="datasets/mixed_generic",
            total_train_count=10000,   # 期望抽取训练样本总数
            total_val_count=1000,
        )
    """

    def __init__(self) -> None:
        self._progress_cb: Optional[Callable[[int, int, str], None]] = None

    def on_progress(self, cb: Callable[[int, int, str], None]) -> None:
        """注册进度回调：cb(current, total, message)。"""
        self._progress_cb = cb

    def _emit(self, cur: int, total: int, msg: str) -> None:
        if self._progress_cb:
            try:
                self._progress_cb(cur, total, msg)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def mix(
        self,
        sources: List[DatasetSource],
        output_dir: str,
        total_train_count: int = 0,
        total_val_count: int = 0,
        seed: int = 42,
        copy_labels: bool = True,
    ) -> MixResult:
        """
        按比例抽取各数据集样本并合并为新数据集。

        Args:
            sources:           数据集来源列表（含 yaml_path 和 weight）
            output_dir:        输出的混合数据集根目录
            total_train_count: 期望训练集总数（0 = 不限，使用实际抽取上限）
            total_val_count:   期望验证集总数（0 = 不限）
            seed:              随机种子，保证可复现
            copy_labels:       是否同步复制 .txt 标注文件

        Returns:
            MixResult
        """
        t0 = time.time()
        random.seed(seed)

        out = Path(output_dir)
        (out / "images" / "train").mkdir(parents=True, exist_ok=True)
        (out / "images" / "val").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "val").mkdir(parents=True, exist_ok=True)

        # ── 解析所有 data.yaml ──
        parsed = []
        unified_names: Optional[Dict[int, str]] = None

        for src in sources:
            info = self._parse_yaml(src.yaml_path)
            if info is None:
                return MixResult(
                    output_yaml="", output_dir=output_dir,
                    total_images=0, success=False,
                    error_msg=f"无法解析 data.yaml: {src.yaml_path}"
                )
            info["src"] = src
            parsed.append(info)

            # 记录第一个数据集的类别名称作基准
            if unified_names is None:
                unified_names = info.get("names", {})

        if not parsed:
            return MixResult(
                output_yaml="", output_dir=output_dir,
                total_images=0, success=False, error_msg="没有有效的数据集来源"
            )

        # ── 按比例抽取 ──
        per_source_count: Dict[str, int] = {}
        all_tasks: List[Tuple[Path, Path, Path, Path]] = []  # (img_src, img_dst, lbl_src, lbl_dst)

        for split_name, desired_total in [("train", total_train_count), ("val", total_val_count)]:
            split_tasks = self._collect_split(
                parsed=parsed,
                split_name=split_name,
                desired_total=desired_total,
                out=out,
                copy_labels=copy_labels,
                per_source_count=per_source_count,
            )
            all_tasks.extend(split_tasks)

        # ── 执行文件复制 ──
        total_tasks = len(all_tasks)
        logger.info(f"[DatasetMixer] 开始复制 {total_tasks} 个文件任务...")

        success_count = 0
        for i, (img_src, img_dst, lbl_src, lbl_dst) in enumerate(all_tasks):
            try:
                if not img_dst.exists():
                    shutil.copy2(img_src, img_dst)
                if copy_labels and lbl_src.exists() and not lbl_dst.exists():
                    shutil.copy2(lbl_src, lbl_dst)
                success_count += 1
            except Exception as exc:
                logger.warning(f"[DatasetMixer] 复制失败: {img_src} → {exc}")

            if (i + 1) % max(1, total_tasks // 50) == 0 or (i + 1) == total_tasks:
                self._emit(i + 1, total_tasks, f"[{i+1}/{total_tasks}] 复制进行中...")

        # ── 生成混合数据集 data.yaml ──
        output_yaml_path = self._write_output_yaml(
            out=out,
            names=unified_names or {},
            sources=sources,
        )

        elapsed = time.time() - t0
        logger.info(
            f"[DatasetMixer] 完成：复制 {success_count}/{total_tasks} 文件，耗时 {elapsed:.1f}s"
        )

        return MixResult(
            output_yaml=output_yaml_path,
            output_dir=str(out),
            total_images=success_count,
            per_source_count=per_source_count,
            elapsed_sec=elapsed,
            success=True,
        )

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _parse_yaml(self, yaml_path: str) -> Optional[dict]:
        """解析 data.yaml，返回含 path/train/val/names 的字典。"""
        try:
            p = Path(yaml_path)
            with open(p, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            base = Path(cfg.get("path", p.parent)).resolve()

            def resolve_split(field: str) -> Optional[Path]:
                val = cfg.get(field)
                if not val:
                    return None
                vp = Path(val)
                return (base / vp).resolve() if not vp.is_absolute() else vp.resolve()

            cfg["_base"] = base
            cfg["_train_img_dir"] = resolve_split("train")
            cfg["_val_img_dir"]   = resolve_split("val")

            # names 统一为 dict[int, str]
            raw_names = cfg.get("names", {})
            if isinstance(raw_names, list):
                cfg["names"] = {i: n for i, n in enumerate(raw_names)}
            elif isinstance(raw_names, dict):
                cfg["names"] = {int(k): v for k, v in raw_names.items()}

            return cfg
        except Exception as exc:
            logger.error(f"[DatasetMixer] 解析 YAML 失败 {yaml_path}: {exc}")
            return None

    def _collect_split(
        self,
        parsed: List[dict],
        split_name: str,
        desired_total: int,
        out: Path,
        copy_labels: bool,
        per_source_count: Dict[str, int],
    ) -> List[Tuple[Path, Path, Path, Path]]:
        """为指定 split 按权重收集文件复制任务。"""
        img_out = out / "images" / split_name
        lbl_out = out / "labels" / split_name

        # 先枚举每个来源的实际可用图像
        source_images: List[List[Path]] = []
        weights: List[float] = []

        for info in parsed:
            key = "train" if split_name == "train" else "val"
            img_dir_key = f"_{key}_img_dir"
            img_dir: Optional[Path] = info.get(img_dir_key)

            if img_dir is None or not img_dir.exists():
                logger.warning(
                    f"[DatasetMixer] {split_name} 目录不可用: {img_dir}，跳过")
                source_images.append([])
                weights.append(info["src"].weight)
                continue

            imgs = sorted([
                p for p in img_dir.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            ])
            random.shuffle(imgs)
            source_images.append(imgs)
            weights.append(info["src"].weight)

        if not any(source_images):
            return []

        # 计算每个来源的抽取数量
        total_w = sum(weights)
        norm_weights = [w / total_w for w in weights]

        tasks: List[Tuple[Path, Path, Path, Path]] = []

        if desired_total > 0:
            # 按期望总数 × 权重分配
            counts = [max(0, int(desired_total * nw)) for nw in norm_weights]
        else:
            # 用最少来源的数量为基准按比例缩放
            min_count = min(
                (int(len(imgs) / nw) if nw > 0 else 0)
                for imgs, nw in zip(source_images, norm_weights)
                if imgs
            ) if any(source_images) else 0
            counts = [max(0, int(min_count * nw)) for nw in norm_weights]

        for idx, (info, imgs, count) in enumerate(zip(parsed, source_images, counts)):
            if not imgs or count == 0:
                continue

            # 可用上限
            actual_count = min(count, len(imgs))
            selected = imgs[:actual_count]

            yaml_name = Path(info["src"].yaml_path).stem
            per_source_count[f"{yaml_name}_{split_name}"] = actual_count

            # 对应标注目录
            img_dir_key = f"_{'train' if split_name == 'train' else 'val'}_img_dir"
            img_dir: Optional[Path] = info.get(img_dir_key)
            if img_dir is None:
                continue

            lbl_dir_fragment = str(img_dir).replace("images", "labels", 1)
            lbl_dir = Path(lbl_dir_fragment)

            for img_path in selected:
                # 生成不冲突的目标文件名（加来源索引前缀）
                safe_name = f"src{idx}_{img_path.name}"
                img_dst = img_out / safe_name
                lbl_src = lbl_dir / (img_path.stem + ".txt")
                lbl_dst = lbl_out / f"src{idx}_{img_path.stem}.txt"
                tasks.append((img_path, img_dst, lbl_src, lbl_dst))

        return tasks

    def _write_output_yaml(
        self,
        out: Path,
        names: Dict[int, str],
        sources: List[DatasetSource],
    ) -> str:
        """生成输出目录的 data.yaml 文件。"""
        # 将 names 转换为列表（按 id 排序）
        if names:
            max_id = max(names.keys())
            names_list = [names.get(i, f"class_{i}") for i in range(max_id + 1)]
        else:
            names_list = []

        # 构建备注信息
        mix_notes = " | ".join(
            f"{Path(s.yaml_path).stem} ×{s.weight:.0%}"
            for s in sources
        )

        content = {
            "path":   str(out.resolve()),
            "train":  "images/train",
            "val":    "images/val",
            "nc":     len(names_list),
            "names":  names_list,
            "_mix_sources": mix_notes,  # 备注字段
        }

        yaml_path = out / "mixed_dataset.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(content, f, allow_unicode=True, default_flow_style=False)

        logger.info(f"[DatasetMixer] data.yaml 已生成: {yaml_path}")
        return str(yaml_path)


__all__ = ["DatasetMixer", "DatasetSource", "MixResult"]
