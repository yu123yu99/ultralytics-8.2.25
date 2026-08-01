#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core dataset page worker threads."""

from __future__ import annotations

from typing import Any

from yolov8.gui.widgets.dataset_page_workers_common import (
    Path,
    QThread,
    Signal,
    logger,
    shutil,
    tempfile,
)

class _RemapThread(QThread):
    log_msg = Signal(str)
    finished_ok = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, dataset_dir: str, old_names: list[str], new_names: list[str], parent=None):
        super().__init__(parent)
        self._dataset_dir = Path(dataset_dir)
        self._old_names = old_names
        self._new_names = new_names

    def run(self) -> None:
        try:
            old_index = {name: i for i, name in enumerate(self._old_names)}
            remap: dict[int, int] = {}
            for new_id, name in enumerate(self._new_names):
                if name in old_index:
                    remap[old_index[name]] = new_id

            self.log_msg.emit(f"映射表: {remap}")

            txt_files: list[Path] = []
            for split in ("train", "val"):
                lbl_dir = self._dataset_dir / split / "labels"
                if lbl_dir.exists():
                    txt_files.extend(lbl_dir.glob("*.txt"))

            flat_labels = self._dataset_dir / "labels"
            if flat_labels.exists():
                txt_files.extend(flat_labels.glob("*.txt"))

            self.log_msg.emit(f"共找到 {len(txt_files)} 个标注文件，开始重映射…")

            processed = 0
            for txt_path in txt_files:
                lines = txt_path.read_text(encoding="utf-8").splitlines()
                new_lines: list[str] = []
                for line in lines:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    old_id = int(parts[0])
                    new_id = remap.get(old_id, old_id)
                    new_lines.append(" ".join([str(new_id)] + parts[1:]))
                txt_path.write_text("\n".join(new_lines), encoding="utf-8")
                processed += 1

            yaml_path = self._dataset_dir / "data.yaml"
            if yaml_path.exists():
                backup = yaml_path.with_suffix(".yaml.bak")
                shutil.copy2(yaml_path, backup)
                self.log_msg.emit(f"已备份 data.yaml -> {backup.name}")

                content = yaml_path.read_text(encoding="utf-8")
                lines = content.splitlines()
                new_content_lines: list[str] = []
                skip = False
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("names:"):
                        new_content_lines.append("names:")
                        for idx, name in enumerate(self._new_names):
                            new_content_lines.append(f"  {idx}: {name}")
                        skip = True
                        continue
                    if skip:
                        if line.startswith(" ") or line.startswith("\t") or stripped == "":
                            continue
                        skip = False
                    new_content_lines.append(line)
                yaml_path.write_text("\n".join(new_content_lines), encoding="utf-8")
                self.log_msg.emit("data.yaml 已同步更新")

            self.log_msg.emit(f"完成，共处理 {processed} 个标注文件")
            self.finished_ok.emit(processed)
        except Exception as exc:
            logger.exception("重映射线程异常: %s", exc)
            self.error_occurred.emit(str(exc))

class _QualityThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, images_dir: str, labels_dir: str, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir

    def run(self) -> None:
        try:
            self.log_msg.emit("初始化质量检查器…")
            from yolov8.data.quality_checker import DatasetQualityChecker

            checker = DatasetQualityChecker(self.images_dir, self.labels_dir)
            self.log_msg.emit("开始质量检查…")
            result = checker.check_dataset_quality(
                check_annotations=True,
                check_images=True,
                check_distribution=True,
                check_anomalies=True,
                parallel=False,
            )
            self.log_msg.emit(f"完成，总体评分: {result['overall_score']:.1f}/100")
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("质量检查错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

class _AugThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int)
    result_ready = Signal(dict)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        num_per_image: int,
        copy_orig: bool,
        parent=None,
        *,
        cfg: Any = None,
    ):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.num_per_image = num_per_image
        self.copy_orig = copy_orig
        self.cfg = cfg

    def run(self) -> None:
        try:
            self.log_msg.emit("初始化数据增强器…")
            from yolov8.data.dataset_augmenter import DatasetAugmenter

            augmenter = DatasetAugmenter(
                self.images_dir,
                self.labels_dir,
                cfg=self.cfg,
            )
            self.log_msg.emit(f"开始增强（每图 {self.num_per_image} 次，保留原图={self.copy_orig}）…")
            result = augmenter.augment_dataset(
                num_augmentations_per_image=self.num_per_image,
                copy_original=self.copy_orig,
                progress=lambda current, total: self.progress.emit(
                    int(current / total * 100) if total else 100
                ),
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "数据增强失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("数据增强已取消")
                else:
                    self.error_occurred.emit(message)
                return
            self.log_msg.emit(
                f"增强完成：原始 {result['total_images']}，生成 {result['augmented_images']}，"
                f"输出目录: {result['output_images_dir']}"
            )
            self.progress.emit(100)
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("增强错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

class _ConvertThread(QThread):
    log_msg = Signal(str)
    finished_ok = Signal(str)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        src_format: str,
        json_or_xml_path: str,
        output_dir: str,
        parent=None,
        *,
        overwrite: bool = False,
    ):
        super().__init__(parent)
        self.src_format = src_format
        self.src_path = json_or_xml_path
        self.output_dir = output_dir
        self.overwrite = overwrite

    def run(self) -> None:
        from yolov8.data.format_ingester import FormatIngester, IngestCancelled

        try:
            normalized = self.src_format.upper().replace("→", "->").replace(" ", "")
            ingester = FormatIngester()
            if normalized == "COCO->YOLO":
                self.log_msg.emit("正在解析 COCO JSON 并转换标注...")
                result = ingester.convert_coco_to_yolo(
                    self.src_path,
                    self.output_dir,
                    overwrite=self.overwrite,
                    should_cancel=self.isInterruptionRequested,
                )
            elif normalized == "VOC->YOLO":
                self.log_msg.emit("正在解析 Pascal VOC XML 并转换标注...")
                result = ingester.convert_voc_to_yolo(
                    self.src_path,
                    self.output_dir,
                    overwrite=self.overwrite,
                    should_cancel=self.isInterruptionRequested,
                )
            else:
                self.error_occurred.emit(f"不支持的转换格式: {self.src_format}")
                return
            if result.get("error"):
                self.error_occurred.emit(str(result["error"]))
                return
            self.log_msg.emit(
                "转换完成：样本 {converted}，标注 {written}，跳过 {skipped}".format(
                    converted=result.get("converted_images", result.get("success", 0)),
                    written=result.get("annotations_written", 0),
                    skipped=result.get("annotations_skipped", 0),
                )
            )
            self.log_msg.emit(f"类别文件: {result.get('classes_file', '--')}")
            self.log_msg.emit(f"转换报告: {result.get('report_file', '--')}")
            self.finished_ok.emit(str(result.get("report_file") or self.output_dir))
        except IngestCancelled:
            self.cancelled.emit("格式转换已取消")
        except Exception as exc:
            logger.error("格式转换错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

class _AutoLabelThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int)
    finished_ok = Signal(int)
    cancelled = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        img_dir: str,
        model_path: str | None,
        conf: float = 0.25,
        parent=None,
        *,
        cfg: Any = None,
    ):
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._model_path = model_path
        self._conf = conf
        self._cfg = cfg

    def run(self) -> None:
        labeler = None
        try:
            from yolov8.data.dataset_auto_label_config import DatasetAutoLabelSettings
            from yolov8.utils.data.auto_labeler import AutoLabeler

            settings = DatasetAutoLabelSettings.from_config(self._cfg)
            if self._model_path is None:
                self.log_msg.emit("正在按生产后端策略选择自动标注模型")
            else:
                self.log_msg.emit(f"正在加载模型: {self._model_path}")
            out_dir = self._img_dir.parent / settings.output_dirname
            labeler = AutoLabeler(
                self._model_path,
                cfg=self._cfg,
            )
            result = labeler.run_on_folder(
                str(self._img_dir),
                str(out_dir),
                self._conf,
                progress=lambda current, total: self.progress.emit(
                    int(current / total * 100)
                ),
                should_cancel=self.isInterruptionRequested,
            )
            if not result.get("success"):
                message = str(result.get("error") or "自动标注失败")
                if self.isInterruptionRequested() and "cancel" in message.casefold():
                    self.cancelled.emit("自动标注已取消")
                else:
                    self.error_occurred.emit(message)
                return
            processed = int(result.get("processed_images", 0))
            self.log_msg.emit(
                "自动标注完成：处理 {processed} 张，写入 {labels} 个标签，"
                "检测框 {detections} 个".format(
                    processed=processed,
                    labels=int(result.get("labels_written", 0)),
                    detections=int(result.get("detections_written", 0)),
                )
            )
            if result.get("status") == "unchanged":
                self.log_msg.emit("输入与现有自动标注结果一致，已复用验证通过的输出。")
            self.log_msg.emit(f"标注输出目录: {result.get('output_dir', out_dir)}")
            self.log_msg.emit(f"标注清单: {result.get('manifest_file', '')}")
            self.progress.emit(100)
            self.finished_ok.emit(processed)
        except Exception as exc:
            logger.exception("自动标注线程异常: %s", exc)
            self.error_occurred.emit(str(exc))
        finally:
            if labeler is not None:
                labeler.close()

class _AnalysisThread(QThread):
    finished_ok = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, dataset_dir: str, parent=None):
        super().__init__(parent)
        self._dataset_dir = Path(dataset_dir)

    def run(self) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
            import yaml
        except ImportError:
            self.error_occurred.emit("未找到数据分析依赖，请安装 matplotlib 和 pyyaml")
            return

        try:
            data_yaml = self._dataset_dir / "data.yaml"
            if not data_yaml.exists():
                self.error_occurred.emit("未找到 data.yaml")
                return

            with open(data_yaml, encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}

            names = config.get("names", {})
            if isinstance(names, list):
                names = {idx: name for idx, name in enumerate(names)}
            else:
                names = {int(idx): name for idx, name in names.items()}

            counts = {idx: 0 for idx in names}
            centers_x: list[float] = []
            centers_y: list[float] = []
            widths: list[float] = []
            heights: list[float] = []

            label_dirs = [
                self._dataset_dir / "labels",
                self._dataset_dir / "train" / "labels",
                self._dataset_dir / "val" / "labels",
                self._dataset_dir / "test" / "labels",
            ]
            label_files = []
            for label_dir in label_dirs:
                if label_dir.exists():
                    label_files.extend(label_dir.glob("*.txt"))

            if not label_files:
                self.error_occurred.emit("未找到标注文件")
                return

            for label_file in label_files:
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    counts[cls_id] = counts.get(cls_id, 0) + 1
                    centers_x.append(cx)
                    centers_y.append(cy)
                    widths.append(bw)
                    heights.append(bh)

            temp_dir = Path(tempfile.mkdtemp(prefix="dataset_analysis_"))
            paths = {}

            fig, ax = plt.subplots(figsize=(8, 4))
            items = sorted(counts.items())
            ax.bar(range(len(items)), [count for _, count in items], color="#60A5FA")
            ax.set_xticks(range(len(items)))
            ax.set_xticklabels([names.get(idx, str(idx)) for idx, _ in items], rotation=45, ha="right")
            ax.set_title("Class Distribution")
            fig.tight_layout()
            paths["class_distribution"] = str(temp_dir / "class_distribution.png")
            fig.savefig(paths["class_distribution"], dpi=140)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 5))
            heatmap, _, _ = np.histogram2d(centers_x, centers_y, bins=30, range=[[0, 1], [0, 1]])
            ax.imshow(heatmap.T, origin="lower", cmap="magma")
            ax.set_title("BBox Center Heatmap")
            fig.tight_layout()
            paths["center_heatmap"] = str(temp_dir / "center_heatmap.png")
            fig.savefig(paths["center_heatmap"], dpi=140)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(widths, heights, s=8, alpha=0.5, c="#34D399")
            ax.set_xlabel("Width")
            ax.set_ylabel("Height")
            ax.set_title("BBox Size Distribution")
            fig.tight_layout()
            paths["size_distribution"] = str(temp_dir / "size_distribution.png")
            fig.savefig(paths["size_distribution"], dpi=140)
            plt.close(fig)

            self.finished_ok.emit(paths)
        except Exception as exc:
            logger.exception("数据分析线程异常: %s", exc)
            self.error_occurred.emit(str(exc))


__all__ = [
    '_RemapThread',
    '_QualityThread',
    '_AugThread',
    '_ConvertThread',
    '_AutoLabelThread',
    '_AnalysisThread',
]
