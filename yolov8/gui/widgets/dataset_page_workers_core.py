#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core dataset page worker threads."""

from __future__ import annotations

from yolov8.gui.widgets.dataset_page_workers_common import *  # noqa: F403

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
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, images_dir: str, labels_dir: str, num_per_image: int, copy_orig: bool, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.num_per_image = num_per_image
        self.copy_orig = copy_orig

    def run(self) -> None:
        try:
            self.log_msg.emit("初始化数据增强器…")
            from yolov8.data.dataset_augmenter import DatasetAugmenter

            augmenter = DatasetAugmenter(self.images_dir, self.labels_dir)
            self.log_msg.emit(f"开始增强（每图 {self.num_per_image} 次，保留原图={self.copy_orig}）…")
            result = augmenter.augment_dataset(
                num_augmentations_per_image=self.num_per_image,
                copy_original=self.copy_orig,
            )
            self.log_msg.emit(
                f"增强完成：原始 {result['total_images']}，生成 {result['augmented_images']}，"
                f"输出目录: {result['output_images_dir']}"
            )
            self.result_ready.emit(result)
        except Exception as exc:
            logger.error("增强错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

class _ConvertThread(QThread):
    log_msg = Signal(str)
    finished_ok = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, src_format: str, json_or_xml_path: str, output_dir: str, parent=None):
        super().__init__(parent)
        self.src_format = src_format
        self.src_path = json_or_xml_path
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            if self.src_format == "COCO→YOLO":
                self.log_msg.emit("加载 COCO JSON…")
                from yolov8.data.coco_converter import COCOToYOLOConverter

                converter = COCOToYOLOConverter(self.src_path)
                self.log_msg.emit(f"检测到 {len(converter.categories)} 个类别，开始转换…")
                converter.convert_all(self.output_dir)
                yaml_path = str(Path(self.output_dir).parent / "data.yaml")
                converter.create_data_yaml(yaml_path, self.output_dir)
                self.log_msg.emit(f"转换完成，data.yaml -> {yaml_path}")
                self.finished_ok.emit(yaml_path)
                return

            if self.src_format == "VOC→YOLO":
                self.log_msg.emit("VOC→YOLO 格式转换开始…")
                from yolov8.data.voc_converter import VOCToYOLOConverter

                converter = VOCToYOLOConverter()
                converter.convert_dataset(self.src_path, self.output_dir)
                self.log_msg.emit(f"转换完成，输出目录: {self.output_dir}")
                self.finished_ok.emit(self.output_dir)
                return

            self.error_occurred.emit(f"不支持的转换格式: {self.src_format}")
        except Exception as exc:
            logger.error("格式转换错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))

class _AutoLabelThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int)
    finished_ok = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, img_dir: str, model_path: str, conf: float = 0.25, parent=None):
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._model_path = model_path
        self._conf = conf

    def run(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            self.error_occurred.emit("未找到 ultralytics，请先安装该依赖")
            return

        try:
            self.log_msg.emit(f"正在加载模型: {self._model_path}")
            model = YOLO(self._model_path)

            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            images = [p for p in self._img_dir.rglob("*") if p.suffix.lower() in exts]
            if not images:
                self.error_occurred.emit("所选目录中未找到图片文件")
                return

            out_dir = self._img_dir.parent / "auto_labels"
            out_dir.mkdir(parents=True, exist_ok=True)
            self.log_msg.emit(f"共找到 {len(images)} 张图片，标注输出目录: {out_dir}")

            processed = 0
            for img_path in images:
                results = model(str(img_path), conf=self._conf, verbose=False)
                lines: list[str] = []
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        cx, cy, bw, bh = box.xywhn[0].tolist()
                        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                txt_path = out_dir / f"{img_path.stem}.txt"
                txt_path.write_text("\n".join(lines), encoding="utf-8")

                processed += 1
                self.progress.emit(int(processed / len(images) * 100))
                if processed % 50 == 0 or processed == len(images):
                    self.log_msg.emit(f"进度: {processed}/{len(images)}")

            self.log_msg.emit(f"自动标注完成，共处理 {processed} 张图片")
            self.finished_ok.emit(processed)
        except Exception as exc:
            logger.exception("自动标注线程异常: %s", exc)
            self.error_occurred.emit(str(exc))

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
