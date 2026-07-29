#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset clustering and synthesis worker threads."""

from __future__ import annotations

from yolov8.gui.widgets.dataset_page_workers_common import (
    Path,
    QThread,
    Signal,
    logger,
    shutil,
    tempfile,
)
from yolov8.gui.widgets.gui_defaults import get_gui_default


def _load_cluster_plot_palette(theme: str) -> dict:
    return dict(get_gui_default(f"dataset_cluster_plot.{theme}"))

class _ClusterThread(QThread):
    progress = Signal(int)
    status_msg = Signal(str)
    finished_ok = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, img_dir: str, max_imgs: int, plot_theme: str, parent=None):
        super().__init__(parent)
        self._img_dir = Path(img_dir)
        self._max_imgs = max_imgs
        self._plot_theme = plot_theme

    def run(self) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            self.error_occurred.emit("请先安装 matplotlib")
            return

        try:
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            images = sorted(path for path in self._img_dir.rglob("*") if path.suffix.lower() in exts)[: self._max_imgs]
            if not images:
                self.error_occurred.emit("目录中未找到图片")
                return

            self.status_msg.emit(f"共 {len(images)} 张，正在提取特征")
            features = self._extract_features(images)
            if features is None or len(features) == 0:
                self.error_occurred.emit("特征提取失败")
                return

            self.progress.emit(80)
            self.status_msg.emit("正在降维到 PCA 2D")

            centered = features - features.mean(axis=0)
            covariance = np.cov(centered.T)
            if covariance.ndim == 0:
                covariance = np.array([[covariance]])
            values, vectors = np.linalg.eigh(covariance)
            order = np.argsort(values)[::-1]
            vectors = vectors[:, order]
            xy = centered @ vectors[:, :2]

            k = min(5, len(xy))
            centroids = xy[np.random.choice(len(xy), k, replace=False)]
            labels = np.zeros(len(xy), dtype=int)
            for _ in range(20):
                distances = np.linalg.norm(xy[:, None] - centroids[None], axis=2)
                labels = distances.argmin(axis=1)
                for cluster_index in range(k):
                    mask = labels == cluster_index
                    if mask.any():
                        centroids[cluster_index] = xy[mask].mean(axis=0)

            self.progress.emit(90)
            palette = _load_cluster_plot_palette(self._plot_theme)
            colors = list(palette["series"])
            plt.rcParams.update(
                {
                    "figure.facecolor": palette["figure_facecolor"],
                    "axes.facecolor": palette["axes_facecolor"],
                    "axes.edgecolor": palette["axes_edgecolor"],
                    "text.color": palette["text_color"],
                    "axes.labelcolor": palette["label_color"],
                    "xtick.color": palette["tick_color"],
                    "ytick.color": palette["tick_color"],
                    "grid.color": palette["grid_color"],
                }
            )
            fig, ax = plt.subplots(figsize=(6, 4.5))
            for cluster_index in range(k):
                mask = labels == cluster_index
                ax.scatter(
                    xy[mask, 0],
                    xy[mask, 1],
                    s=15,
                    c=colors[cluster_index % len(colors)],
                    alpha=0.65,
                    label=f"Cluster {cluster_index + 1}",
                )
            ax.set_title(f"特征聚类 PCA 2D - {len(images)} 张图", fontsize=10)
            ax.set_xlabel("PC-1", fontsize=8)
            ax.set_ylabel("PC-2", fontsize=8)
            ax.legend(fontsize=7, framealpha=0.2)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            out_path = str(Path(tempfile.mkdtemp("_cluster")) / "cluster.png")
            fig.savefig(out_path, dpi=130, bbox_inches="tight")
            plt.close(fig)

            self.progress.emit(100)
            self.status_msg.emit(f"完成 | {k} 簇 | {len(images)} 张图 | 输出: {out_path}")
            self.finished_ok.emit(out_path)
        except Exception as exc:
            logger.exception("Cluster worker failed: %s", exc)
            self.error_occurred.emit(str(exc))

    def _extract_features(self, imgs: list[Path]):
        import numpy as np

        try:
            import torch
            import torchvision
            from torchvision import transforms
            import cv2

            model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            model.fc = torch.nn.Identity()
            model.eval()
            transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((128, 128)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

            features: list[np.ndarray] = []
            with torch.no_grad():
                for index, image_path in enumerate(imgs):
                    image = cv2.imread(str(image_path))
                    if image is None:
                        continue
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    tensor = transform(rgb).unsqueeze(0)
                    features.append(model(tensor).squeeze().numpy())
                    if (index + 1) % 20 == 0:
                        self.progress.emit(int((index + 1) / len(imgs) * 75))
            return np.array(features) if features else None
        except Exception as exc:
            logger.info("ResNet feature extraction unavailable; using color histograms: %s", exc)

        try:
            import cv2

            features = []
            for index, image_path in enumerate(imgs):
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                features.append(hist.flatten() / (hist.sum() + 1e-8))
                if (index + 1) % 20 == 0:
                    self.progress.emit(int((index + 1) / len(imgs) * 75))
            return np.array(features) if features else None
        except Exception:
            return None

class _PoissonThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int)
    finished_ok = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, src_dir: str, bg_dir: str, use_mixed: bool = False, aug_bg: bool = True, parent=None):
        super().__init__(parent)
        self._src_dir = Path(src_dir)
        self._bg_dir = Path(bg_dir)
        self._use_mixed = use_mixed
        self._aug_bg = aug_bg

    def run(self) -> None:
        try:
            import cv2
            import glob as glob_module
            import numpy as np
            import random

            bg_files: list[str] = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                bg_files.extend(glob_module.glob(str(self._bg_dir / "**" / ext), recursive=True))
            if not bg_files:
                self.error_occurred.emit("背景目录中未找到图片")
                return

            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            sources: list[Path] = []
            for split in ("train", "val", ""):
                image_dir = self._src_dir / split / "images" if split else self._src_dir / "images"
                if image_dir.exists():
                    sources.extend(path for path in image_dir.iterdir() if path.suffix.lower() in exts)
            if not sources:
                sources = [path for path in self._src_dir.iterdir() if path.suffix.lower() in exts]
            if not sources:
                self.error_occurred.emit("数据集目录未找到图片")
                return

            out_base = self._src_dir / "_poisson_fused"
            (out_base / "images").mkdir(parents=True, exist_ok=True)
            (out_base / "labels").mkdir(parents=True, exist_ok=True)

            clone_flag = cv2.MIXED_CLONE if self._use_mixed else cv2.NORMAL_CLONE
            processed = 0
            failed = 0
            self.log_msg.emit(f"开始 Poisson 融合，共 {len(sources)} 张，输出到 {out_base}")

            for image_path in sources:
                try:
                    src_image = cv2.imread(str(image_path))
                    if src_image is None:
                        failed += 1
                        logger.warning("Poisson source image is unreadable: %s", image_path)
                        continue
                    height, width = src_image.shape[:2]

                    bg_path = random.choice(bg_files)  # noqa: S311 - synthesis sampling
                    background = cv2.imread(bg_path)
                    if background is None:
                        failed += 1
                        logger.warning("Poisson background image is unreadable: %s", bg_path)
                        continue
                    if self._aug_bg:
                        angle = random.uniform(-15, 15)  # noqa: S311 - augmentation angle
                        matrix = cv2.getRotationMatrix2D((background.shape[1] // 2, background.shape[0] // 2), angle, 1.0)
                        background = cv2.warpAffine(background, matrix, (background.shape[1], background.shape[0]))
                    background = cv2.resize(background, (width, height))

                    mask = np.zeros((height, width), dtype=np.uint8)
                    for label_path in (
                        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
                        image_path.parent / f"{image_path.stem}.txt",
                        image_path.with_suffix(".txt"),
                    ):
                        if not label_path.exists():
                            continue
                        for line in label_path.read_text(encoding="utf-8").splitlines():
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cx, cy, bw, bh = map(float, parts[1:5])
                            x1 = int((cx - bw / 2) * width)
                            y1 = int((cy - bh / 2) * height)
                            x2 = int((cx + bw / 2) * width)
                            y2 = int((cy + bh / 2) * height)
                            pad = max(2, int(min(x2 - x1, y2 - y1) * 0.05))
                            cv2.rectangle(mask, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), 255, -1)
                        break

                    if mask.sum() == 0:
                        mask[height // 4 : height * 3 // 4, width // 4 : width * 3 // 4] = 255

                    center = (width // 2, height // 2)
                    try:
                        fused = cv2.seamlessClone(src_image, background, mask, center, clone_flag)
                    except cv2.error:
                        fused = src_image

                    output_path = out_base / "images" / image_path.name
                    if not cv2.imwrite(str(output_path), fused):
                        raise OSError(f"Failed to write fused image: {output_path}")
                    for label_path in (
                        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
                        image_path.parent / f"{image_path.stem}.txt",
                        image_path.with_suffix(".txt"),
                    ):
                        if label_path.exists():
                            shutil.copy2(label_path, out_base / "labels" / label_path.name)
                            break

                    processed += 1
                    self.progress.emit(int(processed / len(sources) * 100))
                    if processed % 50 == 0:
                        self.log_msg.emit(f"Poisson 进度: {processed}/{len(sources)}")
                except Exception as exc:
                    failed += 1
                    logger.warning("Poisson synthesis skipped %s: %s", image_path, exc)
                    continue

            if processed == 0:
                self.error_occurred.emit(f"Poisson synthesis produced no images ({failed} failed)")
                return
            if failed:
                self.log_msg.emit(f"Poisson synthesis skipped {failed} images")
            self.log_msg.emit(f"Poisson 融合完成，共处理 {processed} 张")
            self.finished_ok.emit(processed)
        except Exception as exc:
            logger.exception("Poisson worker failed: %s", exc)
            self.error_occurred.emit(str(exc))

class _BlendThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int, int)
    finished_ok = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        dataset_a_dir: str,
        dataset_b_dir: str,
        ratio_a: float,
        ratio_b: float,
        output_dir: str,
        dataset_a_name: str = "数据集A",
        dataset_b_name: str = "数据集B",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._dir_a = Path(dataset_a_dir)
        self._dir_b = Path(dataset_b_dir)
        self._ra = ratio_a
        self._rb = ratio_b
        self._out = Path(output_dir)
        self._name_a = dataset_a_name
        self._name_b = dataset_b_name

    @staticmethod
    def _find_imgs(root: Path) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for base in (root / "train" / "images", root / "images", root):
            if base.exists() and base.is_dir():
                images = [path for path in base.rglob("*") if path.suffix.lower() in exts]
                if images:
                    return sorted(images)
        return []

    @staticmethod
    def _find_label(img_path: Path, ds_root: Path) -> Path | None:
        rel = img_path.relative_to(ds_root)
        for part_index, part in enumerate(rel.parts):
            if part != "images":
                continue
            label_rel = Path(*rel.parts[:part_index]) / "labels" / Path(*rel.parts[part_index + 1 :])
            label_path = ds_root / label_rel.with_suffix(".txt")
            if label_path.exists():
                return label_path
        fallback = img_path.with_suffix(".txt")
        return fallback if fallback.exists() else None

    @staticmethod
    def _parse_names(ds_root: Path) -> dict[int, str]:
        import yaml

        for yaml_file in ds_root.glob("*.yaml"):
            try:
                with open(yaml_file, encoding="utf-8") as handle:
                    config = yaml.safe_load(handle) or {}
                names = config.get("names", {})
                if isinstance(names, list):
                    return {idx: name for idx, name in enumerate(names)}
                if isinstance(names, dict):
                    return {int(key): value for key, value in names.items()}
            except Exception as exc:
                logger.warning("Ignoring invalid dataset YAML %s: %s", yaml_file, exc)
                continue
        return {}

    def run(self) -> None:
        import random
        import traceback
        import yaml

        try:
            self.log_msg.emit(f"数据集 A: {self._dir_a.name} ({self._ra:.0%})")
            self.log_msg.emit(f"数据集 B: {self._dir_b.name} ({self._rb:.0%})")

            imgs_a = self._find_imgs(self._dir_a)
            imgs_b = self._find_imgs(self._dir_b)
            if not imgs_a:
                self.error_occurred.emit(f"数据集 A 未找到图片: {self._dir_a}")
                return
            if not imgs_b:
                self.error_occurred.emit(f"数据集 B 未找到图片: {self._dir_b}")
                return

            total_a = len(imgs_a)
            total_b = len(imgs_b)
            if self._ra > 0 and self._rb > 0:
                ideal_b = int(total_a * self._rb / self._ra)
                if ideal_b <= total_b:
                    n_a = total_a
                    n_b = ideal_b
                else:
                    n_b = total_b
                    n_a = min(int(total_b * self._ra / self._rb), total_a)
            else:
                n_a, n_b = total_a, total_b

            random.seed(42)
            sampled_a = random.sample(imgs_a, min(n_a, len(imgs_a)))
            sampled_b = random.sample(imgs_b, min(n_b, len(imgs_b)))

            out_img = self._out / "images" / "train"
            out_lbl = self._out / "labels" / "train"
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            (self._out / "images" / "val").mkdir(parents=True, exist_ok=True)
            (self._out / "labels" / "val").mkdir(parents=True, exist_ok=True)

            total_copy = len(sampled_a) + len(sampled_b)
            copied = 0

            def copy_pair(images: list[Path], ds_root: Path, prefix: str) -> None:
                nonlocal copied
                for image_path in images:
                    shutil.copy2(image_path, out_img / f"{prefix}_{image_path.name}")
                    label_path = self._find_label(image_path, ds_root)
                    if label_path:
                        shutil.copy2(label_path, out_lbl / f"{prefix}_{label_path.name}")
                    copied += 1
                    self.progress.emit(copied, total_copy)

            self.log_msg.emit("开始复制图像和标注")
            copy_pair(sampled_a, self._dir_a, "A")
            copy_pair(sampled_b, self._dir_b, "B")

            names_a = self._parse_names(self._dir_a)
            names_b = self._parse_names(self._dir_b)
            merged_names = dict(names_a)
            next_id = max(merged_names.keys(), default=-1) + 1
            for name in names_b.values():
                if name in merged_names.values():
                    continue
                merged_names[next_id] = name
                next_id += 1
            if not merged_names:
                merged_names = {0: "object"}

            yaml_path = self._out / "merged_data.yaml"
            yaml_content = {
                "path": str(self._out.resolve()),
                "train": "images/train",
                "val": "images/val",
                "nc": len(merged_names),
                "names": merged_names,
                "blend_info": {
                    "dataset_a": {"name": self._name_a, "dir": str(self._dir_a), "count": len(sampled_a)},
                    "dataset_b": {"name": self._name_b, "dir": str(self._dir_b), "count": len(sampled_b)},
                    "ratio": f"{self._ra:.0%}:{self._rb:.0%}",
                },
            }
            with open(yaml_path, "w", encoding="utf-8") as handle:
                yaml.dump(yaml_content, handle, allow_unicode=True, sort_keys=False)

            self.log_msg.emit(f"数据集混合完成，输出: {yaml_path}")
            self.finished_ok.emit(str(yaml_path))
        except Exception as exc:
            self.error_occurred.emit(f"{exc}\n{traceback.format_exc()[-400:]}")


__all__ = [
    '_ClusterThread',
    '_PoissonThread',
    '_BlendThread',
]
