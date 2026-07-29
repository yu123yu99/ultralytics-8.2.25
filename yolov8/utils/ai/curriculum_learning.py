"""Deterministic curriculum analysis, planning, and epoch selection."""

from __future__ import annotations

import copy
import logging
import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from yolov8.utils.common.env_config import get_config_manager

from .curriculum_config import CurriculumSettings
from .curriculum_metrics import (
    DifficultyScorer,
    YoloObject,
    estimate_occlusion,
    parse_yolo_label,
)
from .curriculum_models import SampleDifficulty
from .curriculum_planning import CurriculumPlanner


class CurriculumLearning:
    """Analyze samples and expose a cumulative curriculum for each epoch."""

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        scorer: DifficultyScorer | None = None,
        planner: CurriculumPlanner | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._config = config if config is not None else get_config_manager()
        self.settings = CurriculumSettings.from_config(self._config)
        self.weights = dict(self.settings.weights)
        self._scorer = scorer or DifficultyScorer(self.settings)
        self._planner = planner or CurriculumPlanner(self.settings, self.logger)

        self._total_images_discovered = 0
        self._total_samples_analyzed = 0
        self._total_samples_failed = 0
        self._total_curriculums_created = 0
        self._last_analysis_report: dict[str, Any] = {}
        self._last_curriculum_report: dict[str, Any] = {}

    @staticmethod
    def _directory(path: str | Path, name: str) -> Path:
        normalized = Path(path).expanduser()
        if not normalized.exists():
            raise FileNotFoundError(f"{name} 不存在: {normalized}")
        if not normalized.is_dir():
            raise NotADirectoryError(f"{name} 不是目录: {normalized}")
        return normalized.resolve()

    def _discover_images(self, images_path: Path) -> list[Path]:
        iterator = (
            images_path.rglob("*")
            if self.settings.recursive_images
            else images_path.iterdir()
        )
        extensions = set(self.settings.image_extensions)
        return sorted(
            (
                path.resolve()
                for path in iterator
                if path.is_file() and path.suffix.lower() in extensions
            ),
            key=lambda path: path.as_posix().casefold(),
        )

    def _normalize_sample_size(self, sample_size: int | None) -> int | None:
        selected = (
            self.settings.default_sample_size
            if sample_size is None
            else sample_size
        )
        if selected is None:
            return None
        if isinstance(selected, bool):
            raise ValueError("sample_size 必须是正整数或 None")
        try:
            normalized = int(selected)
        except (TypeError, ValueError) as exc:
            raise ValueError("sample_size 必须是正整数或 None") from exc
        if normalized <= 0 or normalized != selected:
            raise ValueError("sample_size 必须是正整数或 None")
        return normalized

    def analyze_dataset(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        sample_size: int | None = None,
    ) -> list[SampleDifficulty]:
        """Analyze a deterministic image sample and retain per-file failures."""

        images_path = self._directory(images_dir, "图像目录")
        labels_path = self._directory(labels_dir, "标签目录")
        image_files = self._discover_images(images_path)
        normalized_sample_size = self._normalize_sample_size(sample_size)
        discovered_count = len(image_files)
        self._total_images_discovered += discovered_count

        if normalized_sample_size is not None and len(image_files) > normalized_sample_size:
            image_files = random.Random(self.settings.random_seed).sample(
                image_files,
                normalized_sample_size,
            )
            image_files.sort(key=lambda path: path.as_posix().casefold())

        self.logger.info(
            "开始分析数据集难度: discovered=%d selected=%d",
            discovered_count,
            len(image_files),
        )
        samples: list[SampleDifficulty] = []
        errors: list[dict[str, str]] = []
        omitted_errors = 0

        for image_file in image_files:
            relative_path = image_file.relative_to(images_path)
            label_file = labels_path / relative_path.with_suffix(".txt")
            try:
                samples.append(self._analyze_sample(image_file, label_file))
            except (OSError, ValueError, cv2.error) as exc:
                self.logger.warning("分析样本失败 %s: %s", image_file, exc)
                if len(errors) < self.settings.max_reported_errors:
                    errors.append(
                        {
                            "image_path": str(image_file),
                            "label_path": str(label_file),
                            "error": str(exc),
                        }
                    )
                else:
                    omitted_errors += 1

        samples.sort(
            key=lambda sample: (
                sample.difficulty_score,
                sample.image_path.casefold(),
            )
        )
        failed = len(image_files) - len(samples)
        selected_count = len(image_files)
        self._total_samples_analyzed += len(samples)
        self._total_samples_failed += failed
        self._last_analysis_report = {
            "discovered_samples": discovered_count,
            "selected_samples": selected_count,
            "processed_samples": len(samples),
            "failed_samples": failed,
            "coverage_rate": (
                len(samples) / selected_count if selected_count else 0.0
            ),
            "errors": errors,
            "omitted_error_count": omitted_errors,
        }
        self.logger.info(
            "数据集难度分析完成: processed=%d failed=%d coverage=%.2f%%",
            len(samples),
            failed,
            self._last_analysis_report["coverage_rate"] * 100.0,
        )
        return samples

    def _analyze_sample(
        self,
        image_file: Path,
        label_file: Path,
    ) -> SampleDifficulty:
        if not label_file.is_file():
            raise FileNotFoundError(f"缺少标签文件: {label_file}")
        image = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("图像无法解码")
        objects = parse_yolo_label(label_file)
        score, factors = self._scorer.calculate(image, objects)
        height, width = image.shape[:2]
        return SampleDifficulty(
            image_path=str(image_file),
            label_path=str(label_file),
            difficulty_score=score,
            factors=factors,
            metadata={
                "object_count": len(objects),
                "image_size": (width, height),
            },
        )

    def _parse_label_file(
        self,
        label_file: Path,
        img_w: int,
        img_h: int,
    ) -> list[tuple[int, float, float, float, float]]:
        """Compatibility wrapper around the strict YOLO label parser."""

        del img_w, img_h
        return [obj.as_tuple() for obj in parse_yolo_label(label_file)]

    @staticmethod
    def _objects_from_tuples(
        objects: Sequence[tuple[int, float, float, float, float] | YoloObject],
    ) -> list[YoloObject]:
        normalized = []
        for obj in objects:
            if isinstance(obj, YoloObject):
                normalized.append(obj)
                continue
            if len(obj) != 5:
                raise ValueError("目标元组必须包含 class_id、中心坐标和宽高")
            normalized.append(
                YoloObject(
                    class_id=int(obj[0]),
                    x_center=float(obj[1]),
                    y_center=float(obj[2]),
                    width=float(obj[3]),
                    height=float(obj[4]),
                )
            )
        return normalized

    def _estimate_occlusion(
        self,
        objects: Sequence[tuple[int, float, float, float, float] | YoloObject],
        img_w: int,
        img_h: int,
    ) -> float:
        """Compatibility wrapper for normalized overlap estimation."""

        del img_w, img_h
        return estimate_occlusion(self._objects_from_tuples(objects))

    def _estimate_image_complexity(self, img: np.ndarray) -> float:
        return self._scorer.estimate_image_complexity(img)

    def create_curriculum(
        self,
        sample_difficulties: Sequence[SampleDifficulty],
        num_stages: int | None = None,
        strategy: str | None = None,
    ) -> dict[int, list[str]]:
        """Create cumulative stages so the final stage always sees all samples."""

        curriculum, report = self._planner.create_curriculum(
            sample_difficulties,
            num_stages,
            strategy,
        )
        self._last_curriculum_report = report
        self._total_curriculums_created += 1
        return curriculum

    def get_training_schedule(
        self,
        curriculum: Mapping[int, Sequence[str]],
        epochs_per_stage: int | None = None,
        warmup_epochs: int | None = None,
    ) -> dict[str, Any]:
        return self._planner.build_schedule(
            curriculum,
            epochs_per_stage,
            warmup_epochs,
        )

    @staticmethod
    def get_stage_for_epoch(schedule: Mapping[str, Any], epoch: int) -> int:
        return CurriculumPlanner.get_stage_for_epoch(schedule, epoch)

    def get_samples_for_epoch(
        self,
        schedule: Mapping[str, Any],
        epoch: int,
    ) -> list[str]:
        return self._planner.get_samples_for_epoch(schedule, epoch)

    def export_curriculum(
        self,
        curriculum: Mapping[int, Sequence[str]],
        output_path: str | Path,
    ) -> Path:
        return self._planner.export_curriculum(curriculum, output_path)

    def get_statistics(self) -> dict[str, Any]:
        """Return cumulative counters and the latest verifiable reports."""

        total_attempted = self._total_samples_analyzed + self._total_samples_failed
        return {
            "total_images_discovered": self._total_images_discovered,
            "total_samples_analyzed": self._total_samples_analyzed,
            "total_samples_failed": self._total_samples_failed,
            "analysis_coverage_rate": (
                self._total_samples_analyzed / total_attempted
                if total_attempted
                else 0.0
            ),
            "total_curriculums_created": self._total_curriculums_created,
            "last_analysis": copy.deepcopy(self._last_analysis_report),
            "last_curriculum": copy.deepcopy(self._last_curriculum_report),
        }


def create_curriculum_learning(
    logger: Optional[logging.Logger] = None,
    *,
    config: Any = None,
) -> CurriculumLearning:
    """Create a curriculum manager using the unified runtime configuration."""

    return CurriculumLearning(logger, config=config)


__all__ = [
    "CurriculumLearning",
    "SampleDifficulty",
    "create_curriculum_learning",
]
