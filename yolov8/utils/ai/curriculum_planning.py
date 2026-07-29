"""Cumulative curriculum planning, epoch resolution, and persistence."""

from __future__ import annotations

import bisect
import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from yolov8.utils.common.file import atomic_write

from .curriculum_config import CurriculumSettings
from .curriculum_models import SampleDifficulty


class CurriculumPlanner:
    """Turn ordered difficulty evidence into executable epoch schedules."""

    def __init__(
        self,
        settings: CurriculumSettings,
        logger: logging.Logger,
    ) -> None:
        self.settings = settings
        self.logger = logger

    @staticmethod
    def _validated_difficulties(
        sample_difficulties: Sequence[SampleDifficulty],
    ) -> list[SampleDifficulty]:
        if isinstance(sample_difficulties, (str, bytes)) or not isinstance(
            sample_difficulties,
            Sequence,
        ):
            raise TypeError("sample_difficulties 必须是样本难度序列")
        if not sample_difficulties:
            raise ValueError("sample_difficulties 不能为空")

        normalized: list[SampleDifficulty] = []
        seen_paths: set[str] = set()
        for sample in sample_difficulties:
            if not isinstance(sample, SampleDifficulty):
                raise TypeError("sample_difficulties 包含无效样本")
            if not isinstance(sample.image_path, str) or not sample.image_path.strip():
                raise ValueError("样本 image_path 必须是非空字符串")
            if isinstance(sample.difficulty_score, bool):
                raise ValueError("difficulty_score 必须位于 [0, 1]")
            score = float(sample.difficulty_score)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("difficulty_score 必须位于 [0, 1]")
            path_key = Path(sample.image_path).as_posix().casefold()
            if path_key in seen_paths:
                raise ValueError(f"课程样本路径重复: {sample.image_path}")
            seen_paths.add(path_key)
            normalized.append(sample)

        normalized.sort(
            key=lambda sample: (
                sample.difficulty_score,
                sample.image_path.casefold(),
            )
        )
        return normalized

    @staticmethod
    def normalize_positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} 必须是正整数")
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须是正整数") from exc
        if normalized <= 0 or normalized != value:
            raise ValueError(f"{name} 必须是正整数")
        return normalized

    def _stage_counts(
        self,
        samples: list[SampleDifficulty],
        num_stages: int,
        strategy: str,
    ) -> list[int]:
        total_samples = len(samples)
        if strategy == "linear":
            counts = [
                math.ceil(total_samples * (stage + 1) / num_stages)
                for stage in range(num_stages)
            ]
        elif strategy == "exponential":
            denominator = math.expm1(self.settings.exponential_growth)
            counts = [
                math.ceil(
                    total_samples
                    * math.expm1(
                        self.settings.exponential_growth
                        * (stage + 1)
                        / num_stages
                    )
                    / denominator
                )
                for stage in range(num_stages)
            ]
        else:
            scores = [sample.difficulty_score for sample in samples]
            score_range = scores[-1] - scores[0]
            if math.isclose(score_range, 0.0, abs_tol=1e-12):
                counts = [
                    math.ceil(total_samples * (stage + 1) / num_stages)
                    for stage in range(num_stages)
                ]
            else:
                counts = []
                for stage in range(num_stages):
                    threshold = (
                        scores[0]
                        + score_range * (stage + 1) / num_stages
                    )
                    counts.append(
                        bisect.bisect_right(scores, threshold + 1e-12)
                    )

        previous = 0
        for index, count in enumerate(counts):
            count = min(total_samples, max(1, previous, count))
            counts[index] = count
            previous = count
        counts[-1] = total_samples
        return counts

    def create_curriculum(
        self,
        sample_difficulties: Sequence[SampleDifficulty],
        num_stages: int | None = None,
        strategy: str | None = None,
    ) -> tuple[dict[int, list[str]], dict[str, Any]]:
        """Create cumulative stages and a report describing their coverage."""

        samples = self._validated_difficulties(sample_difficulties)
        normalized_stages = self.normalize_positive_int(
            self.settings.default_num_stages
            if num_stages is None
            else num_stages,
            "num_stages",
        )
        normalized_strategy = (
            self.settings.default_strategy
            if strategy is None
            else str(strategy).strip().lower()
        )
        if normalized_strategy not in self.settings.supported_strategies:
            raise ValueError(
                "strategy 必须是 "
                + ", ".join(self.settings.supported_strategies)
            )

        counts = self._stage_counts(
            samples,
            normalized_stages,
            normalized_strategy,
        )
        curriculum = {
            stage: [sample.image_path for sample in samples[:count]]
            for stage, count in enumerate(counts)
        }
        report = {
            "strategy": normalized_strategy,
            "total_stages": normalized_stages,
            "total_unique_samples": len(samples),
            "stage_sizes": counts,
            "stage_max_difficulty": [
                samples[count - 1].difficulty_score for count in counts
            ],
            "final_stage_coverage": len(curriculum[normalized_stages - 1])
            / len(samples),
        }
        for stage, paths in curriculum.items():
            self.logger.info("课程阶段 %d: %d 个累积样本", stage + 1, len(paths))
        return curriculum, report

    @staticmethod
    def validate_curriculum(
        curriculum: Mapping[int, Sequence[str]],
    ) -> dict[int, list[str]]:
        if not isinstance(curriculum, Mapping) or not curriculum:
            raise ValueError("curriculum 必须是非空阶段映射")
        keys = sorted(curriculum)
        if any(isinstance(key, bool) or not isinstance(key, int) for key in keys):
            raise ValueError("课程阶段编号必须是整数")
        if keys != list(range(len(keys))):
            raise ValueError("课程阶段编号必须从 0 连续递增")

        normalized: dict[int, list[str]] = {}
        previous_paths: set[str] = set()
        for stage in keys:
            raw_paths = curriculum[stage]
            if isinstance(raw_paths, (str, bytes)) or not isinstance(
                raw_paths,
                Sequence,
            ):
                raise ValueError(f"阶段 {stage} 的样本必须是路径序列")
            paths = []
            for path in raw_paths:
                if not isinstance(path, str) or not path.strip():
                    raise ValueError(f"阶段 {stage} 包含无效路径")
                paths.append(path)
            if not paths:
                raise ValueError(f"阶段 {stage} 不能为空")
            current_paths = {Path(path).as_posix().casefold() for path in paths}
            if len(current_paths) != len(paths):
                raise ValueError(f"阶段 {stage} 包含重复路径")
            if not previous_paths.issubset(current_paths):
                raise ValueError(f"阶段 {stage} 未累积包含前一阶段样本")
            normalized[stage] = list(paths)
            previous_paths = current_paths
        return normalized

    def build_schedule(
        self,
        curriculum: Mapping[int, Sequence[str]],
        epochs_per_stage: int | None = None,
        warmup_epochs: int | None = None,
    ) -> dict[str, Any]:
        """Build an epoch schedule with explicit exclusive epoch boundaries."""

        stages = self.validate_curriculum(curriculum)
        normalized_epochs = self.normalize_positive_int(
            self.settings.default_epochs_per_stage
            if epochs_per_stage is None
            else epochs_per_stage,
            "epochs_per_stage",
        )
        selected_warmup = (
            self.settings.default_warmup_epochs
            if warmup_epochs is None
            else warmup_epochs
        )
        if isinstance(selected_warmup, bool):
            raise ValueError("warmup_epochs 必须是非负整数")
        try:
            normalized_warmup = int(selected_warmup)
        except (TypeError, ValueError) as exc:
            raise ValueError("warmup_epochs 必须是非负整数") from exc
        if normalized_warmup < 0 or normalized_warmup != selected_warmup:
            raise ValueError("warmup_epochs 必须是非负整数")

        schedule: dict[str, Any] = {
            "total_stages": len(stages),
            "epochs_per_stage": normalized_epochs,
            "warmup_epochs": normalized_warmup,
            "total_epochs": len(stages) * normalized_epochs + normalized_warmup,
            "warmup": {
                "start_epoch": 0,
                "end_epoch": normalized_warmup,
                "end_epoch_exclusive": normalized_warmup,
                "stage": 0,
                "image_paths": list(stages[0]),
                "num_samples": len(stages[0]),
            },
            "stages": {},
        }
        for stage, image_paths in stages.items():
            start_epoch = normalized_warmup + stage * normalized_epochs
            end_epoch = start_epoch + normalized_epochs
            schedule["stages"][stage] = {
                "image_paths": list(image_paths),
                "num_samples": len(image_paths),
                "start_epoch": start_epoch,
                "end_epoch": end_epoch,
                "end_epoch_exclusive": end_epoch,
            }
        return schedule

    @staticmethod
    def get_stage_for_epoch(schedule: Mapping[str, Any], epoch: int) -> int:
        """Resolve an epoch to its active curriculum stage."""

        if isinstance(epoch, bool):
            raise ValueError("epoch 必须是有效的非负整数")
        try:
            normalized_epoch = int(epoch)
            total_epochs = int(schedule["total_epochs"])
            warmup_epochs = int(schedule["warmup_epochs"])
            epochs_per_stage = int(schedule["epochs_per_stage"])
            total_stages = int(schedule["total_stages"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("schedule 缺少有效的课程字段") from exc
        if normalized_epoch != epoch or not 0 <= normalized_epoch < total_epochs:
            raise ValueError(f"epoch 必须位于 [0, {total_epochs})")
        if epochs_per_stage <= 0 or total_stages <= 0 or warmup_epochs < 0:
            raise ValueError("schedule 包含无效的阶段或轮次")
        if normalized_epoch < warmup_epochs:
            return 0
        return min(
            (normalized_epoch - warmup_epochs) // epochs_per_stage,
            total_stages - 1,
        )

    def get_samples_for_epoch(
        self,
        schedule: Mapping[str, Any],
        epoch: int,
    ) -> list[str]:
        """Return a defensive copy of the sample paths active for one epoch."""

        stage = self.get_stage_for_epoch(schedule, epoch)
        try:
            stage_data = schedule["stages"][stage]
            image_paths = stage_data["image_paths"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"schedule 缺少阶段 {stage} 的样本") from exc
        if isinstance(image_paths, (str, bytes)) or not isinstance(
            image_paths,
            Sequence,
        ):
            raise ValueError(f"schedule 阶段 {stage} 的样本格式无效")
        return list(image_paths)

    def export_curriculum(
        self,
        curriculum: Mapping[int, Sequence[str]],
        output_path: str | Path,
    ) -> Path:
        """Atomically export a validated cumulative curriculum."""

        stages = self.validate_curriculum(curriculum)
        if isinstance(output_path, str) and not output_path.strip():
            raise ValueError("output_path 不能为空")
        target = Path(output_path).expanduser().resolve()
        unique_samples = {
            Path(path).as_posix().casefold()
            for paths in stages.values()
            for path in paths
        }
        data = {
            "stages": {str(stage): paths for stage, paths in stages.items()},
            "total_stages": len(stages),
            "total_samples": len(unique_samples),
            "total_assignments": sum(len(paths) for paths in stages.values()),
            "cumulative": True,
        }
        payload = json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        if not atomic_write(target, payload + "\n", encoding="utf-8"):
            raise OSError(f"课程计划原子写入失败: {target}")
        self.logger.info("课程计划已导出: %s", target)
        return target


__all__ = ["CurriculumPlanner"]
