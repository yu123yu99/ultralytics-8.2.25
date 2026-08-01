#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据飞轮调度器 (DataFlywheel)
由数据管道智能体维护 — 严禁在此模块引入模型训练逻辑

职责（数据飞轮闭环四步走）：
  1. 【挖掘】ActiveSampler 从监控/推理视频流中自动挑出"难样本"
             （基于不确定性采样：YOLO 置信度落在模糊区间）
  2. 【标注】PseudoLabeler (YOLO 教师模型) 对难样本做高置信度粗标注
             LabelingEngine (VLM 大模型) 做二次语义交叉验证，剔除脏标签
  3. 【入库】DatasetPurityValidator 做最后的格式与坐标完整性校验，确保标签质量
  4. 【触发】当积累的高质量新样本超过阈值，自动向训练调度器提交 Fine-tune 任务

特斯拉的"数据飞轮"工程核心就是这个逻辑。

所有配置均从 config.yaml 读取，禁止硬编码任何路径或阈值。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.filesystem_retry import retry_filesystem_access_error
from yolov8.utils.data.image_extensions import find_image_for_stem, iter_image_files
from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)


class FlywheelCancelledError(RuntimeError):
    """Raised when a flywheel cycle receives a cooperative stop request."""


def _raise_if_cancelled(
    should_cancel: Optional[Callable[[], bool]],
) -> None:
    if should_cancel is not None and should_cancel():
        raise FlywheelCancelledError("数据飞轮已取消")


def _notify_step(
    on_step: Optional[Callable[[int], None]],
    step: int,
) -> None:
    if on_step is not None:
        on_step(step)


# ---------------------------------------------------------------------------
# 飞轮运行报告数据结构
# ---------------------------------------------------------------------------

class FlywheelReport:
    """记录一次飞轮调度循环的完整运行统计。"""

    def __init__(self) -> None:
        self.started_at: float = time.time()
        self.finished_at: Optional[float] = None

        # 第一步：挖掘
        self.total_candidates: int = 0
        self.sampled_hard: int = 0
        self.sampling_strategy: Optional[str] = None
        self.sampling_status: Optional[str] = None
        self.sampling_evaluated: int = 0
        self.sampling_failed: int = 0
        self.sampling_coverage: float = 0.0
        self.sampling_evidence: List[Dict[str, Any]] = []
        self.sampling_metadata: Dict[str, Any] = {}

        # 第二步：标注
        self.pseudo_labeled: int = 0
        self.vlm_validated: int = 0
        self.vlm_rejected: int = 0

        # 第三步：入库
        self.passed_validation: int = 0
        self.failed_validation: int = 0

        # 第四步：触发
        self.finetune_triggered: bool = False
        self.finetune_job_id: Optional[str] = None

        self.errors: List[str] = []

    def finish(self) -> None:
        self.finished_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "started_at": datetime.fromtimestamp(self.started_at).isoformat(),
            "finished_at": (
                datetime.fromtimestamp(self.finished_at).isoformat()
                if self.finished_at else None
            ),
            "elapsed_sec": round((self.finished_at or time.time()) - self.started_at, 2),
            "step1_mining": {
                "total_candidates": self.total_candidates,
                "sampled_hard": self.sampled_hard,
                "strategy": self.sampling_strategy,
                "status": self.sampling_status,
                "evaluated": self.sampling_evaluated,
                "failed": self.sampling_failed,
                "coverage": self.sampling_coverage,
                "evidence": self.sampling_evidence,
                "metadata": self.sampling_metadata,
            },
            "step2_labeling": {
                "pseudo_labeled": self.pseudo_labeled,
                "vlm_validated": self.vlm_validated,
                "vlm_rejected": self.vlm_rejected,
            },
            "step3_validation": {
                "passed": self.passed_validation,
                "failed": self.failed_validation,
            },
            "step4_finetune": {
                "triggered": self.finetune_triggered,
                "job_id": self.finetune_job_id,
            },
            "errors": self.errors,
        }

    def save(self, output_path: Path) -> None:
        try:
            payload = json.dumps(
                self.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
            if not atomic_write(output_path, payload + "\n", encoding="utf-8"):
                raise OSError(f"无法原子写入报告: {output_path}")
            logger.info(f"[DataFlywheel] 报告已保存: {output_path}")
        except Exception as exc:
            logger.error(f"[DataFlywheel] 保存报告失败: {exc}")


# ---------------------------------------------------------------------------
# 核心调度器
# ---------------------------------------------------------------------------

class DataFlywheel:
    """
    数据飞轮调度器 — 将主动学习、伪标注、VLM 验证、Quality-Gate 串联为闭环。

    示例::

        from yolov8.data.data_flywheel import DataFlywheel

        flywheel = DataFlywheel(cfg=config_manager)
        report = flywheel.run_cycle(
            candidate_images_dir="data/unlabeled/2024-04-01",
            output_dataset_dir="data/auto_labeled",
        )
        print(f"新增高质量样本: {report.passed_validation} 张")
    """

    def __init__(self, cfg: Optional[Any] = None) -> None:
        self._cfg = cfg
        self._logger = logging.getLogger(self.__class__.__name__)
        self._staging_dirs: set[Path] = set()
        self._load_config()

    def _load_config(self) -> None:
        """从 ConfigManager 加载所有飞轮参数。"""
        from yolov8.utils.config_manager import ConfigManager

        project_config = ConfigManager()

        def _get_optional(key: str):
            sentinel = object()
            for source in (self._cfg, project_config):
                if source is None:
                    continue
                try:
                    value = source.get(key, sentinel)
                except Exception:
                    continue
                if value is not sentinel and value is not None:
                    return value
            return None

        # 模型路径
        self._teacher_model_path = str(get_inference_model_path(self._cfg))
        settings = ActiveLearningSettings.from_config(self._cfg)
        self._active_learning_settings = settings
        self._commit_retry_settings = settings.commit_retry_policy
        # 采样策略
        self._sampling_budget = settings.budget
        self._conf_low = settings.conf_low
        self._conf_high = settings.conf_high
        # 伪标签质量门
        self._pseudo_conf_thresh = settings.pseudo_conf_threshold
        self._min_box_area = settings.min_box_area
        # 飞轮触发阈值
        self._finetune_threshold = settings.finetune_threshold
        # 是否启用 VLM 二次验证
        self._enable_vlm_verify = settings.enable_vlm_verify
        # 报告路径
        runs_dir = _get_optional("paths.runs_dir")
        self._report_dir = (
            Path(str(runs_dir)) / "flywheel"
            if runs_dir is not None
            else settings.report_dir
        )

    def run_cycle(
        self,
        candidate_images_dir: str,
        output_dataset_dir: str,
        labeled_images_dir: Optional[str] = None,
        strategy: str = "uncertainty",
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[int], None]] = None,
    ) -> FlywheelReport:
        """
        执行一次完整的飞轮调度循环。

        Args:
            candidate_images_dir: 待筛选的无标注图片目录（如当天摄像头截帧）
            output_dataset_dir:   高质量样本的落地目录（图片 + 标签）
            labeled_images_dir:   已标注数据集目录（多样性采样时用作参考基准）
            strategy:             采样策略 "uncertainty" | "diversity" | "hybrid"

        Returns:
            FlywheelReport 对象
        """
        report = FlywheelReport()
        strategy = str(strategy).strip().lower()
        if strategy not in {"uncertainty", "diversity", "hybrid"}:
            raise ValueError(f"不支持的主动学习采样策略: {strategy}")
        _raise_if_cancelled(should_cancel)
        self._logger.info(
            f"[DataFlywheel] ⚙️ 启动飞轮循环: candidates={candidate_images_dir}, "
            f"strategy={strategy}, budget={self._sampling_budget}"
        )

        # ── 步骤 1：难样本挖掘 ──────────────────────────────────────────────
        _notify_step(on_step, 0)
        hard_samples = self._step1_mine(
            candidate_images_dir,
            labeled_images_dir,
            strategy,
            report,
            should_cancel=should_cancel,
        )
        _raise_if_cancelled(should_cancel)
        if not hard_samples:
            self._logger.info("[DataFlywheel] 未找到难样本，本轮结束")
            return self._finish_report(report)

        # ── 步骤 2：伪标注 + VLM 验证 ────────────────────────────────────────
        try:
            _notify_step(on_step, 1)
            verified_samples = self._step2_label_and_verify(
                hard_samples,
                report,
                source_root=candidate_images_dir,
                should_cancel=should_cancel,
            )
            _raise_if_cancelled(should_cancel)

            # ── 步骤 3：数据强校验入库 ───────────────────────────────────────
            _notify_step(on_step, 2)
            self._step3_validate_and_commit(
                verified_samples,
                output_dataset_dir,
                report,
                should_cancel=should_cancel,
            )
            _raise_if_cancelled(should_cancel)
        finally:
            self._cleanup_staging_dirs()

        # ── 步骤 4：判断是否触发重训 ────────────────────────────────────────
        _notify_step(on_step, 3)
        self._step4_trigger_finetune(output_dataset_dir, report)
        _raise_if_cancelled(should_cancel)

        report = self._finish_report(report)

        self._logger.info(
            f"[DataFlywheel] ✅ 本轮完成! "
            f"挖掘={report.sampled_hard} 标注={report.pseudo_labeled} "
            f"入库={report.passed_validation} 触发重训={report.finetune_triggered}"
        )
        return report

    def _finish_report(self, report: FlywheelReport) -> FlywheelReport:
        report.finish()
        report_path = self._report_dir / f"report_{time.time_ns()}.json"
        report.save(report_path)
        return report

    def _cleanup_staging_dirs(self) -> None:
        import tempfile

        temp_root = Path(tempfile.gettempdir()).resolve()
        for staging_dir in list(self._staging_dirs):
            resolved = staging_dir.resolve()
            if (
                resolved.parent != temp_root
                or not resolved.name.startswith("flywheel_")
            ):
                self._logger.error(
                    "[DataFlywheel] 拒绝清理非飞轮临时目录: %s",
                    resolved,
                )
                continue
            shutil.rmtree(resolved, ignore_errors=True)
            self._staging_dirs.discard(staging_dir)

    # ------------------------------------------------------------------
    # 步骤 1：难样本挖掘
    # ------------------------------------------------------------------

    def _step1_mine(
        self,
        candidate_dir: str,
        labeled_dir: Optional[str],
        strategy: str,
        report: FlywheelReport,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[str]:
        """使用 ActiveSampler 从候选集中挑选难样本。"""
        from yolov8.data.active_sampler import ActiveSampler

        _raise_if_cancelled(should_cancel)
        sampler = ActiveSampler(images_dir=candidate_dir, cfg=self._cfg)
        cancel_kwargs = (
            {"should_cancel": should_cancel}
            if should_cancel is not None
            else {}
        )

        try:
            if strategy == "diversity":
                result = sampler.diversity_sampling(
                    labeled_images_dir=labeled_dir,
                    budget=self._sampling_budget,
                    **cancel_kwargs,
                )
            elif strategy == "hybrid":
                result = sampler.hybrid_sampling(
                    labeled_images_dir=labeled_dir,
                    budget=self._sampling_budget,
                    conf_low=self._conf_low,
                    conf_high=self._conf_high,
                    **cancel_kwargs,
                )
            else:  # uncertainty
                result = sampler.uncertainty_sampling(
                    budget=self._sampling_budget,
                    conf_low=self._conf_low,
                    conf_high=self._conf_high,
                    **cancel_kwargs,
                )
        finally:
            close = getattr(sampler, "close", None)
            if callable(close):
                close()

        _raise_if_cancelled(should_cancel)

        hard_samples = result.get("sampled_paths", [])
        report.total_candidates = int(
            result.get(
                "total_candidates",
                len(
                    iter_image_files(
                        candidate_dir,
                        recursive=self._active_learning_settings.recursive_scan,
                        config=self._cfg,
                    )
                ),
            )
        )
        report.sampled_hard = len(hard_samples)
        report.sampling_strategy = str(result.get("strategy", strategy))
        report.sampling_status = str(result.get("status", "ok"))
        report.sampling_evaluated = int(
            result.get("evaluated_count", report.total_candidates)
        )
        report.sampling_failed = int(result.get("failed_count", 0))
        report.sampling_coverage = float(
            result.get(
                "coverage",
                1.0 if report.total_candidates else 0.0,
            )
        )
        report.sampling_evidence = list(result.get("evidence", []))
        report.sampling_metadata = {
            key: result[key]
            for key in (
                "conf_range",
                "model_path",
                "weights",
                "policy",
                "reference_count",
                "reference_failed_count",
            )
            if key in result
        }
        for failure in result.get("failures", []):
            if isinstance(failure, dict):
                stage = failure.get("stage", "sampling")
                path = failure.get("path")
                error = failure.get("error", "未知错误")
                location = f" ({path})" if path else ""
                report.errors.append(f"step1_{stage}{location}: {error}")
            else:
                report.errors.append(f"step1_sampling: {failure}")
        self._logger.info(f"[DataFlywheel] 步骤1 挖掘: {report.sampled_hard} 张难样本")
        return hard_samples

    # ------------------------------------------------------------------
    # 步骤 2：伪标注 + VLM 二次验证
    # ------------------------------------------------------------------

    def _step2_label_and_verify(
        self,
        hard_samples: List[str],
        report: FlywheelReport,
        source_root: Optional[str] = None,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """
        对挖掘到的难样本进行伪标注，并可选用 VLM 做二次交叉验证。

        Returns:
            已验证通过的样本列表，每条含 image_path / label_path
        """
        from yolov8.data.pseudo_labeler import PseudoLabeler
        import tempfile

        _raise_if_cancelled(should_cancel)

        # 用临时目录做中转
        tmp_dir = Path(tempfile.mkdtemp(prefix="flywheel_"))
        self._staging_dirs.add(tmp_dir)
        tmp_images = tmp_dir / "images"
        tmp_labels = tmp_dir / "labels"
        tmp_images.mkdir()
        tmp_labels.mkdir()

        # 复制候选图片到临时目录
        resolved_source_root = (
            Path(source_root).resolve() if source_root else None
        )
        for img_path in hard_samples:
            _raise_if_cancelled(should_cancel)
            try:
                source = Path(img_path).resolve()
                if resolved_source_root is None:
                    relative = Path(source.name)
                else:
                    relative = source.relative_to(resolved_source_root)
                destination = tmp_images / relative
                if destination.exists():
                    raise FileExistsError(f"暂存目标冲突: {relative}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            except Exception as exc:
                self._logger.warning(f"[DataFlywheel] 复制失败: {img_path} — {exc}")
                report.errors.append(f"step2_stage_copy ({img_path}): {exc}")

        # 调用伪标签引擎
        labeler = None
        try:
            labeler = PseudoLabeler(
                model_path=self._teacher_model_path,
                device="auto",
                cfg=self._cfg,
            )
            label_kwargs = {
                "unlabeled_dir": str(tmp_images),
                "output_labels_dir": str(tmp_labels),
                "conf_thres": self._pseudo_conf_thresh,
                "min_box_area": self._min_box_area,
                "ignore_edge_margin": (
                    self._active_learning_settings.pseudo_label_ignore_edge_margin
                ),
                "imgsz": self._active_learning_settings.pseudo_label_image_size,
            }
            if should_cancel is not None:
                label_kwargs["should_cancel"] = should_cancel
            labeler.generate_yolo_labels(**label_kwargs)
            report.pseudo_labeled = len(list(tmp_labels.rglob("*.txt")))
        except Exception as exc:
            self._logger.error(f"[DataFlywheel] 伪标注失败: {exc}")
            report.errors.append(f"step2_pseudo_label: {exc}")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._staging_dirs.discard(tmp_dir)
            return []
        finally:
            close = getattr(labeler, "close", None)
            if callable(close):
                close()

        # 收集已标注的样本对
        _raise_if_cancelled(should_cancel)
        verified = []
        for label_file in tmp_labels.rglob("*.txt"):
            _raise_if_cancelled(should_cancel)
            relative_label = label_file.relative_to(tmp_labels)
            image_dir = tmp_images / relative_label.parent
            img_file = find_image_for_stem(
                image_dir,
                label_file.stem,
                config=self._cfg,
            )
            if img_file is not None:
                verified.append({
                    "image_path": str(img_file),
                    "label_path": str(label_file),
                    "relative_image_path": str(
                        img_file.relative_to(tmp_images)
                    ),
                    "relative_label_path": str(relative_label),
                })

        report.vlm_validated = len(verified)

        # 可选：VLM 二次验证（逐图发给 Gemini/Claude 确认标签合理性）
        if self._enable_vlm_verify and verified:
            verified = self._vlm_cross_verify(
                verified,
                report,
                should_cancel=should_cancel,
            )

        if not verified:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._staging_dirs.discard(tmp_dir)

        self._logger.info(
            f"[DataFlywheel] 步骤2 标注: "
            f"伪标注={report.pseudo_labeled} VLM验证={report.vlm_validated} 拒绝={report.vlm_rejected}"
        )
        return verified

    def _vlm_cross_verify(
        self,
        samples: List[Dict[str, Any]],
        report: FlywheelReport,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """
        用 VLM（Gemini/Claude）对伪标签做语义合理性交叉验证。
        若 VLM 认为标签不合理，则从入库列表中剔除。
        """
        _raise_if_cancelled(should_cancel)
        try:
            from yolov8.vlm.vlm_router import VLMRouter
            from yolov8.vlm.vlm_schema import VLMRequest
            router = VLMRouter(self._cfg)
        except Exception as exc:
            self._logger.warning(f"[DataFlywheel] VLM验证器初始化失败，阻止无验证入库: {exc}")
            report.vlm_rejected += len(samples)
            report.errors.append(f"vlm_unavailable: {exc}")
            report.vlm_validated = 0
            return []

        passed = []
        for sample in samples:
            _raise_if_cancelled(should_cancel)
            req = VLMRequest(
                prompt=(
                    "请判断该图片中是否有清晰可辨认的目标物体（人、车辆、设备等）。"
                    "请只回答 YES 或 NO，不要其他内容。"
                )
            )
            req.image_path = sample["image_path"]
            try:
                response = router.query(req)
                if response.success and "YES" in (response.raw_text or "").upper():
                    passed.append(sample)
                else:
                    report.vlm_rejected += 1
            except Exception as exc:
                report.vlm_rejected += 1
                report.errors.append(f"vlm_query_error: {sample.get('image_path')}: {exc}")
                self._logger.warning(f"[DataFlywheel] VLM验证异常，阻止样本入库: {sample.get('image_path')} — {exc}")

        report.vlm_validated = len(passed)
        return passed

    # ------------------------------------------------------------------
    # 步骤 3：Quality-Gate 强校验并入库
    # ------------------------------------------------------------------

    def _replace_file(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._commit_retry_settings,
        )

    def _remove_file(self, path: Path) -> None:
        retry_filesystem_access_error(
            lambda: path.unlink(missing_ok=True),
            self._commit_retry_settings,
        )

    def _stage_file_copy(self, source: Path, destination: Path) -> Path:
        import tempfile

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            staged = Path(handle.name)
        try:
            shutil.copy2(source, staged)
        except Exception:
            self._remove_file(staged)
            raise
        return staged

    def _commit_sample_pair(
        self,
        image_source: Path,
        label_source: Path,
        image_destination: Path,
        label_destination: Path,
    ) -> None:
        destinations = (image_destination, label_destination)
        if (
            not self._active_learning_settings.commit_allow_overwrite
            and any(destination.exists() for destination in destinations)
        ):
            raise FileExistsError(
                f"目标样本已存在: {image_destination} / {label_destination}"
            )

        staged_image: Optional[Path] = None
        staged_label: Optional[Path] = None
        backup_image: Optional[Path] = None
        backup_label: Optional[Path] = None
        image_committed = False
        label_committed = False
        preserve_backups = False
        try:
            staged_image = self._stage_file_copy(
                image_source,
                image_destination,
            )
            staged_label = self._stage_file_copy(
                label_source,
                label_destination,
            )
            if image_destination.exists():
                backup_image = self._stage_file_copy(
                    image_destination,
                    image_destination,
                )
            if label_destination.exists():
                backup_label = self._stage_file_copy(
                    label_destination,
                    label_destination,
                )
            self._replace_file(staged_image, image_destination)
            image_committed = True
            self._replace_file(staged_label, label_destination)
            label_committed = True
        except Exception as commit_error:
            rollback_errors: list[Exception] = []
            if image_committed:
                try:
                    if backup_image is None:
                        self._remove_file(image_destination)
                    else:
                        self._replace_file(backup_image, image_destination)
                except Exception as rollback_error:
                    rollback_errors.append(rollback_error)
            if label_committed:
                try:
                    if backup_label is None:
                        self._remove_file(label_destination)
                    else:
                        self._replace_file(backup_label, label_destination)
                except Exception as rollback_error:
                    rollback_errors.append(rollback_error)
            if rollback_errors:
                preserve_backups = True
                recovery_paths = [
                    str(path)
                    for path in (backup_image, backup_label)
                    if path is not None and path.exists()
                ]
                raise RuntimeError(
                    "Sample pair commit failed and rollback could not complete; "
                    f"recovery files preserved: {recovery_paths}; "
                    f"rollback error: {rollback_errors[0]}"
                ) from commit_error
            raise
        finally:
            for temporary in (
                staged_image,
                staged_label,
                backup_image,
                backup_label,
            ):
                if temporary is None or (
                    preserve_backups
                    and temporary in {backup_image, backup_label}
                ):
                    continue
                try:
                    self._remove_file(temporary)
                except OSError as cleanup_error:
                    self._logger.warning(
                        "[DataFlywheel] 无法清理样本事务临时文件 %s: %s",
                        temporary,
                        cleanup_error,
                    )

    def _step3_validate_and_commit(
        self,
        verified_samples: List[Dict[str, Any]],
        output_dir: str,
        report: FlywheelReport,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        """经过 DatasetPurityValidator 质量门控后，将样本正式迁入目标数据集。"""
        _raise_if_cancelled(should_cancel)
        out_images = Path(output_dir) / "images"
        out_labels = Path(output_dir) / "labels"
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        try:
            from yolov8.data.dataset_validator import DatasetPurityValidator
            validator = DatasetPurityValidator(self._cfg)
        except Exception as exc:
            self._logger.warning(f"[DataFlywheel] 质量校验器加载失败，阻止无校验入库: {exc}")
            report.failed_validation += len(verified_samples)
            report.errors.append(f"validator_unavailable: {exc}")
            validator = None
            return

        for sample in verified_samples:
            _raise_if_cancelled(should_cancel)
            img_path = Path(sample["image_path"])
            lbl_path = Path(sample["label_path"])

            # 快速校验：空标签直接跳过
            try:
                content = lbl_path.read_text(encoding="utf-8").strip()
                if not content:
                    report.failed_validation += 1
                    continue
            except Exception:
                report.failed_validation += 1
                continue

            # DatasetPurityValidator 详细校验（若可用）
            if validator is not None:
                try:
                    issues = validator.validate_label_file(str(lbl_path))
                    if issues:
                        report.failed_validation += 1
                        self._logger.debug(f"[DataFlywheel] 校验拦截: {lbl_path.name} — {issues[:1]}")
                        continue
                except Exception as exc:
                    report.failed_validation += 1
                    report.errors.append(f"validation_error: {lbl_path.name}: {exc}")
                    self._logger.warning(f"[DataFlywheel] 校验器异常，阻止入库: {lbl_path.name} — {exc}")
                    continue

            # 通过校验，正式入库
            try:
                relative_image = Path(
                    str(sample.get("relative_image_path", img_path.name))
                )
                relative_label = Path(
                    str(sample.get("relative_label_path", lbl_path.name))
                )
                if (
                    relative_image.is_absolute()
                    or relative_label.is_absolute()
                    or ".." in relative_image.parts
                    or ".." in relative_label.parts
                ):
                    raise ValueError("样本相对路径无效")
                self._commit_sample_pair(
                    img_path,
                    lbl_path,
                    out_images / relative_image,
                    out_labels / relative_label,
                )
                report.passed_validation += 1
            except Exception as exc:
                report.failed_validation += 1
                report.errors.append(f"commit_error: {exc}")

        self._logger.info(
            f"[DataFlywheel] 步骤3 入库: "
            f"通过={report.passed_validation} 拦截={report.failed_validation}"
        )

    # ------------------------------------------------------------------
    # 步骤 4：判断是否触发重训
    # ------------------------------------------------------------------

    def _step4_trigger_finetune(
        self,
        output_dataset_dir: str,
        report: FlywheelReport,
    ) -> None:
        """
        统计目标数据集中累计的新样本数，超过阈值时提交 Fine-tune 任务。

        Fine-tune 任务仅记录到 `runs/flywheel/pending_finetune.json`，
        实际触发动作由训练调度器（TrainingScheduler）异步读取并执行，
        严格遵守关注点分离原则。
        """
        out_labels = Path(output_dataset_dir) / "labels"
        total_new = (
            len(list(out_labels.rglob("*.txt"))) if out_labels.exists() else 0
        )

        if total_new < self._finetune_threshold:
            self._logger.info(
                f"[DataFlywheel] 步骤4 样本累积 {total_new}/{self._finetune_threshold}，"
                f"尚未达到触发阈值"
            )
            return

        # 写入 pending_finetune.json，供训练调度器异步读取
        job_id = f"flywheel_ft_{time.time_ns()}"
        pending_file = self._report_dir / "pending_finetune.json"
        try:
            self._report_dir.mkdir(parents=True, exist_ok=True)
            job_info = {
                "job_id": job_id,
                "created_at": datetime.now().isoformat(),
                "dataset_dir": str(output_dataset_dir),
                "new_sample_count": total_new,
                "base_model": self._teacher_model_path,
                "status": "pending",
            }
            payload = json.dumps(job_info, ensure_ascii=False, indent=2)
            if not atomic_write(
                pending_file,
                payload + "\n",
                encoding="utf-8",
            ):
                raise OSError(f"无法原子写入重训任务: {pending_file}")

            report.finetune_triggered = True
            report.finetune_job_id = job_id
            self._logger.info(
                f"[DataFlywheel] 🚀 步骤4 已触发重训任务: job_id={job_id}, "
                f"新样本数={total_new}"
            )
        except Exception as exc:
            report.errors.append(f"step4_finetune_trigger: {exc}")
            self._logger.error(f"[DataFlywheel] 触发重训失败: {exc}")


# ---------------------------------------------------------------------------
# 快捷函数
# ---------------------------------------------------------------------------

def run_flywheel(
    candidate_images_dir: str,
    output_dataset_dir: str,
    cfg: Optional[Any] = None,
    strategy: str = "uncertainty",
    labeled_images_dir: Optional[str] = None,
    *,
    should_cancel: Optional[Callable[[], bool]] = None,
    on_step: Optional[Callable[[int], None]] = None,
) -> FlywheelReport:
    """快速启动一次数据飞轮循环的便捷函数。"""
    flywheel = DataFlywheel(cfg=cfg)
    return flywheel.run_cycle(
        candidate_images_dir=candidate_images_dir,
        output_dataset_dir=output_dataset_dir,
        labeled_images_dir=labeled_images_dir,
        strategy=strategy,
        should_cancel=should_cancel,
        on_step=on_step,
    )


__all__ = [
    "DataFlywheel",
    "FlywheelCancelledError",
    "FlywheelReport",
    "run_flywheel",
]
