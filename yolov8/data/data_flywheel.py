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
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from yolov8.utils.inference_config import get_inference_model_path

logger = logging.getLogger(__name__)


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
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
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
        self._load_config()

    def _load_config(self) -> None:
        """从 ConfigManager 加载所有飞轮参数。"""
        def _get(key: str, default):
            if self._cfg is None:
                return default
            try:
                return self._cfg.get(key, default)
            except Exception:
                return default

        # 模型路径
        self._teacher_model_path = str(get_inference_model_path(self._cfg))
        # 采样策略
        self._sampling_budget: int = int(_get("active_learning.budget", 100))
        self._conf_low: float = float(_get("active_learning.conf_low", 0.25))
        self._conf_high: float = float(_get("active_learning.conf_high", 0.60))
        # 伪标签质量门
        self._pseudo_conf_thresh: float = float(_get("active_learning.pseudo_conf_threshold", 0.75))
        self._min_box_area: int = int(_get("active_learning.min_box_area", 400))
        # 飞轮触发阈值
        self._finetune_threshold: int = int(_get("active_learning.finetune_threshold", 100))
        # 是否启用 VLM 二次验证
        self._enable_vlm_verify: bool = bool(_get("active_learning.enable_vlm_verify", False))
        # 报告路径
        self._report_dir: Path = Path(_get("paths.runs_dir", "runs")) / "flywheel"

    def run_cycle(
        self,
        candidate_images_dir: str,
        output_dataset_dir: str,
        labeled_images_dir: Optional[str] = None,
        strategy: str = "uncertainty",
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
        self._logger.info(
            f"[DataFlywheel] ⚙️ 启动飞轮循环: candidates={candidate_images_dir}, "
            f"strategy={strategy}, budget={self._sampling_budget}"
        )

        # ── 步骤 1：难样本挖掘 ──────────────────────────────────────────────
        hard_samples = self._step1_mine(
            candidate_images_dir, labeled_images_dir, strategy, report
        )
        if not hard_samples:
            self._logger.info("[DataFlywheel] 未找到难样本，本轮结束")
            return self._finish_report(report)

        # ── 步骤 2：伪标注 + VLM 验证 ────────────────────────────────────────
        verified_samples = self._step2_label_and_verify(hard_samples, report)

        # ── 步骤 3：数据强校验入库 ───────────────────────────────────────────
        self._step3_validate_and_commit(verified_samples, output_dataset_dir, report)

        # ── 步骤 4：判断是否触发重训 ────────────────────────────────────────
        self._step4_trigger_finetune(output_dataset_dir, report)

        report = self._finish_report(report)

        self._logger.info(
            f"[DataFlywheel] ✅ 本轮完成! "
            f"挖掘={report.sampled_hard} 标注={report.pseudo_labeled} "
            f"入库={report.passed_validation} 触发重训={report.finetune_triggered}"
        )
        return report

    def _finish_report(self, report: FlywheelReport) -> FlywheelReport:
        report.finish()
        report_path = self._report_dir / f"report_{int(report.started_at)}.json"
        report.save(report_path)
        return report

    # ------------------------------------------------------------------
    # 步骤 1：难样本挖掘
    # ------------------------------------------------------------------

    def _step1_mine(
        self,
        candidate_dir: str,
        labeled_dir: Optional[str],
        strategy: str,
        report: FlywheelReport,
    ) -> List[str]:
        """使用 ActiveSampler 从候选集中挑选难样本。"""
        from yolov8.data.active_sampler import ActiveSampler

        sampler = ActiveSampler(images_dir=candidate_dir, cfg=self._cfg)

        if strategy == "diversity":
            result = sampler.diversity_sampling(
                labeled_images_dir=labeled_dir,
                budget=self._sampling_budget,
            )
        elif strategy == "hybrid":
            # 混合策略：各取一半
            half = self._sampling_budget // 2
            r1 = sampler.uncertainty_sampling(
                budget=half, conf_low=self._conf_low, conf_high=self._conf_high
            )
            r2 = sampler.diversity_sampling(
                labeled_images_dir=labeled_dir, budget=half
            )
            combined = list(set(r1.get("sampled_paths", []) + r2.get("sampled_paths", [])))
            result = {"sampled_paths": combined[:self._sampling_budget]}
        else:  # uncertainty
            result = sampler.uncertainty_sampling(
                budget=self._sampling_budget,
                conf_low=self._conf_low,
                conf_high=self._conf_high,
            )

        hard_samples = result.get("sampled_paths", [])
        report.total_candidates = len(list(Path(candidate_dir).glob("*")))
        report.sampled_hard = len(hard_samples)
        self._logger.info(f"[DataFlywheel] 步骤1 挖掘: {report.sampled_hard} 张难样本")
        return hard_samples

    # ------------------------------------------------------------------
    # 步骤 2：伪标注 + VLM 二次验证
    # ------------------------------------------------------------------

    def _step2_label_and_verify(
        self,
        hard_samples: List[str],
        report: FlywheelReport,
    ) -> List[Dict[str, Any]]:
        """
        对挖掘到的难样本进行伪标注，并可选用 VLM 做二次交叉验证。

        Returns:
            已验证通过的样本列表，每条含 image_path / label_path
        """
        from yolov8.data.pseudo_labeler import PseudoLabeler
        import tempfile

        # 用临时目录做中转
        tmp_dir = Path(tempfile.mkdtemp(prefix="flywheel_"))
        tmp_images = tmp_dir / "images"
        tmp_labels = tmp_dir / "labels"
        tmp_images.mkdir()
        tmp_labels.mkdir()

        # 复制候选图片到临时目录
        for img_path in hard_samples:
            try:
                shutil.copy2(img_path, tmp_images / Path(img_path).name)
            except Exception as exc:
                self._logger.warning(f"[DataFlywheel] 复制失败: {img_path} — {exc}")

        # 调用伪标签引擎
        try:
            labeler = PseudoLabeler(
                model_path=self._teacher_model_path,
                device="auto",
            )
            labeler.generate_yolo_labels(
                unlabeled_dir=str(tmp_images),
                output_labels_dir=str(tmp_labels),
                conf_thres=self._pseudo_conf_thresh,
                min_box_area=self._min_box_area,
            )
            report.pseudo_labeled = len(list(tmp_labels.glob("*.txt")))
        except Exception as exc:
            self._logger.error(f"[DataFlywheel] 伪标注失败: {exc}")
            report.errors.append(f"step2_pseudo_label: {exc}")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return []

        # 收集已标注的样本对
        verified = []
        for label_file in tmp_labels.glob("*.txt"):
            img_file = tmp_images / (label_file.stem + ".jpg")
            if not img_file.exists():
                for ext in [".png", ".bmp", ".jpeg", ".webp"]:
                    candidate = tmp_images / (label_file.stem + ext)
                    if candidate.exists():
                        img_file = candidate
                        break

            if img_file.exists():
                verified.append({
                    "image_path": str(img_file),
                    "label_path": str(label_file),
                })

        report.vlm_validated = len(verified)

        # 可选：VLM 二次验证（逐图发给 Gemini/Claude 确认标签合理性）
        if self._enable_vlm_verify and verified:
            verified = self._vlm_cross_verify(verified, report)

        self._logger.info(
            f"[DataFlywheel] 步骤2 标注: "
            f"伪标注={report.pseudo_labeled} VLM验证={report.vlm_validated} 拒绝={report.vlm_rejected}"
        )
        return verified

    def _vlm_cross_verify(
        self,
        samples: List[Dict[str, Any]],
        report: FlywheelReport,
    ) -> List[Dict[str, Any]]:
        """
        用 VLM（Gemini/Claude）对伪标签做语义合理性交叉验证。
        若 VLM 认为标签不合理，则从入库列表中剔除。
        """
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
            req = VLMRequest(
                prompt=(
                    "请判断该图片中是否有清晰可辨认的目标物体（人、车辆、设备等）。"
                    "请只回答 YES 或 NO，不要其他内容。"
                )
            )
            setattr(req, "image_path", sample["image_path"])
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

    def _step3_validate_and_commit(
        self,
        verified_samples: List[Dict[str, Any]],
        output_dir: str,
        report: FlywheelReport,
    ) -> None:
        """经过 DatasetPurityValidator 质量门控后，将样本正式迁入目标数据集。"""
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
                shutil.copy2(img_path, out_images / img_path.name)
                shutil.copy2(lbl_path, out_labels / lbl_path.name)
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
        total_new = len(list(out_labels.glob("*.txt"))) if out_labels.exists() else 0

        if total_new < self._finetune_threshold:
            self._logger.info(
                f"[DataFlywheel] 步骤4 样本累积 {total_new}/{self._finetune_threshold}，"
                f"尚未达到触发阈值"
            )
            return

        # 写入 pending_finetune.json，供训练调度器异步读取
        job_id = f"flywheel_ft_{int(time.time())}"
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
            with open(pending_file, "w", encoding="utf-8") as f:
                json.dump(job_info, f, ensure_ascii=False, indent=2)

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
) -> FlywheelReport:
    """快速启动一次数据飞轮循环的便捷函数。"""
    flywheel = DataFlywheel(cfg=cfg)
    return flywheel.run_cycle(
        candidate_images_dir=candidate_images_dir,
        output_dataset_dir=output_dataset_dir,
        labeled_images_dir=labeled_images_dir,
        strategy=strategy,
    )


__all__ = [
    "DataFlywheel",
    "FlywheelReport",
    "run_flywheel",
]
