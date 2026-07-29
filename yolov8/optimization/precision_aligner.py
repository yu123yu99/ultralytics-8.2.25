#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare detection fidelity between a source model and an exported model."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

CancelCheck = Callable[[], bool]


class AlignmentCancelled(RuntimeError):
    """Raised when precision alignment is cooperatively cancelled."""


class PrecisionAligner:
    def __init__(
        self,
        pt_model: Any,
        engine_model: Any,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not callable(pt_model) or not callable(engine_model):
            raise TypeError("精度对齐需要两个可调用模型")
        self.pt = pt_model
        self.eg = engine_model
        self._clock = clock

    @staticmethod
    def _check_cancelled(should_cancel: CancelCheck | None) -> None:
        if should_cancel is not None and should_cancel():
            raise AlignmentCancelled("精度对齐已取消")

    @staticmethod
    def _calculate_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
        left = max(box_a[0], box_b[0])
        top = max(box_a[1], box_b[1])
        right = min(box_a[2], box_b[2])
        bottom = min(box_a[3], box_b[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(
            0.0, box_a[3] - box_a[1]
        )
        area_b = max(0.0, box_b[2] - box_b[0]) * max(
            0.0, box_b[3] - box_b[1]
        )
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _extract_predictions(results: Any, source_name: str) -> list[dict[str, Any]]:
        if not isinstance(results, Sequence) or not results:
            raise RuntimeError(f"{source_name} 模型未返回有效结果容器")
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            raise RuntimeError(f"{source_name} 模型结果缺少 boxes 字段")

        predictions: list[dict[str, Any]] = []
        for box in boxes:
            try:
                coordinates = [
                    float(value)
                    for value in box.xyxy[0].detach().cpu().tolist()
                ]
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                raise RuntimeError(f"{source_name} 模型返回了无效检测框") from exc
            if len(coordinates) != 4 or any(
                not math.isfinite(value) for value in coordinates
            ):
                raise RuntimeError(f"{source_name} 模型返回了无效检测框")
            if not math.isfinite(confidence):
                raise RuntimeError(f"{source_name} 模型返回了无效置信度")
            predictions.append(
                {
                    "box": coordinates,
                    "cls": class_id,
                    "conf": confidence,
                }
            )
        return predictions

    def _match_predictions(
        self,
        reference: list[dict[str, Any]],
        candidate: list[dict[str, Any]],
        *,
        match_iou_threshold: float,
        should_cancel: CancelCheck | None,
    ) -> list[dict[str, float]]:
        differences: list[dict[str, float]] = []
        class_ids = sorted(
            {prediction["cls"] for prediction in reference}
            | {prediction["cls"] for prediction in candidate}
        )
        for class_id in class_ids:
            self._check_cancelled(should_cancel)
            reference_indices = [
                index
                for index, prediction in enumerate(reference)
                if prediction["cls"] == class_id
            ]
            candidate_indices = [
                index
                for index, prediction in enumerate(candidate)
                if prediction["cls"] == class_id
            ]
            if not reference_indices or not candidate_indices:
                continue

            iou_matrix = np.asarray(
                [
                    [
                        self._calculate_iou(
                            reference[reference_index]["box"],
                            candidate[candidate_index]["box"],
                        )
                        for candidate_index in candidate_indices
                    ]
                    for reference_index in reference_indices
                ],
                dtype=float,
            )
            rows, columns = linear_sum_assignment(iou_matrix, maximize=True)
            for row, column in zip(rows.tolist(), columns.tolist()):
                iou = float(iou_matrix[row, column])
                if iou < match_iou_threshold:
                    continue
                reference_prediction = reference[reference_indices[row]]
                candidate_prediction = candidate[candidate_indices[column]]
                box_mae = float(
                    np.abs(
                        np.asarray(reference_prediction["box"], dtype=float)
                        - np.asarray(candidate_prediction["box"], dtype=float)
                    ).mean()
                )
                differences.append(
                    {
                        "iou": iou,
                        "box_mae": box_mae,
                        "conf_mae": abs(
                            reference_prediction["conf"]
                            - candidate_prediction["conf"]
                        ),
                    }
                )
        return differences

    def compare_on_image(
        self,
        img_path: str,
        *,
        confidence_threshold: float,
        match_iou_threshold: float,
        perfect_iou_threshold: float,
        perfect_box_mae_px: float,
        perfect_match_ratio: float,
        high_fidelity_iou_threshold: float,
        high_fidelity_match_ratio: float,
        should_cancel: CancelCheck | None = None,
    ) -> dict[str, float | int | str]:
        """Run both models and calculate fidelity, coverage, and latency metrics."""
        if not str(img_path).strip():
            raise ValueError("测试图像路径不能为空")
        unit_values = (
            confidence_threshold,
            match_iou_threshold,
            perfect_iou_threshold,
            perfect_match_ratio,
            high_fidelity_iou_threshold,
            high_fidelity_match_ratio,
        )
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in unit_values):
            raise ValueError("置信度、IoU 和匹配率阈值必须在 [0, 1] 范围内")
        if not math.isfinite(perfect_box_mae_px) or perfect_box_mae_px < 0:
            raise ValueError("完美对齐框偏移阈值不能为负数")
        if perfect_iou_threshold < high_fidelity_iou_threshold:
            raise ValueError("完美对齐 IoU 阈值不能低于高精度阈值")
        if perfect_match_ratio < high_fidelity_match_ratio:
            raise ValueError("完美对齐匹配率不能低于高精度阈值")

        self._check_cancelled(should_cancel)
        started = self._clock()
        pt_results = self.pt(
            img_path,
            conf=confidence_threshold,
            verbose=False,
        )
        pt_latency_ms = max(0.0, self._clock() - started) * 1000.0

        self._check_cancelled(should_cancel)
        started = self._clock()
        engine_results = self.eg(
            img_path,
            conf=confidence_threshold,
            verbose=False,
        )
        engine_latency_ms = max(0.0, self._clock() - started) * 1000.0
        self._check_cancelled(should_cancel)

        pt_predictions = self._extract_predictions(pt_results, "PT")
        engine_predictions = self._extract_predictions(engine_results, "Engine")
        differences = self._match_predictions(
            pt_predictions,
            engine_predictions,
            match_iou_threshold=match_iou_threshold,
            should_cancel=should_cancel,
        )

        matched_count = len(differences)
        pt_total = len(pt_predictions)
        engine_total = len(engine_predictions)
        total_detections = pt_total + engine_total
        match_ratio = (
            2.0 * matched_count / total_detections
            if total_detections
            else 1.0
        )
        mean_iou = (
            float(np.mean([difference["iou"] for difference in differences]))
            if differences
            else (1.0 if total_detections == 0 else 0.0)
        )
        mean_box_mae = (
            float(np.mean([difference["box_mae"] for difference in differences]))
            if differences
            else 0.0
        )
        mean_conf_mae = (
            float(np.mean([difference["conf_mae"] for difference in differences]))
            if differences
            else 0.0
        )
        speedup_ratio = (
            pt_latency_ms / engine_latency_ms if engine_latency_ms > 0 else 0.0
        )

        if total_detections == 0:
            alignment_status = "无目标，输出一致 (No Detections)"
        elif (
            mean_iou >= perfect_iou_threshold
            and mean_box_mae <= perfect_box_mae_px
            and match_ratio >= perfect_match_ratio
        ):
            alignment_status = "完美对齐 (Pixel Perfect)"
        elif (
            mean_iou >= high_fidelity_iou_threshold
            and match_ratio >= high_fidelity_match_ratio
        ):
            alignment_status = "高精度 (High Fidelity)"
        else:
            alignment_status = "存在可见漂移 (Significant Drift)"

        return {
            "pt_latency_ms": pt_latency_ms,
            "engine_latency_ms": engine_latency_ms,
            "speedup_ratio": speedup_ratio,
            "matched_count": matched_count,
            "pt_total": pt_total,
            "engine_total": engine_total,
            "unmatched_pt_count": pt_total - matched_count,
            "unmatched_engine_count": engine_total - matched_count,
            "match_ratio": match_ratio,
            "mean_iou": mean_iou,
            "mean_box_mae_px": mean_box_mae,
            "mean_conf_mae": mean_conf_mae,
            "alignment_status": alignment_status,
        }


__all__ = ["AlignmentCancelled", "PrecisionAligner"]
