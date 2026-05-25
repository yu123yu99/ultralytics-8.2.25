#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/vlm/temporal_context.py — VLM 时序上下文管理器

职责：
  - 维护一个滑动时间窗口帧缓冲（RingBuffer）
  - 将多帧检测结果序列化为结构化 Prompt，让 VLM 拥有"时间轴感知"
  - 将关键帧拼接为时序对比图（Grid Mosaic），供多模态 VLM 视觉理解
  - 提供"过去 N 秒发生了什么"的时序消摘自动生成

严禁引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import base64
import io
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


# ── 数据结构 ─────────────────────────────────────────────────────────────────

@dataclass
class FrameSnapshot:
    """单帧快照：检测结果 + 可选的编码图像。"""
    ts: float                            # UNIX 时间戳
    frame_id: int                        # 全局帧序号
    detections: List[Dict]               # [{class_name, conf, bbox}]
    jpeg_b64: Optional[str] = None       # Base64 编码的 JPEG（可选，供视觉 VLM）
    summary: str = ""                    # 当帧简短文字摘要

    @property
    def age_sec(self) -> float:
        return time.time() - self.ts

    @property
    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for d in self.detections:
            cn = d.get("class_name", "unknown")
            counts[cn] = counts.get(cn, 0) + 1
        return counts


# ── 时序上下文管理器 ─────────────────────────────────────────────────────────

class TemporalContextManager:
    """
    VLM 时序感知上下文管理器。

    在每帧检测完成后调用 push()，它将维护一个固定时长的滑动窗口缓冲，
    并在需要时生成"时间轴感知 Prompt"和关键帧马赛克图。

    使用示例::

        ctx = TemporalContextManager(window_sec=15, keyframe_interval=30)

        # 在推理回调中
        ctx.push(snapshot)

        # 当需要向 VLM 提问时
        prompt = ctx.build_temporal_prompt("当前场景是否安全？")
        mosaic = ctx.build_keyframe_mosaic()   # 返回 np.ndarray 或 None
    """

    def __init__(
        self,
        window_sec: float = 15.0,
        max_frames: int = 300,
        keyframe_interval: int = 30,
        max_keyframes: int = 6,
    ) -> None:
        """
        Args:
            window_sec:        时序窗口时长（秒），超出此时长的帧自动丢弃
            max_frames:        缓冲区最大帧数上限（防止内存无限增长）
            keyframe_interval: 每隔多少帧采样一个关键帧（用于拼图）
            max_keyframes:     用于 Mosaic 最大关键帧数量
        """
        self._window_sec = window_sec
        self._max_frames = max_frames
        self._keyframe_interval = keyframe_interval
        self._max_keyframes = max_keyframes

        self._buffer: Deque[FrameSnapshot] = deque(maxlen=max_frames)
        self._keyframes: Deque[FrameSnapshot] = deque(maxlen=max_keyframes)
        self._frame_counter = 0

    # ------------------------------------------------------------------
    # 写入 API
    # ------------------------------------------------------------------

    def push(self, snapshot: FrameSnapshot) -> None:
        """
        推入新帧快照，自动维护滑动窗口并采样关键帧。
        """
        self._buffer.append(snapshot)
        self._frame_counter += 1

        # 滑动窗口裁剪：丢弃过期帧
        cutoff = time.time() - self._window_sec
        while self._buffer and self._buffer[0].ts < cutoff:
            self._buffer.popleft()

        # 关键帧采样
        if self._frame_counter % self._keyframe_interval == 0:
            if snapshot.jpeg_b64:
                self._keyframes.append(snapshot)

    # ------------------------------------------------------------------
    # Prompt 构建
    # ------------------------------------------------------------------

    def build_temporal_prompt(
        self,
        user_question: str,
        include_timeline: bool = True,
    ) -> str:
        """
        构建包含时序上下文的 VLM Prompt。

        Args:
            user_question:    用户的具体问题
            include_timeline: 是否附上逐帧时间轴摘要

        Returns:
            结构化多段 Prompt 字符串
        """
        frames = list(self._buffer)
        if not frames:
            return user_question

        total = len(frames)
        dur_sec = frames[-1].ts - frames[0].ts if total > 1 else 0
        window_summary = self._compute_window_summary(frames)

        parts = [
            f"【系统：以下是过去 {dur_sec:.1f} 秒内的视频推理记录（共 {total} 帧）】",
            "",
            "📊 时间窗口目标统计：",
        ]

        for cls, cnt in sorted(window_summary["class_totals"].items(), key=lambda x: -x[1]):
            parts.append(f"  - {cls}: 累计出现 {cnt} 次")

        parts += [
            "",
            f"⚡ 高频报警目标: {', '.join(window_summary['high_freq_classes']) or '无'}",
            f"🔢 平均每帧目标数: {window_summary['avg_det_per_frame']:.1f}",
            f"📈 最大单帧目标数: {window_summary['max_det_in_frame']}",
        ]

        if include_timeline and total > 0:
            parts += ["", "🕐 时间轴摘要（抽样）："]
            # 最多展示 10 个时间点
            step = max(1, total // 10)
            for i in range(0, total, step):
                f = frames[i]
                elapsed = f.ts - frames[0].ts
                cls_str = ", ".join(
                    f"{k}×{v}" for k, v in f.class_counts.items()
                ) or "无目标"
                parts.append(f"  t+{elapsed:.1f}s: {cls_str}")

        parts += [
            "",
            "━" * 40,
            "【用户问题】",
            user_question,
        ]

        return "\n".join(parts)

    def build_keyframe_mosaic(
        self,
        tile_size: Tuple[int, int] = (320, 240),
    ) -> Optional[np.ndarray]:
        """
        将缓冲区内关键帧拼接为 2×N Grid 马赛克图（BGR 格式）。

        Returns:
            np.ndarray (BGR) 或 None（若无关键帧）
        """
        kfs = list(self._keyframes)
        if not kfs:
            return None

        try:
            import cv2

            tiles = []
            for kf in kfs:
                # 解码 JPEG base64
                img_bytes = base64.b64decode(kf.jpeg_b64)
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                img = cv2.resize(img, tile_size)
                # 绘制时间戳标签
                elapsed = kf.ts - (kfs[0].ts if kfs else kf.ts)
                cv2.putText(
                    img,
                    f"t+{elapsed:.1f}s  {len(kf.detections)} det",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 200),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(img)

            if not tiles:
                return None

            # 两列排布
            cols = 2
            rows = (len(tiles) + cols - 1) // cols
            # 补齐
            while len(tiles) < rows * cols:
                tiles.append(np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8))

            grid_rows = []
            for r in range(rows):
                row_imgs = tiles[r * cols: (r + 1) * cols]
                grid_rows.append(np.hstack(row_imgs))
            mosaic = np.vstack(grid_rows)
            return mosaic

        except Exception:
            return None

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _compute_window_summary(self, frames: List[FrameSnapshot]) -> Dict:
        class_totals: Dict[str, int] = {}
        det_counts: List[int] = []

        for f in frames:
            n = len(f.detections)
            det_counts.append(n)
            for cls, cnt in f.class_counts.items():
                class_totals[cls] = class_totals.get(cls, 0) + cnt

        avg_det = sum(det_counts) / len(det_counts) if det_counts else 0.0
        max_det = max(det_counts) if det_counts else 0
        # 高频类：在 > 30% 帧中出现
        threshold = len(frames) * 0.3
        high_freq = [k for k, v in class_totals.items() if v >= threshold]

        return {
            "class_totals": class_totals,
            "avg_det_per_frame": avg_det,
            "max_det_in_frame": max_det,
            "high_freq_classes": high_freq,
        }

    def clear(self) -> None:
        self._buffer.clear()
        self._keyframes.clear()

    @property
    def frame_count(self) -> int:
        return len(self._buffer)

    @property
    def latest_snapshot(self) -> Optional[FrameSnapshot]:
        return self._buffer[-1] if self._buffer else None


__all__ = ["TemporalContextManager", "FrameSnapshot"]
