"""yolov8/vision/calibration_quality.py — 由3D视觉智能体维护

标定质量评估工具 + 合成测试数据生成器

功能:
  1. CalibrationQualityChecker  — 对已有标定结果进行量化评估，输出质量等级
  2. SyntheticChessboardGenerator — 合成棋盘格图像生成器，用于离线验证标定流程
  3. run_calibration_smoke_test — 端到端冒烟测试，无需真实摄像头
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 标定质量评估器
# ─────────────────────────────────────────────────────────────────────────────

class CalibrationQualityChecker:
    """对双目标定结果进行量化质量评估，输出综合质量报告。

    评估维度:
      - 重投影 RMS 误差（越小越好，< 0.5px 为优秀）
      - 外极线偏差（stereoRectify 后左右行偏差）
      - 畸变系数合理性检查
      - Q 矩阵有效性检查
    """

    # 质量阈值（单位：像素）
    RMS_EXCELLENT = 0.5
    RMS_GOOD      = 1.0
    RMS_WARN      = 2.0

    def check(self, calib_result: Dict) -> Dict:
        """执行完整质量评估，返回 QualityReport 字典。

        Args:
            calib_result: CameraCalibrator.calibrate_stereo() 的返回字典

        Returns:
            {
              'grade':  str,   # 'EXCELLENT' / 'GOOD' / 'WARN' / 'FAIL'
              'rms':    float, # 双目标定总体 RMS
              'issues': list[str],  # 问题描述
              'passed': bool,
            }
        """
        issues: List[str] = []
        rms = calib_result.get("rms_error", float("inf"))
        rms_left = calib_result.get("rms_left", float("inf"))
        rms_right = calib_result.get("rms_right", float("inf"))

        # ① RMS 评估
        if rms > self.RMS_WARN:
            issues.append(f"双目 RMS 误差过高: {rms:.3f}px（建议 < {self.RMS_WARN}px，需重新标定）")
        elif rms > self.RMS_GOOD:
            issues.append(f"双目 RMS 误差偏高: {rms:.3f}px（建议 < {self.RMS_GOOD}px）")

        if abs(rms_left - rms_right) > 0.5:
            issues.append(
                f"左右相机 RMS 不均衡: 左={rms_left:.3f} 右={rms_right:.3f}（差异 > 0.5px，检查右相机图像质量）"
            )

        # ② Q 矩阵有效性
        Q: Optional[np.ndarray] = calib_result.get("Q")
        if Q is None:
            issues.append("Q 矩阵缺失，3D 重投影将退化为近似估计，精度严重下降")
        else:
            if not np.all(np.isfinite(Q)):
                issues.append("Q 矩阵包含 NaN 或 Inf，标定过程可能存在奇异性")
            # Q[3,2] 为 -1/baseline（理论上非零）
            if abs(Q[3, 2]) < 1e-9:
                issues.append("Q 矩阵 [3,2] 接近零，基线距离估计失效")

        # ③ 畸变系数检查
        for side in ("dist_coeffs_left", "dist_coeffs_right"):
            d = calib_result.get(side)
            if d is None:
                issues.append(f"{side} 缺失")
                continue
            flat = np.array(d).flatten()
            if np.any(np.abs(flat) > 2.0):
                issues.append(
                    f"{side} 畸变系数异常: {flat.tolist()} （abs > 2 通常表示标定图像数量不足或角点误识别）"
                )

        # ④ 基线距离合理性（必须 > 0）
        baseline = calib_result.get("baseline", 0.0)
        if baseline <= 0:
            issues.append(f"基线距离 ({baseline:.4f}m) 无效，平移向量 T 可能为零或方向错误")
        elif baseline > 1.0:
            issues.append(f"基线距离 ({baseline:.3f}m) 异常偏大，请确认单位是否正确（应为米）")

        # ── 综合评分 ──
        if not issues and rms <= self.RMS_EXCELLENT:
            grade = "EXCELLENT"
        elif len([i for i in issues if "过高" in i or "缺失" in i or "无效" in i]) == 0 and rms <= self.RMS_GOOD:
            grade = "GOOD"
        elif rms <= self.RMS_WARN and len(issues) <= 1:
            grade = "WARN"
        else:
            grade = "FAIL"

        passed = grade in ("EXCELLENT", "GOOD")
        report = {
            "grade": grade,
            "rms": round(rms, 4),
            "rms_left": round(rms_left, 4),
            "rms_right": round(rms_right, 4),
            "baseline_m": round(baseline, 4),
            "issues": issues,
            "passed": passed,
        }

        if passed:
            logger.info(f"[标定质量] {grade} — RMS={rms:.4f}px  基线={baseline:.3f}m")
        else:
            logger.warning(f"[标定质量] {grade} — 发现 {len(issues)} 项问题: {issues}")

        return report


# ─────────────────────────────────────────────────────────────────────────────
# 2. 合成棋盘格图像生成器
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticChessboardGenerator:
    """生成用于离线标定测试的合成双目棋盘格图像对。

    通过在虚拟相机模型中投影棋盘格，模拟真实标定数据采集，
    无需实物摄像头即可验证标定流程的端到端正确性。
    """

    def __init__(
        self,
        pattern_size: Tuple[int, int] = (9, 6),
        square_size_m: float = 0.025,
        image_size: Tuple[int, int] = (640, 480),
        num_images: int = 20,
        seed: int = 42,
    ) -> None:
        self.pattern_size   = pattern_size   # (cols, rows) 内角点
        self.square_size_m  = square_size_m
        self.image_size     = image_size     # (width, height)
        self.num_images     = num_images
        self.rng            = np.random.default_rng(seed)

        # 虚拟相机内参（左）
        w, h = image_size
        self.K_left = np.array([
            [720.0,   0.0, w / 2],
            [  0.0, 720.0, h / 2],
            [  0.0,   0.0,   1.0],
        ], dtype=np.float64)

        # 右相机：平移 60mm 基线
        self.K_right = self.K_left.copy()
        self.baseline_m = 0.06  # 60mm

        self.dist_left  = np.zeros(5, dtype=np.float64)
        self.dist_right = np.zeros(5, dtype=np.float64)

        # 棋盘格世界坐标 (内角点)
        cols, rows = pattern_size
        self._objp = np.zeros((cols * rows, 3), np.float32)
        # 内角点对应的格子网格索引是 1 到 cols，1 到 rows
        for r in range(rows):
            for c in range(cols):
                self._objp[r * cols + c] = [
                    (c + 1) * square_size_m,
                    (r + 1) * square_size_m,
                    0.0
                ]

        # 用于绘制的所有网格顶点 (cols + 2) * (rows + 2)
        self.grid_cols = cols + 2
        self.grid_rows = rows + 2
        self._draw_objp = np.zeros((self.grid_cols * self.grid_rows, 3), np.float32)
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                self._draw_objp[r * self.grid_cols + c] = [
                    c * square_size_m,
                    r * square_size_m,
                    0.0
                ]

    def generate_pairs(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """生成 num_images 对左右目合成棋盘格图像。

        Returns:
            (left_images, right_images): 各含 num_images 张灰度 numpy 数组
        """
        left_images:  List[np.ndarray] = []
        right_images: List[np.ndarray] = []

        for _ in range(self.num_images):
            # 随机棋盘格姿态
            # 限制旋转角度以防畸变过大导致检测失败
            rx = self.rng.uniform(-0.15, 0.15)
            ry = self.rng.uniform(-0.15, 0.15)
            rz = self.rng.uniform(-0.1, 0.1)
            # 平移：X和Y轻微偏移，Z在0.8米到1.2米之间
            tx = self.rng.uniform(-0.05, 0.05)
            ty = self.rng.uniform(-0.05, 0.05)
            tz = self.rng.uniform(0.8, 1.2)

            rvec = np.array([rx, ry, rz], dtype=np.float64)
            
            # 将棋盘格中心化处理，使得旋转中心在棋盘中心
            center_x = (self.grid_cols * self.square_size_m) / 2.0
            center_y = (self.grid_rows * self.square_size_m) / 2.0
            
            tvec_left = np.array([tx - center_x, ty - center_y, tz], dtype=np.float64)
            tvec_right = tvec_left + np.array([-self.baseline_m, 0.0, 0.0], dtype=np.float64)

            img_left  = self._project_board(rvec, tvec_left,  self.K_left,  self.dist_left)
            img_right = self._project_board(rvec, tvec_right, self.K_right, self.dist_right)

            left_images.append(img_left)
            right_images.append(img_right)

        return left_images, right_images

    def _project_board(
        self,
        rvec: np.ndarray,
        tvec: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
    ) -> np.ndarray:
        """将棋盘格投影到图像平面，生成灰度合成图像。"""
        w, h = self.image_size
        canvas = np.ones((h, w), dtype=np.uint8) * 255  # 纯白底色，提供边框

        # 投影所有的网格点
        pts_2d, _ = cv2.projectPoints(self._draw_objp, rvec, tvec, K, dist)
        pts_2d = pts_2d.reshape(self.grid_rows, self.grid_cols, 2)

        # 绘制棋盘格方格 (填充黑白色)
        for r in range(self.grid_rows - 1):
            for c in range(self.grid_cols - 1):
                p0 = pts_2d[r, c]
                p1 = pts_2d[r, c + 1]
                p2 = pts_2d[r + 1, c]
                p3 = pts_2d[r + 1, c + 1]

                # 填充多边形 (r+c 为偶数填充黑色，奇数填充白色)
                if (r + c) % 2 == 0:
                    pts = np.array([p0, p1, p3, p2], dtype=np.float32)
                    # 确保投影点在图像内外都可以画，CV2 会做裁剪
                    cv2.fillConvexPoly(canvas, pts.astype(np.int32), 0)

        return canvas


# ─────────────────────────────────────────────────────────────────────────────
# 3. 端到端冒烟测试（无需真实摄像头）
# ─────────────────────────────────────────────────────────────────────────────

def run_calibration_smoke_test(
    pattern_size: Tuple[int, int] = (9, 6),
    num_images: int = 20,
    image_size: Tuple[int, int] = (640, 480),
) -> Dict:
    """完整的端到端标定流程冒烟测试。

    流程:
      1. 合成棋盘格图像生成
      2. 角点检测
      3. 双目标定
      4. 质量评估
      5. 保存 + 读取参数验证

    Returns:
        {
          'success': bool,
          'quality_report': dict,
          'num_pairs_used': int,
          'message': str,
        }
    """
    import tempfile
    import os
    from yolov8.vision.camera_calibration import CameraCalibrator

    logger.info("[冒烟测试] 启动标定流程冒烟测试 ...")

    # Step 1: 生成合成图像对
    gen = SyntheticChessboardGenerator(
        pattern_size=pattern_size,
        num_images=num_images,
        image_size=image_size,
    )
    left_imgs, right_imgs = gen.generate_pairs()

    # Step 2: 角点检测 + 收集标定数据
    calibrator = CameraCalibrator(pattern_size=pattern_size, square_size=gen.square_size_m)
    collected = 0
    for l_img, r_img in zip(left_imgs, right_imgs):
        # 合成图为灰度，转为 BGR 以兼容 CameraCalibrator
        l_bgr = cv2.cvtColor(l_img, cv2.COLOR_GRAY2BGR)
        r_bgr = cv2.cvtColor(r_img, cv2.COLOR_GRAY2BGR)
        if calibrator.add_calibration_image(l_bgr, r_bgr):
            collected += 1

    if collected < 10:
        return {
            "success": False,
            "quality_report": {},
            "num_pairs_used": collected,
            "message": f"有效标定图像对不足（收集到 {collected} 对，至少需要 10 对）",
        }

    # Step 3: 执行双目标定
    try:
        calib_result = calibrator.calibrate_stereo(image_size=image_size)
    except Exception as exc:
        return {
            "success": False,
            "quality_report": {},
            "num_pairs_used": collected,
            "message": f"标定过程抛出异常: {exc}",
        }

    # Step 4: 质量评估
    checker = CalibrationQualityChecker()
    quality_report = checker.check(calib_result)

    # Step 5: 保存 + 读取验证
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_calib")
        calibrator.save_calibration(save_path)
        loaded = CameraCalibrator.load_calibration(save_path + ".npz")
        # 验证 Q 矩阵读取一致性
        q_ok = loaded.get("Q") is not None and np.allclose(
            calib_result["Q"], loaded["Q"], atol=1e-8
        )

    if not q_ok:
        quality_report["issues"].append("Q 矩阵保存/读取不一致，存在数据丢失风险")
        quality_report["passed"] = False

    success = quality_report["passed"]
    msg = (
        f"标定冒烟测试 {'通过' if success else '失败'} — "
        f"等级={quality_report['grade']} RMS={quality_report['rms']}px "
        f"使用图像对={collected}/{num_images}"
    )
    logger.info(f"[冒烟测试] {msg}")

    return {
        "success": success,
        "quality_report": quality_report,
        "num_pairs_used": collected,
        "message": msg,
    }
