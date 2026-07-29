"""yolov8/vision/depth_utils.py — 由3D视觉智能体维护"""
import logging
from typing import Dict
import numpy as np


logger = logging.getLogger(__name__)


def _finite_float(value, default=None):
    """Return a finite float or a caller-provided fallback."""
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _safe_position(depth_m: float = 0.0) -> Dict[str, float]:
    depth = _finite_float(depth_m, 0.0)
    if depth <= 0.0:
        depth = 0.0
    return {"x_m": 0.0, "y_m": 0.0, "z_m": round(depth, 3)}


def _cfg_get(cfg, key, default=None):
    if cfg is None or not hasattr(cfg, "get"):
        return default
    try:
        return cfg.get(key, default)
    except Exception:
        return default


def _bbox_center(bbox):
    try:
        coords = [float(v) for v in bbox[:4]]
    except (OverflowError, TypeError, ValueError):
        return None
    if len(coords) < 4 or not np.all(np.isfinite(coords)):
        return None
    x1, y1, x2, y2 = coords
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def pixel_to_3d(u: float, v: float, depth_m: float, cfg) -> Dict[str, float]:
    """
    将像素坐标 (u,v) + 深度值反投影为相机坐标系下的 3D 点。
    所有相机内参从 config.yaml 读取。
    返回：{"x_m": float, "y_m": float, "z_m": float}（单位：米）
    """
    depth = _finite_float(depth_m)
    if depth is None or depth <= 0.0:
        return _safe_position()

    u_value = _finite_float(u)
    v_value = _finite_float(v)
    if u_value is None or v_value is None:
        return _safe_position(depth)

    fx = _finite_float(_cfg_get(cfg, "vision.camera.fx"))
    fy = _finite_float(_cfg_get(cfg, "vision.camera.fy"))
    cx = _finite_float(_cfg_get(cfg, "vision.camera.cx"))
    cy = _finite_float(_cfg_get(cfg, "vision.camera.cy"))

    if fx is None or fy is None or fx <= 0.0 or fy <= 0.0 or cx is None or cy is None:
        # 若内参缺失返回坐标原点作为降级方案
        return _safe_position(depth)

    # 动态去畸变校正
    dist_list = _cfg_get(cfg, "vision.camera.distortion")
    if isinstance(dist_list, (list, tuple, np.ndarray)) and len(dist_list) > 0:
        valid_dist = []
        for val in dist_list:
            v_float = _finite_float(val)
            if v_float is not None:
                valid_dist.append(v_float)
        if len(valid_dist) > 0 and np.any(np.abs(valid_dist) > 0.0):
            try:
                import cv2
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
                D = np.array(valid_dist, dtype=np.float32)
                pts = np.array([[[u_value, v_value]]], dtype=np.float32)
                undistorted_pts = cv2.undistortPoints(pts, K, D, None, K)
                u_value = float(undistorted_pts[0, 0, 0])
                v_value = float(undistorted_pts[0, 0, 1])
            except Exception as exc:
                logger.debug("Camera distortion correction failed; using raw pixel coordinates: %s", exc)

    xc = (u_value - cx) * depth / fx
    yc = (v_value - cy) * depth / fy
    zc = depth

    # 获取相机外参（相对于地面的高度和角度，参数均从全局配置读取，绝无硬编码）
    height_m = _finite_float(_cfg_get(cfg, "vision.camera.height_m", 0.0), 0.0)
    pitch_deg = _finite_float(_cfg_get(cfg, "vision.camera.pitch_degrees", 0.0), 0.0)
    yaw_deg = _finite_float(_cfg_get(cfg, "vision.camera.yaw_degrees", 0.0), 0.0)

    # 只要有外参配置（高度或偏角不为 0），就执行相机坐标系到世界坐标系（以相机地面投影为原点）的转换
    if height_m > 0.0 or abs(pitch_deg) > 0.0 or abs(yaw_deg) > 0.0:
        # 将角度转为弧度
        pitch_rad = np.radians(pitch_deg)
        yaw_rad = np.radians(yaw_deg)

        cos_p = np.cos(pitch_rad)
        sin_p = np.sin(pitch_rad)
        cos_y = np.cos(yaw_rad)
        sin_y = np.sin(yaw_rad)

        # 1. 绕 X 轴旋转（俯仰角，向下看为正）
        # 相机坐标系下 zc 为光轴方向，yc 为向下方向
        z_temp = zc * cos_p - yc * sin_p
        y_temp = zc * sin_p + yc * cos_p
        x_temp = xc

        # 地面高度 yw：高度零点设为地面，相机挂高为 height_m，则 yw = height_m - y_temp
        yw = height_m - y_temp

        # 2. 绕 Y 轴旋转（偏航角）
        xw = x_temp * cos_y + z_temp * sin_y
        zw = -x_temp * sin_y + z_temp * cos_y

        return {"x_m": round(xw, 3), "y_m": round(yw, 3), "z_m": round(zw, 3)}

    return {"x_m": round(xc, 3), "y_m": round(yc, 3), "z_m": round(zc, 3)}


def enrich_detections_with_3d(
    detections_2d: list,
    depth_map: np.ndarray,
    cfg,
    estimator=None,
) -> list:
    """
    将 2D 检测结果（来自 InferenceEngine.predict()）
    与深度信息融合，生成带 3D 坐标的增强检测结果。

    输入：
    - detections_2d: List[Dict]，格式为 InferenceEngine 标准输出
    - depth_map: 深度图 numpy 数组

    输出：
    - List[Dict]，在原字段基础上追加 "depth" 和 "position_3d" 字段
    严禁删除原有字段，只做追加。
    """
    if estimator is None:
        from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
        estimator = DepthEstimator(cfg)
    
    # 因为 estimator 中 model 已经被剥离到了 `estimate` 里。我们在获取 ROI 是数学计算。
    # 这里直接复用实例化出来的类方法进行纯计算即可（无需加载权重文件本身）

    enriched = []
    for det in detections_2d:
        if "bbox" not in det:
            enriched.append(det)
            continue
            
        depth_info = estimator.get_depth_at_bbox(depth_map, det["bbox"])
        if not isinstance(depth_info, dict):
            depth_info = {"mean_depth": 0.0}
        mean_depth = _finite_float(depth_info.get("mean_depth"), 0.0)
        center = _bbox_center(det["bbox"])
        pos_3d = (
            _safe_position()
            if center is None
            else pixel_to_3d(center[0], center[1], mean_depth, cfg)
        )
        
        enriched_det = det.copy()
        enriched_det["depth"] = depth_info
        enriched_det["position_3d"] = pos_3d
        enriched.append(enriched_det)
        
    return enriched
