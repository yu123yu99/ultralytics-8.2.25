"""yolov8/vision/radar_filter.py — 由3D视觉智能体维护

3D 坐标时空滤波器 (3D Coordinates Temporal Filter)

功能:
  1. Radar3DKalmanFilter - 单点 3D 状态卡尔曼滤波器 (状态: x, y, z, vx, vy, vz)
  2. Radar3DTracker - 维护多个目标的 3D 坐标轨迹，并在帧间进行平滑与生命周期管理
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class Radar3DKalmanFilter:
    """3D 恒速运动模型卡尔曼滤波器"""

    def __init__(
        self,
        dt: float = 0.033,  # 假设 30 FPS
        process_noise_std: float = 0.1,
        measurement_noise_std: float = 0.2,
        vel_damping: float = 0.0,
    ) -> None:
        # 状态向量 X = [x, y, z, vx, vy, vz]^T
        self.X = np.zeros((6, 1), dtype=np.float32)

        # 状态协方差 P
        self.P = np.eye(6, dtype=np.float32) * 1.0

        # 状态转移矩阵 A
        self.A = np.eye(6, dtype=np.float32)
        self.A[0, 3] = dt
        self.A[1, 4] = dt
        self.A[2, 5] = dt

        # 速度阻尼
        self.A[3, 3] = 1.0 - vel_damping
        self.A[4, 4] = 1.0 - vel_damping
        self.A[5, 5] = 1.0 - vel_damping

        # 观测矩阵 H (只测量位置 x, y, z)
        self.H = np.zeros((3, 6), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        # 过程噪声协方差 Q
        self.Q = np.eye(6, dtype=np.float32) * (process_noise_std**2)

        # 测量噪声协方差 R
        self.R = np.eye(3, dtype=np.float32) * (measurement_noise_std**2)

    def initialize(self, x: float, y: float, z: float) -> None:
        """用首次测量初始化滤波器状态"""
        self.X[:3, 0] = [x, y, z]
        self.X[3:, 0] = 0.0  # 初始速度为 0
        self.P = np.eye(6, dtype=np.float32) * 1.0

    def predict(self) -> None:
        """预测步骤"""
        self.X = np.dot(self.A, self.X)
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q

    def update(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """更新步骤并返回平滑后的位置"""
        Z = np.array([[x], [y], [z]], dtype=np.float32)
        # 创新 (Innovation)
        Y = Z - np.dot(self.H, self.X)

        # 协方差 S
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R

        # 卡尔曼增益 K
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # 更新状态与协方差
        self.X = self.X + np.dot(K, Y)
        identity_matrix = np.eye(6, dtype=np.float32)
        self.P = np.dot(identity_matrix - np.dot(K, self.H), self.P)

        return float(self.X[0, 0]), float(self.X[1, 0]), float(self.X[2, 0])

    def get_position(self) -> Tuple[float, float, float]:
        """获取当前估计的位置"""
        return float(self.X[0, 0]), float(self.X[1, 0]), float(self.X[2, 0])

    def adjust_measurement_noise(self, z: float, coeff: float) -> None:
        """根据当前深度动态调节 Z 轴方向的测量噪声协方差 R_zz"""
        base_var = self.R[0, 0]
        self.R[2, 2] = base_var * ((1.0 + coeff * max(0.0, z)) ** 2)


class Radar3DTracker:
    """管理并平滑多目标 3D 轨迹的追踪器"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        # 从配置中读取时空滤波参数
        self.dt = cfg.get("vision.radar.filter_dt", 0.033)
        self.process_noise = cfg.get("vision.radar.process_noise", 0.1)
        self.measurement_noise = cfg.get("vision.radar.measurement_noise", 0.3)
        self.max_age = cfg.get("vision.radar.max_track_age", 10)  # 最大丢失帧数
        self.dist_threshold = cfg.get(
            "vision.radar.assoc_dist_m", 2.0
        )  # 关联距离阈值 (米)

        # 调优参数，全部从全局配置中读取
        self.adaptive_assoc = cfg.get("vision.radar.adaptive_assoc", True)
        self.assoc_depth_coeff = cfg.get("vision.radar.assoc_depth_coeff", 0.15)
        measurement_depth_coeff = cfg.get("vision.radar.measurement_depth_coeff")
        if isinstance(measurement_depth_coeff, bool):
            raise ValueError("vision.radar.measurement_depth_coeff must be a non-negative number")
        try:
            self.measurement_depth_coeff = float(measurement_depth_coeff)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "vision.radar.measurement_depth_coeff must be a non-negative number"
            ) from exc
        if not np.isfinite(self.measurement_depth_coeff) or self.measurement_depth_coeff < 0:
            raise ValueError("vision.radar.measurement_depth_coeff must be a non-negative number")
        self.weight_x = cfg.get("vision.radar.weight_x", 1.0)
        self.weight_z = cfg.get("vision.radar.weight_z", 0.5)
        self.vel_damping = cfg.get("vision.radar.vel_damping", 0.05)

        self.tracks: Dict[int, Dict] = {}  # track_id -> track_info
        self._next_id = 1
        self.lock = threading.Lock()  # 线程锁，防止大并发下的读写 Race Condition

    def _reserve_external_track_id(self, track_id: object) -> None:
        """Keep internally generated IDs from colliding with upstream tracker IDs."""
        if isinstance(track_id, (int, np.integer)) and not isinstance(track_id, bool):
            self._next_id = max(self._next_id, int(track_id) + 1)

    def _allocate_track_id(self) -> int:
        """Return an unused integer track ID."""
        while self._next_id in self.tracks:
            self._next_id += 1
        track_id = self._next_id
        self._next_id += 1
        return track_id

    def snapshot_tracks(self) -> Dict[int, Dict]:
        """Return a lock-protected, UI-safe snapshot of public track state."""
        with self.lock:
            return {
                tid: {
                    "class_name": track.get("class_name", "unknown"),
                    "age": track.get("age", 0),
                    "last_seen_pos": dict(track.get("last_seen_pos", {})),
                }
                for tid, track in self.tracks.items()
            }

    def update(self, detections_3d: List[Dict]) -> List[Dict]:
        """输入检测到的 3D 目标，与已有轨迹匹配并进行卡尔曼平滑

        Args:
            detections_3d: 包含 'position_3d': {'x_m', 'y_m', 'z_m'} 且可能有 'track_id' 或 'class_name' 的字典列表

        Returns:
            平滑后的 detections_3d 列表
        """
        with self.lock:
            # 1. 对每个已有的轨迹进行预测，并增加 age
            for _tid, track in list(self.tracks.items()):
                track["kf"].predict()
                track["age"] += 1

            # 2. 区分带有 track_id 的 2D 关联（如果是经过 SORT 追踪的结果）和纯位置关联
            # 优先使用输入的 track_id 关联
            matched_dets = set()

            # 2.1 尝试使用输入的 track_id 进行对齐关联
            for idx, det in enumerate(detections_3d):
                input_tid = det.get("track_id")
                if input_tid is not None:
                    # 检查此 track_id 是否已有 KF 滤波器，若没有则创建
                    if input_tid not in self.tracks:
                        pos = det["position_3d"]
                        kf = Radar3DKalmanFilter(
                            self.dt,
                            self.process_noise,
                            self.measurement_noise,
                            vel_damping=self.vel_damping,
                        )
                        kf.initialize(pos["x_m"], pos["y_m"], pos["z_m"])
                        kf.adjust_measurement_noise(
                            pos["z_m"], self.measurement_depth_coeff
                        )
                        self._reserve_external_track_id(input_tid)
                        self.tracks[input_tid] = {
                            "kf": kf,
                            "class_name": det.get("class_name", "unknown"),
                            "age": 0,
                            "last_seen_pos": pos,
                        }
                    else:
                        # 更新已有
                        pos = det["position_3d"]
                        self.tracks[input_tid]["kf"].adjust_measurement_noise(
                            pos["z_m"], self.measurement_depth_coeff
                        )
                        px, py, pz = self.tracks[input_tid]["kf"].update(
                            pos["x_m"], pos["y_m"], pos["z_m"]
                        )
                        self.tracks[input_tid]["age"] = 0
                        self.tracks[input_tid]["last_seen_pos"] = {
                            "x_m": px,
                            "y_m": py,
                            "z_m": pz,
                        }

                    # 回写平滑后的坐标
                    det["position_3d"] = self.tracks[input_tid]["last_seen_pos"]
                    matched_dets.add(idx)

            # 2.2 针对没有 track_id 的目标，采用欧氏距离最小邻域关联
            unmatched_tracks = [tid for tid, t in self.tracks.items() if t["age"] > 0]

            for idx, det in enumerate(detections_3d):
                if idx in matched_dets:
                    continue

                pos = det["position_3d"]
                x, y, z = pos["x_m"], pos["y_m"], pos["z_m"]

                # 在未匹配的轨迹中寻找最近的
                best_dist = float("inf")
                best_tid = -1

                for tid in unmatched_tracks:
                    track = self.tracks[tid]
                    tx, ty, tz = track["kf"].get_position()

                    # 1. 加权 3D 距离计算（对波动较大的 Z 轴给予较小权重，增强容差）
                    dist = np.sqrt(
                        self.weight_x * (x - tx) ** 2
                        + self.weight_x * (y - ty) ** 2
                        + self.weight_z * (z - tz) ** 2
                    )

                    # 2. 自适应阈值计算（随轨迹深度自适应增大关联范围，以容忍远距离测量噪点）
                    current_threshold = self.dist_threshold
                    if self.adaptive_assoc:
                        current_threshold = self.dist_threshold * (
                            1.0 + self.assoc_depth_coeff * max(0.0, tz)
                        )

                    if dist < best_dist and dist < current_threshold:
                        best_dist = dist
                        best_tid = tid

                if best_tid != -1:
                    # 关联成功
                    self.tracks[best_tid]["kf"].adjust_measurement_noise(
                        z, self.measurement_depth_coeff
                    )
                    px, py, pz = self.tracks[best_tid]["kf"].update(x, y, z)
                    self.tracks[best_tid]["age"] = 0
                    self.tracks[best_tid]["last_seen_pos"] = {
                        "x_m": px,
                        "y_m": py,
                        "z_m": pz,
                    }
                    det["track_id"] = best_tid
                    det["position_3d"] = self.tracks[best_tid]["last_seen_pos"]
                    unmatched_tracks.remove(best_tid)
                else:
                    # 新起一个未关联的轨迹
                    new_id = self._allocate_track_id()
                    kf = Radar3DKalmanFilter(
                        self.dt,
                        self.process_noise,
                        self.measurement_noise,
                        vel_damping=self.vel_damping,
                    )
                    kf.initialize(x, y, z)
                    kf.adjust_measurement_noise(z, self.measurement_depth_coeff)
                    self.tracks[new_id] = {
                        "kf": kf,
                        "class_name": det.get("class_name", "unknown"),
                        "age": 0,
                        "last_seen_pos": pos,
                    }
                    det["track_id"] = new_id

                matched_dets.add(idx)

            # 3. 清理生存期超出 max_age 的轨迹
            for tid, track in list(self.tracks.items()):
                if track["age"] > self.max_age:
                    del self.tracks[tid]

            # 4. 对于在当前帧“瞬灭”(age > 0) 的活跃轨迹，可通过“余晖”形式补齐，防止雷达点瞬闪
            results = list(detections_3d)

            # 把缺失但尚未被清理的活跃轨迹补齐（余晖渲染）
            for tid, track in self.tracks.items():
                if 0 < track["age"] <= 3:  # 短期丢失，进行前推预测补齐
                    pred_pos = track["kf"].get_position()
                    results.append(
                        {
                            "class_name": track["class_name"],
                            "track_id": tid,
                            "position_3d": {
                                "x_m": pred_pos[0],
                                "y_m": pred_pos[1],
                                "z_m": pred_pos[2],
                            },
                            "confidence": 0.5 * (0.8 ** track["age"]),  # 衰减置信度
                            "is_interpolated": True,  # 标记为插值帧
                        }
                    )

            return results
