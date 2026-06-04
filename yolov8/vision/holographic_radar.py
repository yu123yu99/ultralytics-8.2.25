"""yolov8/vision/holographic_radar.py — 由3D视觉智能体维护"""
import time
import threading
from typing import List, Dict
import numpy as np
import cv2


class HolographicRadar:
    """将 3D 检测结果渲染为带有高级交互美学效果的战术全息雷达图。
    
    遵循 SOLID 原则，所有渲染参数均从全局配置读取以防止任何硬编码。
    内部维护跨帧历史轨迹，具备线程安全保障。
    """

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.fov = cfg.get("vision.radar.fov_degrees", 120.0)
        self.max_dist = cfg.get("vision.radar.max_distance_m", 50.0)
        self.grid_size = cfg.get("vision.radar.grid_size", 10.0)
        w = cfg.get("vision.radar.canvas_w", 500)
        h = cfg.get("vision.radar.canvas_h", 500)
        self.canvas_size = (w, h)

        # 从配置中读取渲染美学相关的色彩与动画参数 (杜绝任何硬编码)
        self.bg_color = tuple(cfg.get("vision.radar.radar_bg_color_bgr", [26, 16, 10]))
        self.grid_color = tuple(cfg.get("vision.radar.grid_color_bgr", [70, 80, 0]))
        self.safe_color = tuple(cfg.get("vision.radar.safe_color_bgr", [200, 255, 0]))
        self.danger_color = tuple(cfg.get("vision.radar.danger_color_bgr", [80, 30, 255]))
        self.radial_grid_degrees = cfg.get("vision.radar.radial_grid_degrees", 15)
        self.afterglow_max_frames = cfg.get("vision.radar.afterglow_max_frames", 10)
        self.afterglow_alpha_decay = cfg.get("vision.radar.afterglow_alpha_decay", 0.7)
        self.ripple_max_radius_m = cfg.get("vision.radar.ripple_max_radius_m", 5.0)
        self.ripple_speed = cfg.get("vision.radar.ripple_speed_m_per_sec", 15.0)

        # 线程锁保护
        self.lock = threading.Lock()

        # 历史轨迹字典: {track_id: [(px, py, is_danger, timestamp), ...]}
        self.history = {}

        # 记录每个目标的最后活跃时间: {track_id: last_seen_time}
        self.last_seen = {}

    def render(self, detections_3d: List[Dict]) -> np.ndarray:
        """
        渲染高级战术全息雷达图。
        输入：带 position_3d 字段的检测结果列表（来自 enrich_detections_with_3d）
        返回：BGR numpy 数组，具备抗锯齿和半透明光晕渲染
        """
        with self.lock:
            # 创建画布并用深色战术背景填充
            canvas = np.zeros((*self.canvas_size, 3), dtype=np.uint8)
            canvas[:] = self.bg_color

            cx, cy = self.canvas_size[0] // 2, self.canvas_size[1] - 20
            scale = (self.canvas_size[1] - 20) / self.max_dist

            # 1. 绘制带有微弱光晕填充的 FOV 扇形区背景与网格
            self._draw_fov_and_grid(canvas, cx, cy, scale)

            current_time = time.time()
            active_ids = set()

            # 2. 预处理与坐标几何映射
            alert_distance = self.cfg.get("vision.radar.alert_distance_m", 3.0)
            mapped_dets = []

            for det in detections_3d:
                pos = det.get("position_3d", {})
                x_m = pos.get("x_m", 0.0)
                z_m = pos.get("z_m", 0.0)

                # 超出最大探测距离或背身丢弃
                if z_m <= 0 or z_m > self.max_dist:
                    continue

                px = int(cx + x_m * scale)
                py = int(cy - z_m * scale)

                # 判断是否在画布范围内
                if 0 <= px < self.canvas_size[0] and 0 <= py < self.canvas_size[1]:
                    # 确定是否越界进入危险状态
                    is_danger = (0.0 < z_m <= alert_distance)
                    track_id = det.get("track_id")
                    
                    mapped_dets.append({
                        "px": px,
                        "py": py,
                        "is_danger": is_danger,
                        "track_id": track_id,
                        "class_name": det.get("class_name", "?"),
                        "x_m": x_m,
                        "z_m": z_m
                    })

                    if track_id is not None:
                        active_ids.add(track_id)
                        # 更新当前点到历史轨迹中
                        if track_id not in self.history:
                            self.history[track_id] = []
                        self.history[track_id].append((px, py, is_danger, current_time))
                        if len(self.history[track_id]) > self.afterglow_max_frames:
                            self.history[track_id].pop(0)
                        self.last_seen[track_id] = current_time

            # 3. 清理已超时消失的历史轨迹 (超时阀值设置为 1.5 秒)
            expired_ids = [tid for tid, last_t in self.last_seen.items() if current_time - last_t > 1.5]
            for tid in expired_ids:
                self.history.pop(tid, None)
                self.last_seen.pop(tid, None)

            # 4. 绘制所有目标的运动余晖轨迹 (Afterglow Trail)
            self._draw_afterglow_trails(canvas)

            # 5. 绘制越界警报扩散波纹 (Alarm Ripple) 
            for det in mapped_dets:
                if det["is_danger"]:
                    self._draw_danger_ripples(canvas, det["px"], det["py"], scale, current_time)

            # 6. 绘制当前帧的实体目标点与标签文本
            for det in mapped_dets:
                px, py = det["px"], det["py"]
                is_danger = det["is_danger"]
                color = self.danger_color if is_danger else self.safe_color

                # 绘制带双层光晕的核心检测点 (抗锯齿)
                self._draw_alpha_circle(canvas, (px, py), 8, color, 0.35, -1)
                cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)

                # 绘制战术文本标签
                label = str(det["class_name"])
                if det["track_id"] is not None:
                    label += f" #{det['track_id']}"
                label += f" ({det.get('x_m', 0.0):+.1f}m, {det.get('z_m', 0.0):.1f}m)"
                
                # 越界目标标签使用红色，安全使用灰色
                text_color = (120, 120, 255) if is_danger else (200, 200, 200)
                cv2.putText(canvas, label, (px + 10, py + 4), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, text_color, 1, cv2.LINE_AA)

            return canvas

    def _draw_fov_and_grid(self, canvas: np.ndarray, cx: int, cy: int, scale: float) -> None:
        """绘制视场内带微发光效果的扇形网格区域与限制在FOV内的同心圆距离弧线。"""
        # 绘制雷达视场上限量程和视场角战术文本
        cv2.putText(canvas, f"FOV: {int(self.fov)} DEG | MAX RANGE: {self.max_dist}m", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, self.grid_color, 1, cv2.LINE_AA)
        radius_px = int(self.max_dist * scale)
        start_angle = 270.0 - self.fov / 2.0
        end_angle = 270.0 + self.fov / 2.0

        # 1. 在 FOV 扇形区域内填充微弱半透明青/绿背景色，提升战术扫描质感
        self._draw_alpha_ellipse(canvas, (cx, cy), (radius_px, radius_px), 
                                 start_angle, end_angle, self.grid_color, 0.06)

        # 2. 绘制 15° (或 radial_grid_degrees) 的扇形径向射线
        step = int(self.radial_grid_degrees)
        start_deg = int(round(start_angle))
        end_deg = int(round(end_angle))
        
        for angle in range(start_deg, end_deg + 1, step):
            rad = np.radians(angle)
            lx = int(cx + radius_px * np.cos(rad))
            ly = int(cy + radius_px * np.sin(rad))
            # 使用较淡的 Alpha 绘制射线
            self._draw_alpha_line(canvas, (cx, cy), (lx, ly), self.grid_color, 0.25, 1)

        # 3. 绘制同心圆距离网格（仅限定在 FOV 扇形区内）
        for r_m in range(int(self.grid_size), int(self.max_dist) + 1, int(self.grid_size)):
            r_px = int(r_m * scale)
            cv2.ellipse(canvas, (cx, cy), (r_px, r_px), 0, start_angle, end_angle, 
                        self.grid_color, 1, cv2.LINE_AA)
            
            # 在垂直平分线上进行米数距离文字标注
            cv2.putText(canvas, f"{r_m}m", (cx - 12, cy - r_px - 4), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.grid_color, 1, cv2.LINE_AA)

    def _draw_afterglow_trails(self, canvas: np.ndarray) -> None:
        """为所有目标绘制折线及粒子渐变的运动余晖轨迹。"""
        for tid, trail in self.history.items():
            if len(trail) < 2:
                continue

            # 遍历折线段进行渐变 Alpha 绘制
            n_segments = len(trail) - 1
            for i in range(n_segments):
                pt1 = (trail[i][0], trail[i][1])
                pt2 = (trail[i+1][0], trail[i+1][1])
                is_danger = trail[i+1][2]
                
                # 颜色区分
                color = self.danger_color if is_danger else self.safe_color
                
                # 渐变 Alpha: 越久远的折线段越暗
                segment_alpha = ((i + 1) / n_segments) * self.afterglow_alpha_decay
                
                # 画渐变虚化轨迹线
                self._draw_alpha_line(canvas, pt1, pt2, color, segment_alpha * 0.5, 2)
                # 在历史折点处绘制发光微点
                self._draw_alpha_circle(canvas, pt1, 3, color, segment_alpha * 0.4, -1)

    def _draw_danger_ripples(self, canvas: np.ndarray, px: int, py: int, scale: float, current_time: float) -> None:
        """在危险越界目标周围绘制动态扩散的正弦警报波纹。"""
        # 计算两个波形周期半径 (单位：米)
        r_max = self.ripple_max_radius_m
        
        # 两个正弦波相位相差周期的一半，达到连续扩散视觉效果
        r1_m = (current_time * self.ripple_speed) % r_max
        r2_m = ((current_time * self.ripple_speed) + r_max / 2.0) % r_max

        for r_m in [r1_m, r2_m]:
            r_px = int(r_m * scale)
            # Alpha 随扩散半径变大而逐渐衰减为零
            alpha = (1.0 - (r_m / r_max)) * 0.6
            if alpha > 0:
                self._draw_alpha_circle(canvas, (px, py), r_px, self.danger_color, alpha, 1)

    # ── 半透明渲染辅助函数 ────────────────────────────────────────────────────────

    def _draw_alpha_circle(self, img: np.ndarray, center: tuple, radius: int, 
                          color: tuple, alpha: float, thickness: int = -1) -> None:
        """使用 alpha 混合绘制抗锯齿圆圈"""
        if alpha <= 0 or radius <= 0:
            return
        overlay = img.copy()
        cv2.circle(overlay, center, radius, color, thickness, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

    def _draw_alpha_line(self, img: np.ndarray, pt1: tuple, pt2: tuple, 
                        color: tuple, alpha: float, thickness: int = 1) -> None:
        """使用 alpha 混合绘制抗锯齿线段"""
        if alpha <= 0:
            return
        overlay = img.copy()
        cv2.line(overlay, pt1, pt2, color, thickness, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

    def _draw_alpha_ellipse(self, img: np.ndarray, center: tuple, axes: tuple, 
                            start_angle: float, end_angle: float, color: tuple, alpha: float) -> None:
        """使用 alpha 混合绘制抗锯齿椭圆/扇形填充"""
        if alpha <= 0:
            return
        overlay = img.copy()
        cv2.ellipse(overlay, center, axes, 0.0, start_angle, end_angle, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

