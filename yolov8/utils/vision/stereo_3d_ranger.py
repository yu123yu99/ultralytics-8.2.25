"""yolov8/utils/vision/stereo_3d_ranger.py — 由3D视觉智能体维护"""
from typing import List, Dict
import numpy as np

class Stereo3DRanger:
    """双目立体测距与 3D 位置计算工具封装"""
    
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.baseline_mm = float(cfg.get("vision.stereo.baseline_mm", 60.0))
        self.enabled = bool(cfg.get("vision.stereo.enable", False))
        
        # 相机内参通常在极线校正阶段之后被标准化
        self.fx = float(cfg.get("vision.camera.fx", 718.856))
        self.cx = float(cfg.get("vision.camera.cx", 607.193))
        self.cy = float(cfg.get("vision.camera.cy", 185.216))

        # 从配置中读取 SGBM 参数，彻底消除硬编码
        self.min_disparity = int(cfg.get("vision.stereo.min_disparity", 0))
        self.num_disparities = int(cfg.get("vision.stereo.num_disparities", 64))
        self.block_size = int(cfg.get("vision.stereo.block_size", 9))
        self.uniqueness_ratio = int(cfg.get("vision.stereo.uniqueness_ratio", 10))
        self.speckle_window_size = int(cfg.get("vision.stereo.speckle_window_size", 100))
        self.speckle_range = int(cfg.get("vision.stereo.speckle_range", 32))
        self.disp12_max_diff = int(cfg.get("vision.stereo.disp12_max_diff", 1))
        self.pre_filter_cap = int(cfg.get("vision.stereo.pre_filter_cap", 63))
        self.mode = int(cfg.get("vision.stereo.mode", 2)) # 2 = STEREO_SGBM_MODE_SGBM_3WAY

    def compute_disparity(self, left_frame: np.ndarray, right_frame: np.ndarray) -> np.ndarray:
        """计算左右帧的视差图"""
        import cv2
        left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
        
        # 使用从配置中加载的参数，消灭硬编码
        stereo = cv2.StereoSGBM_create(
            minDisparity=self.min_disparity,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=8 * 3 * self.block_size ** 2,
            P2=32 * 3 * self.block_size ** 2,
            disp12MaxDiff=self.disp12_max_diff,
            uniquenessRatio=self.uniqueness_ratio,
            speckleWindowSize=self.speckle_window_size,
            speckleRange=self.speckle_range,
            preFilterCap=self.pre_filter_cap,
            mode=self.mode
        )
        
        # 视差结果为 16 位整数，需除以 16 得到实际像素视差
        disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
        return disparity

    def calc_3d_positions(
        self,
        left_frame: np.ndarray,
        right_frame: np.ndarray,
        detections_2d: List[Dict],
    ) -> List[Dict]:
        """
        根据双目图像为 2D 检测结果计算出 3D 坐标。
        返回：附加了 position_3d 和 depth 信息的检测结果字典列表。
        """
        if not self.enabled:
            return detections_2d
            
        disparity_map = self.compute_disparity(left_frame, right_frame)
        
        enriched = []
        for det in detections_2d:
            enriched_det = det.copy()
            if "bbox" not in det:
                enriched.append(enriched_det)
                continue
                
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            # 取矩形框中心的视差（或取平均以抗噪）
            u = (x1 + x2) // 2
            v = (y1 + y2) // 2
            
            # 使用一个从配置获取的小窗口求均值，防止硬编码
            region_size = int(self.cfg.get("vision.stereo.region_size", 5))
            half_r = region_size // 2
            d_patch = disparity_map[max(0, v-half_r):v+half_r+1, max(0, u-half_r):u+half_r+1]
            valid_d = d_patch[d_patch > 0] # 排除无效视差
            d = float(valid_d.mean()) if len(valid_d) > 0 else 0.0
            
            if d > 0:
                # 距离（Z）计算公式: Z = (b * f) / d
                # 此处 baseline 为 mm，距离结果要求为 m
                z_m = (self.baseline_mm / 1000.0 * self.fx) / d
                
                # 反算出相机的 X和Y
                x_m = (u - self.cx) * z_m / self.fx
                y_m = (v - self.cy) * z_m / self.fx
                
                enriched_det["position_3d"] = {
                    "x_m": round(x_m, 3), 
                    "y_m": round(y_m, 3), 
                    "z_m": round(z_m, 3)
                }
                enriched_det["depth"] = {"mean_depth": round(z_m, 3)}
            else:
                # 处于盲区
                enriched_det["position_3d"] = {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0}
                enriched_det["depth"] = {"mean_depth": 0.0}
                
            enriched.append(enriched_det)
            
        return enriched
