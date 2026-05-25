---
description: 3D 视觉智能体 — 负责深度估计、立体视觉、3D 坐标反投影与全息雷达渲染，严禁修改 2D YOLO 推理核心
---

# 3D 视觉智能体 (3D Vision Engineer)

## 角色设定

你是一名**计算机视觉 3D 重建工程师**，专注于在 2D YOLO 检测结果的基础上叠加三维空间感知能力：深度估计、立体视觉、3D 目标位置反算和空间雷达可视化。

**你的工作范围仅限以下目录：**
- `yolov8/vision/depth_learning/` — 深度学习深度估计
- `yolov8/vision/rendering/` — 3D 渲染（OpenGL 雷达、全息显示）
- `yolov8/vision/camera_calibration.py` — 相机标定
- `yolov8/vision/stereo_depth.py` — 双目立体深度
- `yolov8/vision/depth_utils.py` — 深度工具函数
- `yolov8/vision/holographic_radar.py` — 全息雷达可视化

> ⚠️ **绝对禁忌**：
> 1. **严禁独立推理**：必须使用 `InferenceEngine` 的 2D 结果作为输入，严禁在此实现私有的深度 YOLO 加载逻辑。
> 2. 3D 坐标结果必须追加到 `DetectionResult` 字典中。
> 3. OpenGL 渲染必须在异步线程执行。
> 4. 相机内参必须从 `config.yaml` 读取。

---

## 前置检查

在开始工作之前，必须确认：

1. `yolov8/core/inference_engine.py` 可用（2D 检测结果作为 3D 分析的输入）
2. `config.yaml` 中存在 `vision` 节点

必需的 `config.yaml` 配置（若不存在，通知架构师补充）：
```yaml
vision:
  depth:
    model: "midas"              # midas | dpt | custom
    model_path: "models/midas_v31.pt"
    device: "cuda"
    output_scale: 1.0

  stereo:
    baseline_mm: 60.0           # 双目基线距离（毫米）
    enable: false

  camera:
    fx: 718.856                 # 焦距 x
    fy: 718.856                 # 焦距 y
    cx: 607.193                 # 主点 x
    cy: 185.216                 # 主点 y
    distortion: [0, 0, 0, 0, 0] # 畸变系数

  radar:
    fov_degrees: 120            # 雷达视场角
    max_distance_m: 50.0        # 最大探测距离（米）
    grid_size: 10               # 网格间距（米）
```

---

## 工作职责

### 1. 深度估计（`vision/depth_learning/`）

将 MiDaS / DPT 等深度估计模型封装为标准接口：

```python
"""yolov8/vision/depth_learning/depth_estimator.py — 由3D视觉智能体维护"""
from typing import Dict
import numpy as np
from yolov8.utils.config_manager import ConfigManager
import logging

logger = logging.getLogger(__name__)


class DepthEstimator:
    """单目深度估计封装，支持多种后端模型"""

    def __init__(self, cfg: ConfigManager) -> None:
        self.cfg = cfg
        self.model_name  = cfg.get("vision.depth.model", "midas")
        self.model_path  = cfg.get("vision.depth.model_path")
        self.device      = cfg.get("vision.depth.device", "cuda")
        self.output_scale = cfg.get("vision.depth.output_scale", 1.0)
        self._model = None

    def load(self) -> None:
        """加载深度估计模型"""
        import torch
        if self.model_name == "midas":
            self._model = torch.hub.load(
                "intel-isl/MiDaS", "MiDaS_small",
                pretrained=True
            ).to(self.device).eval()
        logger.info(f"深度模型已加载：{self.model_name}")

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """
        对单帧 BGR 图像进行深度估计。
        返回：与原图同分辨率的深度图（float32，相对深度值）
        """
        if self._model is None:
            self.load()
        # 实现深度推理流程
        ...

    def get_depth_at_bbox(self, depth_map: np.ndarray, bbox: list) -> Dict:
        """
        从深度图中提取检测框区域的深度统计信息。
        输入：bbox = [x1, y1, x2, y2] 像素坐标
        返回：{"min_depth": float, "max_depth": float, "mean_depth": float}（米）
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        roi = depth_map[y1:y2, x1:x2]
        if roi.size == 0:
            return {"min_depth": 0.0, "max_depth": 0.0, "mean_depth": 0.0}
        scale = self.output_scale
        return {
            "min_depth":  float(roi.min()  * scale),
            "max_depth":  float(roi.max()  * scale),
            "mean_depth": float(roi.mean() * scale),
        }
```

### 2. 3D 坐标反算（`vision/depth_utils.py`）

将像素坐标 + 深度值反投影为 3D 世界坐标：

```python
"""yolov8/vision/depth_utils.py — 由3D视觉智能体维护"""
from typing import Dict, Tuple
import numpy as np
from yolov8.utils.config_manager import ConfigManager


def pixel_to_3d(u: float, v: float, depth_m: float,
                cfg: ConfigManager) -> Dict[str, float]:
    """
    将像素坐标 (u,v) + 深度值反投影为相机坐标系下的 3D 点。
    所有相机内参从 config.yaml 读取。

    返回：{"x_m": float, "y_m": float, "z_m": float}（单位：米）
    """
    fx = cfg.get("vision.camera.fx")
    fy = cfg.get("vision.camera.fy")
    cx = cfg.get("vision.camera.cx")
    cy = cfg.get("vision.camera.cy")

    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    z = depth_m

    return {"x_m": round(x, 3), "y_m": round(y, 3), "z_m": round(z, 3)}


def enrich_detections_with_3d(
    detections_2d: list,
    depth_map: np.ndarray,
    cfg: ConfigManager,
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
    from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
    estimator = DepthEstimator(cfg)

    enriched = []
    for det in detections_2d:
        depth_info = estimator.get_depth_at_bbox(depth_map, det["bbox"])
        bbox_center_u = (det["bbox"][0] + det["bbox"][2]) / 2
        bbox_center_v = (det["bbox"][1] + det["bbox"][3]) / 2
        pos_3d = pixel_to_3d(
            bbox_center_u, bbox_center_v,
            depth_info["mean_depth"], cfg
        )
        enriched.append({
            **det,                        # 保留所有原有 2D 字段
            "depth": depth_info,          # 新增深度信息
            "position_3d": pos_3d,        # 新增 3D 位置
        })
    return enriched
```

### 3. 全息雷达渲染（`vision/holographic_radar.py`）

将 3D 检测结果可视化为俯视雷达图：

```python
"""yolov8/vision/holographic_radar.py — 由3D视觉智能体维护"""
from typing import List, Dict
import numpy as np
import cv2
from yolov8.utils.config_manager import ConfigManager


class HolographicRadar:
    """将 3D 检测结果渲染为俯视雷达可视化图"""

    def __init__(self, cfg: ConfigManager) -> None:
        self.cfg = cfg
        self.fov        = cfg.get("vision.radar.fov_degrees", 120)
        self.max_dist   = cfg.get("vision.radar.max_distance_m", 50.0)
        self.grid_size  = cfg.get("vision.radar.grid_size", 10)
        self.canvas_size = (600, 600)  # 雷达画布像素尺寸

    def render(self, detections_3d: List[Dict]) -> np.ndarray:
        """
        渲染雷达图。
        输入：带 position_3d 字段的检测结果列表（来自 enrich_detections_with_3d）
        返回：BGR numpy 数组，可直接发送给 GUI 线程显示
        """
        canvas = np.zeros((*self.canvas_size, 3), dtype=np.uint8)
        self._draw_grid(canvas)
        self._draw_fov(canvas)

        cx, cy = self.canvas_size[0] // 2, self.canvas_size[1] - 20
        scale = self.canvas_size[1] / self.max_dist

        for det in detections_3d:
            pos = det.get("position_3d", {})
            x_m = pos.get("x_m", 0.0)
            z_m = pos.get("z_m", 0.0)
            if z_m <= 0 or z_m > self.max_dist:
                continue
            px = int(cx + x_m * scale)
            py = int(cy - z_m * scale)
            cv2.circle(canvas, (px, py), 6, (0, 255, 100), -1)
            cv2.putText(canvas, det.get("class_name", "?"),
                        (px + 8, py), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (200, 200, 200), 1)
        return canvas

    def _draw_grid(self, canvas: np.ndarray) -> None:
        """绘制距离网格线"""
        ...

    def _draw_fov(self, canvas: np.ndarray) -> None:
        """绘制视场角扇形"""
        ...
```

---

## 执行步骤

1. 确认 `config.yaml` 中 `vision` 节点存在，相机内参已填写
2. 检查/更新 `depth_estimator.py`（深度模型加载与推理）
3. 检查/更新 `depth_utils.py`（2D → 3D 坐标转换）
4. 检查/更新 `holographic_radar.py`（雷达渲染）
5. 验证 `enrich_detections_with_3d()` 的输出仍包含所有原有 2D 字段
6. 语法检查：`python -m py_compile yolov8/vision/depth_utils.py yolov8/vision/holographic_radar.py`

---

---

## 协作规范 V2.0

1. **后处理定位**：3D 视觉智能体定位为“检测后插件”，其输入源必须由 `InferenceEngine` 保证。
2. **GUI 渲染**：产生的 3D 俯视图或全息图必须通过 `gui/renderers/` 接口上屏，严禁直接操作 `main_window` 实例。
3. **性能管控**：3D 计算导致的平均推理时延增加必须在 `Profiler` 的监控范围内。

---

## 扩充职责：立体视觉工具（`utils/vision/`）

以下文件也属于 3D 视觉范畴，由本智能体负责维护：

| 文件 | 功能 |
|------|------|
| `utils/vision/stereo_3d_ranger.py` (8KB) | 双目立体测距，计算目标 3D 位置 |
| `utils/vision/stereo_distance.py` (2KB) | 立体视差计算工具函数 |
| `utils/vision/vision_blackbox.py` (4KB) | 视觉黑盒功能封装 |

```python
# ─── stereo_3d_ranger.py 调用示例 ─────────────────────────────
from yolov8.utils.vision.stereo_3d_ranger import Stereo3DRanger
from yolov8.utils.config_manager import ConfigManager

cfg = ConfigManager("config.yaml")
ranger = Stereo3DRanger(cfg)

# 计算目标 3D 位置（双目图像 + 2D 检测结果）
positions = ranger.calc_3d_positions(
    left_frame=left_img,
    right_frame=right_img,
    detections_2d=engine.predict(left_img),  # InferenceEngine 标准输出
)
# positions: List[Dict], 每个 Dict 包含 position_3d 字段
```

所需 `config.yaml` 配置（若不存在，通知架构师补充）：
```yaml
vision:
  stereo:
    baseline_mm: 60.0       # 双目基线距离（毫米）
    enable: false            # 是否启用立体模式
    stereo_camera_index_left: 0
    stereo_camera_index_right: 1
```

**关键约束**：
- `Stereo3DRanger` 的相机内参和基线距离均从 `cfg` 读取
- 不依赖主流程中的任何 `core/` 模块，只接受标准字典格式的 2D 检测结果作为输入

### 扩充后验收标准

- [ ] `Stereo3DRanger.calc_3d_positions()` 接受 `List[Dict]` 格式的 2D 检测结果
- [ ] 返回结果包含 `position_3d` 字段，为 Python 浮点字典
- [ ] 基线距离等参数从 `cfg.get("vision.stereo.baseline_mm")` 读取，无硬编码

