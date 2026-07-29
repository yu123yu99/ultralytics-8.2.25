import sys
import traceback
import logging

try:
    sys.path.append(".")
    from yolov8.vision.depth_learning.depth_estimator import DepthEstimator

    class Cfg:
        def get(self, k, default=None):
            if k == "vision.depth.model":
                return "midas"
            if k == "vision.depth.device":
                return "cpu"
            return default

    logging.basicConfig(level=logging.DEBUG)
    print("====== 开始下载 MiDaS 模型 ======")
    de = DepthEstimator(Cfg())
    de.load()
    print("====== 下载并迁移完成！======")
except Exception:
    print("====== 发生错误 ======")
    traceback.print_exc()
