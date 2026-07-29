# -*- coding: utf-8 -*-
"""
无监督异常检测插件
支持 statistical (统计对比度/边缘分析), vlm (大视觉模型语义判断), model (外部无监督缺陷模型) 以及 mock 四种后端
"""
import numpy as np
import cv2
import logging
from typing import Dict, Any
from yolov8.plugins import BasePlugin, PluginNotAvailable

logger = logging.getLogger(__name__)


class AnomalyDetectorPlugin(BasePlugin):
    """工业无监督异常检测插件"""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.backend = "statistical"
        self.anomaly_threshold = 0.5
        self.roi_classes = []
        self.vlm_prompt = ""
        self.statistical_method = "contrast"
        self.model_path = ""
        self._vlm_manager = None
        self._model = None

    def start(self) -> None:
        """初始化异常检测资源，保证依赖与配置合法加载"""
        try:
            # 1. 从全局配置对象动态读取，杜绝硬编码
            plugin_cfg = getattr(self.cfg.plugins, "anomaly_detector", None)
            if plugin_cfg is None:
                logger.warning("未能在全局配置中找到 anomaly_detector 节点，采用默认配置")
                self._enabled = False
                return

            self._enabled = plugin_cfg.enabled
            if not self._enabled:
                logger.info("无监督异常检测插件已在配置中禁用")
                return

            self.backend = plugin_cfg.backend
            self.anomaly_threshold = plugin_cfg.anomaly_threshold
            self.roi_classes = plugin_cfg.roi_classes
            self.vlm_prompt = plugin_cfg.vlm_prompt
            self.statistical_method = plugin_cfg.statistical_method
            self.model_path = plugin_cfg.model_path

            # 2. 根据后端做延迟初始化，防启动阻塞
            if self.backend == "vlm":
                self._init_vlm_backend()
            elif self.backend == "model":
                self._init_model_backend()
            elif self.backend == "statistical":
                logger.info(f"无监督异常检测插件：统计学后端已激活 (方法: {self.statistical_method})")
            elif self.backend == "mock":
                logger.info("无监督异常检测插件：Mock 模拟后端已激活")
            else:
                logger.warning(f"未知异常检测后端: {self.backend}，降级为 statistical 模式")
                self.backend = "statistical"

            logger.info("无监督异常检测插件启动成功")

        except Exception as e:
            logger.error(f"异常检测插件启动失败: {e}", exc_info=True)
            self._enabled = False
            raise PluginNotAvailable(f"异常检测插件启动失败: {e}") from e

    def _init_vlm_backend(self) -> None:
        """加载 VLM 推理后端"""
        try:
            from yolov8.vlm.vlm_manager import VLMManager
            # 获取配置中 vlm.backend
            vlm_backend = getattr(self.cfg.vlm, "backend", "auto")
            self._vlm_manager = VLMManager(backend=vlm_backend, logger=logger)
            logger.info(f"异常检测 VLM 后端初始化成功 (后端: {vlm_backend})")
        except Exception as e:
            logger.error(f"异常检测初始化 VLM 依赖失败: {e}，将降级为 statistical 模式")
            self.backend = "statistical"

    def _init_model_backend(self) -> None:
        """加载外部无监督缺陷模型 (如 ONNX)"""
        if not self.model_path:
            logger.warning("模型路径为空，无法初始化 model 后端，降级为 statistical 模式")
            self.backend = "statistical"
            return

        try:
            # 延迟加载，防止无 ONNXRuntime 运行环境崩盘
            import onnxruntime as ort
            self._model = ort.InferenceSession(self.model_path)
            logger.info(f"异常检测外部模型已成功加载: {self.model_path}")
        except Exception as e:
            logger.error(f"加载 ONNX 异常检测模型失败: {e}，降级为 statistical 模式")
            self.backend = "statistical"

    def stop(self) -> None:
        """释放占用的显存或文件资源"""
        self._vlm_manager = None
        self._model = None
        self._enabled = False
        logger.info("无监督异常检测插件已停止并释放资源")

    def detect(self, img: np.ndarray) -> Dict[str, Any]:
        """
        对图像（整图或裁剪 ROI）进行异常缺陷检测

        Args:
            img: OpenCV 图像 (H, W, C) BGR 格式

        Returns:
            异常分析结果字典
        """
        if not self._enabled:
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": ["插件未启用"]}

        if img is None or img.size == 0:
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": ["输入图像为空"]}

        try:
            if self.backend == "statistical":
                return self._detect_statistical(img)
            elif self.backend == "vlm":
                return self._detect_vlm(img)
            elif self.backend == "model":
                return self._detect_model(img)
            elif self.backend == "mock":
                return self._detect_mock(img)
        except Exception as e:
            logger.error(f"异常检测推理过程崩溃: {e}", exc_info=True)
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": [f"计算崩溃: {e}"]}

        return {"has_anomaly": False, "anomaly_score": 0.0}

    def _detect_statistical(self, img: np.ndarray) -> Dict[str, Any]:
        """利用高频纹理、边缘密度与灰度局部非均匀性计算无监督异常得分"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float32)

        if self.statistical_method == "edge":
            # 1. 边缘密度方法：基于高频局部突变计算粗糙度
            laplacian = cv2.Laplacian(gray_f, cv2.CV_32F)
            abs_laplacian = np.absolute(laplacian)
            mean_intensity = float(np.mean(abs_laplacian))
            # 归一化得分 (以阈值映射，设定最大异常强度映射为 1.0)
            score = min(1.0, mean_intensity / 50.0)
        else:
            # 2. 对比度异常（默认 contrast）：计算灰度局部均方差，反映亮度非均匀结构
            kernel_size = min(15, max(3, min(gray.shape[0], gray.shape[1]) // 10))
            if kernel_size % 2 == 0:
                kernel_size += 1

            # 使用 OpenCV 模糊滤波加速平均值计算
            mean_img = cv2.blur(gray_f, (kernel_size, kernel_size))
            mean_sq_img = cv2.blur(gray_f**2, (kernel_size, kernel_size))
            var_img = mean_sq_img - mean_img**2
            var_img[var_img < 0] = 0
            std_img = np.sqrt(var_img)

            # 融合均值标准差与极端局部极大标准差
            mean_std = float(np.mean(std_img))
            max_std = float(np.max(std_img))
            score = min(1.0, (mean_std * 0.4 + max_std * 0.6) / 80.0)

        has_anomaly = score >= self.anomaly_threshold
        return {
            "has_anomaly": has_anomaly,
            "anomaly_score": score,
            "method": self.statistical_method,
            "backend": "statistical"
        }

    def _detect_vlm(self, img: np.ndarray) -> Dict[str, Any]:
        """调用大视觉模型进行零样本物理缺陷异常核验"""
        if self._vlm_manager is None:
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": ["VLM 后端未成功初始化"]}

        try:
            # 将 OpenCV 图像编码为字节，传递给 VLMManager
            _, buffer = cv2.imencode(".jpg", img)
            img_bytes = buffer.tobytes()

            # 构造临时数据供 VLM 消费
            response = self._vlm_manager.generate(
                prompt=self.vlm_prompt,
                image_bytes=img_bytes
            )

            logger.info(f"无监督异常检测 VLM 响应: {response}")
            # 判断响应中是否表示有缺陷（结合否定前缀过滤）
            has_no = "没有" in response or "无" in response or "正常" in response or "否" in response or "no" in response.lower()
            has_anomaly = ("是" in response or "有" in response or "yes" in response.lower() or "defect" in response.lower()) and not has_no
            score = 0.95 if has_anomaly else 0.05

            return {
                "has_anomaly": has_anomaly,
                "anomaly_score": score,
                "vlm_response": response,
                "backend": "vlm"
            }
        except Exception as e:
            logger.error(f"VLM 推理异常检测失败: {e}")
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": [f"VLM 计算失败: {e}"]}

    def _detect_model(self, img: np.ndarray) -> Dict[str, Any]:
        """使用外部 ONNX 重建/嵌入模型进行缺陷异常图的推理计算"""
        if self._model is None:
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": ["ONNX 模型未加载"]}

        try:
            # 获取输入信息
            input_name = self._model.get_inputs()[0].name
            input_shape = self._model.get_inputs()[0].shape  # 例如 [1, 3, 224, 224]
            h, w = 224, 224
            if len(input_shape) == 4:
                h, w = input_shape[2], input_shape[3]

            resized = cv2.resize(img, (w, h))
            # 归一化输入
            input_data = resized.astype(np.float32) / 255.0
            input_data = np.transpose(input_data, (2, 0, 1))  # HWC -> CHW
            input_data = np.expand_dims(input_data, axis=0)   # NCHW

            # 执行推理
            outputs = self._model.run(None, {input_name: input_data})
            score_out = outputs[0]
            if isinstance(score_out, np.ndarray):
                score = float(np.mean(score_out))
                score = min(1.0, max(0.0, score))
            else:
                score = float(score_out)

            has_anomaly = score >= self.anomaly_threshold
            return {
                "has_anomaly": has_anomaly,
                "anomaly_score": score,
                "backend": "model"
            }
        except Exception as e:
            logger.error(f"外部模型推理异常缺陷失败: {e}")
            return {"has_anomaly": False, "anomaly_score": 0.0, "warnings": [f"ONNX 推理失败: {e}"]}

    def _detect_mock(self, img: np.ndarray) -> Dict[str, Any]:
        """Mock 后端用于测试或高容灾情况"""
        patch = img[0:10, 0:10].astype(np.float32)
        gray_val = float(np.mean(patch))
        base_score = (gray_val / 255.0) * 0.4
        texture_score = (float(np.std(patch)) / 255.0) * 0.2
        score = min(1.0, base_score + texture_score)
        has_anomaly = score >= self.anomaly_threshold

        return {
            "has_anomaly": has_anomaly,
            "anomaly_score": score,
            "backend": "mock"
        }
