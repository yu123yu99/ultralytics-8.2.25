#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动设置和初始化模块
实现"呆瓜式"操作：自动创建目录、自动下载模型、自动检查依赖等
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional, Dict, List, Union, Any

# 延迟导入重量级模块
try:
    from ultralytics import YOLO

    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class AutoSetup:
    """自动设置类 - 实现完全自动化初始化"""

    def __init__(self, config_manager=None, logger=None):
        """
        初始化自动设置

        Args:
            config_manager: 配置管理器实例
            logger: 日志记录器
        """
        self.config = config_manager
        self.logger = logger or self._get_default_logger()
        self.base_dir = Path.cwd()

        # ✅ 新增：自动设置统计
        self._total_setups = 0
        self._config_files_created = 0
        self._directories_created = 0
        self._models_downloaded = 0
        self._dependencies_checked = 0

    def _get_default_logger(self):
        """获取默认日志记录器"""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def ensure_config_file(self, config_path: str = "config/config.yaml") -> bool:
        """
        确保配置文件存在，如果不存在则创建默认配置

        Args:
            config_path: 配置文件路径

        Returns:
            是否成功
        """
        config_file = Path(config_path)
        if config_file.exists():
            self.logger.debug(f"配置文件已存在: {config_path}")
            return True

        self.logger.info(f"配置文件不存在，正在创建默认配置: {config_path}")

        # 创建默认配置文件
        default_config = """# YOLOv8 轻量级配置文件
# 修改此文件即可完成所有路径和参数配置

# 路径配置
paths:
  dataset: data
  train: data/images/train
  val: data/images/val
  test: data/images/test
  data_config: ''
  output: runs/detect
  images: data/images
  videos: data/videos
  temp: temp

data:
  active_dataset: ''
  registry_path: yolov8/config/datasets/registry.yaml

# 模型配置
model:
  type: yolov8/weights/yolov8n.pt
  path: yolov8/weights/yolov8n.pt
  paths:
    train: yolov8/weights/yolov8n.pt
    predict: yolov8/weights/yolov8n.pt
    webcam: yolov8/weights/yolov8n.pt
    video: yolov8/weights/yolov8n.pt
  device: auto
  imgsz: 640

# 训练配置
training:
  epochs: 200
  batch: 16
  workers: 8
  optimizer: SGD
  lr0: 0.001
  amp: true
  resume: true
  name: train

# 预测配置
prediction:
  conf: 0.25
  iou: 0.7
  max_det: 300
  save: true

# 视频检测配置
video:
  default_source: "0"
  webcam_fps: 30.0
  conf: 0.25
  iou: 0.7

# 摄像头配置
webcam:
  device_id: 0
  show_result: true
  save_screenshot: true
  screenshot_dir: temp/webcam_screenshots

# TTS配置
tts:
  enabled: false
  engine: auto
  cooldown: 2.0
  min_confidence: 0.5

# 可视化配置
visualization:
  enabled: true
  show_panel: true
  show_count: true
  panel_alpha: 0.85
  font_scale: 1.0
"""

        try:
            config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(config_file, "w", encoding="utf-8") as f:
                f.write(default_config)
            self.logger.info(f"✓ 默认配置文件已创建: {config_path}")
            self._config_files_created += 1
            return True
        except Exception as e:
            self.logger.error(f"创建配置文件失败: {e}")
            return False

    def ensure_directories(self, dirs: Optional[List[str]] = None) -> Dict[str, bool]:
        """
        确保所有必要的目录存在，如果不存在则自动创建

        Args:
            dirs: 要创建的目录列表，如果为None则创建所有必要目录

        Returns:
            创建结果字典
        """
        if dirs is None:
            dirs = [
                "data",
                "data/images",
                "data/images/train",
                "data/images/val",
                "data/images/test",
                "data/labels",
                "data/videos",
                "data/Annotations",
                "data/JPEGImages",
                "runs",
                "runs/detect",
                "temp",
                "temp/webcam_screenshots",
                "logs",
                "config",
                "config/datasets",
                "deployed_models", # 存放训练完或导出的生产环境模型
            ]

        results = {}
        for dir_path in dirs:
            try:
                dir_obj = self.base_dir / dir_path
                if not dir_obj.exists():
                    dir_obj.mkdir(parents=True, exist_ok=True)
                    self._directories_created += 1
                results[dir_path] = True
                self.logger.debug(f"✓ 目录已确保存在: {dir_path}")
            except Exception as e:
                results[dir_path] = False
                self.logger.warning(f"创建目录失败: {dir_path}, 错误: {e}")

        return results

    def ensure_model_file(self, model_path: Union[str, Path], auto_download: bool = True) -> bool:
        """
        确保模型文件存在，如果不存在则自动下载

        Args:
            model_path: 模型文件路径
            auto_download: 是否自动下载

        Returns:
            是否成功
        """
        model_file = Path(model_path)

        # 如果是相对路径，基于当前目录解析
        if not model_file.is_absolute():
            model_file = self.base_dir / model_file

        if model_file.exists():
            self.logger.debug(f"模型文件已存在: {model_path}")
            return True

        if not auto_download:
            self.logger.warning(f"模型文件不存在: {model_path}，且未启用自动下载")
            return False

        if not ULTRALYTICS_AVAILABLE:
            self.logger.error("ultralytics未安装，无法自动下载模型")
            return False

        # 提取模型名称（如 yolov8n.pt）
        model_name = model_file.name

        self.logger.info(f"模型文件不存在，正在自动下载: {model_name}")

        try:
            # 使用ultralytics自动下载模型
            model = YOLO(model_name)
            # 模型会自动下载到当前目录或ultralytics缓存目录
            # 检查是否下载成功
            if model_file.exists():
                self.logger.info(f"✓ 模型下载成功: {model_path}")
                self._models_downloaded += 1
                return True
            else:
                # 可能下载到了其他位置，尝试查找
                possible_locations = [
                    self.base_dir / model_name,
                    Path.home() / ".ultralytics" / "weights" / model_name,
                ]
                for loc in possible_locations:
                    if loc.exists():
                        self.logger.info(f"✓ 模型已下载到: {loc}")
                        # 复制到目标位置
                        import shutil

                        model_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(loc, model_file)
                        return True

                self.logger.warning(f"模型下载可能失败，请手动检查: {model_name}")
                return False
        except Exception as e:
            self.logger.error(f"自动下载模型失败: {e}")
            return False

    def ensure_dataset_config(self, config_path: str = "data.yaml") -> bool:
        """
        确保数据集配置文件存在

        Args:
            config_path: 数据集配置文件路径

        Returns:
            是否成功
        """
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = self.base_dir / config_file

        if config_file.exists():
            return True

        self.logger.info(f"数据集配置文件不存在，正在创建默认配置: {config_path}")

        # 创建默认COCO数据集配置
        default_config = """# Generic YOLO Dataset Configuration
path: data  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')
test: images/test  # test images (optional)

# Classes
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
  10: fire hydrant
  11: stop sign
  12: parking meter
  13: bench
  14: bird
  15: cat
  16: dog
  17: horse
  18: sheep
  19: cow
  20: elephant
  21: bear
  22: zebra
  23: giraffe
  24: backpack
  25: umbrella
  26: handbag
  27: tie
  28: suitcase
  29: frisbee
  30: skis
  31: snowboard
  32: sports ball
  33: kite
  34: baseball bat
  35: baseball glove
  36: skateboard
  37: surfboard
  38: tennis racket
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  48: sandwich
  49: orange
  50: broccoli
  51: carrot
  52: hot dog
  53: pizza
  54: donut
  55: cake
  56: chair
  57: couch
  58: potted plant
  59: bed
  60: dining table
  61: toilet
  62: tv
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  68: microwave
  69: oven
  70: toaster
  71: sink
  72: refrigerator
  73: book
  74: clock
  75: vase
  76: scissors
  77: teddy bear
  78: hair drier
  79: toothbrush
"""

        try:
            config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(config_file, "w", encoding="utf-8") as f:
                f.write(default_config)
            self.logger.info(f"✓ 默认数据集配置文件已创建: {config_path}")
            return True
        except Exception as e:
            self.logger.error(f"创建数据集配置文件失败: {e}")
            return False

    def check_dependencies(self, auto_install: bool = False) -> Dict[str, bool]:
        """
        检查核心依赖是否安装（训练/推理/部署必需）（增强版：添加修复建议）

        Args:
            auto_install: 是否自动安装缺失的依赖（仅针对核心依赖）

        Returns:
            依赖检查结果字典
        """
        # 核心依赖：不区分平台，所有功能都需要
        # 注意：torch>=1.13.0 是最低要求，实际推荐使用 torch>=2.0.0 以获得更好的性能
        dependencies = {
            "ultralytics": "ultralytics>=8.0.0",
            "opencv-python": "opencv-python>=4.5.0",
            "numpy": "numpy>=1.21.0",
            "pyyaml": "pyyaml>=5.4.0",
            "torch": "torch>=1.13.0",  # 最低要求，推荐 >=2.0.0
            "Pillow": "Pillow>=9.0.0",
        }

        results: Dict[str, bool] = {}
        missing: List[str] = []
        missing_packages: List[str] = []

        for package, requirement in dependencies.items():
            try:
                # ✅ 增强：特殊处理torch和opencv的导入名
                import_name = package.replace("-", "_")
                if package == "opencv-python":
                    import_name = "cv2"
                elif package == "pyyaml":
                    import_name = "yaml"
                elif package == "Pillow":
                    import_name = "PIL"  # ✅ Pillow 的导入名是 PIL，不是 Pillow

                __import__(import_name)
                results[package] = True
            except ImportError:
                results[package] = False
                missing.append(requirement)
                missing_packages.append(package)
                self.logger.warning(f"核心依赖缺失: {package}")

        # ✅ 增强：提供详细的修复建议
        if missing:
            self.logger.warning("=" * 60)
            self.logger.warning("核心依赖缺失，建议修复方法：")
            self.logger.warning("=" * 60)
            self.logger.warning("方法1（推荐）：安装所有依赖")
            self.logger.warning("  pip install -r requirements.txt")
            self.logger.warning("")
            self.logger.warning("方法2：单独安装缺失的依赖")
            for pkg, req in zip(missing_packages, missing):
                self.logger.warning(f"  pip install {req}")
            self.logger.warning("=" * 60)

        if missing and auto_install:
            self.logger.info("正在自动安装缺失的核心依赖...")
            try:
                import subprocess

                cmd = [sys.executable, "-m", "pip", "install"] + missing
                subprocess.check_call(cmd)
                self.logger.info("✓ 核心依赖安装完成")
                # 重新检查
                return self.check_dependencies(auto_install=False)
            except Exception as e:
                self.logger.error(f"自动安装核心依赖失败: {e}")
                self.logger.info("请手动运行: pip install -r requirements.txt")

        return results

    def check_optional_dependencies(
        self,
        check_gui: bool = False,
        check_edge: bool = False,
        auto_install_gui: bool = False,
        auto_install_edge: bool = False,
    ) -> Dict[str, Dict[str, bool]]:
        """
        检查可选依赖（YOLOSHOW GUI、边缘设备加速库）

        Args:
            check_gui: 是否检查GUI相关依赖（qfluentwidgets, colorlog, PySide6）
            check_edge: 是否检查边缘加速相关依赖（onnxruntime, openvino, tensorrt等）
            auto_install_gui: 是否自动安装GUI依赖（仅pip可安装部分）
            auto_install_edge: 是否自动安装边缘依赖（不推荐，仅在明确同意时开启）

        Returns:
            {'gui': {...}, 'edge': {...}} 形式的结果字典
        """
        results: Dict[str, Dict[str, bool]] = {"gui": {}, "edge": {}}

        # GUI 可选依赖：仅在使用 YOLOSHOW 或 GUI 时需要
        if check_gui:
            gui_deps = {
                # import 名 -> pip 安装说明
                "PySide6": "PySide6>=6.5.0",
                "qfluentwidgets": "PySide6-Fluent-Widgets[full]",
                "colorlog": "colorlog>=6.0.0",
                "pyttsx3": "pyttsx3 (语音播报支持)",
                "flask": "flask (Web镜像支持)",
            }
            missing_gui: List[str] = []
            self.logger.info("检查可选GUI依赖（仅在使用GUI/YOLOSHOW时需要）...")
            for module_name, requirement in gui_deps.items():
                try:
                    __import__(module_name)
                    results["gui"][module_name] = True
                except ImportError:
                    results["gui"][module_name] = False
                    missing_gui.append(requirement)
                    self.logger.warning(f"GUI可选依赖缺失: {module_name} ({requirement})")

            if missing_gui and auto_install_gui:
                self.logger.info("正在自动安装缺失的GUI依赖...")
                try:
                    import subprocess

                    cmd = [sys.executable, "-m", "pip", "install"] + missing_gui
                    subprocess.check_call(cmd)
                    self.logger.info("✓ GUI依赖安装完成")
                    # 不再递归检查，避免复杂逻辑；由调用方在下次启动时重新检测
                except Exception as e:
                    self.logger.error(f"自动安装GUI依赖失败: {e}")
                    self.logger.info(
                        '如需使用YOLOSHOW GUI，请手动运行: pip install colorlog pyttsx3 flask "PySide6-Fluent-Widgets[full]"'
                    )
            elif missing_gui:
                # 给出明确提示但不自动安装
                self.logger.info("提示: 如需使用YOLOSHOW GUI，请安装以下依赖：")
                self.logger.info('  pip install colorlog pyttsx3 flask "PySide6-Fluent-Widgets[full]"')

        # 边缘设备加速可选依赖：TensorRT / OpenVINO / ONNX Runtime 等
        if check_edge:
            edge_deps = {
                # import 名 -> pip 安装说明（注意某些库实际安装方式可能因平台而异）
                "onnxruntime": "onnxruntime>=1.10.0",
                "openvino": "openvino-dev>=2022.1.0",
                # TensorRT 通常需要官方安装包，这里仅作占位提示
                "tensorrt": "nvidia-tensorrt (请参考NVIDIA官方文档手动安装)",
            }
            missing_edge: List[str] = []
            self.logger.info("检查可选边缘加速依赖（TensorRT / OpenVINO / ONNX Runtime 等）...")
            for module_name, requirement in edge_deps.items():
                try:
                    __import__(module_name)
                    results["edge"][module_name] = True
                except ImportError:
                    results["edge"][module_name] = False
                    missing_edge.append(requirement)
                    self.logger.warning(f"边缘加速可选依赖缺失: {module_name} ({requirement})")

            if missing_edge and auto_install_edge:
                # 仅对pip可安装的依赖尝试安装，TensorRT仍建议手动安装
                self.logger.info("正在尝试自动安装部分边缘加速依赖（可能因平台限制而失败）...")
                try:
                    import subprocess

                    pip_reqs = [req for req in missing_edge if not req.startswith("nvidia-tensorrt")]
                    if pip_reqs:
                        cmd = [sys.executable, "-m", "pip", "install"] + pip_reqs
                        subprocess.check_call(cmd)
                        self.logger.info("✓ 部分边缘加速依赖安装完成")
                except Exception as e:
                    self.logger.error(f"自动安装边缘加速依赖失败: {e}")
                    self.logger.info("如需充分利用TensorRT/OpenVINO，请参考官方文档进行手动安装和环境配置")
            elif missing_edge:
                self.logger.info("提示: 如需在边缘设备上获得最佳性能，建议安装以下可选依赖：")
                self.logger.info("  - onnxruntime>=1.10.0")
                self.logger.info("  - openvino-dev>=2022.1.0")
                self.logger.info("  - nvidia-tensorrt（请参考NVIDIA官方文档）")

        return results

    def full_setup(self, auto_download_models: bool = True, auto_install_deps: bool = False) -> bool:
        """
        完整自动设置：创建所有必要的目录、配置文件、下载模型等

        Args:
            auto_download_models: 是否自动下载模型
            auto_install_deps: 是否自动安装依赖

        Returns:
            是否成功
        """
        self.logger.info("=" * 60)
        self.logger.info("开始自动设置...")
        self.logger.info("=" * 60)

        # 1. 检查核心依赖
        self.logger.info("检查核心依赖...")
        deps = self.check_dependencies(auto_install=auto_install_deps)
        self._dependencies_checked += 1
        if not all(deps.values()):
            missing = [k for k, v in deps.items() if not v]
            self.logger.warning(f"部分核心依赖缺失: {missing}")
            if not auto_install_deps:
                self.logger.info("提示: 运行 'pip install -r requirements.txt' 安装依赖")

        # 1.1 可选依赖检查（GUI / 边缘加速）
        gui_optional = False
        edge_optional = False
        auto_install_gui = False
        auto_install_edge = False
        if self.config:
            gui_optional = self.config.get("auto_setup.check_optional_deps", default=True)
            auto_install_gui = self.config.get("auto_setup.auto_install_gui_deps", default=False)
            edge_optional = self.config.get("auto_setup.check_edge_optional_deps", default=True)
            auto_install_edge = self.config.get("auto_setup.auto_install_edge_deps", default=False)

        if gui_optional or edge_optional:
            self.check_optional_dependencies(
                check_gui=gui_optional,
                check_edge=edge_optional,
                auto_install_gui=auto_install_gui,
                auto_install_edge=auto_install_edge,
            )

        # 2. 创建配置文件
        self.logger.info("检查配置文件...")
        if self.ensure_config_file():
            # 统计已在ensure_config_file中更新
            pass

        # 3. 创建数据集配置
        self.logger.info("检查数据集配置...")
        if self.ensure_dataset_config():
            self._config_files_created += 1

        # 4. 创建目录
        self.logger.info("创建必要目录...")
        dir_results = self.ensure_directories()
        failed_dirs = [k for k, v in dir_results.items() if not v]
        if failed_dirs:
            self.logger.warning(f"部分目录创建失败: {failed_dirs}")

        # 5. 下载模型（如果需要）
        if auto_download_models and self.config:
            self.logger.info("检查模型文件...")
            model_paths = [
                self.config.get("model.paths.train", default="yolov8/weights/yolov8n.pt"),
                self.config.get("model.paths.predict", default="yolov8/weights/yolov8n.pt"),
                self.config.get("model.paths.webcam", default="yolov8/weights/yolov8n.pt"),
            ]
            for model_path in set(model_paths):  # 去重
                if model_path:
                    self.ensure_model_file(model_path, auto_download=True)

        # ✅ 新增：更新统计
        self._total_setups += 1

        self.logger.info("=" * 60)
        self.logger.info("自动设置完成！")
        self.logger.info("=" * 60)

        return True

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取自动设置统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_setups": self._total_setups,
            "config_files_created": self._config_files_created,
            "directories_created": self._directories_created,
            "models_downloaded": self._models_downloaded,
            "dependencies_checked": self._dependencies_checked,
        }
        return stats

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("自动设置退出。")
        return False

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_setups = 0
        self._config_files_created = 0
        self._directories_created = 0
        self._models_downloaded = 0
        self._dependencies_checked = 0
        self.logger.info("自动设置统计信息已重置。")


def auto_setup(config_manager=None, logger=None, **kwargs) -> bool:
    """
    自动设置快捷函数

    Args:
        config_manager: 配置管理器
        logger: 日志记录器
        **kwargs: 传递给full_setup的参数

    Returns:
        是否成功
    """
    setup = AutoSetup(config_manager, logger)
    return setup.full_setup(**kwargs)
