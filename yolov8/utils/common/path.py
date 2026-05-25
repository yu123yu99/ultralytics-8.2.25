"""
路径管理辅助模块
提供统一的路径获取和管理功能，确保所有脚本使用一致的路径配置
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple, Any
from yolov8.utils.common.env_config import ConfigManager

logger = logging.getLogger(__name__)

# ✅ 性能优化：添加缓存装饰器
try:
    from yolov8.utils.monitoring.performance_optimizer import lru_cache_with_ttl

    PERFORMANCE_OPTIMIZER_AVAILABLE = True
except ImportError:
    PERFORMANCE_OPTIMIZER_AVAILABLE = False

    def lru_cache_with_ttl(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


# ---------------------------------------------------------------------------
# 统一默认路径常量 — 修改默认值只需改这里，禁止在方法内硬编码路径字符串
# ---------------------------------------------------------------------------
_PATH_DEFAULTS: dict[str, str] = {
    # 模型相关
    "model.dir":               "yolov8/weights",
    "model.path":              "yolov8/weights/yolov8n.pt",
    "model.backup_path":       "runs/detect/train/weights/last.pt",
    "model.backup_fallback":   "yolov8/deployed_models/last.pt",
    # 数据集相关
    "dataset.config":          "data.yaml",
    "dataset.data_dir":        "data",
    "dataset.images_dir":      "data/images",
    "dataset.labels_dir":      "data/labels",
    "dataset.annotations_dir": "data/Annotations",
    "dataset.coco_root":       "../coco2017",
    # 输出相关
    "paths.outputs.root":      "runs",
    "training.project":        "runs/detect",
    "validation.project":      "runs/val",
    "paths.outputs.predict":   "runs/detect/predict",
    "paths.reports.root":      "runs/reports",
    "paths.specialized_data.root": "data/specialized",
    # 日志相关
    "paths.logs.root":         "logs",
    "logging.file":            "logs/yolov8.log",
    # 视频相关
    "paths.videos.input":      "data/videos",
    "paths.videos.output":     "data/videos/output",
    "video.output_prefix":     "output_",
    # 截图相关
    "paths.screenshots.root":  "screenshots",
    "paths.screenshots.webcam":"screenshots/webcam",
    "paths.screenshots.video": "screenshots/video",
    "paths.screenshots.prefix":"screenshot_",
    "webcam.screenshot_prefix":"screenshot_",
    # 部署相关
    "paths.deployment.root":   "deploy_package",
    "paths.deployment.models": "deploy_package/models",
    "paths.deployment.scripts":"deploy_package/scripts",
    "paths.deployment.configs":"deploy_package/configs",
    "paths.deployment.temp":   "temp/deploy",
    # 临时文件相关
    "paths.temp.root":         "temp",
    "paths.temp.cache":        "temp/cache",
    "paths.temp.upload":       "temp/upload",
    "paths.temp.download":     "temp/download",
    "paths.temp.cleanup_max_age_days": "7",
    # GUI 模型目录
    "paths.weights":           "yolov8/weights",
}


class PathHelper:
    """路径管理助手类"""

    def __init__(self, config: ConfigManager):
        """
        初始化路径管理器

        Args:
            config: 配置管理器实例
        """
        self.config = config
        # ✅ 锚点寻址 V5.0 (抗干扰版)
        import os
        # 使用 os.path.abspath 代替 Path.resolve() 以避免某些 Windows 环境下的符号链接死循环或权限异常
        current_file = os.path.abspath(__file__)
        # utils/common/path.py -> yolov8/utils/common -> yolov8/ -> project_root/
        self.base_dir = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file)))))
        
        # 记录实际的项目根目录，用于路径验证
        self.project_root = self.base_dir

    def _resolve_path(self, path: Union[str, Path], create: bool = True) -> Path:
        """
        解析路径，支持相对路径和绝对路径

        Args:
            path: 路径（字符串或Path对象）
            create: 是否创建目录（如果不存在）

        Returns:
            解析后的Path对象
        """
        path_obj = Path(path)

        # 如果是相对路径，基于当前工作目录解析
        if not path_obj.is_absolute():
            path_obj = self.base_dir / path_obj

        # 如果需要创建目录
        if create and not path_obj.exists():
            # 检查是否为目录（无扩展名或以分隔符结尾）
            is_directory = path_obj.suffix == "" or str(path_obj).endswith(("/", "\\"))
            if is_directory:
                path_obj.mkdir(parents=True, exist_ok=True)

        return path_obj

    def get_path(self, path_key: str, default: str = "", create: bool = False) -> Path:
        """
        通用路径获取方法，通过配置键获取路径

        Args:
            path_key: 配置中的路径键
            default: 默认路径
            create: 是否创建目录

        Returns:
            路径对象
        """
        path = self.config.get(path_key, default=default)
        if path:
            return self._resolve_path(path, create=create)
        return self._resolve_path(default, create=create)

    def validate_path(self, path: Union[str, Path], base_dir: Optional[Path] = None) -> Tuple[bool, str]:
        """
        验证路径的安全性，防止路径遍历攻击（增强版：返回详细错误信息）

        Args:
            path: 要验证的路径
            base_dir: 基础目录（None则使用当前工作目录）

        Returns:
            (路径是否安全, 错误消息)
        """
        try:
            path_obj = Path(path).resolve()
            if base_dir is None:
                base_dir = Path.cwd().resolve()
            else:
                base_dir = Path(base_dir).resolve()

            # 检查路径是否在基础目录下
            path_obj.relative_to(base_dir)

            # ✅ 增强：检查路径长度（防止路径过长攻击）
            if len(str(path_obj)) > 4096:  # 常见文件系统路径长度限制
                return False, "路径过长（超过4096字符）"

            # ✅ 增强：检查危险字符
            path_str = str(path_obj)
            dangerous_chars = ["\x00", "\r", "\n"]
            for char in dangerous_chars:
                if char in path_str:
                    return False, f"路径包含危险字符: {repr(char)}"

            return True, ""
        except ValueError:
            # 路径在基础目录之外
            return False, "路径不在允许的目录范围内"
        except Exception as e:
            return False, f"路径验证失败: {e}"

    def safe_path_join(self, *path_parts: Union[str, Path]) -> Path:
        """
        安全地连接路径部分，防止路径遍历攻击

        Args:
            *path_parts: 路径部分

        Returns:
            安全的路径对象
        """
        # 首先将所有部分转换为字符串并清理
        cleaned_parts = []
        for part in path_parts:
            part_str = str(part)
            # 移除潜在的危险字符序列
            part_str = part_str.replace("..", "").replace("../", "").replace("..\\", "")
            if part_str.strip():  # 只添加非空部分
                cleaned_parts.append(part_str)

        if not cleaned_parts:
            return self.base_dir

        path = Path(self.base_dir)
        for part in cleaned_parts:
            path = path / part

        is_safe, message = self.validate_path(path, self.base_dir)
        if not is_safe:
            raise ValueError(f"Unsafe path: {path} ({message})")

        # 验证最终路径是否安全
        return path

    def resolve_model_path(self, model_path: Union[str, Path]) -> Path:
        """
        解析模型路径

        Args:
            model_path: 模型路径

        Returns:
            解析后的路径对象
        """
        return self._resolve_path(model_path)

    def resolve_output_path(self, output_path: Union[str, Path], create: bool = False) -> Path:
        """
        解析输出路径

        Args:
            output_path: 输出路径
            create: 是否创建目录

        Returns:
            解析后的路径对象
        """
        return self._resolve_path(output_path, create=create)

    def resolve_data_path(self, data_path: Union[str, Path], create: bool = False) -> Path:
        """
        解析数据路径

        Args:
            data_path: 数据路径
            create: 是否创建目录

        Returns:
            解析后的路径对象
        """
        return self._resolve_path(data_path, create=create)

    def ensure_directory_exists(self, path: Union[str, Path]) -> Path:
        """
        确保目录存在，如果不存在则创建

        Args:
            path: 目录路径

        Returns:
            路径对象
        """
        return self._resolve_path(path, create=True)

    # ==================== 模型路径 ====================

    def get_model_path(self, model_type: str = "best") -> Path:
        """
        获取模型路径
        优先在模型文件夹中查找，如果不存在则使用配置的路径

        Args:
            model_type: 模型类型 ('best', 'last', 'train', 'predict', 'val', 'webcam', 'video', 'edge')

        Returns:
            模型路径
        """
        # ✅ 统一配置键名：优先使用新的路径配置格式 model.paths.*
        paths = self.config.get("model.paths", {})
        if model_type in paths and paths[model_type]:
            configured_path = self._resolve_path(paths[model_type])
            # ✅ 增强：如果配置的路径不存在，尝试在模型文件夹中查找
            if not configured_path.exists():
                model_dir = self.get_model_dir()
                model_file_in_dir = model_dir / Path(paths[model_type]).name
                if model_file_in_dir.exists():
                    return model_file_in_dir
            return configured_path

        # ✅ 向后兼容：检查旧版配置（带警告）
        old_config_map = {
            "train": "model_path",
            "predict": "predict_model_path",
            "val": "val_model_path",
            "webcam": "webcam_model_path",
            "video": "video_model_path",
            "edge": "edge_model_path",
        }

        if model_type in old_config_map:
            old_key = old_config_map[model_type]
            old_path = self.config.get(old_key)
            if old_path:
                # 发出警告，提示使用新格式
                import warnings

                new_key = f"model.paths.{model_type}"
                warnings.warn(
                    f"配置键名已弃用: '{old_key}' 将在未来版本中移除。"
                    f"请使用新格式: '{new_key}' 在 config.yaml 中配置。",
                    DeprecationWarning,
                    stacklevel=2,
                )
                configured_path = self._resolve_path(old_path)
                # ✅ 增强：如果配置的路径不存在，尝试在模型文件夹中查找
                if not configured_path.exists():
                    model_dir = self.get_model_dir()
                    model_file_in_dir = model_dir / Path(old_path).name
                    if model_file_in_dir.exists():
                        return model_file_in_dir
                return configured_path

        # 默认使用主模型路径（已包含模型文件夹查找逻辑）
        return self.get_main_model_path()

    def get_model_dir(self) -> Path:
        """
        获取模型文件夹路径

        Returns:
            模型文件夹路径（默认为项目根目录下的 yolov8/weights）
        """
        # 优先从配置中读取模型文件夹路径
        model_dir = self.config.get("model.dir", default=_PATH_DEFAULTS["model.dir"])

        # 统一使用项目根目录下的 yolov8/weights，便于集中管理模型文件。
        model_dir_path = Path(model_dir)
        if model_dir_path.is_absolute():
            # 绝对路径直接使用
            return model_dir_path

        # ✅ 相对路径：基于项目根目录（yolov8 的父目录）解析
        yolov8_dir = Path(__file__).parent.parent  # utils/path.py -> yolov8/
        project_root = yolov8_dir.parent  # yolov8/ -> 项目根目录

        # 优先使用统一模型目录中的同名文件
        project_model_dir = project_root / model_dir
        return project_model_dir

    def get_main_model_path(self) -> Path:
        """
        获取主模型路径
        优先在模型文件夹中查找，如果不存在则使用配置的路径
        """
        # 获取模型文件名
        model_name = self.config.get("model.path", default=_PATH_DEFAULTS["model.path"])

        # ✅ 增强：优先在模型文件夹中查找
        model_dir = self.get_model_dir()
        model_file_in_dir = model_dir / Path(model_name).name

        # 如果模型文件夹中存在该文件，优先使用
        if model_file_in_dir.exists():
            return model_file_in_dir

        # 否则使用配置的路径（可能是相对路径或绝对路径）
        return self._resolve_path(model_name)

    def get_backup_model_path(self) -> Path:
        """获取备份模型路径"""
        path = self.config.get("model.backup_path", default=_PATH_DEFAULTS["model.backup_path"])
        resolved = self._resolve_path(path)
        if not resolved.exists():
            return self._resolve_path(_PATH_DEFAULTS["model.backup_fallback"])
        return resolved

    def get_root_weights_dir(self, create: bool = False) -> Path:
        """获取统一模型目录 yolov8/weights 的路径"""
        return self.get_path("paths.weights", default=_PATH_DEFAULTS["paths.weights"], create=create)

    def get_gui_ptfiles_dir(self, create: bool = False) -> Path:
        """获取 GUI 加载模型文件夹路径 (现在统一使用 weights 目录)"""
        return self.get_path("paths.weights", default=_PATH_DEFAULTS["paths.weights"], create=create)

    def get_model_search_paths(self) -> List[Path]:
        """获取模型搜索路径列表"""
        patterns = self.config.get("model.search_paths", [])
        return [self._resolve_path(p) for p in patterns]

    # ==================== 数据集路径 ====================

    def get_dataset_config(self) -> Path:
        """获取数据集配置文件路径"""
        path = self.config.get("dataset.config", default=_PATH_DEFAULTS["dataset.config"])
        return self._resolve_path(path)

    def get_data_root(self, create: bool = False) -> Path:
        """获取数据根目录"""
        # 优先使用新的路径配置
        path = self.config.get("paths.datasets.root")
        if path:
            return self._resolve_path(path, create=create)

        # 使用旧版配置
        path = self.config.get("dataset.paths.data_dir", default=_PATH_DEFAULTS["dataset.data_dir"])
        return self._resolve_path(path, create=create)

    def get_images_dir(self, create: bool = False) -> Path:
        """获取图片目录"""
        # 优先使用新的路径配置
        path = self.config.get("paths.datasets.images")
        if path:
            return self._resolve_path(path, create=create)

        # 使用旧版配置
        path = self.config.get("dataset.paths.images_dir", default=_PATH_DEFAULTS["dataset.images_dir"])
        return self._resolve_path(path, create=create)

    def get_labels_dir(self, create: bool = False) -> Path:
        """获取标签目录"""
        # 优先使用新的路径配置
        path = self.config.get("paths.datasets.labels")
        if path:
            return self._resolve_path(path, create=create)

        # 使用旧版配置
        path = self.config.get("dataset.paths.labels_dir", default=_PATH_DEFAULTS["dataset.labels_dir"])
        return self._resolve_path(path, create=create)

    def get_annotations_dir(self, create: bool = False) -> Path:
        """获取VOC标注目录"""
        # 优先使用新的路径配置
        path = self.config.get("paths.datasets.annotations")
        if path:
            return self._resolve_path(path, create=create)

        # 使用旧版配置
        path = self.config.get("dataset.paths.annotations_dir", default=_PATH_DEFAULTS["dataset.annotations_dir"])
        return self._resolve_path(path, create=create)

    def get_coco_root(self) -> Path:
        """获取COCO数据集根目录"""
        # 优先使用新的路径配置
        path = self.config.get("paths.datasets.coco_root")
        if path:
            return self._resolve_path(path)

        # 使用旧版配置
        path = self.config.get("dataset.paths.coco_root", default=_PATH_DEFAULTS["dataset.coco_root"])
        return self._resolve_path(path)

    # ==================== 输出路径 ====================

    def get_output_root(self, create: bool = False) -> Path:
        """获取输出根目录"""
        path = self.config.get("paths.outputs.root", default=_PATH_DEFAULTS["paths.outputs.root"])
        return self._resolve_path(path, create=create)

    def get_train_output_dir(self, create: bool = False) -> Path:
        """获取训练输出目录"""
        path = self.config.get("training.project", default=_PATH_DEFAULTS["training.project"])
        return self._resolve_path(path, create=create)

    def get_val_output_dir(self, create: bool = False) -> Path:
        """获取验证输出目录"""
        path = self.config.get("validation.project", default=_PATH_DEFAULTS["validation.project"])
        return self._resolve_path(path, create=create)

    def get_predict_output_dir(self, create: bool = False) -> Path:
        """获取预测输出目录"""
        path = self.config.get("paths.outputs.predict", default=_PATH_DEFAULTS["paths.outputs.predict"])
        return self._resolve_path(path, create=create)

    # ==================== 日志路径 ====================

    def get_log_root(self, create: bool = False) -> Path:
        """获取日志根目录"""
        path = self.config.get("paths.logs.root", default=_PATH_DEFAULTS["paths.logs.root"])
        return self._resolve_path(path, create=create)

    def get_main_log_file(self, create: bool = False) -> Path:
        """获取主日志文件路径"""
        path = self.config.get("logging.file", default=_PATH_DEFAULTS["logging.file"])
        return self._resolve_path(path, create=create)

    def get_train_log_file(self, create: bool = False) -> Path:
        """获取训练日志文件路径"""
        # 优先使用新的配置
        path = self.config.get("logging.modules.train")
        if path:
            return self._resolve_path(path, create=create)

        # 默认使用主日志
        return self.get_main_log_file(create)

    def get_predict_log_file(self, create: bool = False) -> Path:
        """获取预测日志文件路径"""
        # 优先使用新的配置
        path = self.config.get("logging.modules.predict")
        if path:
            return self._resolve_path(path, create=create)

        # 默认使用主日志
        return self.get_main_log_file(create)

    def get_evaluate_log_file(self, create: bool = False) -> Path:
        """获取评估日志文件路径"""
        # 优先使用新的配置
        path = self.config.get("logging.modules.evaluate")
        if path:
            return self._resolve_path(path, create=create)

        # 默认使用主日志
        return self.get_main_log_file(create)

    # ==================== 视频路径 ====================

    def get_video_input_dir(self, create: bool = False) -> Path:
        """获取视频输入目录"""
        path = self.config.get("paths.videos.input", default=_PATH_DEFAULTS["paths.videos.input"])
        return self._resolve_path(path, create=create)

    def get_video_output_dir(self, create: bool = False) -> Path:
        """获取视频输出目录"""
        path = self.config.get("paths.videos.output", default=_PATH_DEFAULTS["paths.videos.output"])
        return self._resolve_path(path, create=create)

    def get_video_output_prefix(self) -> str:
        """获取视频输出前缀"""
        return self.config.get("video.output_prefix", default=_PATH_DEFAULTS["video.output_prefix"])

    # ==================== 截图路径 ====================

    def get_screenshot_root(self, create: bool = False) -> Path:
        """获取截图根目录"""
        path = self.config.get("paths.screenshots.root", default=_PATH_DEFAULTS["paths.screenshots.root"])
        return self._resolve_path(path, create=create)

    def get_webcam_screenshot_dir(self, create: bool = False) -> Path:
        """获取摄像头截图目录"""
        path = self.config.get("paths.screenshots.webcam", default=_PATH_DEFAULTS["paths.screenshots.webcam"])
        return self._resolve_path(path, create=create)

    def get_video_screenshot_dir(self, create: bool = False) -> Path:
        """获取视频截图目录"""
        path = self.config.get("paths.screenshots.video", default=_PATH_DEFAULTS["paths.screenshots.video"])
        return self._resolve_path(path, create=create)

    def get_screenshot_prefix(self, screenshot_type: str = "webcam") -> str:
        """获取截图文件前缀"""
        if screenshot_type == "webcam":
            return self.config.get("webcam.screenshot_prefix", default=_PATH_DEFAULTS["webcam.screenshot_prefix"])
        elif screenshot_type == "video":
            return self.config.get("paths.screenshots.prefix", default=_PATH_DEFAULTS["paths.screenshots.prefix"])
        else:
            return "screenshot_"

    # ==================== 部署路径 ====================

    def get_deployment_root(self, create: bool = False) -> Path:
        """获取部署包根目录"""
        path = self.config.get("paths.deployment.root", default=_PATH_DEFAULTS["paths.deployment.root"])
        return self._resolve_path(path, create=create)

    def get_deployment_models_dir(self, create: bool = False) -> Path:
        """获取部署包模型目录"""
        path = self.config.get("paths.deployment.models", default=_PATH_DEFAULTS["paths.deployment.models"])
        return self._resolve_path(path, create=create)

    def get_deployment_scripts_dir(self, create: bool = False) -> Path:
        """获取部署包脚本目录"""
        path = self.config.get("paths.deployment.scripts", default=_PATH_DEFAULTS["paths.deployment.scripts"])
        return self._resolve_path(path, create=create)

    def get_deployment_configs_dir(self, create: bool = False) -> Path:
        """获取部署包配置目录"""
        path = self.config.get("paths.deployment.configs", default=_PATH_DEFAULTS["paths.deployment.configs"])
        return self._resolve_path(path, create=create)

    def get_deployment_temp_dir(self, create: bool = False) -> Path:
        """获取部署临时目录"""
        path = self.config.get("paths.deployment.temp", default=_PATH_DEFAULTS["paths.deployment.temp"])
        return self._resolve_path(path, create=create)

    # ==================== 临时文件路径 ====================

    def get_temp_root(self, create: bool = False) -> Path:
        """获取临时文件根目录"""
        path = self.config.get("paths.temp.root", default=_PATH_DEFAULTS["paths.temp.root"])
        return self._resolve_path(path, create=create)

    def get_temp_cache_dir(self, create: bool = False) -> Path:
        """获取临时缓存目录"""
        path = self.config.get("paths.temp.cache", default=_PATH_DEFAULTS["paths.temp.cache"])
        return self._resolve_path(path, create=create)

    def get_temp_upload_dir(self, create: bool = False) -> Path:
        """获取上传临时目录"""
        path = self.config.get("paths.temp.upload", default=_PATH_DEFAULTS["paths.temp.upload"])
        return self._resolve_path(path, create=create)

    def get_temp_download_dir(self, create: bool = False) -> Path:
        """获取下载临时目录"""
        path = self.config.get("paths.temp.download", default=_PATH_DEFAULTS["paths.temp.download"])
        return self._resolve_path(path, create=create)

    def get_report_dir(self, create: bool = False) -> Path:
        """获取推理报告根目录"""
        path = self.config.get("paths.reports.root", default=_PATH_DEFAULTS["paths.reports.root"])
        return self._resolve_path(path, create=create)

    # ==================== 辅助方法 ====================

    def ensure_directories(self, dir_types: Optional[list] = None) -> dict:
        """
        确保指定类型的目录存在

        Args:
            dir_types: 目录类型列表 ('all', 'model', 'data', 'output', 'log', 'video', 'screenshot', 'deploy', 'temp')

        Returns:
            创建的目录信息字典
        """
        if dir_types is None or "all" in dir_types:
            dir_types = ["model", "data", "output", "log", "video", "screenshot", "deploy", "temp", "report"]

        created_dirs = {}

        if "data" in dir_types:
            created_dirs["data_root"] = str(self.get_data_root(create=True))
            created_dirs["images_dir"] = str(self.get_images_dir(create=True))
            created_dirs["labels_dir"] = str(self.get_labels_dir(create=True))

        if "output" in dir_types:
            created_dirs["output_root"] = str(self.get_output_root(create=True))
            created_dirs["train_output"] = str(self.get_train_output_dir(create=True))
            created_dirs["val_output"] = str(self.get_val_output_dir(create=True))
            created_dirs["predict_output"] = str(self.get_predict_output_dir(create=True))

        if "log" in dir_types:
            created_dirs["log_root"] = str(self.get_log_root(create=True))
            created_dirs["main_log"] = str(self.get_main_log_file(create=True))

        if "video" in dir_types:
            created_dirs["video_input"] = str(self.get_video_input_dir(create=True))
            created_dirs["video_output"] = str(self.get_video_output_dir(create=True))

        if "report" in dir_types:
            created_dirs["report_root"] = str(self.get_report_dir(create=True))

        if "screenshot" in dir_types:
            created_dirs["screenshot_root"] = str(self.get_screenshot_root(create=True))
            created_dirs["webcam_screenshot"] = str(self.get_webcam_screenshot_dir(create=True))
            created_dirs["video_screenshot"] = str(self.get_video_screenshot_dir(create=True))

        if "deploy" in dir_types:
            created_dirs["deploy_root"] = str(self.get_deployment_root(create=True))
            created_dirs["deploy_models"] = str(self.get_deployment_models_dir(create=True))
            created_dirs["deploy_scripts"] = str(self.get_deployment_scripts_dir(create=True))
            created_dirs["deploy_configs"] = str(self.get_deployment_configs_dir(create=True))

        if "temp" in dir_types:
            created_dirs["temp_root"] = str(self.get_temp_root(create=True))
            created_dirs["temp_cache"] = str(self.get_temp_cache_dir(create=True))

        return created_dirs

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取路径统计信息（增强版：统一方法名称）

        Returns:
            路径统计字典
        """
        return self.get_path_statistics()

    def get_path_statistics(self) -> Dict[str, Any]:
        """
        获取路径统计信息（增强版：新增功能）

        Returns:
            路径统计字典
        """
        stats = {"base_dir": str(self.base_dir), "resolved_paths": {}}

        # 统计常用路径
        common_paths = ["paths.dataset", "paths.output", "paths.images", "paths.models", "paths.temp", "paths.logs"]

        for path_key in common_paths:
            try:
                path = self.get_path(path_key, create=False)
                stats["resolved_paths"][path_key] = {
                    "path": str(path),
                    "exists": path.exists(),
                    "is_dir": path.is_dir() if path.exists() else None,
                    "size_mb": (
                        round(path.stat().st_size / (1024 * 1024), 2) if path.exists() and path.is_file() else None
                    ),
                }
            except Exception as _e:
                logger.debug("Path statistics collection failed for %s: %s", path_key, _e, exc_info=True)
        return stats

    def check_paths_exist(self, path_keys: list) -> dict:
        """
        检查多个路径是否存在

        Args:
            path_keys: 路径键列表

        Returns:
            路径存在性检查结果字典
        """
        results = {}
        for key in path_keys:
            try:
                path = self.get_path(key)
                results[key] = {
                    "path": str(path),
                    "exists": path.exists(),
                    "is_file": path.is_file() if path.exists() else False,
                    "is_dir": path.is_dir() if path.exists() else False,
                }
            except Exception as e:
                results[key] = {"path": "N/A", "exists": False, "error": str(e)}
        return results

    def get_available_path(self, base_path: Union[str, Path], suffix: str = "") -> Path:
        """
        获取可用的路径（如果文件已存在，则添加数字后缀）

        Args:
            base_path: 基础路径
            suffix: 文件后缀

        Returns:
            可用的路径
        """
        base_path = Path(base_path)
        if not base_path.exists():
            return base_path

        # 分离文件名和扩展名
        stem = base_path.stem
        ext = base_path.suffix
        parent = base_path.parent

        counter = 1
        while True:
            new_path = parent / f"{stem}_{counter}{ext}"
            if not new_path.exists():
                return new_path
            counter += 1

    def cleanup_temp_paths(self, max_age_days: int | None = None) -> Dict[str, Any]:
        """Clean stale files under the configured temp root."""
        import time

        configured_days = (
            self.config.get("paths.temp.cleanup_max_age_days", _PATH_DEFAULTS["paths.temp.cleanup_max_age_days"])
            if max_age_days is None
            else max_age_days
        )
        try:
            retention_days = max(int(configured_days), 0)
        except (TypeError, ValueError):
            retention_days = int(_PATH_DEFAULTS["paths.temp.cleanup_max_age_days"])

        stats: Dict[str, Any] = {"files_deleted": 0, "dirs_deleted": 0, "space_freed_mb": 0.0}
        temp_dir = self.get_temp_root(create=False)
        if not temp_dir.exists():
            return stats

        cutoff_time = time.time() - (retention_days * 24 * 3600)
        for item in sorted(temp_dir.rglob("*"), key=lambda path: len(path.parts), reverse=True):
            try:
                if item.is_file() and item.stat().st_mtime < cutoff_time:
                    size = item.stat().st_size
                    item.unlink()
                    stats["files_deleted"] += 1
                    stats["space_freed_mb"] += size / (1024 * 1024)
                elif item.is_dir() and not any(item.iterdir()):
                    item.rmdir()
                    stats["dirs_deleted"] += 1
            except OSError:
                logger.debug("Skipping temp cleanup item: %s", item, exc_info=True)
        return stats

    def get_path_usage(self, path_key: str) -> Dict[str, Any]:
        """Return size and item-count information for a configured path."""
        path = self.get_path(path_key, create=False)
        if not path.exists():
            return {"exists": False, "size_mb": 0.0, "file_count": 0, "dir_count": 0, "path": str(path)}

        total_size = 0
        file_count = 0
        dir_count = 0
        try:
            if path.is_file():
                total_size = path.stat().st_size
                file_count = 1
            elif path.is_dir():
                for item in path.rglob("*"):
                    try:
                        if item.is_file():
                            total_size += item.stat().st_size
                            file_count += 1
                        elif item.is_dir():
                            dir_count += 1
                    except OSError:
                        logger.debug("Skipping path usage item: %s", item, exc_info=True)
        except OSError:
            logger.debug("Failed to inspect path usage: %s", path, exc_info=True)
        return {
            "exists": True,
            "size_mb": total_size / (1024 * 1024),
            "file_count": file_count,
            "dir_count": dir_count,
            "path": str(path),
        }

    def calculate_md5(self, file_path: Union[str, Path]) -> str:
        """Calculate an MD5 checksum for an existing file."""
        import hashlib

        file_path = Path(file_path)
        if not file_path.exists() or not file_path.is_file():
            return ""

        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def sync_weights(self) -> int:
        """Deprecated no-op retained for compatibility with older callers."""
        return 0

    def print_path_summary(self) -> None:
        """Log a concise path configuration summary."""
        summary_items = [
            ("model_dir", self.get_model_dir()),
            ("main_model", self.get_main_model_path()),
            ("data_root", self.get_data_root()),
            ("output_root", self.get_output_root()),
            ("log_root", self.get_log_root()),
            ("temp_root", self.get_temp_root()),
        ]
        logger.info("Path configuration summary")
        for name, value in summary_items:
            logger.info("  %s: %s", name, value)


_path_helper: Optional[PathHelper] = None


def init_path_helper(config: ConfigManager) -> PathHelper:
    """Initialize the process-wide PathHelper instance."""
    global _path_helper
    _path_helper = PathHelper(config)
    return _path_helper


def get_path_helper() -> PathHelper:
    """Return the process-wide PathHelper instance."""
    global _path_helper
    if _path_helper is None:
        from yolov8.utils.common.env_config import config

        _path_helper = PathHelper(config)
    return _path_helper


def format_path_for_display(path: Union[str, Path], max_length: int = 60) -> str:
    """Format a path for compact UI display."""
    from yolov8.utils.common.format_utils import format_path

    return format_path(path, max_length)


if __name__ == "__main__":
    from yolov8.utils.common.env_config import config

    path_helper = PathHelper(config)
    path_helper.print_path_summary()
