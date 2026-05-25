"""
统一初始化工具模块
消除各模块中重复的初始化代码
"""

from typing import Optional, Tuple, Any
from .config import ConfigManager, config
from .logger import get_logger, init_logger_config
from .path import get_path_helper, init_path_helper, PathHelper

# ✅ 性能优化：添加缓存装饰器
try:
    from .performance_optimizer import lru_cache_with_ttl

    PERFORMANCE_OPTIMIZER_AVAILABLE = True
except ImportError:
    PERFORMANCE_OPTIMIZER_AVAILABLE = False

    def lru_cache_with_ttl(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


def init_common_modules(
    config_manager: Optional[ConfigManager] = None,
    init_logger: bool = True,
    init_path: bool = True,
    auto_setup: bool = True,
) -> Tuple[ConfigManager, Optional[Any], Optional[PathHelper]]:
    """
    统一初始化通用模块（配置、日志、路径）

    Args:
        config_manager: 配置管理器实例（None则使用全局config）
        init_logger: 是否初始化日志
        init_path: 是否初始化路径管理器

    Returns:
        (config_manager, logger, path_helper) 三元组

    Example:
        ```python
        from .common_init import init_common_modules

        config, logger, path_helper = init_common_modules()
        ```
    """
    # 使用提供的配置管理器或全局配置
    cfg = config_manager if config_manager is not None else config

    # 初始化日志（如果启用）
    logger = None
    if init_logger:
        init_logger_config(cfg)
        logger = get_logger()

    # 初始化路径管理器（如果启用）
    path_helper = None
    if init_path:
        init_path_helper(cfg)
        path_helper = get_path_helper()

    # ✅ 呆瓜式操作：自动设置（创建目录、配置文件等）
    if auto_setup:
        try:
            from .auto_setup import AutoSetup

            setup = AutoSetup(cfg, logger)
            # 只创建目录和配置文件，不下载模型（避免启动延迟）
            setup.ensure_config_file()
            setup.ensure_directories()
            setup.ensure_dataset_config()
        except Exception as exc:
            # 自动设置失败不影响主程序运行
            if logger:
                logger.debug(f"common auto setup skipped: {exc}", exc_info=True)

    return cfg, logger, path_helper


# ✅ 性能优化：添加缓存装饰器
@lru_cache_with_ttl(maxsize=1, ttl=3600)  # 缓存1小时
def get_common_modules() -> Tuple[ConfigManager, Optional[Any], Optional[PathHelper]]:
    """
    获取已初始化的通用模块（不进行初始化）

    这个函数是 `init_common_modules()` 的便捷包装，用于获取已初始化的模块。
    如果模块未初始化，会自动调用 `init_common_modules()` 进行初始化。

    Returns:
        Tuple[ConfigManager, Optional[Any], Optional[PathHelper]]:
            (config_manager, logger, path_helper) 三元组
            - config_manager: 配置管理器实例
            - logger: 日志记录器（如果已初始化）
            - path_helper: 路径管理器实例（如果已初始化）

    Note:
        如果模块未初始化，会自动调用 `init_common_modules()` 进行初始化。
        这与直接调用 `init_common_modules()` 的行为相同。

    Example:
        ```python
        from yolov8.utils.common_init import get_common_modules

        config, logger, path_helper = get_common_modules()
        if logger:
            logger.info("模块已初始化")
        ```
    """
    return init_common_modules()
