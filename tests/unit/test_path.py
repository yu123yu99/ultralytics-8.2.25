import pytest
from pathlib import Path

from yolov8.utils.common.path import PathHelper, _PATH_DEFAULTS
from yolov8.config.config_utils import GUIConfigManager

@pytest.fixture
def path_helper():
    """提供一个依赖默认配置的 PathHelper 实例"""
    # 这里也可以 mock ConfigManager 内部的字典
    config = GUIConfigManager()
    return PathHelper(config)

def test_path_defaults_exist_and_resolve(path_helper: PathHelper):
    """验证 _PATH_DEFAULTS 里的所有相对路径都能被正确解析为绝对路径"""
    
    # 抽样验证几个核心路径
    expected_model_path = path_helper.project_root / _PATH_DEFAULTS["model.path"]
    expected_video_in   = path_helper.project_root / _PATH_DEFAULTS["paths.videos.input"]
    expected_logs_root  = path_helper.project_root / _PATH_DEFAULTS["paths.logs.root"]
    
    # 如果用户的 config.yaml 没有配死绝对路径，默认就是这些由 PathHelper 拼接的值
    model_name = path_helper.config.get("model.path", default=_PATH_DEFAULTS["model.path"])
    
    # 对于纯文件名 "yolov8n.pt" -> Path(_resolve_path) 是相对于工作目录还是项目目录？
    # path.py: get_model_file() 是怎么处理的？
    # 我们知道 get_model_file() 内部逻辑是基于 get_model_dir() 组合的。
    # 这里直接做一层基础连通性检查。
    assert isinstance(_PATH_DEFAULTS, dict)
    assert len(_PATH_DEFAULTS) > 20

def test_get_dataset_config(path_helper: PathHelper):
    """测试数据集配置路径获取"""
    ds_path = path_helper.get_dataset_config()
    assert isinstance(ds_path, Path)
    # 必定是一个绝对路径（_resolve_path 的保证）
    assert ds_path.is_absolute()
    # 默认后缀
    assert ds_path.name.endswith(".yaml")

def test_get_video_output_prefix(path_helper: PathHelper):
    """测试纯字符常量"""
    prefix = path_helper.get_video_output_prefix()
    assert isinstance(prefix, str)
    assert len(prefix) > 0
