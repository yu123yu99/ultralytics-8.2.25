"""
工具模块统一导出
提供统一的日志、错误处理、配置管理等接口
"""
import sys
import logging
import importlib.util
import importlib.machinery
from importlib import import_module

import types

class ModuleProxy(types.ModuleType):
    def __init__(self, fullname, real_target):
        super().__init__(fullname)
        self.__dict__["_real_target"] = real_target
        self.__dict__["_real_module"] = None

    def _get_real(self):
        real_mod = self.__dict__.get("_real_module")
        if real_mod is None:
            real_target = self.__dict__.get("_real_target")
            if real_target:
                real_mod = import_module(real_target)
                self.__dict__["_real_module"] = real_mod
        return real_mod

    def __getattr__(self, name):
        real_mod = self._get_real()
        if real_mod is not None:
            return getattr(real_mod, name)
        raise AttributeError(f"module has no attribute '{name}'")
        
    def __dir__(self):
        real_mod = self._get_real()
        if real_mod is not None:
            return dir(real_mod)
        return super().__dir__()

class SysPathProxyLoader:
    def create_module(self, spec):
        fullname = spec.name
        real_target = fullname.replace("yolov8.utils.ops_governance", "yolov8.governance.ops_governance")
        return ModuleProxy(fullname, real_target)
        
    def exec_module(self, module):
        if hasattr(module, "_get_real"):
            real_module = module._get_real()
            if real_module:
                sys.modules[module.__name__] = real_module

class SysPathProxyImporter:
    """动态模块拦截器，允许将 utils 下缺失的子模块重定向到其实际位置，从而清除冗余的 Shim 代理文件"""
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("yolov8.utils.ops_governance"):
            if fullname in sys.modules:
                return None
            spec = importlib.machinery.ModuleSpec(fullname, SysPathProxyLoader())
            return spec
        return None

sys.meta_path.insert(0, SysPathProxyImporter())

logger = logging.getLogger(__name__)

# 模块重映射表:{旧模块名: 新子包路径}
_MODULE_REMAP = {
    # Common
    'path': 'yolov8.utils.common.path',
    'file': 'yolov8.utils.common.file',
    'common_utils': 'yolov8.utils.common.common_utils',
    'logger': 'yolov8.utils.common.logger',
    'standardized_logger': 'yolov8.utils.common.standardized_logger',
    'format_utils': 'yolov8.utils.common.format_utils',
    'retry': 'yolov8.utils.common.retry',
    'env_config': 'yolov8.utils.common.env_config',
    'dependency_doctor': 'yolov8.utils.common.dependency_doctor',
    'error_management': 'yolov8.utils.common.error_management',
    'enhanced_model_version_manager': 'yolov8.utils.common.enhanced_model_version_manager',
    'system_monitor': 'yolov8.utils.common.system_monitor',
    'performance_optimizer': 'yolov8.utils.common.performance_optimizer',
    
    # System
    'self_healing': 'yolov8.utils.self_healing',
    'health_monitor': 'yolov8.utils.health_monitor',
    'system_health': 'yolov8.utils.system.system_health',
    'resource_manager': 'yolov8.utils.system.resource_manager',
    'resource_context': 'yolov8.utils.system.resource_context',
    'backup_manager': 'yolov8.utils.system.backup_manager',
    'backup_recovery': 'yolov8.utils.system.backup_recovery',
    'crash_recovery': 'yolov8.utils.crash_recovery',
    'auto_setup': 'yolov8.utils.system.auto_setup',
    'config': 'yolov8.utils.config',
    'unified_error_handler': 'yolov8.utils.unified_error_handler',
    
    # Data
    'auto_labeler': 'yolov8.utils.data.auto_labeler',
    'auto_annotation': 'yolov8.utils.data.auto_annotation',
    'annotation_auto_fixer': 'yolov8.utils.data.annotation_auto_fixer',
    'active_learning': 'yolov8.utils.data.active_learning',
    'data_miner': 'yolov8.utils.data.data_miner',
    'dataset_statistics': 'yolov8.utils.data.dataset_statistics',
    'hard_example_mining': 'yolov8.utils.data.hard_example_mining',
    
    # Model
    'model_loader': 'yolov8.utils.model.model_loader',
    'model_utils': 'yolov8.utils.model.model_utils',
    'checkpoint_manager': 'yolov8.utils.model.checkpoint_manager',
    'module_registry': 'yolov8.utils.model.module_registry',
    'model_performance_tracker': 'yolov8.utils.model.model_performance_tracker',
    'model_performance_predictor': 'yolov8.utils.model.model_performance_predictor',
    'model_version_control': 'yolov8.utils.model.model_version_control',
    
    # AI
    'knowledge_graph': 'yolov8.utils.ai.knowledge_graph',
    'semantic_search': 'yolov8.utils.ai.semantic_search',
    'vlm_reasoning': 'yolov8.utils.ai.vlm_reasoning',
    'curriculum_learning': 'yolov8.utils.ai.curriculum_learning',
    'shadow_trainer': 'yolov8.utils.shadow_trainer',
    'hp_evolver': 'yolov8.utils.hp_evolver',
    
    # GUI (已移除)
    # 'visualizer': 'yolov8.utils.gui.visualizer',
    # 'xai_visualizer': 'yolov8.utils.gui.xai_visualizer',
    # 'heatmap_engine': 'yolov8.utils.gui.heatmap_engine',
    # 'ar_draw_utils': 'yolov8.utils.gui.ar_draw_utils',
    
    # API
    'api_auth': 'yolov8.utils.api.api_auth',
    'api_middleware': 'yolov8.utils.api.api_middleware',
    'realtime_stream_api': 'yolov8.utils.api.realtime_stream_api',

    # Ops
    'ops_policy': 'yolov8.utils.ops_policy',
    'ops_policy_orchestration': 'yolov8.utils.ops_policy_orchestration',
    'ops_policy_digest': 'yolov8.utils.ops_policy_digest',
    'ops_policy_delivery': 'yolov8.utils.ops_policy_delivery',
    'ops_policy_approval': 'yolov8.utils.ops_policy_approval',
    'ops_policy_visual': 'yolov8.utils.ops_policy_visual',
    'ops_feature_hub_records': 'yolov8.utils.ops_feature_hub_records',
    'ops_feature_hub_records_core': 'yolov8.utils.ops_feature_hub_records_core',
    'ops_feature_hub_records_multisite': 'yolov8.utils.ops_feature_hub_records_multisite',
    'ops_feature_hub_records_runtime': 'yolov8.utils.ops_feature_hub_records_runtime',
    'ops_feature_hub_records_governance': 'yolov8.utils.ops_feature_hub_records_governance',
    'ops_feature_hub_records_policy': 'yolov8.utils.ops_feature_hub_records_policy',
    'ops_feature_hub_extra_records': 'yolov8.utils.ops_feature_hub_extra_records',
    'ops_feature_hub_exports': 'yolov8.utils.ops_feature_hub_exports',
    'ops_feature_hub_model_recommendation': 'yolov8.utils.ops_feature_hub_model_recommendation',
    'ops_feature_hub_payloads': 'yolov8.utils.ops_feature_hub_payloads',
    'ops_feature_hub_asset_lifecycle': 'yolov8.utils.ops_feature_hub_asset_lifecycle',
    'ops_feature_hub_inbox_sync': 'yolov8.utils.ops_feature_hub_inbox_sync',
    'ops_feature_hub_multisite_facade': 'yolov8.utils.ops_feature_hub_multisite_facade',
    'ops_feature_hub_release_risk': 'yolov8.utils.ops_feature_hub_release_risk',
    'ops_report_writers': 'yolov8.utils.ops_report_writers',
    'ops_camera_policy_runtime': 'yolov8.utils.ops_camera_policy_runtime',
    'ops_field_upgrade_assistant': 'yolov8.utils.ops_field_upgrade_assistant',
    'ops_resource_guard': 'yolov8.utils.ops_resource_guard',
    'ops_camera_resource_runtime': 'yolov8.utils.ops_camera_resource_runtime',
    'ops_resource_queue': 'yolov8.utils.ops_resource_queue',
    'ops_feature_hub_compat_common': 'yolov8.utils.ops_feature_hub_compat_common',
    'ops_feature_hub_compat_paths': 'yolov8.utils.ops_feature_hub_compat_paths',
    'ops_feature_hub_compat_state': 'yolov8.utils.ops_feature_hub_compat_state',
    'ops_feature_hub_compat_core': 'yolov8.utils.ops_feature_hub_compat_core',
    'ops_feature_hub_compat_delegates': 'yolov8.utils.ops_feature_hub_compat_delegates',
    'ops_feature_hub_compat_helpers': 'yolov8.utils.ops_feature_hub_compat_helpers',
    'ops_feature_hub_compat_asset': 'yolov8.utils.ops_feature_hub_compat_asset',
    'ops_feature_hub_compat_exports': 'yolov8.utils.ops_feature_hub_compat_exports',
    'ops_feature_hub_delegate_groups_core': 'yolov8.utils.ops_feature_hub_delegate_groups_core',
    'ops_feature_hub_delegate_groups_policy': 'yolov8.utils.ops_feature_hub_delegate_groups_policy',
    'ops_feature_hub_delegate_groups_governance': 'yolov8.utils.ops_feature_hub_delegate_groups_governance',
    'ops_feature_hub_delegate_groups_multisite': 'yolov8.utils.ops_feature_hub_delegate_groups_multisite',
    'ops_feature_hub_delegate_groups_runtime': 'yolov8.utils.ops_feature_hub_delegate_groups_runtime',
    'ops_governance': 'yolov8.utils.ops_governance',
    'ops_governance_exports': 'yolov8.utils.ops_governance_exports',
    'ops_governance_config': 'yolov8.utils.ops_governance_config',
    'ops_governance_config_impact': 'yolov8.utils.ops_governance_config_impact',
    'ops_governance_cold_restore': 'yolov8.utils.ops_governance_cold_restore',
    'ops_governance_ledger': 'yolov8.utils.ops_governance_ledger',
    'ops_governance_ledger_shared': 'yolov8.utils.ops_governance_ledger_shared',
    'ops_governance_ledger_sync': 'yolov8.utils.ops_governance_ledger_sync',
    'ops_governance_ledger_health': 'yolov8.utils.ops_governance_ledger_health',
    'ops_governance_ledger_search': 'yolov8.utils.ops_governance_ledger_search',
    'ops_governance_ledger_backup': 'yolov8.utils.ops_governance_ledger_backup',
    'ops_governance_quick_fix': 'yolov8.utils.ops_governance_quick_fix',
    'ops_governance_dashboard': 'yolov8.utils.ops_governance_dashboard',
    'ops_governance_inspection': 'yolov8.utils.ops_governance_inspection',
    'ops_governance_knowledge': 'yolov8.utils.ops_governance_knowledge',
    'ops_governance_periodic': 'yolov8.utils.ops_governance_periodic',
    'ops_governance_acceptance': 'yolov8.utils.ops_governance_acceptance',
    'ops_governance_delivery': 'yolov8.utils.ops_governance_delivery',
    'ops_governance_field_delivery': 'yolov8.utils.ops_governance_field_delivery',
    'ops_governance_runtime': 'yolov8.utils.ops_governance_runtime',
    'ops_governance_site_merge': 'yolov8.utils.ops_governance_site_merge',
    'ops_governance_followups': 'yolov8.utils.ops_governance_followups',
    'ops_governance_facade_ledger': 'yolov8.utils.ops_governance_facade_ledger',
    'ops_governance_facade_config': 'yolov8.utils.ops_governance_facade_config',
    'ops_governance_facade_ops': 'yolov8.utils.ops_governance_facade_ops',
    'ops_governance_facade_knowledge': 'yolov8.utils.ops_governance_facade_knowledge',
    'ops_governance_facade_periodic': 'yolov8.utils.ops_governance_facade_periodic',
    'ops_governance_facade_storage': 'yolov8.utils.ops_governance_facade_storage',
    'ops_release_review': 'yolov8.utils.ops_release_review',
    'ops_multi_site_effect': 'yolov8.utils.ops_multi_site_effect',
    'ops_multi_site_batch_shared': 'yolov8.utils.ops_multi_site_batch_shared',
    'ops_multi_site_batch_schedule': 'yolov8.utils.ops_multi_site_batch_schedule',
    'ops_multi_site_batch_queue': 'yolov8.utils.ops_multi_site_batch_queue',
    'ops_multi_site_batch_execution': 'yolov8.utils.ops_multi_site_batch_execution',
    'ops_multi_site_batch_report': 'yolov8.utils.ops_multi_site_batch_report',
    'ops_dataset_augmentation': 'yolov8.utils.ops_dataset_augmentation',
    'ops_model_rollback': 'yolov8.utils.ops_model_rollback',
    'ops_asset': 'yolov8.utils.ops_asset',
    'ops_asset_ab': 'yolov8.utils.ops_asset_ab',
    'ops_inbox': 'yolov8.utils.ops_inbox',
     'yolo_family_adapter': 'yolov8.utils.yolo_family_adapter',
     'yolo_family_adapter_common': 'yolov8.utils.yolo_family_adapter_common',
     'yolo_family_adapter_metrics': 'yolov8.utils.yolo_family_adapter_metrics',
     'yolo_family_adapter_support': 'yolov8.utils.yolo_family_adapter_support',
     'yolo_family_adapter_extensions': 'yolov8.utils.yolo_family_adapter_extensions',
     'yolo_legacy_runtime': 'yolov8.utils.yolo_legacy_runtime',
     'yolo_legacy_runtime_bridge': 'yolov8.utils.yolo_legacy_runtime_bridge',
     'yolo_legacy_runtime_commands': 'yolov8.utils.yolo_legacy_runtime_commands',
     'yolo_legacy_runtime_common': 'yolov8.utils.yolo_legacy_runtime_common',
     'yolo_legacy_runtime_install': 'yolov8.utils.yolo_legacy_runtime_install',
     'yolo_ecosystem_runtime': 'yolov8.utils.yolo_ecosystem_runtime',
     'yolo_ecosystem_runtime_constants': 'yolov8.utils.yolo_ecosystem_runtime_constants',
     'yolo_ecosystem_runtime_darknet': 'yolov8.utils.yolo_ecosystem_runtime_darknet',
     'yolo_ecosystem_runtime_install_helpers': 'yolov8.utils.yolo_ecosystem_runtime_install_helpers',
     'yolo_ecosystem_runtime_patches': 'yolov8.utils.yolo_ecosystem_runtime_patches',
     'yolo_ecosystem_runtime_results': 'yolov8.utils.yolo_ecosystem_runtime_results',
     'yolo_ecosystem_bridge': 'yolov8.utils.yolo_ecosystem_bridge',
     'yolo_ecosystem_bridge_adapter': 'yolov8.utils.yolo_ecosystem_bridge_adapter',
     'yolo_ecosystem_bridge_execution': 'yolov8.utils.yolo_ecosystem_bridge_execution',
     'yolo_ecosystem_bridge_export_execution': 'yolov8.utils.yolo_ecosystem_bridge_export_execution',
     'yolo_ecosystem_bridge_prediction_execution': 'yolov8.utils.yolo_ecosystem_bridge_prediction_execution',
     'yolo_ecosystem_bridge_results': 'yolov8.utils.yolo_ecosystem_bridge_results',
     'yolo_ecosystem_bridge_common': 'yolov8.utils.yolo_ecosystem_bridge_common',
     'yolo_ecosystem_bridge_predict': 'yolov8.utils.yolo_ecosystem_bridge_predict',
     'yolo_ecosystem_bridge_training_facade': 'yolov8.utils.yolo_ecosystem_bridge_training_facade',
     'yolo_ecosystem_bridge_prediction_facade': 'yolov8.utils.yolo_ecosystem_bridge_prediction_facade',
     'yolo_ecosystem_bridge_export_facade': 'yolov8.utils.yolo_ecosystem_bridge_export_facade',
     'yolo_ppyoloe_smoke': 'yolov8.utils.yolo_ppyoloe_smoke',
     'yolo_ppyoloe_export_smoke': 'yolov8.utils.yolo_ppyoloe_export_smoke',
     'yolo_nas_smoke': 'yolov8.utils.yolo_nas_smoke',
     'yolo_ecosystem_detect_smoke': 'yolov8.utils.yolo_ecosystem_detect_smoke',
     'yolo_ecosystem_capability_smoke': 'yolov8.utils.yolo_ecosystem_capability_smoke',
     'yolo_support_report': 'yolov8.utils.yolo_support_report',
     'yolo_legacy_smoke': 'yolov8.utils.yolo_legacy_smoke',
     'yolo_legacy_export_smoke': 'yolov8.utils.yolo_legacy_export_smoke',
     'yolo_legacy_track_smoke': 'yolov8.utils.yolo_legacy_track_smoke',
     'yolo_modern_smoke': 'yolov8.utils.yolo_modern_smoke',
     'yolo10_smoke': 'yolov8.utils.yolo10_smoke',
     'yolo12_smoke': 'yolov8.utils.yolo12_smoke',
     'yolo26_smoke': 'yolov8.utils.yolo26_smoke',
    
    # 其他兼容项 (已清理 GUI 相关)
    'vision_blackbox': 'yolov8.utils.vision.vision_blackbox',
    'shared_buffer': 'yolov8.utils.shared_buffer',
}

# 优化:移除启动时的全部导入,改为按需加载
# 这样可以显著提升启动速度和减少内存占用
# 原代码:
# for _name, _new_path in _MODULE_REMAP.items():
#     try:
#         globals()[_name] = import_module(_new_path)
#     except (ImportError, KeyError):
#         continue

# 模块缓存,避免重复导入
_module_cache = {}

# 性能监控:记录模块加载时间和使用频率
_module_load_stats = {}  # {module_name: {'count': int, 'total_time': float, 'last_time': float}}
_enable_performance_monitoring = True  # 可通过环境变量控制

# 预加载关键模块列表
_PRELOAD_MODULES = ['logger', 'config', 'path']  # 核心模块,启动时预加载


def _load_module_with_monitoring(name, module_path):
    """
    加载模块并记录性能数据
    """
    import time
    
    start_time = time.perf_counter()
    module = import_module(module_path)
    load_time = time.perf_counter() - start_time
    
    # 记录统计信息
    if _enable_performance_monitoring:
        if name not in _module_load_stats:
            _module_load_stats[name] = {'count': 0, 'total_time': 0.0, 'last_time': 0.0}
        
        _module_load_stats[name]['count'] += 1
        _module_load_stats[name]['total_time'] += load_time
        _module_load_stats[name]['last_time'] = load_time
    
    return module


def _preload_critical_modules():
    """
    预加载关键模块,提升常用功能的响应速度
    """
    for module_name in _PRELOAD_MODULES:
        if module_name in _MODULE_REMAP and module_name not in _module_cache:
            try:
                module = _load_module_with_monitoring(module_name, _MODULE_REMAP[module_name])
                _module_cache[module_name] = module
            except ImportError:
                pass  # 静默失败,不影响启动


def get_module_load_stats():
    """
    获取模块加载统计信息
    
    Returns:
        dict: 模块加载统计,包含使用次数、总时间、平均时间等
    """
    stats = {}
    for name, data in _module_load_stats.items():
        stats[name] = {
            'count': data['count'],
            'total_time_ms': round(data['total_time'] * 1000, 2),
            'avg_time_ms': round((data['total_time'] / data['count']) * 1000, 2) if data['count'] > 0 else 0,
            'last_time_ms': round(data['last_time'] * 1000, 2)
        }
    # 按使用次数排序
    return dict(sorted(stats.items(), key=lambda x: x[1]['count'], reverse=True))


def save_module_cache():
    """
    将模块缓存统计信息持久化到磁盘
    用于分析模块使用模式
    """
    try:
        import json
        from pathlib import Path
        
        cache_dir = Path.home() / '.yolov8' / 'cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / 'module_stats.json'
        
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(get_module_load_stats(), f, indent=2)
    except Exception:
        pass  # 静默失败,不影响主流程


def load_module_cache():
    """
    从磁盘加载模块统计信息
    用于持续跟踪模块使用模式
    """
    try:
        import json
        from pathlib import Path
        
        cache_file = Path.home() / '.yolov8' / 'cache' / 'module_stats.json'
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as _e:
        logger.debug("Module cache load failed: %s", _e, exc_info=True)
    return {}


def __getattr__(name):
    """
    按需动态导入模块(延迟加载)
    使用缓存避免重复导入,提升性能
    支持性能监控和统计
    """
    # 检查是否在重映射表中
    if name in _MODULE_REMAP:
        mapped_path = _MODULE_REMAP[name]
        
        # 如果已经存在于 sys.modules 中，直接返回以防止与系统导入机制脱节 (Desync)
        if mapped_path in sys.modules:
            if _enable_performance_monitoring and name in _module_load_stats:
                _module_load_stats[name]['count'] += 1
            return sys.modules[mapped_path]
            
        try:
            _load_module_with_monitoring(name, mapped_path)
            # 强行从 sys.modules 中获取最新加载成功的实例，确立 Single Source of Truth
            if mapped_path in sys.modules:
                return sys.modules[mapped_path]
            raise AttributeError(f"Import of {mapped_path} did not populate sys.modules")
        except ImportError as e:
            # 提供更友好的错误信息
            raise AttributeError(
                f"module '{__name__}' has attribute '{name}' mapped to '{mapped_path}', "
                f"but import failed: {e}"
            )
    
    # 属性不存在
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# ✅ 统一日志接口
try:
    from .common.logger import get_logger
except ImportError:
    get_logger = None

# ✅ 统一错误处理接口
try:
    from .system.error_management import handle_error, ErrorHandler
except ImportError:
    # 尝试从新整理的目录获取（如果原名为 error_management）
    try:
        from .system.error_recovery_wizard import handle_error, ErrorHandler
    except ImportError:
        def handle_error(error, **kwargs):
            raise error
        class ErrorHandler:
            @staticmethod
            def handle_error(error, **kwargs):
                raise error

# ✅ 统一配置管理接口
try:
    from .common.env_config import ConfigManager
except ImportError:
    # 尝试从系统目录获取（如果原名为 config）
    try:
        from .system.auto_setup import ConfigManager
    except ImportError:
         ConfigManager = None

# ✅ 统一路径管理接口
try:
    from .common.path import PathHelper
except ImportError:
    PathHelper = None

# ✅ 导出常用工具
__all__ = [
    "get_logger",
    "handle_error",
    "ErrorHandler",
    "ConfigManager",
    "PathHelper",
    # 性能监控和缓存管理
    "get_module_load_stats",
    "save_module_cache",
    "load_module_cache",
] + list(_MODULE_REMAP.keys())

# ✅ 兼容历史导入路径
import sys as _sys
_sys.modules.setdefault("utils", _sys.modules[__name__])

# ✅ 预加载关键模块(提升常用功能响应速度)
# 可通过环境变量 YOLO_DISABLE_PRELOAD=1 禁用
import os as _os
if not _os.environ.get('YOLO_DISABLE_PRELOAD'):
    _preload_critical_modules()

# ✅ 在包初始化尾部执行对 ops_feature_hub 的延迟重导出初始化
try:
    from yolov8.utils.ops_feature_hub import _initialize_feature_hub
    _initialize_feature_hub()
except Exception:
    pass
