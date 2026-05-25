"""
设备检测示例
演示如何使用设备检测器自动检测硬件并获取推荐配置
"""
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.utils.device import (
    DeviceDetector,
    JetsonDetector,
    RaspberryDetector,
    GPUDetector,
    CPUDetector,
    detect_device,
    get_optimized_config_for_device
)
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


def example_basic_detection():
    """示例1: 基础设备检测"""
    logger.info("=" * 60)
    logger.info("示例1: 基础设备检测")
    logger.info("=" * 60)
    
    # 创建检测器
    detector = DeviceDetector()
    
    # 自动检测设备类型
    device_type = detector.detect()
    logger.info(f"检测到设备类型: {device_type}")
    
    # 获取设备详细信息
    device_info = detector.get_device_info()
    logger.info(f"设备信息: {device_info}")
    
    # 获取推荐配置
    config = detector.get_recommended_config()
    logger.info(f"推荐模型: yolov8{config['recommended_model_size']}.pt")
    logger.info(f"推荐图像尺寸: {config['recommended_imgsz']}")
    logger.info(f"推荐批次大小: {config['recommended_batch_size']}")
    logger.info(f"推荐格式: {config['recommended_format']}")
    logger.info("")


def example_print_report():
    """示例2: 打印完整检测报告"""
    logger.info("=" * 60)
    logger.info("示例2: 打印完整检测报告")
    logger.info("=" * 60)
    
    detector = DeviceDetector()
    
    # 打印详细报告
    detector.print_detection_report()
    logger.info("")


def example_specific_detectors():
    """示例3: 使用专门检测器"""
    logger.info("=" * 60)
    logger.info("示例3: 使用专门检测器")
    logger.info("=" * 60)
    
    # GPU检测
    gpu_detector = GPUDetector()
    if gpu_detector.is_this_device():
        gpu_info = gpu_detector.get_gpu_info()
        logger.info(f"✓ 检测到GPU: {gpu_info.get('gpu_name', 'Unknown')}")
        logger.info(f"  显存: {gpu_info.get('gpu_memory_mb', 0)} MB")
        logger.info(f"  CUDA版本: {gpu_info.get('cuda_version', 'N/A')}")
    else:
        logger.info("✗ 未检测到GPU")
    
    # CPU检测
    cpu_detector = CPUDetector()
    cpu_info = cpu_detector.get_cpu_info()
    memory_info = cpu_detector.get_memory_info()
    logger.info(f"✓ CPU核心数: {cpu_info.get('cpu_count', 0)}")
    logger.info(f"  总内存: {memory_info.get('total_memory_mb', 0)} MB")
    logger.info(f"  可用内存: {memory_info.get('available_memory_mb', 0)} MB")
    
    # Jetson检测
    jetson_detector = JetsonDetector()
    if jetson_detector.is_this_device():
        model = jetson_detector.get_jetson_model()
        logger.info(f"✓ 检测到Jetson设备: {model}")
    else:
        logger.info("✗ 未检测到Jetson设备")
    
    # 树莓派检测
    raspberry_detector = RaspberryDetector()
    if raspberry_detector.is_this_device():
        model = raspberry_detector.get_raspberry_model()
        logger.info(f"✓ 检测到树莓派: {model}")
    else:
        logger.info("✗ 未检测到树莓派")
    
    logger.info("")


def example_convenience_functions():
    """示例4: 使用便捷函数"""
    logger.info("=" * 60)
    logger.info("示例4: 使用便捷函数")
    logger.info("=" * 60)
    
    # 快速检测
    device_type, config = detect_device()
    logger.info(f"设备类型: {device_type}")
    logger.info(f"推荐模型: yolov8{config['recommended_model_size']}.pt")
    
    # 获取优化配置
    config = get_optimized_config_for_device()
    logger.info(f"优化配置: {config}")
    logger.info("")


def example_device_based_optimization():
    """示例5: 基于设备的优化策略"""
    logger.info("=" * 60)
    logger.info("示例5: 基于设备的优化策略")
    logger.info("=" * 60)
    
    detector = DeviceDetector()
    device_type = detector.detect()
    config = detector.get_recommended_config()
    
    logger.info(f"检测到设备: {device_type}")
    logger.info("推荐优化策略:")
    
    if device_type == 'jetson':
        logger.info("  - 使用TensorRT引擎")
        logger.info("  - 启用FP16精度")
        logger.info("  - 使用较小的模型(yolov8n/s)")
    elif device_type == 'raspberry':
        logger.info("  - 使用ONNX格式")
        logger.info("  - 降低输入分辨率")
        logger.info("  - 使用最小模型(yolov8n)")
    elif device_type == 'gpu':
        logger.info("  - 使用TensorRT引擎")
        logger.info("  - 启用FP16精度")
        logger.info("  - 可以使用较大模型")
    else:  # cpu
        logger.info("  - 使用ONNX格式")
        logger.info("  - 考虑INT8量化")
        logger.info("  - 使用中小型模型")
    
    logger.info("")


def main():
    """主函数"""
    logger.info("\n" + "=" * 60)
    logger.info("设备检测示例")
    logger.info("=" * 60 + "\n")
    
    try:
        # 运行所有示例
        example_basic_detection()
        example_print_report()
        example_specific_detectors()
        example_convenience_functions()
        example_device_based_optimization()
        
        logger.info("=" * 60)
        logger.info("✅ 所有示例运行完成!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ 示例运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
