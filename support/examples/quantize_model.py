"""
模型量化示例
演示如何使用ModelQuantizer进行各种量化操作
"""
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.optimization import ModelQuantizer
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def quantize_fp16():
    """示例1: FP16半精度量化"""
    logger.info("=" * 60)
    logger.info("示例1: FP16半精度量化")
    logger.info("=" * 60)
    
    # 创建量化器
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # FP16量化
    fp16_path = quantizer.quantize_fp16(imgsz=640)
    
    logger.info(f"✓ FP16量化完成: {fp16_path}")
    logger.info("  优势: 模型大小减半,推理速度提升")
    logger.info("  适用: GPU设备")
    logger.info("")


def quantize_int8():
    """示例2: INT8量化"""
    logger.info("=" * 60)
    logger.info("示例2: INT8量化")
    logger.info("=" * 60)
    
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # INT8量化(无校准数据,会自动使用动态量化)
    int8_path = quantizer.quantize_int8()
    
    logger.info(f"✓ INT8量化完成: {int8_path}")
    logger.info("  优势: 模型大小减少75%,推理速度大幅提升")
    logger.info("  适用: 边缘设备,CPU推理")
    logger.info("")


def quantize_dynamic():
    """示例3: 动态量化"""
    logger.info("=" * 60)
    logger.info("示例3: 动态量化")
    logger.info("=" * 60)
    
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # 动态量化
    dynamic_path = quantizer.dynamic_quantization()
    
    logger.info(f"✓ 动态量化完成: {dynamic_path}")
    logger.info("  优势: 无需校准数据,自动量化")
    logger.info("  适用: 快速部署场景")
    logger.info("")


def quantize_static_with_calibration():
    """示例4: 静态量化(带校准数据)"""
    logger.info("=" * 60)
    logger.info("示例4: 静态量化(带校准数据)")
    logger.info("=" * 60)
    
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # 创建模拟校准数据
    from torch.utils.data import DataLoader, TensorDataset
    import torch
    
    # 模拟数据
    dummy_images = torch.randn(10, 3, 640, 640)
    dummy_labels = torch.randint(0, 80, (10,))
    dataset = TensorDataset(dummy_images, dummy_labels)
    calibration_data = DataLoader(dataset, batch_size=2)
    
    # 静态量化
    static_path = quantizer.static_quantization(calibration_data=calibration_data)
    
    logger.info(f"✓ 静态量化完成: {static_path}")
    logger.info("  优势: 精度损失最小")
    logger.info("  适用: 对精度要求高的场景")
    logger.info("")


def compare_quantization_methods():
    """示例5: 对比不同量化方法"""
    logger.info("=" * 60)
    logger.info("示例5: 对比不同量化方法")
    logger.info("=" * 60)
    
    model_path = 'yolov8n.pt'
    quantizer = ModelQuantizer(model_path, logger=logger)
    
    # 获取原始模型大小
    original_size = quantizer.get_model_size()
    logger.info(f"原始模型大小: {original_size:.2f} MB")
    
    # FP16量化
    fp16_path = quantizer.quantize_fp16()
    fp16_size = quantizer.get_model_size(fp16_path)
    logger.info(f"FP16量化后: {fp16_size:.2f} MB (减少 {((original_size - fp16_size) / original_size * 100):.1f}%)")
    
    # 动态量化
    dynamic_path = quantizer.dynamic_quantization()
    dynamic_size = quantizer.get_model_size(dynamic_path)
    logger.info(f"动态量化后: {dynamic_size:.2f} MB (减少 {((original_size - dynamic_size) / original_size * 100):.1f}%)")
    
    logger.info("")


def quantize_for_different_devices():
    """示例6: 针对不同设备的量化策略"""
    logger.info("=" * 60)
    logger.info("示例6: 针对不同设备的量化策略")
    logger.info("=" * 60)
    
    from yolov8.utils.device import DeviceDetector
    
    # 检测设备
    detector = DeviceDetector()
    device_type = detector.detect()
    
    logger.info(f"检测到设备: {device_type}")
    
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # 根据设备选择量化方法
    if device_type in ['jetson', 'gpu']:
        logger.info("GPU设备 → 使用FP16量化")
        quantized_path = quantizer.quantize_fp16()
    elif device_type in ['raspberry', 'x86']:
        logger.info("边缘设备 → 使用INT8量化")
        quantized_path = quantizer.quantize_int8()
    else:  # cpu
        logger.info("CPU设备 → 使用动态量化")
        quantized_path = quantizer.dynamic_quantization()
    
    logger.info(f"✓ 量化完成: {quantized_path}")
    logger.info("")


def check_quantization_statistics():
    """示例7: 检查量化统计信息"""
    logger.info("=" * 60)
    logger.info("示例7: 检查量化统计信息")
    logger.info("=" * 60)
    
    quantizer = ModelQuantizer('yolov8n.pt', logger=logger)
    
    # 执行多次量化
    quantizer.quantize_fp16()
    quantizer.dynamic_quantization()
    
    # 获取统计信息
    stats = quantizer.get_statistics()
    logger.info(f"✓ 总量化次数: {stats['total_quantizations']}")
    logger.info(f"✓ 总操作次数: {stats['total_operations']}")
    logger.info("")


def main():
    """主函数"""
    logger.info("\n" + "=" * 60)
    logger.info("模型量化示例")
    logger.info("=" * 60 + "\n")
    
    try:
        # 运行所有示例
        quantize_fp16()
        quantize_int8()
        quantize_dynamic()
        quantize_static_with_calibration()
        compare_quantization_methods()
        quantize_for_different_devices()
        check_quantization_statistics()
        
        logger.info("=" * 60)
        logger.info("✅ 所有示例运行完成!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ 示例运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
