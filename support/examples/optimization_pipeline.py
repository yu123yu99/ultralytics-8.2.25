"""
完整优化流程示例
演示如何组合使用多个优化器完成完整的模型优化流程
"""

import logging
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from yolov8.optimization import DeviceOptimizer  # noqa: E402
from yolov8.optimization import ModelExporter  # noqa: E402
from yolov8.optimization import ModelPruner  # noqa: E402
from yolov8.optimization import ModelQuantizer  # noqa: E402
from yolov8.utils.device import DeviceDetector  # noqa: E402

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def pipeline_basic():
    """基础优化流程: 导出 → 量化"""
    logger.info("=" * 60)
    logger.info("流程1: 基础优化 (导出 → 量化)")
    logger.info("=" * 60)

    model_path = "yolov8n.pt"

    # 步骤1: 导出为ONNX
    logger.info("步骤1: 导出为ONNX...")
    exporter = ModelExporter(model_path, logger=logger)
    onnx_path = exporter.export_onnx(imgsz=640, dynamic=False)

    # 步骤2: FP16量化
    logger.info("步骤2: FP16量化...")
    quantizer = ModelQuantizer(model_path, logger=logger)
    quantized_path = quantizer.quantize_fp16()

    logger.info("✓ 优化完成!")
    logger.info(f"  ONNX模型: {onnx_path}")
    logger.info(f"  量化模型: {quantized_path}")
    logger.info("")


def pipeline_advanced():
    """高级优化流程: 剪枝 → 量化 → 导出"""
    logger.info("=" * 60)
    logger.info("流程2: 高级优化 (剪枝 → 量化 → 导出)")
    logger.info("=" * 60)

    model_path = "yolov8n.pt"

    # 步骤1: 模型剪枝
    logger.info("步骤1: 模型剪枝...")
    pruner = ModelPruner(model_path, logger=logger)
    pruned_path = pruner.prune_model(
        pruning_ratio=0.3, prune_type="structured", pruning_method="l1"
    )

    # 步骤2: 量化剪枝后的模型
    logger.info("步骤2: 量化剪枝后的模型...")
    quantizer = ModelQuantizer(pruned_path, logger=logger)
    quantized_path = quantizer.quantize_fp16()

    # 步骤3: 导出为TensorRT
    logger.info("步骤3: 导出为TensorRT...")
    exporter = ModelExporter(quantized_path, logger=logger)
    engine_path = exporter.export_tensorrt(fp16=True)

    logger.info("✓ 高级优化完成!")
    logger.info(f"  剪枝模型: {pruned_path}")
    logger.info(f"  量化模型: {quantized_path}")
    logger.info(f"  TensorRT引擎: {engine_path}")
    logger.info("")


def pipeline_device_aware():
    """设备感知优化流程: 自动检测设备并选择最佳策略"""
    logger.info("=" * 60)
    logger.info("流程3: 设备感知优化")
    logger.info("=" * 60)

    model_path = "yolov8n.pt"

    # 步骤1: 检测设备
    logger.info("步骤1: 检测设备...")
    detector = DeviceDetector(logger=logger)
    device_type = detector.detect()
    config = detector.get_recommended_config()
    logger.info(f"  设备推荐配置: {config}")

    logger.info(f"  检测到设备: {device_type}")
    logger.info(f"  推荐模型: yolov8{config['recommended_model_size']}.pt")
    logger.info(f"  推荐格式: {config['recommended_format']}")

    # 步骤2: 根据设备选择优化策略
    logger.info("步骤2: 执行设备优化...")
    device_optimizer = DeviceOptimizer(model_path, logger=logger)
    optimized_path = device_optimizer.optimize_for_device(
        target_device=device_type, auto_detect=False
    )

    logger.info("✓ 设备感知优化完成!")
    logger.info(f"  优化后模型: {optimized_path}")
    logger.info("")


def pipeline_full():
    """完整优化流程: 剪枝 → 量化 → 设备优化"""
    logger.info("=" * 60)
    logger.info("流程4: 完整优化流程")
    logger.info("=" * 60)

    model_path = "yolov8n.pt"

    # 步骤1: 检测设备
    logger.info("步骤1: 检测设备...")
    detector = DeviceDetector(logger=logger)
    device_type = detector.detect()
    config = detector.get_recommended_config()

    # 步骤2: 剪枝
    logger.info(f"  设备推荐配置: {config}")
    logger.info("步骤2: 模型剪枝...")
    pruner = ModelPruner(model_path, logger=logger)
    result = pruner.pruning_pipeline(pruning_ratio=0.3, pruning_type="structured")
    pruned_path = result["pruned_model_path"]
    logger.info(f"  压缩率: {result['compression_ratio']:.2f}%")

    # 步骤3: 量化
    logger.info("步骤3: 模型量化...")
    quantizer = ModelQuantizer(pruned_path, logger=logger)

    if device_type in ["jetson", "gpu"]:
        # GPU设备使用FP16
        quantized_path = quantizer.quantize_fp16()
    else:
        # CPU/边缘设备使用INT8
        quantized_path = quantizer.quantize_int8()

    # 步骤4: 设备优化
    logger.info("步骤4: 设备优化...")
    device_optimizer = DeviceOptimizer(quantized_path, logger=logger)
    final_path = device_optimizer.optimize_for_device(target_device=device_type)

    logger.info("✓ 完整优化流程完成!")
    logger.info(f"  原始模型: {model_path}")
    logger.info(f"  剪枝模型: {pruned_path}")
    logger.info(f"  量化模型: {quantized_path}")
    logger.info(f"  最终模型: {final_path}")
    logger.info("")


def compare_model_sizes():
    """比较优化前后的模型大小"""
    logger.info("=" * 60)
    logger.info("流程5: 模型大小对比")
    logger.info("=" * 60)

    model_path = "yolov8n.pt"

    # 获取原始模型大小
    from yolov8.optimization.base import BaseOptimizer

    base_optimizer = BaseOptimizer(model_path, logger=logger)
    original_size = base_optimizer.get_model_size()

    logger.info(f"原始模型大小: {original_size:.2f} MB")

    # 剪枝后大小
    pruner = ModelPruner(model_path, logger=logger)
    pruned_path = pruner.prune_model(pruning_ratio=0.3)
    pruned_size = base_optimizer.get_model_size(pruned_path)

    logger.info(f"剪枝后大小: {pruned_size:.2f} MB")
    logger.info(f"  减少: {((original_size - pruned_size) / original_size * 100):.2f}%")

    # 量化后大小
    quantizer = ModelQuantizer(pruned_path, logger=logger)
    quantized_path = quantizer.quantize_fp16()
    quantized_size = base_optimizer.get_model_size(quantized_path)

    logger.info(f"量化后大小: {quantized_size:.2f} MB")
    logger.info(
        f"  总减少: {((original_size - quantized_size) / original_size * 100):.2f}%"
    )
    logger.info("")


def main():
    """主函数"""
    logger.info("\n" + "=" * 60)
    logger.info("完整优化流程示例")
    logger.info("=" * 60 + "\n")

    try:
        # 运行所有流程
        pipeline_basic()
        pipeline_advanced()
        pipeline_device_aware()
        pipeline_full()
        compare_model_sizes()

        logger.info("=" * 60)
        logger.info("✅ 所有优化流程运行完成!")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"❌ 优化流程失败: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
