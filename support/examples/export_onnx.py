"""
ONNX导出示例
演示如何使用ModelExporter导出ONNX格式模型
"""
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.optimization import ModelExporter
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def export_onnx_basic():
    """基础ONNX导出"""
    logger.info("=" * 60)
    logger.info("示例1: 基础ONNX导出")
    logger.info("=" * 60)
    
    # 创建导出器
    exporter = ModelExporter('yolov8n.pt', logger=logger)
    
    # 导出为ONNX (使用默认参数)
    onnx_path = exporter.export_onnx()
    
    logger.info(f"✓ ONNX模型已导出: {onnx_path}")
    logger.info("")


def export_onnx_dynamic():
    """动态输入尺寸ONNX导出"""
    logger.info("=" * 60)
    logger.info("示例2: 动态输入尺寸ONNX导出")
    logger.info("=" * 60)
    
    exporter = ModelExporter('yolov8n.pt', logger=logger)
    
    # 导出为ONNX (动态输入尺寸)
    onnx_path = exporter.export_onnx(
        imgsz=640,
        dynamic=True,  # 支持动态输入尺寸
        half=False
    )
    
    logger.info(f"✓ 动态ONNX模型已导出: {onnx_path}")
    logger.info("  支持任意输入尺寸")
    logger.info("")


def export_onnx_fp16():
    """FP16精度ONNX导出"""
    logger.info("=" * 60)
    logger.info("示例3: FP16精度ONNX导出")
    logger.info("=" * 60)
    
    exporter = ModelExporter('yolov8n.pt', logger=logger)
    
    # 导出为ONNX (FP16精度)
    onnx_path = exporter.export_onnx(
        imgsz=640,
        dynamic=False,
        half=True  # 使用FP16精度
    )
    
    logger.info(f"✓ FP16 ONNX模型已导出: {onnx_path}")
    logger.info("  模型大小减半,推理速度更快")
    logger.info("")


def export_multiple_sizes():
    """导出多个尺寸的ONNX模型"""
    logger.info("=" * 60)
    logger.info("示例4: 导出多个尺寸的ONNX模型")
    logger.info("=" * 60)
    
    exporter = ModelExporter('yolov8n.pt', logger=logger)
    
    # 导出不同尺寸的模型
    sizes = [320, 416, 640]
    for size in sizes:
        onnx_path = exporter.export_onnx(imgsz=size, dynamic=False)
        logger.info(f"✓ 导出 {size}x{size} 模型: {onnx_path}")
    
    logger.info("")


def check_export_statistics():
    """检查导出统计信息"""
    logger.info("=" * 60)
    logger.info("示例5: 检查导出统计信息")
    logger.info("=" * 60)
    
    exporter = ModelExporter('yolov8n.pt', logger=logger)
    
    # 执行多次导出
    exporter.export_onnx(imgsz=640)
    exporter.export_onnx(imgsz=416)
    
    # 获取统计信息
    stats = exporter.get_statistics()
    logger.info(f"✓ 总导出次数: {stats['total_exports']}")
    logger.info(f"✓ 总操作次数: {stats['total_operations']}")
    logger.info("")


def main():
    """主函数"""
    logger.info("\n" + "=" * 60)
    logger.info("ONNX导出示例")
    logger.info("=" * 60 + "\n")
    
    try:
        # 运行所有示例
        export_onnx_basic()
        export_onnx_dynamic()
        export_onnx_fp16()
        export_multiple_sizes()
        check_export_statistics()
        
        logger.info("=" * 60)
        logger.info("✅ 所有示例运行完成!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ 示例运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
