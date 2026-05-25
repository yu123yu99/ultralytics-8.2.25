#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 使用示例集合
展示如何使用 VLM 进行图像分析和报告生成
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from yolov8.vlm.vlm_manager import VLMManager
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def example_1_basic_analysis():
    """示例 1: 基础图像分析"""
    logger.info("=" * 60)
    logger.info("示例 1: 基础图像分析")
    logger.info("=" * 60)
    
    # 创建 VLM 管理器
    vlm = VLMManager(
        backend='minicpm',
        model_path='models/minicpm-v-2'
    )
    
    # 分析图像
    result = vlm.analyze(
        image_path='test_images/sample.jpg',
        prompt='请详细描述这张图片中的内容'
    )
    
    logger.info(f"分析结果:\n{result}")
    return result


def example_2_detection_report():
    """示例 2: 生成检测报告"""
    logger.info("\n" + "=" * 60)
    logger.info("示例 2: 生成检测报告")
    logger.info("=" * 60)
    
    vlm = VLMManager(backend='minicpm', model_path='models/minicpm-v-2')
    
    # 生成报告
    report = vlm.generate_report(
        images=['result1.jpg', 'result2.jpg'],
        context={
            'detected_objects': ['person', 'car', 'bicycle'],
            'confidence': [0.95, 0.88, 0.76],
            'timestamp': '2026-01-24 19:30:00'
        }
    )
    
    logger.info(f"生成的报告:\n{report}")
    return report


def example_3_yolo_vlm_integration():
    """示例 3: YOLO 检测 + VLM 分析"""
    logger.info("\n" + "=" * 60)
    logger.info("示例 3: YOLO 检测 + VLM 分析")
    logger.info("=" * 60)
    
    # 模拟 YOLO 检测结果
    yolo_results = {
        'image': 'test.jpg',
        'detections': [
            {'class': 'person', 'confidence': 0.95, 'bbox': [100, 100, 200, 300]},
            {'class': 'car', 'confidence': 0.88, 'bbox': [300, 150, 500, 400]}
        ]
    }
    
    # 使用 VLM 分析检测结果
    vlm = VLMManager(backend='minicpm', model_path='models/minicpm-v-2')
    
    prompt = f"""
    这张图片中检测到了以下对象：
    {', '.join([d['class'] for d in yolo_results['detections']])}
    
    请分析：
    1. 这些对象之间的关系
    2. 可能的场景和情况
    3. 潜在的安全问题或注意事项
    """
    
    analysis = vlm.analyze(yolo_results['image'], prompt)
    
    logger.info(f"综合分析:\n{analysis}")
    return analysis


def example_4_batch_analysis():
    """示例 4: 批量图像分析"""
    logger.info("\n" + "=" * 60)
    logger.info("示例 4: 批量图像分析")
    logger.info("=" * 60)
    
    vlm = VLMManager(backend='minicpm', model_path='models/minicpm-v-2')
    
    images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
    prompts = [
        '描述图片中的主要对象',
        '分析图片中的场景',
        '识别图片中的异常情况'
    ]
    
    results = []
    for img, prompt in zip(images, prompts):
        logger.info(f"分析: {img}")
        result = vlm.analyze(img, prompt)
        results.append(result)
    
    logger.info(f"批量分析完成，共 {len(results)} 张图片")
    return results


def example_5_custom_prompt():
    """示例 5: 自定义提示词"""
    logger.info("\n" + "=" * 60)
    logger.info("示例 5: 自定义提示词")
    logger.info("=" * 60)
    
    vlm = VLMManager(backend='minicpm', model_path='models/minicpm-v-2')
    
    # 自定义提示词模板
    custom_prompts = {
        'safety': '从安全角度分析这张图片，指出潜在的危险因素',
        'quality': '评估图片质量，包括清晰度、光照、构图等',
        'anomaly': '检测图片中的异常情况或不寻常的地方'
    }
    
    image = 'test.jpg'
    results = {}
    
    for task, prompt in custom_prompts.items():
        logger.info(f"任务: {task}")
        result = vlm.analyze(image, prompt)
        results[task] = result
    
    return results


def main():
    """主函数 - 运行所有示例"""
    logger.info("VLM 使用示例集合")
    logger.info("=" * 60)
    
    examples = [
        ("基础图像分析", example_1_basic_analysis),
        ("生成检测报告", example_2_detection_report),
        ("YOLO+VLM 集成", example_3_yolo_vlm_integration),
        ("批量图像分析", example_4_batch_analysis),
        ("自定义提示词", example_5_custom_prompt)
    ]
    
    for name, func in examples:
        try:
            logger.info(f"\n运行示例: {name}")
            func()
            logger.info(f"✓ {name} 完成")
        except Exception as e:
            logger.error(f"✗ {name} 失败: {e}")
    
    logger.info("\n" + "=" * 60)
    logger.info("所有示例运行完成")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
