#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建测试数据
生成测试所需的示例文件
"""
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

FIXTURES_DIR = Path(__file__).parent


def create_test_image(filename: str, width: int = 640, height: int = 480):
    """创建测试图像"""
    image_dir = FIXTURES_DIR / 'images'
    image_dir.mkdir(exist_ok=True)
    
    # 创建随机图像
    img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    image_path = image_dir / filename
    img.save(image_path)
    print(f"创建测试图像: {image_path}")
    return image_path


def create_test_voc_xml(image_name: str, width: int = 640, height: int = 480):
    """创建VOC格式的XML标注文件"""
    annotations_dir = FIXTURES_DIR / 'annotations'
    annotations_dir.mkdir(exist_ok=True)
    
    root = ET.Element('annotation')
    
    # 添加文件夹和文件名
    ET.SubElement(root, 'folder').text = 'images'
    ET.SubElement(root, 'filename').text = image_name
    
    # 添加源信息
    source = ET.SubElement(root, 'source')
    ET.SubElement(source, 'database').text = 'Test Database'
    
    # 添加图像尺寸
    size = ET.SubElement(root, 'size')
    ET.SubElement(size, 'width').text = str(width)
    ET.SubElement(size, 'height').text = str(height)
    ET.SubElement(size, 'depth').text = '3'
    
    # 添加分割信息
    ET.SubElement(root, 'segmented').text = '0'
    
    # 添加示例对象（在图像中心）
    obj = ET.SubElement(root, 'object')
    ET.SubElement(obj, 'name').text = 'person'
    ET.SubElement(obj, 'pose').text = 'Unspecified'
    ET.SubElement(obj, 'truncated').text = '0'
    ET.SubElement(obj, 'difficult').text = '0'
    
    bbox = ET.SubElement(obj, 'bndbox')
    center_x, center_y = width // 2, height // 2
    box_size = min(width, height) // 4
    ET.SubElement(bbox, 'xmin').text = str(center_x - box_size)
    ET.SubElement(bbox, 'ymin').text = str(center_y - box_size)
    ET.SubElement(bbox, 'xmax').text = str(center_x + box_size)
    ET.SubElement(bbox, 'ymax').text = str(center_y + box_size)
    
    # 保存XML
    xml_name = image_name.replace('.jpg', '.xml').replace('.png', '.xml')
    xml_path = annotations_dir / xml_name
    tree = ET.ElementTree(root)
    tree.write(xml_path, encoding='utf-8', xml_declaration=True)
    print(f"创建VOC标注文件: {xml_path}")
    return xml_path


def create_test_yolo_label(image_name: str, width: int = 640, height: int = 480):
    """创建YOLO格式的标注文件"""
    labels_dir = FIXTURES_DIR / 'labels'
    labels_dir.mkdir(exist_ok=True)
    
    # YOLO格式: class_id x_center y_center width height (归一化)
    # 示例：在图像中心的一个对象
    center_x, center_y = width // 2, height // 2
    box_size = min(width, height) // 4
    
    x_center_norm = center_x / width
    y_center_norm = center_y / height
    width_norm = (box_size * 2) / width
    height_norm = (box_size * 2) / height
    
    label_name = image_name.replace('.jpg', '.txt').replace('.png', '.txt')
    label_path = labels_dir / label_name
    
    with open(label_path, 'w') as f:
        f.write(f"0 {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
    
    print(f"创建YOLO标注文件: {label_path}")
    return label_path


def create_test_classes_file():
    """创建类别文件"""
    classes_file = FIXTURES_DIR / 'classes.txt'
    classes = ['person', 'car', 'dog', 'cat', 'bicycle']
    
    with open(classes_file, 'w', encoding='utf-8') as f:
        for cls in classes:
            f.write(f"{cls}\n")
    
    print(f"创建类别文件: {classes_file}")
    return classes_file


def create_all_test_data():
    """创建所有测试数据"""
    print("=" * 60)
    print("创建测试数据")
    print("=" * 60)
    
    # 创建测试图像
    for i in range(5):
        image_name = f"test_image_{i+1}.jpg"
        create_test_image(image_name)
    
    # 创建VOC标注
    for i in range(5):
        image_name = f"test_image_{i+1}.jpg"
        create_test_voc_xml(image_name)
    
    # 创建YOLO标注
    for i in range(5):
        image_name = f"test_image_{i+1}.jpg"
        create_test_yolo_label(image_name)
    
    # 创建类别文件
    create_test_classes_file()
    
    print("=" * 60)
    print("测试数据创建完成！")
    print("=" * 60)
    print(f"测试数据目录: {FIXTURES_DIR}")
    print(f"  - 图像: {FIXTURES_DIR / 'images'}")
    print(f"  - VOC标注: {FIXTURES_DIR / 'annotations'}")
    print(f"  - YOLO标注: {FIXTURES_DIR / 'labels'}")
    print(f"  - 类别文件: {FIXTURES_DIR / 'classes.txt'}")


if __name__ == "__main__":
    create_all_test_data()
