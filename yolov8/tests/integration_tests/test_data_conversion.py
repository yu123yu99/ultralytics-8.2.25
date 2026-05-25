#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据转换集成测试
测试VOC和COCO格式转换功能
"""
import unittest
import os
import sys
import tempfile
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from data.voc_converter import VOCToYOLOConverter
    VOC_CONVERTER_AVAILABLE = True
except ImportError:
    VOC_CONVERTER_AVAILABLE = False


@unittest.skipIf(not VOC_CONVERTER_AVAILABLE, "VOC转换器模块不可用")
class TestVOCToYOLOConverter(unittest.TestCase):
    """VOC到YOLO转换器测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = (Path(self.temp_dir) / 'annotations')
        self.output_dir = (Path(self.temp_dir) / 'labels')
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 创建测试XML文件
        self.create_test_xml()
    
    def tearDown(self):
        """测试后清理"""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def create_test_xml(self):
        """创建测试XML文件"""
        xml_file = (Path(self.input_dir) / 'test.xml')
        
        # 创建简单的VOC格式XML
        root = ET.Element('annotation')
        size = ET.SubElement(root, 'size')
        ET.SubElement(size, 'width').text = '640'
        ET.SubElement(size, 'height').text = '480'
        
        obj = ET.SubElement(root, 'object')
        ET.SubElement(obj, 'name').text = 'person'
        bbox = ET.SubElement(obj, 'bndbox')
        ET.SubElement(bbox, 'xmin').text = '100'
        ET.SubElement(bbox, 'ymin').text = '100'
        ET.SubElement(bbox, 'xmax').text = '200'
        ET.SubElement(bbox, 'ymax').text = '200'
        
        tree = ET.ElementTree(root)
        tree.write(xml_file, encoding='utf-8', xml_declaration=True)
    
    def test_converter_initialization(self):
        """测试转换器初始化"""
        classes = ['person', 'car', 'dog']
        converter = VOCToYOLOConverter(classes)
        self.assertIsNotNone(converter)
        self.assertEqual(converter.classes, classes)
    
    def test_convert_single_file(self):
        """测试转换单个文件"""
        classes = ['person', 'car', 'dog']
        converter = VOCToYOLOConverter(classes)
        
        xml_file = (Path(self.input_dir) / 'test.xml')
        output_file = (Path(self.output_dir) / 'test.txt')
        
        converter.convert(xml_file, output_file)
        
        # 检查输出文件是否存在
        self.assertTrue(os.path.exists(output_file))
        
        # 检查输出文件内容
        with open(output_file, 'r') as f:
            content = f.read().strip()
            self.assertNotEqual(content, '')
            # YOLO格式应该是: class_id x_center y_center width height (归一化)
            parts = content.split()
            self.assertEqual(len(parts), 5)


if __name__ == '__main__':
    unittest.main()
