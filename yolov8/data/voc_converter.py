"""
VOC格式转换为YOLO格式
将VOC格式的标注文件（XML）转换为YOLO格式（TXT）
"""
import xml.etree.ElementTree as ET
import math
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any
import argparse

# ✅ 统一初始化通用模块
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.common.error_management import error_handler, ErrorHandler

# ✅ 统一初始化（避免重复初始化）
config, logger, path_helper = init_common_modules()


def _normalize_class_names(classes: Any) -> List[str]:
    if not isinstance(classes, (list, tuple)):
        raise ValueError("classes must be a non-empty list")

    normalized: List[str] = []
    seen = set()
    for name in classes:
        class_name = str(name).strip()
        if not class_name or class_name in seen:
            continue
        seen.add(class_name)
        normalized.append(class_name)

    if not normalized:
        raise ValueError("classes must contain at least one valid class name")
    return normalized


class VOCToYOLOConverter:
    """VOC到YOLO格式转换器"""

    def __init__(self, classes: List[str]):
        """
        初始化转换器

        Args:
            classes: 类别名称列表
        """
        self.classes = _normalize_class_names(classes)
        self.class_to_id = {
            cls_name: idx
            for idx, cls_name in enumerate(self.classes)
        }
        self.logger = logger
        
        # ✅ 新增：转换统计
        self._total_conversions = 0
        self._total_conversion_time = 0.0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_files_converted = 0

    def parse_xml(self, xml_path: str) -> Tuple[Tuple[int, int], List[Tuple[int, float, float, float, float]]]:
        """
        解析VOC格式的XML文件

        Args:
            xml_path: XML文件路径

        Returns:
            (图像尺寸, 标注列表) 其中标注列表格式为: [(class_id, x_center, y_center, width, height), ...]
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # 获取图像尺寸
        size = root.find('size')
        if size is None or size.find('width') is None or size.find('height') is None:
            raise ValueError(f"VOC XML missing image size: {xml_path}")
        try:
            img_width = int(float(size.find('width').text))
            img_height = int(float(size.find('height').text))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"VOC XML has invalid image size: {xml_path}") from exc
        if img_width <= 0 or img_height <= 0:
            raise ValueError(f"VOC XML image size must be positive: {xml_path}")

        # 解析所有目标
        annotations = []
        for obj in root.findall('object'):
            # 获取类别
            name_node = obj.find('name')
            class_name = name_node.text.strip() if name_node is not None and name_node.text else ""
            if not class_name:
                self.logger.warning(f"跳过缺失类别名的VOC目标: {xml_path}")
                continue

            if class_name not in self.class_to_id:
                self.logger.warning(f"未知类别 '{class_name}' 在文件 {xml_path} 中")
                continue

            class_id = self.class_to_id[class_name]

            # 获取边界框
            bbox = obj.find('bndbox')
            if bbox is None:
                self.logger.warning(f"跳过缺失bndbox的VOC目标: {xml_path}")
                continue
            try:
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
            except (AttributeError, TypeError, ValueError) as exc:
                self.logger.warning(f"跳过无效VOC bndbox: {xml_path}, error={exc}")
                continue
            if not all(math.isfinite(value) for value in [xmin, ymin, xmax, ymax]):
                self.logger.warning(f"跳过非有限VOC bndbox: {xml_path}")
                continue
            xmin, xmax = sorted((xmin, xmax))
            ymin, ymax = sorted((ymin, ymax))
            xmin = max(0.0, min(xmin, float(img_width)))
            xmax = max(0.0, min(xmax, float(img_width)))
            ymin = max(0.0, min(ymin, float(img_height)))
            ymax = max(0.0, min(ymax, float(img_height)))
            if xmax <= xmin or ymax <= ymin:
                self.logger.warning(f"跳过退化VOC bndbox: {xml_path}")
                continue

            # 转换为YOLO格式（归一化坐标）
            x_center = (xmin + xmax) / 2.0 / img_width
            y_center = (ymin + ymax) / 2.0 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height

            annotations.append((class_id, x_center, y_center, width, height))

        return (img_width, img_height), annotations

    def convert(self, xml_path: str, output_txt_path: str):
        """
        转换单个XML文件为YOLO格式

        Args:
            xml_path: 输入XML文件路径
            output_txt_path: 输出TXT文件路径
        """
        _, annotations = self.parse_xml(xml_path)

        # 写入YOLO格式文件
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            for class_id, x_center, y_center, width, height in annotations:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    def convert_dir(self, xml_dir: str, output_dir: str):
        """
        转换目录中的所有XML文件

        Args:
            xml_dir: 输入XML目录
            output_dir: 输出TXT目录
        """
        import time
        conversion_start = time.time()
        self._total_conversions += 1
        
        xml_path = Path(xml_dir)
        output_path = Path(output_dir)

        # 创建输出目录
        output_path.mkdir(parents=True, exist_ok=True)

        if not xml_path.exists() or not xml_path.is_dir():
            self.logger.error(f"VOC XML目录不存在或不是目录: {xml_dir}")
            self._failed_conversions += 1
            return

        # 获取所有XML文件
        xml_files = list(xml_path.glob('*.xml'))

        if not xml_files:
            self.logger.warning(f"在目录 {xml_dir} 中未找到XML文件")
            self._failed_conversions += 1
            return

        self.logger.info(f"找到 {len(xml_files)} 个XML文件")

        # 转换每个文件
        converted_count = 0
        failed_before = self._failed_conversions
        for xml_file in xml_files:
            try:
                txt_file = output_path / f"{xml_file.stem}.txt"
                self.convert(str(xml_file), str(txt_file))
                converted_count += 1
            except Exception as e:
                self.logger.error(f"转换文件失败 {xml_file}: {e}")
                self._failed_conversions += 1
        
        # ✅ 新增：更新统计
        conversion_time = time.time() - conversion_start
        self._total_conversion_time += conversion_time
        self._total_files_converted += converted_count
        if converted_count > 0:
            self._successful_conversions += 1
        elif self._failed_conversions == failed_before:
            self._failed_conversions += 1

        self.logger.info(f"转换完成！输出目录: {output_dir}")

    def create_classes_txt(self, output_path: str):
        """
        创建classes.txt文件

        Args:
            output_path: 输出文件路径
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            for cls in self.classes:
                f.write(f"{cls}\n")

        self.logger.info(f"类别文件已创建: {output_path}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取VOC转换统计信息（增强版：新增功能）
        
        Returns:
            统计字典
        """
        stats = {
            'total_conversions': self._total_conversions,
            'successful_conversions': self._successful_conversions,
            'failed_conversions': self._failed_conversions,
            'success_rate': self._successful_conversions / self._total_conversions if self._total_conversions > 0 else 0.0,
            'total_files_converted': self._total_files_converted,
            'average_files_per_conversion': self._total_files_converted / self._total_conversions if self._total_conversions > 0 else 0.0,
            'total_conversion_time': self._total_conversion_time,
            'average_conversion_time': self._total_conversion_time / self._total_conversions if self._total_conversions > 0 else 0.0
        }
        return stats
    
    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("VOC转换器退出。")
        return False
    
    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_conversions = 0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_files_converted = 0
        self._total_conversion_time = 0.0
        self.logger.info("VOC转换器统计信息已重置。")


def load_classes_from_yaml(yaml_path: str) -> List[str]:
    """
    从YAML配置文件加载类别

    Args:
        yaml_path: YAML文件路径

    Returns:
        类别列表
    """
    import yaml

    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or 'names' not in data:
        raise ValueError("YAML文件中未找到 'names' 字段")

    names = data['names']
    if isinstance(names, dict):
        names = [
            name for _, name in sorted(names.items(), key=lambda item: int(item[0]))
        ]
    if not isinstance(names, list):
        raise ValueError("YAML文件中的 'names' 必须是列表或字典")

    return _normalize_class_names(names)


def load_classes_from_txt(txt_path: str) -> List[str]:
    """
    从TXT文件加载类别

    Args:
        txt_path: TXT文件路径

    Returns:
        类别列表
    """
    with open(txt_path, 'r', encoding='utf-8') as f:
        classes = [
            line.strip()
            for line in f
            if line.strip() and not line.lstrip().startswith("#")
        ]

    return _normalize_class_names(classes)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='VOC格式转YOLO格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用命令行参数
  python voc_yolo.py --input Annotations/ --output labels/ --classes classes.txt

  # 使用配置文件（只需修改config.yaml）
  python voc_yolo.py --config

注意：--config 参数从 config.yaml 的 data_convert.voc 部分读取配置
        """
    )
    parser.add_argument('--input', type=str, help='输入XML文件或目录')
    parser.add_argument('--output', type=str, help='输出TXT文件或目录')
    parser.add_argument('--classes', type=str, help='类别文件或YAML配置文件')
    parser.add_argument('--config', action='store_true', help='从config.yaml读取配置')

    args = parser.parse_args()

    # 如果指定了--config，从配置文件读取
    if args.config:
        # ✅ 统一使用common_init获取配置
        from yolov8.utils.common_init import init_common_modules
        config, _, _ = init_common_modules()

        input_dir = config.get('data_convert.voc.input_dir', default='Annotations')
        output_dir = config.get('data_convert.voc.output_dir', default='labels')
        classes_file = config.get('data_convert.voc.classes_file', default=None)

        logger.info("=" * 60)
        logger.info("VOC转YOLO格式（配置驱动）")
        logger.info("=" * 60)
        logger.info(f"输入目录: {input_dir}")
        logger.info(f"输出目录: {output_dir}")
        logger.info(f"类别文件: {classes_file if classes_file else '使用配置文件中的默认类别'}")
        logger.info("=" * 60)

        # 加载类别
        if classes_file:
            if classes_file.endswith('.yaml'):
                classes = load_classes_from_yaml(classes_file)
            elif classes_file.endswith('.txt'):
                classes = load_classes_from_txt(classes_file)
            else:
                logger.error("类别文件必须是 .yaml 或 .txt 格式")
                return
        else:
            # 从配置文件读取默认类别
            classes = config.get('data_convert.voc.default_classes', default=['person', 'car', 'dog', 'cat'])
            logger.info(f"使用默认类别: {classes}")

        # 创建转换器
        converter = VOCToYOLOConverter(classes)

        # 创建classes.txt
        classes_txt_path = Path(output_dir).parent / 'classes.txt'
        converter.create_classes_txt(str(classes_txt_path))

        # 判断输入是文件还是目录
        if os.path.isfile(input_dir):
            converter.convert(input_dir, output_dir)
        elif os.path.isdir(input_dir):
            converter.convert_dir(input_dir, output_dir)
        else:
            logger.error(f"输入路径不存在 {input_dir}")

        logger.info("\n格式转换完成!")
        return

    # 否则使用命令行参数
    if not args.input or not args.output:
        parser.print_help()
        return

    # 加载类别
    if args.classes:
        if args.classes.endswith('.yaml'):
            classes = load_classes_from_yaml(args.classes)
        elif args.classes.endswith('.txt'):
            classes = load_classes_from_txt(args.classes)
        else:
            logger.error("类别文件必须是 .yaml 或 .txt 格式")
            return
    else:
        # 从配置文件读取默认类别
        # ✅ 统一使用common_init获取配置
        from yolov8.utils.common_init import init_common_modules
        config, _, _ = init_common_modules()
        classes = config.get('data_convert.voc.default_classes', default=['person', 'car', 'dog', 'cat'])
        logger.info(f"使用默认类别: {classes}")

    # 创建转换器
    converter = VOCToYOLOConverter(classes)

    # 创建classes.txt
    if os.path.isdir(args.output):
        classes_txt_path = Path(args.output).parent / 'classes.txt'
        converter.create_classes_txt(str(classes_txt_path))

    # 判断输入是文件还是目录
    if os.path.isfile(args.input):
        converter.convert(args.input, args.output)
    elif os.path.isdir(args.input):
        converter.convert_dir(args.input, args.output)
    else:
        logger.error(f"输入路径不存在 {args.input}")


if __name__ == '__main__':
    main()
