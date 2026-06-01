"""
COCO格式转换为YOLO格式
将COCO格式的JSON标注文件转换为YOLO格式（TXT）
"""
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional
import argparse
import shutil

# ✅ 统一初始化通用模块
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.common.error_management import error_handler, ErrorHandler

# ✅ 统一初始化（避免重复初始化）
config, logger, path_helper = init_common_modules()


class COCOToYOLOConverter:
    """COCO到YOLO格式转换器"""

    def __init__(self, coco_json_path: str):
        """
        初始化转换器

        Args:
            coco_json_path: COCO格式JSON文件路径
        """
        self.coco_path = coco_json_path
        self.logger = logger
        
        # ✅ 新增：转换统计
        self._total_conversions = 0
        self._total_conversion_time = 0.0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_images_converted = 0
        
        self._load_coco_data()

    def _load_coco_data(self):
        """加载COCO数据"""
        with open(self.coco_path, 'r', encoding='utf-8') as f:
            self.coco_data = json.load(f)

        if not isinstance(self.coco_data, dict):
            raise ValueError("COCO JSON root must be an object")

        # 构建类别映射，坏记录跳过，避免整批转换失败。
        self.categories = []
        seen_cat_ids = set()
        for cat in self._coerce_list(self.coco_data.get('categories', [])):
            if not isinstance(cat, dict):
                self.logger.warning("跳过无效 COCO category: not an object")
                continue
            try:
                cat_id = self._coerce_coco_id(cat.get('id'), "category id")
                name = str(cat.get('name', '')).strip()
                if not name:
                    raise ValueError("category name is empty")
            except ValueError as exc:
                self.logger.warning(f"跳过无效 COCO category: {exc}")
                continue
            if cat_id in seen_cat_ids:
                self.logger.warning(f"跳过重复 COCO category id: {cat_id}")
                continue
            seen_cat_ids.add(cat_id)
            self.categories.append({'id': cat_id, 'name': name})

        self.cat_id_to_name = {cat['id']: cat['name'] for cat in self.categories}
        self.cat_id_to_idx = {cat['id']: idx for idx, cat in enumerate(self.categories)}

        # 构建图像ID到文件名的映射，过滤缺字段、坏尺寸、危险路径。
        self.images = {}
        for img in self._coerce_list(self.coco_data.get('images', [])):
            if not isinstance(img, dict):
                self.logger.warning("跳过无效 COCO image: not an object")
                continue
            try:
                img_id = self._coerce_coco_id(img.get('id'), "image id")
                rel_path = self._safe_coco_relative_path(img.get('file_name'))
                if rel_path is None:
                    raise ValueError("image file_name is empty")
                width = self._coerce_positive_dimension(img.get('width'), "image width")
                height = self._coerce_positive_dimension(img.get('height'), "image height")
            except ValueError as exc:
                self.logger.warning(f"跳过无效 COCO image: {exc}")
                continue
            if img_id in self.images:
                self.logger.warning(f"跳过重复 COCO image id: {img_id}")
                continue
            image_info = dict(img)
            image_info.update(
                {
                    'id': img_id,
                    'file_name': str(rel_path),
                    'width': width,
                    'height': height,
                }
            )
            self.images[img_id] = image_info

        # 构建图像ID到标注的映射，跳过坏 annotation 结构。
        self.annotations = {}
        for ann in self._coerce_list(self.coco_data.get('annotations', [])):
            if not isinstance(ann, dict):
                self.logger.warning("跳过无效 COCO annotation: not an object")
                continue
            try:
                img_id = self._coerce_coco_id(ann.get('image_id'), "annotation image_id")
            except ValueError as exc:
                self.logger.warning(f"跳过无效 COCO annotation: {exc}")
                continue
            if img_id not in self.images:
                self.logger.warning(
                    f"Skip invalid COCO annotation: unknown image_id={img_id}"
                )
                continue
            ann = dict(ann)
            ann['image_id'] = img_id
            if 'category_id' in ann:
                try:
                    ann['category_id'] = self._coerce_coco_id(
                        ann.get('category_id'),
                        "annotation category_id",
                    )
                except ValueError:
                    pass
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append(ann)

    @staticmethod
    def _coerce_list(value: Any) -> List[Any]:
        return value if isinstance(value, list) else []

    @staticmethod
    def _coerce_coco_id(value: Any, field_name: str) -> int:
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be an integer") from exc

    @staticmethod
    def _coerce_positive_dimension(value: Any, field_name: str) -> int:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be numeric") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{field_name} must be positive")
        return int(number)

    @staticmethod
    def _safe_coco_relative_path(file_name: Any) -> Optional[Path]:
        try:
            raw = str(file_name).strip()
        except Exception:
            return None
        if not raw:
            return None
        candidate = Path(raw)
        if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
            return Path(candidate.name) if candidate.name else None
        return candidate

    def get_classes(self) -> List[str]:
        """获取类别列表"""
        return [self.cat_id_to_name[cat_id] for cat_id in sorted(self.cat_id_to_name.keys())]

    def convert_bbox(self, bbox: List[float], img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """
        转换边界框从COCO格式到YOLO格式

        COCO格式: [x_min, y_min, width, height] (绝对坐标)
        YOLO格式: [x_center, y_center, width, height] (归一化坐标)

        Args:
            bbox: COCO格式边界框
            img_width: 图像宽度
            img_height: 图像高度

        Returns:
            YOLO格式边界框 (归一化)
        """
        try:
            bbox_values = list(bbox)
        except TypeError as exc:
            raise ValueError("COCO bbox must be an iterable of four values") from exc

        if len(bbox_values) != 4:
            raise ValueError("COCO bbox must contain exactly four values")

        try:
            x_min, y_min, width, height = [float(value) for value in bbox_values]
            img_width = float(img_width)
            img_height = float(img_height)
        except (TypeError, ValueError) as exc:
            raise ValueError("COCO bbox and image dimensions must be numeric") from exc

        values = [x_min, y_min, width, height, img_width, img_height]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("COCO bbox and image dimensions must be finite")
        if img_width <= 0 or img_height <= 0:
            raise ValueError("image dimensions must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("COCO bbox width and height must be positive")

        # 计算中心点
        x_center = (x_min + width / 2.0) / img_width
        y_center = (y_min + height / 2.0) / img_height

        # 归一化宽高
        width = width / img_width
        height = height / img_height

        # 限制在[0, 1]范围内
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))

        return x_center, y_center, width, height

    def convert_image(self, img_id: int, output_txt_path: str) -> bool:
        """
        转换单张图像的标注

        Args:
            img_id: 图像ID
            output_txt_path: 输出TXT文件路径
        """
        if img_id not in self.images:
            self.logger.warning(f"未找到图像ID {img_id}")
            return False

        if img_id not in self.annotations:
            self.logger.warning(f"图像ID {img_id} 没有标注")
            return False

        image_info = self.images[img_id]
        try:
            img_width = self._coerce_positive_dimension(image_info.get('width'), "image width")
            img_height = self._coerce_positive_dimension(image_info.get('height'), "image height")
        except ValueError as exc:
            self.logger.warning(f"跳过无效 COCO image: image_id={img_id}, error={exc}")
            return False
        annotations = self.annotations[img_id]

        # 转换每个标注
        yolo_annotations = []
        for ann in annotations:
            if not isinstance(ann, dict):
                self.logger.warning(f"跳过无效 COCO annotation: image_id={img_id}")
                continue

            # 跳过无效标注
            if ann.get('iscrowd', 0) == 1:
                continue

            # 跳过非矩形标注
            if 'segmentation' in ann and ann['segmentation']:
                # 如果有分割，仍然可以处理边界框
                pass

            if 'bbox' not in ann:
                continue

            try:
                cat_id = self._coerce_coco_id(ann.get('category_id'), "annotation category_id")
            except ValueError:
                cat_id = ann.get('category_id')
            if cat_id not in self.cat_id_to_idx:
                self.logger.warning(f"未知的类别ID {cat_id}")
                continue

            class_id = self.cat_id_to_idx[cat_id]
            bbox = ann['bbox']

            # 转换边界框
            try:
                x_center, y_center, width, height = self.convert_bbox(bbox, img_width, img_height)
            except ValueError as exc:
                self.logger.warning(f"跳过无效 COCO bbox: image_id={img_id}, error={exc}")
                continue

            yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

        # 写入文件
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_annotations))
        return True

    @error_handler(context="COCO格式转换", exit_on_error=False)
    def convert_all(self, output_dir: str, image_dir: str = None):
        """
        转换所有图像的标注

        Args:
            output_dir: 输出目录
            image_dir: 图像目录（如果提供，则复制图像）
        """
        import time
        conversion_start = time.time()
        self._total_conversions += 1
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 创建图像和标注目录
        labels_dir = output_path / 'labels'
        images_dir = output_path / 'images'

        labels_dir.mkdir(exist_ok=True)
        images_dir.mkdir(exist_ok=True)

        self.logger.info(f"开始转换 {len(self.images)} 张图像的标注...")

        converted_count = 0
        for img_id, image_info in self.images.items():
            # 生成输出文件名
            rel_file = self._safe_coco_relative_path(image_info.get('file_name'))
            if rel_file is None or not rel_file.stem:
                self.logger.warning(f"跳过无效 COCO image file_name: image_id={img_id}")
                continue
            # 转换标注
            txt_path = labels_dir / rel_file.with_suffix(".txt")
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            converted = self.convert_image(img_id, str(txt_path))
            if converted:
                converted_count += 1

            # 复制图像（如果提供了图像目录）
            if image_dir:
                src_image_path = Path(image_dir) / rel_file
                if src_image_path.exists():
                    dst_image_path = images_dir / rel_file
                    dst_image_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_image_path, dst_image_path)

        # ✅ 新增：更新统计
        conversion_time = time.time() - conversion_start
        self._total_conversion_time += conversion_time
        self._total_images_converted += converted_count
        self._successful_conversions += 1
        
        self.logger.info(f"转换完成！共转换 {converted_count} 个标注文件")
        self.logger.info(f"输出目录: {output_dir}")

    def create_data_yaml(self, output_path: str, data_root: str):
        """
        创建YOLO数据配置文件

        Args:
            output_path: 输出YAML文件路径
            data_root: 数据根目录
        """
        yaml_content = f"""# YOLO数据配置文件
# 自动从COCO格式转换

path: {data_root}
train: images/train
val: images/val
test: images/test

names:
"""

        for cat_id in sorted(self.cat_id_to_name.keys()):
            idx = self.cat_id_to_idx[cat_id]
            name = self.cat_id_to_name[cat_id]
            yaml_content += f"  {idx}: {name}\n"

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

        self.logger.info(f"数据配置文件已创建: {output_path}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取COCO转换统计信息（增强版：新增功能）
        
        Returns:
            统计字典
        """
        stats = {
            'total_conversions': self._total_conversions,
            'successful_conversions': self._successful_conversions,
            'failed_conversions': self._failed_conversions,
            'success_rate': self._successful_conversions / self._total_conversions if self._total_conversions > 0 else 0.0,
            'total_images_converted': self._total_images_converted,
            'average_images_per_conversion': self._total_images_converted / self._total_conversions if self._total_conversions > 0 else 0.0,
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
            self.logger.info("COCO转换器退出。")
        return False
    
    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_conversions = 0
        self._successful_conversions = 0
        self._failed_conversions = 0
        self._total_images_converted = 0
        self._total_conversion_time = 0.0
        self.logger.info("COCO转换器统计信息已重置。")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='COCO格式转YOLO格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用命令行参数
  python coco_to_yolo_converter.py --input coco.json --output yolo_output/

  # 使用配置文件（只需修改config.yaml）
  python coco_to_yolo_converter.py --config

注意：--config 参数从 config.yaml 的 data_convert.coco 部分读取配置
        """
    )
    parser.add_argument('--input', type=str, help='输入COCO格式JSON文件')
    parser.add_argument('--output', type=str, help='输出目录')
    parser.add_argument('--images', type=str, help='图像目录（可选，会复制图像）')
    parser.add_argument('--config', action='store_true', help='从config.yaml读取配置')

    args = parser.parse_args()

    # 如果指定了--config，从配置文件读取
    if args.config:
        # ✅ 统一使用common_init获取配置
        from yolov8.utils.common_init import init_common_modules
        config, _, _ = init_common_modules()

        input_json = config.get('data_convert.coco.input_json', default='coco.json')
        output_dir = config.get('data_convert.coco.output_dir', default='yolo_output')
        copy_images = config.get('data_convert.coco.copy_images', default=True)

        logger.info("=" * 60)
        logger.info("COCO转YOLO格式（配置驱动）")
        logger.info("=" * 60)
        logger.info(f"输入JSON文件: {input_json}")
        logger.info(f"输出目录: {output_dir}")
        logger.info(f"复制图像: {copy_images}")
        logger.info("=" * 60)

        # 创建转换器
        converter = COCOToYOLOConverter(input_json)

        # 显示类别信息
        classes = converter.get_classes()
        logger.info(f"\n类别数量: {len(classes)}")
        logger.info(f"类别: {classes}")

        # 转换所有标注
        if copy_images:
            images_dir = config.get('paths.images', default='data/images')
            converter.convert_all(output_dir, images_dir)
        else:
            converter.convert_all(output_dir, None)

        # 创建数据配置文件
        data_yaml_path = Path(output_dir).parent / 'data.yaml'
        converter.create_data_yaml(str(data_yaml_path), output_dir)

        logger.info("\n格式转换完成!")
        return

    # 否则使用命令行参数
    if not args.input or not args.output:
        parser.print_help()
        return

    # 创建转换器
    converter = COCOToYOLOConverter(args.input)

    # 显示类别信息
    classes = converter.get_classes()
    logger.info(f"类别数量: {len(classes)}")
    logger.info(f"类别: {classes}")

    # 转换所有标注
    converter.convert_all(args.output, args.images)

    # 创建数据配置文件
    data_yaml_path = Path(args.output).parent / 'data.yaml'
    converter.create_data_yaml(str(data_yaml_path), args.output)


if __name__ == '__main__':
    main()
