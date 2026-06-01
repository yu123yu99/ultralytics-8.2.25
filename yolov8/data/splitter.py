"""
数据集划分脚本 (优化版)
- 消除重复代码
- 添加详细日志
- 支持进度显示
- 异常处理
- 支持硬链接(节省磁盘空间)
"""
import os
import shutil
import random
import math
from pathlib import Path
from typing import Tuple, List, Dict, Any

# ✅ 统一初始化通用模块
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.common.error_management import error_handler, ErrorHandler

# ✅ 统一初始化（避免重复初始化）
config, logger, path_helper = init_common_modules()


def _positive_int(value: Any, default: int = 1) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return number if number > 0 else default


def _coerce_split_rates(
    train_rate: float,
    val_rate: float,
    test_rate: float,
) -> Tuple[float, float, float]:
    try:
        rates = (float(train_rate), float(val_rate), float(test_rate))
    except (TypeError, ValueError) as exc:
        raise ValueError("split rates must be numeric") from exc
    if not all(math.isfinite(rate) for rate in rates):
        raise ValueError("split rates must be finite")
    if any(rate < 0.0 for rate in rates):
        raise ValueError("split rates must be non-negative")
    total = sum(rates)
    if not abs(total - 1.0) < 1e-6:
        raise ValueError(f"比例总和应为1.0, 当前为: {total}")
    return rates


def _build_stem_map(
    filenames: List[str],
    logger_obj: Any,
    file_kind: str,
) -> Tuple[Dict[str, str], List[str]]:
    stem_map: Dict[str, str] = {}
    duplicate_stems: List[str] = []
    for filename in sorted(filenames):
        stem = os.path.splitext(filename)[0]
        if stem in stem_map:
            duplicate_stems.append(stem)
            if logger_obj:
                logger_obj.warning(
                    f"Duplicate {file_kind} stem ignored: "
                    f"{stem} -> {filename}"
                )
            continue
        stem_map[stem] = filename
    return stem_map, duplicate_stems


class DatasetSplitter:
    """数据集划分器"""

    def __init__(self,
                 file_path: str,
                 label_path: str,
                 output_path: str,
                 use_hardlinks: bool = False):
        """
        初始化

        Args:
            file_path: 图片文件夹路径
            label_path: 标签文件夹路径
            output_path: 输出路径
            use_hardlinks: 是否使用硬链接(节省空间)
        """
        self.file_path = Path(file_path)
        self.label_path = Path(label_path)
        self.output_path = Path(output_path)
        self.use_hardlinks = use_hardlinks
        self.logger = logger

        # 确保输出目录存在
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # ✅ 新增：数据集划分统计
        self._total_splits = 0
        self._total_files_processed = 0
        self._total_split_time = 0.0
        self._successful_splits = 0
        self._failed_splits = 0

    def load_and_match_files(self) -> Tuple[List[Tuple[str, str, str]], List[str], List[str]]:
        """
        加载并匹配图片和标签文件

        Returns:
            (匹配的文件列表, 未匹配的图片, 未匹配的标签)
        """
        self.logger.info(f"正在加载图片: {self.file_path}")
        if not self.file_path.is_dir():
            self.logger.error(f"图片目录不存在或不是目录: {self.file_path}")
            return [], [], []
        images = os.listdir(self.file_path)

        self.logger.info(f"正在加载标签: {self.label_path}")
        if not self.label_path.is_dir():
            self.logger.error(f"标签目录不存在或不是目录: {self.label_path}")
            return [], [], []
        labels = os.listdir(self.label_path)

        # 创建映射
        images_no_ext, duplicate_images = _build_stem_map(
            images,
            self.logger,
            "image",
        )
        labels_no_ext, duplicate_labels = _build_stem_map(
            labels,
            self.logger,
            "label",
        )

        # 匹配文件
        matched_data = [(img, images_no_ext[img], labels_no_ext[img])
                       for img in sorted(images_no_ext) if img in labels_no_ext]

        # 找出未匹配的文件
        unmatched_images = sorted(img for img in images_no_ext if img not in labels_no_ext)
        unmatched_labels = sorted(label for label in labels_no_ext if label not in images_no_ext)


        self.logger.info(f"匹配的图片: {len(matched_data)}")
        if unmatched_images:
            self.logger.warning(f"未匹配的图片: {len(unmatched_images)}")
        if unmatched_labels:
            self.logger.warning(f"未匹配的标签: {len(unmatched_labels)}")

        if duplicate_images:
            self.logger.warning(f"Duplicate image stems: {len(duplicate_images)}")
        if duplicate_labels:
            self.logger.warning(f"Duplicate label stems: {len(duplicate_labels)}")

        return matched_data, unmatched_images, unmatched_labels

    def split_data(self,
                   matched_data: List,
                   train_rate: float,
                   val_rate: float,
                   test_rate: float,
                   random_seed: int = None) -> Tuple[List, List, List]:
        """
        划分数据集

        Args:
            matched_data: 匹配的数据列表
            train_rate: 训练集比例
            val_rate: 验证集比例
            test_rate: 测试集比例
            random_seed: 随机种子

        Returns:
            (训练集, 验证集, 测试集)
        """
        # 验证比例
        train_rate, val_rate, test_rate = _coerce_split_rates(
            train_rate,
            val_rate,
            test_rate,
        )

        # 设置随机种子
        if random_seed is not None:
            random.seed(random_seed)
            self.logger.info(f"使用随机种子: {random_seed}")

        # 打乱数据
        shuffled_data = list(matched_data)
        random.shuffle(shuffled_data)
        total_count = len(shuffled_data)

        # 计算划分点
        train_end = int(train_rate * total_count)
        val_end = train_end + int(val_rate * total_count)

        train_data = shuffled_data[:train_end]
        val_data = shuffled_data[train_end:val_end]
        test_data = shuffled_data[val_end:]

        self.logger.info(f"\n数据集划分完成:")
        self.logger.info(f"  训练集: {len(train_data)} ({train_rate*100:.1f}%)")
        self.logger.info(f"  验证集: {len(val_data)} ({val_rate*100:.1f}%)")
        self.logger.info(f"  测试集: {len(test_data)} ({test_rate*100:.1f}%)")

        return train_data, val_data, test_data

    def copy_split(self, split_data: List, split_name: str):
        """
        复制或链接划分后的数据

        Args:
            split_data: 划分数据列表
            split_name: 划分名称 (train, val, test)
        """
        self.logger.info(f"\n正在处理{split_name}集...")

        # 创建目录
        img_dir = self.output_path / split_name / 'images'
        label_dir = self.output_path / split_name / 'labels'
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        success_count = 0
        error_count = 0

        for i, (img_name, img_file, label_file) in enumerate(split_data):
            try:
                old_img_path = self.file_path / img_file
                old_label_path = self.label_path / label_file
                new_img_path = img_dir / img_file
                new_label_path = label_dir / label_file

                # 复制或链接图片
                if self.use_hardlinks and os.name != 'nt':  # Windows不支持硬链接
                    try:
                        os.link(old_img_path, new_img_path)
                        os.link(old_label_path, new_label_path)
                    except OSError:
                        # 硬链接失败,降级为复制
                        self.logger.debug(f"硬链接失败，使用复制: {img_name}")
                        shutil.copy2(old_img_path, new_img_path)
                        shutil.copy2(old_label_path, new_label_path)
                else:
                    shutil.copy2(old_img_path, new_img_path)
                    shutil.copy2(old_label_path, new_label_path)

                success_count += 1

                # 显示进度（从配置读取间隔）
                # ✅ 统一使用common_init获取配置（延迟导入，避免不必要的初始化）
                try:
                    from yolov8.utils.common_init import init_common_modules
                    config, _, _ = init_common_modules()
                    progress_interval = config.get('data_split.progress_interval', default=None)
                except ImportError as exc:
                    self.logger.debug("data split progress config unavailable: %s", exc, exc_info=True)
                    progress_interval = None
                progress_interval = _positive_int(progress_interval or 1)
                if (i + 1) % progress_interval == 0:
                    self.logger.info(f"  进度: {i + 1}/{len(split_data)}")

            except Exception as e:
                error_count += 1
                self.logger.error(f"  错误: 无法处理 {img_name}: {e}")

        self.logger.info(f"{split_name}集处理完成: 成功 {success_count}, 失败 {error_count}")

    @error_handler(context="数据集划分", exit_on_error=False)
    def split_dataset(self,
                      train_rate: float = 0.8,
                      val_rate: float = 0.1,
                      test_rate: float = 0.1,
                      random_seed: int = None,
                      verbose: bool = True):
        """
        完整的数据集划分流程

        Args:
            train_rate: 训练集比例
            val_rate: 验证集比例
            test_rate: 测试集比例
            random_seed: 随机种子
            verbose: 是否显示详细信息
        """
        import time
        split_start = time.time()
        self._total_splits += 1
        
        if verbose:
            logger.info("="*50)
            logger.info("数据集划分工具")
            logger.info("="*50)
            logger.info(f"图片路径: {self.file_path}")
            logger.info(f"标签路径: {self.label_path}")
            logger.info(f"输出路径: {self.output_path}")
            logger.info(f"使用硬链接: {self.use_hardlinks}")
            logger.info("="*50)

        # 1. 加载并匹配文件
        matched_data, unmatched_images, unmatched_labels = self.load_and_match_files()

        # 打印未匹配文件信息
        if verbose and unmatched_images:
            logger.warning(f"\n未匹配的图片 (前5个):")
            for img in unmatched_images[:5]:
                logger.warning(f"  {img}")

        if verbose and unmatched_labels:
            logger.warning(f"\n未匹配的标签 (前5个):")
            for label in unmatched_labels[:5]:
                logger.warning(f"  {label}")

        # 2. 划分数据集
        train_data, val_data, test_data = self.split_data(
            matched_data, train_rate, val_rate, test_rate, random_seed
        )

        # 3. 复制文件
        self.copy_split(train_data, 'train')
        self.copy_split(val_data, 'val')
        if test_data:
            self.copy_split(test_data, 'test')

        # ✅ 新增：更新统计
        split_time = time.time() - split_start
        self._total_split_time += split_time
        total_files = len(train_data) + len(val_data) + len(test_data)
        self._total_files_processed += total_files
        self._successful_splits += 1
        
        if verbose:
            logger.info("\n" + "="*50)
            logger.info("数据集划分完成!")
            logger.info("="*50)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据集划分统计信息（增强版：新增功能）
        
        Returns:
            统计字典
        """
        stats = {
            'total_splits': self._total_splits,
            'successful_splits': self._successful_splits,
            'failed_splits': self._failed_splits,
            'success_rate': self._successful_splits / self._total_splits if self._total_splits > 0 else 0.0,
            'total_files_processed': self._total_files_processed,
            'total_split_time': self._total_split_time,
            'average_split_time': self._total_split_time / self._total_splits if self._total_splits > 0 else 0.0,
            'average_files_per_split': self._total_files_processed / self._total_splits if self._total_splits > 0 else 0.0
        }
        return stats
    
    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("数据集划分器退出。")
        return False
    
    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_splits = 0
        self._total_files_processed = 0
        self._total_split_time = 0.0
        self._successful_splits = 0
        self._failed_splits = 0
        self.logger.info("数据集划分统计信息已重置。")


def split_data(file_path: str,
               label_path: str,
               new_file_path: str,
               train_rate: float = 0.8,
               val_rate: float = 0.1,
               test_rate: float = 0.1,
               random_seed: int = None,
               use_hardlinks: bool = False):
    """
    便捷函数: 数据集划分

    Args:
        file_path: 图片文件夹路径
        label_path: 标签文件夹路径
        new_file_path: 输出路径
        train_rate: 训练集比例
        val_rate: 验证集比例
        test_rate: 测试集比例
        random_seed: 随机种子
        use_hardlinks: 是否使用硬链接
    """
    splitter = DatasetSplitter(
        file_path=file_path,
        label_path=label_path,
        output_path=new_file_path,
        use_hardlinks=use_hardlinks
    )

    splitter.split_dataset(
        train_rate=train_rate,
        val_rate=val_rate,
        test_rate=test_rate,
        random_seed=random_seed
    )



if __name__ == '__main__':
    # 从配置文件读取所有参数
    # ✅ 统一使用common_init获取配置
    from yolov8.utils.common_init import init_common_modules
    config, _, _ = init_common_modules()

    # 读取数据集划分配置
    file_path = config.get('data_split.images_dir', default=None) or str(path_helper.get_images_dir(create=False))
    label_path = config.get('data_split.labels_dir', default=None) or str(path_helper.get_labels_dir(create=False))
    new_file_path = config.get('data_split.output_dir', default=None) or str(path_helper.get_data_root(create=True))
    train_rate = config.get('data_split.train_rate', default=None)
    val_rate = config.get('data_split.val_rate', default=None)
    test_rate = config.get('data_split.test_rate', default=None)
    random_seed = config.get('data_split.random_seed', default=None)
    use_hardlinks = config.get('data_split.use_hardlinks', default=None)

    logger.info("=" * 60)
    logger.info("数据集划分工具（配置驱动）")
    logger.info("=" * 60)
    logger.info(f"图片目录: {file_path}")
    logger.info(f"标签目录: {label_path}")
    logger.info(f"输出目录: {new_file_path}")
    logger.info(f"训练/验证/测试比例: {train_rate}/{val_rate}/{test_rate}")
    logger.info(f"随机种子: {random_seed}")
    logger.info(f"使用硬链接: {use_hardlinks}")
    logger.info("=" * 60)

    # 执行划分
    split_data(
        file_path=file_path,
        label_path=label_path,
        new_file_path=new_file_path,
        train_rate=train_rate,
        val_rate=val_rate,
        test_rate=test_rate,
        random_seed=random_seed,
        use_hardlinks=use_hardlinks
    )
