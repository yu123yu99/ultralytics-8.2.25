#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 性能优化模块
包含模型量化、缓存机制和批处理优化
"""

import torch
from typing import Optional, Dict, Any, List
import json
from pathlib import Path
import logging

from yolov8.utils.common.hashing import hash_text

logger = logging.getLogger(__name__)


class ModelQuantizer:
    """模型量化工具"""
    
    @staticmethod
    def load_4bit_model(model_path: str, **kwargs):
        """
        加载 4-bit 量化模型
        
        Args:
            model_path: 模型路径
            **kwargs: 其他参数
            
        Returns:
            量化后的模型
        """
        try:
            from transformers import BitsAndBytesConfig, AutoModel
            
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            logger.info("加载 4-bit 量化模型...")
            model = AutoModel.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                trust_remote_code=True,
                **kwargs
            )
            
            logger.info("✓ 4-bit 量化模型加载成功")
            return model
            
        except ImportError:
            logger.warning("bitsandbytes 未安装，无法使用量化功能")
            logger.info("安装命令: pip install bitsandbytes")
            return None
        except Exception as e:
            logger.error(f"量化模型加载失败: {e}")
            return None
    
    @staticmethod
    def load_8bit_model(model_path: str, **kwargs):
        """
        加载 8-bit 量化模型
        
        Args:
            model_path: 模型路径
            **kwargs: 其他参数
            
        Returns:
            量化后的模型
        """
        try:
            from transformers import BitsAndBytesConfig, AutoModel
            
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )
            
            logger.info("加载 8-bit 量化模型...")
            model = AutoModel.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                trust_remote_code=True,
                **kwargs
            )
            
            logger.info("✓ 8-bit 量化模型加载成功")
            return model
            
        except ImportError:
            logger.warning("bitsandbytes 未安装，无法使用量化功能")
            return None
        except Exception as e:
            logger.error(f"量化模型加载失败: {e}")
            return None


class ResultCache:
    """VLM 结果缓存系统"""
    
    def __init__(self, cache_dir: str = ".cache/vlm", max_size: int = 1000):
        """
        初始化缓存系统
        
        Args:
            cache_dir: 缓存目录
            max_size: 最大缓存数量
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size = max_size
        self.memory_cache: Dict[str, Any] = {}
        
        # 加载缓存索引
        self.index_file = self.cache_dir / "index.json"
        self.index = self._load_index()
    
    def _load_index(self) -> Dict[str, Any]:
        """加载缓存索引"""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"加载缓存索引失败: {e}")
        return {}
    
    def _save_index(self):
        """保存缓存索引"""
        try:
            with open(self.index_file, 'w', encoding='utf-8') as f:
                json.dump(self.index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"保存缓存索引失败: {e}")
    
    def _get_cache_key(self, image_path: str, prompt: str, model: str = "default") -> str:
        """
        生成缓存键
        
        Args:
            image_path: 图像路径
            prompt: 提示词
            model: 模型名称
            
        Returns:
            缓存键
        """
        # 使用图像路径、提示词和模型名称生成唯一键
        content = f"{image_path}:{prompt}:{model}"
        return hash_text(content)
    
    def get(self, image_path: str, prompt: str, model: str = "default") -> Optional[str]:
        """
        获取缓存结果
        
        Args:
            image_path: 图像路径
            prompt: 提示词
            model: 模型名称
            
        Returns:
            缓存的结果，如果不存在返回 None
        """
        cache_key = self._get_cache_key(image_path, prompt, model)
        
        # 先查内存缓存
        if cache_key in self.memory_cache:
            logger.debug(f"内存缓存命中: {cache_key}")
            return self.memory_cache[cache_key]
        
        # 再查磁盘缓存
        if cache_key in self.index:
            cache_file = self.cache_dir / f"{cache_key}.txt"
            if cache_file.exists():
                try:
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        result = f.read()
                    
                    # 加载到内存缓存
                    self.memory_cache[cache_key] = result
                    logger.debug(f"磁盘缓存命中: {cache_key}")
                    return result
                except Exception as e:
                    logger.warning(f"读取缓存文件失败: {e}")
        
        return None
    
    def set(self, image_path: str, prompt: str, result: str, model: str = "default"):
        """
        设置缓存结果
        
        Args:
            image_path: 图像路径
            prompt: 提示词
            result: 分析结果
            model: 模型名称
        """
        cache_key = self._get_cache_key(image_path, prompt, model)
        
        # 保存到内存缓存
        self.memory_cache[cache_key] = result
        
        # 保存到磁盘缓存
        cache_file = self.cache_dir / f"{cache_key}.txt"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write(result)
            
            # 更新索引
            self.index[cache_key] = {
                'image': image_path,
                'prompt': prompt[:50],  # 只保存前50个字符
                'model': model
            }
            
            # 检查缓存大小
            if len(self.index) > self.max_size:
                self._cleanup_old_cache()
            
            self._save_index()
            logger.debug(f"缓存已保存: {cache_key}")
            
        except Exception as e:
            logger.warning(f"保存缓存失败: {e}")
    
    def _cleanup_old_cache(self):
        """清理旧缓存"""
        # 简单的 FIFO 策略，删除最早的缓存
        keys_to_remove = list(self.index.keys())[:len(self.index) - self.max_size]
        
        for key in keys_to_remove:
            cache_file = self.cache_dir / f"{key}.txt"
            if cache_file.exists():
                cache_file.unlink()
            
            del self.index[key]
            if key in self.memory_cache:
                del self.memory_cache[key]
        
        logger.info(f"清理了 {len(keys_to_remove)} 个旧缓存")
    
    def clear(self):
        """清空所有缓存"""
        # 清空内存缓存
        self.memory_cache.clear()
        
        # 清空磁盘缓存
        for cache_file in self.cache_dir.glob("*.txt"):
            cache_file.unlink()
        
        self.index.clear()
        self._save_index()
        
        logger.info("所有缓存已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        return {
            'total_cached': len(self.index),
            'memory_cached': len(self.memory_cache),
            'disk_cached': len(self.index),
            'cache_dir': str(self.cache_dir),
            'max_size': self.max_size
        }


class BatchOptimizer:
    """批处理优化器"""
    
    def __init__(self, batch_size: int = 4, num_workers: int = 2):
        """
        初始化批处理优化器
        
        Args:
            batch_size: 批大小
            num_workers: 工作进程数
        """
        self.batch_size = batch_size
        self.num_workers = num_workers
    
    def process_batch(
        self,
        items: List[Any],
        process_func,
        **kwargs
    ) -> List[Any]:
        """
        批量处理
        
        Args:
            items: 要处理的项目列表
            process_func: 处理函数
            **kwargs: 其他参数
            
        Returns:
            处理结果列表
        """
        from torch.utils.data import DataLoader, Dataset
        
        class SimpleDataset(Dataset):
            def __init__(self, data):
                self.data = data
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                return self.data[idx]
        
        dataset = SimpleDataset(items)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        results = []
        for batch in dataloader:
            batch_results = [process_func(item, **kwargs) for item in batch]
            results.extend(batch_results)
        
        return results


# 使用示例
if __name__ == '__main__':
    # 测试缓存系统
    cache = ResultCache()
    
    # 设置缓存
    cache.set('test.jpg', '描述图片', '这是一张测试图片')
    
    # 获取缓存
    result = cache.get('test.jpg', '描述图片')
    print(f"缓存结果: {result}")
    
    # 获取统计信息
    stats = cache.get_stats()
    print(f"缓存统计: {stats}")
