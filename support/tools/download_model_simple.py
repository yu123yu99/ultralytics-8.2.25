#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的 VLM 模型下载脚本（带进度显示）
"""

import sys
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

def download_minicpm_simple():
    """简化的 MiniCPM-V 下载"""
    try:
        logger.info("=" * 60)
        logger.info("开始下载 MiniCPM-V-2 模型")
        logger.info("=" * 60)
        
        from transformers import AutoModel, AutoTokenizer
        
        model_name = "openbmb/MiniCPM-V-2"
        save_dir = "models/minicpm-v-2"
        
        # 创建目录
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"模型: {model_name}")
        logger.info(f"保存到: {save_dir}")
        logger.info("")
        logger.info("注意: 模型约 4-8GB，下载可能需要 10-30 分钟")
        logger.info("下载过程中可能看起来没有反应，请耐心等待...")
        logger.info("")
        
        # 下载模型（这会显示 HuggingFace 的下载进度）
        logger.info("步骤 1/2: 下载模型...")
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype='auto',
            low_cpu_mem_usage=True
        )
        logger.info("✓ 模型下载完成")
        
        # 下载 tokenizer
        logger.info("步骤 2/2: 下载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        logger.info("✓ Tokenizer 下载完成")
        
        # 保存
        logger.info(f"保存模型到 {save_dir}...")
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        
        logger.info("")
        logger.info("=" * 60)
        logger.info("✓ 下载完成！")
        logger.info("=" * 60)
        
        # 显示文件信息
        import os
        files = os.listdir(save_dir)
        logger.info(f"已下载 {len(files)} 个文件")
        
        return True
        
    except KeyboardInterrupt:
        logger.warning("\n下载被用户中断")
        return False
    except Exception as e:
        logger.error(f"\n下载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = download_minicpm_simple()
    sys.exit(0 if success else 1)
