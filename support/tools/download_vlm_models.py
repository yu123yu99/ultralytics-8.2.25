#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 模型下载脚本
用于下载 MiniCPM-V 和其他 VLM 模型
"""

import os
import sys
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def download_minicpm_v(model_dir="models/minicpm-v-2"):
    """
    下载 MiniCPM-V 模型
    
    Args:
        model_dir: 模型保存目录
    """
    try:
        from transformers import AutoModel, AutoTokenizer
        
        model_name = "openbmb/MiniCPM-V-2"
        logger.info(f"开始下载模型: {model_name}")
        logger.info(f"保存路径: {model_dir}")
        
        # 创建目录
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        
        # 下载模型
        logger.info("正在下载模型（这可能需要几分钟到几十分钟）...")
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype='auto'
        )
        
        # 下载 tokenizer
        logger.info("正在下载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        # 保存到本地
        logger.info(f"保存模型到: {model_dir}")
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        
        logger.info("✓ MiniCPM-V 模型下载完成！")
        return True
        
    except Exception as e:
        logger.error(f"下载失败: {e}")
        logger.error("请检查网络连接和磁盘空间")
        return False


def verify_model(model_dir="models/minicpm-v-2"):
    """
    验证模型是否正确下载
    
    Args:
        model_dir: 模型目录
    """
    try:
        from transformers import AutoModel, AutoTokenizer
        
        logger.info(f"验证模型: {model_dir}")
        
        # 尝试加载模型
        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype='auto'
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=True
        )
        
        logger.info("✓ 模型验证成功！")
        logger.info(f"模型类型: {type(model).__name__}")
        logger.info(f"Tokenizer 类型: {type(tokenizer).__name__}")
        
        return True
        
    except Exception as e:
        logger.error(f"模型验证失败: {e}")
        return False


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='下载 VLM 模型')
    parser.add_argument(
        '--model',
        type=str,
        default='minicpm',
        choices=['minicpm', 'llava'],
        help='要下载的模型'
    )
    parser.add_argument(
        '--model-dir',
        type=str,
        default='models/minicpm-v-2',
        help='模型保存目录'
    )
    parser.add_argument(
        '--verify-only',
        action='store_true',
        help='仅验证已下载的模型'
    )
    
    args = parser.parse_args()
    
    if args.verify_only:
        # 仅验证
        success = verify_model(args.model_dir)
    else:
        # 下载模型
        if args.model == 'minicpm':
            success = download_minicpm_v(args.model_dir)
            
            if success:
                # 验证下载的模型
                verify_model(args.model_dir)
        else:
            logger.error(f"暂不支持下载 {args.model} 模型")
            logger.info("请手动下载 LLaVA 模型")
            success = False
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
