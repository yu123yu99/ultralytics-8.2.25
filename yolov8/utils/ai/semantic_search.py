#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态语义检索引擎 (Semantic Search)
利用 CLIP 模型实现“自然语言找图”功能。
"""

import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path


class SemanticSearchEngine:
    """语义检索核心"""

    def __init__(self, samples_dir: str):
        self.samples_dir = Path(samples_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.preprocess = None
        self.feature_db = {}  # {path: vector}

    def _lazy_load_clip(self):
        """按需加载 CLIP 模型以节省内存"""
        if self.model is None:
            print("🕒 正在加载 CLIP 多模态引擎 (OpenAI/CLIP-ViT)...")
            import clip

            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            print("✅ CLIP 引擎加载完成")

    def index_samples(self):
        """对样本库进行离线索引特征化"""
        self._lazy_load_clip()
        import clip

        valid_exts = (".jpg", ".png", ".jpeg")
        img_list = [f for f in self.samples_dir.iterdir() if f.suffix.lower() in valid_exts]

        print(f"🔎 正在索引 {len(img_list)} 张样本图片...")
        for img_path in img_list:
            if str(img_path) in self.feature_db:
                continue

            image = self.preprocess(Image.open(img_path)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = self.model.encode_image(image)
                feat /= feat.norm(dim=-1, keepdim=True)
                self.feature_db[str(img_path)] = feat.cpu().numpy()

        print("✅ 样本库特征索引构建完成")

    def search(self, query: str, top_k: int = 5):
        """执行语义搜索"""
        self._lazy_load_clip()
        import clip

        if not self.feature_db:
            self.index_samples()

        print(f"📡 语义检索中: '{query}'...")
        text = clip.tokenize([query]).to(self.device)

        with torch.no_grad():
            text_feat = self.model.encode_text(text)
            text_feat /= text_feat.norm(dim=-1, keepdim=True)
            text_feat = text_feat.cpu().numpy()

        # 计算相似度 (Cosine Similarity)
        results = []
        for path, feat in self.feature_db.items():
            similarity = np.dot(text_feat, feat.T)[0][0]
            results.append((path, similarity))

        # 排序
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


def run_semantic_demo(samples_dir, query):
    engine = SemanticSearchEngine(samples_dir)
    return engine.search(query)
