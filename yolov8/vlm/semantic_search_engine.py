#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态语义向量检索引擎 (Semantic Search Engine)

功能：
  - 利用 CLIP 模型将图像帧/视频截图转化为 512 维语义向量
  - 使用 FAISS 建立持久化"可视记忆"索引库（支持保存/加载）
  - 支持自然语言文字查询：输入"戴安全帽的工人在二楼"→返回最相关历史帧
  - 支持图像查询：输入一张参考图→找出相似历史帧

依赖：
  - faiss-cpu  (pip install faiss-cpu) 或 faiss-gpu
  - transformers (pip install transformers) + PIL
  - 首次运行自动下载 openai/clip-vit-base-patch32 (~350MB)

所有路径和配置均从 ConfigManager / config.yaml 读取，严禁硬编码。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from yolov8.utils.inference_config import build_inference_params

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 懒加载 CLIP 与 FAISS（避免启动时阻塞）
# ---------------------------------------------------------------------------

def _load_clip(model_name: str = "openai/clip-vit-base-patch32"):
    """懒加载 CLIP 模型与处理器，失败时抛出带清晰指引的 ImportError。"""
    try:
        from transformers import CLIPModel, CLIPProcessor
        processor = CLIPProcessor.from_pretrained(model_name)
        model = CLIPModel.from_pretrained(model_name)
        model.eval()
        return model, processor
    except ImportError as exc:
        raise ImportError(
            "请先安装 transformers: pip install transformers Pillow\n"
            "若网络受限，请在联网机器下载后拷贝模型至本地并修改 config.yaml 中的 vlm.clip_model_name。"
        ) from exc


def _load_faiss():
    """懒加载 FAISS，失败时给出安装指引。"""
    try:
        import faiss
        return faiss
    except ImportError as exc:
        raise ImportError(
            "请先安装 faiss: pip install faiss-cpu\n"
            "有 NVIDIA GPU 时推荐: pip install faiss-gpu"
        ) from exc


# ---------------------------------------------------------------------------
# 索引条目数据结构
# ---------------------------------------------------------------------------

class IndexEntry:
    """向量索引中一条记录的完整元信息。"""

    __slots__ = ("entry_id", "image_id", "logic_description", "source_path", "timestamp")

    def __init__(
        self,
        entry_id: int,
        image_id: str,
        logic_description: str,
        source_path: str = "",
        timestamp: Optional[float] = None,
    ) -> None:
        self.entry_id = entry_id
        self.image_id = image_id
        self.logic_description = logic_description
        self.source_path = source_path
        self.timestamp = timestamp or time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "image_id": self.image_id,
            "logic_description": self.logic_description,
            "source_path": self.source_path,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IndexEntry":
        return cls(
            entry_id=d["entry_id"],
            image_id=d["image_id"],
            logic_description=d.get("logic_description", ""),
            source_path=d.get("source_path", ""),
            timestamp=d.get("timestamp"),
        )


# ---------------------------------------------------------------------------
# 核心引擎
# ---------------------------------------------------------------------------

class SemanticSearchEngine:
    """
    多模态语义向量检索引擎（CLIP + FAISS）。

    典型使用场景：
      1. 监控摄像头回溯检索："找出过去 7 天所有未戴安全帽的工人"
      2. 历史推理结果语义聚类："把所有含摩托车的帧归一类"
      3. 以图搜图："找与这张参考截图最相似的历史帧"

    示例::

        engine = SemanticSearchEngine(index_dir=".cache/semantic_index")
        engine.index_event(image_id="frame_001", image_path="frames/001.jpg",
                           logic_chains=["行人", "未戴安全帽", "二楼区域"])
        results = engine.search_by_query("没有佩戴安全帽的人", top_k=5)
    """

    # FAISS 索引文件名
    _FAISS_FILE = "vectors.faiss"
    _META_FILE = "metadata.json"
    _DIM = 512  # CLIP ViT-B/32 输出维度

    def __init__(
        self,
        index_dir: str = ".cache/semantic_index",
        clip_model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cpu",
        cfg: Optional[Any] = None,
    ) -> None:
        # 优先从配置读取
        if cfg is not None:
            try:
                index_dir = cfg.get("vlm.semantic_index_dir", index_dir)
                clip_model_name = cfg.get("vlm.clip_model_name", clip_model_name)
                device = build_inference_params(cfg)["device"]
                if device == "auto":
                    device = self._auto_device()
            except Exception as exc:
                logger.warning("Failed to load semantic-search configuration; using supplied defaults: %s", exc)

        self._index_dir = Path(index_dir)
        self._index_dir.mkdir(parents=True, exist_ok=True)
        self._clip_model_name = clip_model_name
        self._device = device

        # 懒加载，首次调用时初始化
        self._clip_model = None
        self._clip_processor = None
        self._faiss = None
        self._faiss_index = None

        # 元信息存储（向量 ID → IndexEntry）
        self._meta: Dict[int, IndexEntry] = {}
        self._next_id: int = 0

        # 尝试加载已有索引
        self._try_load()

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def index_event(
        self,
        image_id: str,
        logic_chains: Optional[List[str]] = None,
        image_path: Optional[str] = None,
        image_array: Optional[np.ndarray] = None,
        source_path: str = "",
    ) -> int:
        """
        将一个视觉事件编码为向量并存入索引。

        Args:
            image_id:     唯一标识符（如帧号、文件名）
            logic_chains: 该帧的逻辑描述标签（如 ["行人", "未戴安全帽"]）
            image_path:   图片文件路径（与 image_array 二选一）
            image_array:  BGR numpy 数组（与 image_path 二选一）
            source_path:  原始来源路径（供检索结果回溯用）

        Returns:
            索引内部 ID
        """
        vector = self._encode_image(image_path=image_path, image_array=image_array)
        if vector is None:
            logger.warning(f"[SemanticSearch] 图像编码失败，跳过: {image_id}")
            return -1

        entry_id = self._next_id
        self._next_id += 1

        # 写入 FAISS
        idx = self._get_faiss_index()
        idx.add(vector.reshape(1, -1).astype(np.float32))

        # 写入元信息
        self._meta[entry_id] = IndexEntry(
            entry_id=entry_id,
            image_id=image_id,
            logic_description=" | ".join(logic_chains or []),
            source_path=source_path,
        )

        # 异步持久化（每 50 条批量存一次）
        if entry_id % 50 == 0:
            self.save()

        return entry_id

    def rebuild_index_from_dir(
        self,
        images_dir: str,
        label_fn: Optional[Any] = None,
    ) -> int:
        """
        批量索引一个目录下的所有图片。

        Args:
            images_dir: 图片目录路径
            label_fn:   可选的回调函数 fn(image_path) -> List[str]，为每张图生成描述标签

        Returns:
            成功索引的数量
        """
        images_dir = Path(images_dir)
        if not images_dir.exists() or not images_dir.is_dir():
            logger.warning("[SemanticSearch] Image directory is missing or not a directory: %s", images_dir)
            return 0
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts])

        success = 0
        for img_path in image_files:
            tags = label_fn(str(img_path)) if label_fn else [img_path.stem]
            entry_id = self.index_event(
                image_id=img_path.stem,
                image_path=str(img_path),
                logic_chains=tags,
                source_path=str(img_path),
            )
            if entry_id >= 0:
                success += 1

        self.save()
        logger.info(f"[SemanticSearch] 批量索引完成: {success}/{len(image_files)} 张")
        return success

    def search_by_query(
        self,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        基于自然语言文字执行语义检索。

        Args:
            query_text:      用户输入的自然语言查询（如"在工地上不戴安全帽的工人"）
            top_k:           返回最相关的 K 条结果
            score_threshold: 余弦相似度最低阈值（0~1），低于此值的过滤

        Returns:
            结果列表，每条含 id / image_id / score / logic_description / source_path / timestamp
        """
        if top_k <= 0:
            return []
        if len(self._meta) == 0:
            return []

        query_vector = self._encode_text(query_text)
        if query_vector is None:
            return []

        return self._search_by_vector(query_vector, top_k=top_k, score_threshold=score_threshold)

    def search_by_image(
        self,
        image_path: Optional[str] = None,
        image_array: Optional[np.ndarray] = None,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        以图搜图：输入一张参考图，返回索引库中最相似的历史帧。
        """
        if top_k <= 0:
            return []
        if len(self._meta) == 0:
            return []

        query_vector = self._encode_image(image_path=image_path, image_array=image_array)
        if query_vector is None:
            return []

        return self._search_by_vector(query_vector, top_k=top_k, score_threshold=score_threshold)

    def save(self) -> None:
        """将 FAISS 索引和元信息持久化到磁盘。"""
        faiss = self._get_faiss()
        try:
            faiss.write_index(self._faiss_index, str(self._index_dir / self._FAISS_FILE))
            meta_list = [e.to_dict() for e in self._meta.values()]
            with open(self._index_dir / self._META_FILE, "w", encoding="utf-8") as f:
                json.dump({"entries": meta_list, "next_id": self._next_id}, f, ensure_ascii=False, indent=2)
            logger.debug(f"[SemanticSearch] 索引已持久化: {len(self._meta)} 条记录")
        except Exception as exc:
            logger.error(f"[SemanticSearch] 保存索引失败: {exc}")

    def get_index_stats(self) -> Dict[str, Any]:
        """返回当前索引库的规模统计信息。"""
        return {
            "indexed_frames": len(self._meta),
            "index_dim": self._DIM,
            "index_dir": str(self._index_dir),
            "faiss_available": self._faiss is not None,
            "clip_loaded": self._clip_model is not None,
        }

    # ------------------------------------------------------------------
    # 私有：编码
    # ------------------------------------------------------------------

    def _encode_image(
        self,
        image_path: Optional[str] = None,
        image_array: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """将图像编码为归一化 512 维 CLIP 向量。"""
        try:
            from PIL import Image
            model, processor = self._get_clip()

            if image_array is not None:
                import cv2
                rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb)
            elif image_path is not None:
                pil_image = Image.open(image_path).convert("RGB")
            else:
                return None

            import torch
            inputs = processor(images=pil_image, return_tensors="pt")
            with torch.no_grad():
                feat = model.get_image_features(**inputs)
            vec = feat[0].cpu().numpy().astype(np.float32)
            # L2 归一化（余弦相似度用）
            vec /= (np.linalg.norm(vec) + 1e-8)
            return vec
        except Exception as exc:
            logger.warning(f"[SemanticSearch] 图像编码失败: {exc}")
            return None

    def _encode_text(self, text: str) -> Optional[np.ndarray]:
        """将自然语言文本编码为归一化 512 维 CLIP 向量。"""
        try:
            model, processor = self._get_clip()
            import torch
            inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                feat = model.get_text_features(**inputs)
            vec = feat[0].cpu().numpy().astype(np.float32)
            vec /= (np.linalg.norm(vec) + 1e-8)
            return vec
        except Exception as exc:
            logger.warning(f"[SemanticSearch] 文本编码失败: {exc}")
            return None

    def _search_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int,
        score_threshold: float,
    ) -> List[Dict[str, Any]]:
        """在 FAISS 索引中执行近似最近邻查询。"""
        idx = self._get_faiss_index()
        actual_k = min(top_k, len(self._meta))
        if actual_k == 0:
            return []

        query = query_vector.reshape(1, -1).astype(np.float32)
        distances, indices = idx.search(query, actual_k)

        results = []
        for dist, faiss_idx in zip(distances[0], indices[0], strict=True):
            if faiss_idx < 0:
                continue
            # FAISS inner product on L2-normalized vectors = cosine similarity
            score = float(dist)
            if score < score_threshold:
                continue
            entry = self._meta.get(int(faiss_idx))
            if entry is None:
                continue
            results.append({
                "id": entry.entry_id,
                "image_id": entry.image_id,
                "score": round(score, 4),
                "logic_description": entry.logic_description,
                "source_path": entry.source_path,
                "timestamp": entry.timestamp,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # 私有：懒加载与持久化
    # ------------------------------------------------------------------

    def _get_clip(self):
        if self._clip_model is None:
            logger.info("[SemanticSearch] 正在加载 CLIP 模型（首次加载可能需要几秒）...")
            self._clip_model, self._clip_processor = _load_clip(self._clip_model_name)
        return self._clip_model, self._clip_processor

    def _get_faiss(self):
        if self._faiss is None:
            self._faiss = _load_faiss()
        return self._faiss

    def _get_faiss_index(self):
        """获取（或新建）FAISS Inner Product 索引（适用于 L2 归一化向量，等价于余弦相似度）。"""
        if self._faiss_index is None:
            faiss = self._get_faiss()
            self._faiss_index = faiss.IndexFlatIP(self._DIM)
        return self._faiss_index

    def _try_load(self) -> None:
        """尝试从磁盘加载已有索引，失败时静默新建。"""
        faiss_file = self._index_dir / self._FAISS_FILE
        meta_file = self._index_dir / self._META_FILE

        if not faiss_file.exists() or not meta_file.exists():
            return

        try:
            faiss = self._get_faiss()
            self._faiss_index = faiss.read_index(str(faiss_file))
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._next_id = data.get("next_id", 0)
            self._meta = {
                e["entry_id"]: IndexEntry.from_dict(e)
                for e in data.get("entries", [])
            }
            logger.info(f"[SemanticSearch] 已恢复索引: {len(self._meta)} 条记录")
        except Exception as exc:
            logger.warning(f"[SemanticSearch] 加载已有索引失败，将新建: {exc}")
            self._faiss_index = None
            self._meta = {}
            self._next_id = 0

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


# ---------------------------------------------------------------------------
# 全局单例（向后兼容旧代码）
# ---------------------------------------------------------------------------
semantic_search = SemanticSearchEngine()


__all__ = [
    "SemanticSearchEngine",
    "IndexEntry",
    "semantic_search",
]
