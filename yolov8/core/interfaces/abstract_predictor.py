"""abstract_predictor.py — 推理器抽象接口（从 core/interfaces.py 迁移）"""
from abc import ABC, abstractmethod
from typing import Any


class AbstractPredictor(ABC):
    """推理器抽象基类。所有推理实现均须继承此类。"""

    @abstractmethod
    def load_model(self, model_path: str) -> None: ...

    @abstractmethod
    def predict(self, source: Any, **kwargs) -> Any: ...

    @abstractmethod
    def release(self) -> None: ...
