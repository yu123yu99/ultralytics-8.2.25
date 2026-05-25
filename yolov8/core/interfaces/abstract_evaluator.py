"""abstract_evaluator.py — 评估器抽象接口（从 core/interfaces.py 迁移）"""
from abc import ABC, abstractmethod
from typing import Dict


class AbstractEvaluator(ABC):
    """模型评估器抽象基类。"""

    @abstractmethod
    def evaluate(self, model_path: str, data_config: str, **kwargs) -> Dict[str, float]: ...

    @abstractmethod
    def save_report(self, metrics: Dict[str, float], output_path: str) -> None: ...
