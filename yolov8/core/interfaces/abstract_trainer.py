"""abstract_trainer.py — 训练器抽象接口（从 core/interfaces.py 迁移）"""
from abc import ABC, abstractmethod
from typing import Any


class AbstractTrainer(ABC):
    """训练器抽象基类。所有训练实现均须继承此类。"""

    @abstractmethod
    def setup(self, config: Any) -> None: ...

    @abstractmethod
    def train(self, **kwargs) -> Any: ...

    @abstractmethod
    def resume(self, checkpoint_path: str) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...
