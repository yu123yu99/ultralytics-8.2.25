"""abstract_exporter.py — 导出器抽象接口（从 core/interfaces.py 迁移）"""
from abc import ABC, abstractmethod
from pathlib import Path


class AbstractExporter(ABC):
    """模型导出器抽象基类。所有导出格式均须继承此类。"""

    @abstractmethod
    def export(self, model_path: str, output_dir: str, format: str, **kwargs) -> Path: ...

    @abstractmethod
    def validate_output(self, exported_path: Path) -> bool: ...
