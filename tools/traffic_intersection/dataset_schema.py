from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class SourceConfig:
    name: str
    enabled: bool
    root: Path
    options: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class IntersectionDatasetConfig:
    dataset_name: str
    output_root: Path
    target_classes: List[str]
    sources: Dict[str, SourceConfig]

    @property
    def class_to_id(self) -> Dict[str, int]:
        return {name: idx for idx, name in enumerate(self.target_classes)}
