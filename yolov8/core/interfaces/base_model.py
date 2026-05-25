from abc import ABC, abstractmethod
from typing import List, Dict
import numpy as np

class BaseModel(ABC):
    @abstractmethod
    def load(self, path: str = None) -> None:
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> List[Dict]:
        pass
