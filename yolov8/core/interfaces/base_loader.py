from abc import ABC, abstractmethod
from typing import Generator
import numpy as np

class BaseLoader(ABC):
    @abstractmethod
    def load(self) -> Generator[np.ndarray, None, None]:
        pass

    @abstractmethod
    def release(self) -> None:
        pass
