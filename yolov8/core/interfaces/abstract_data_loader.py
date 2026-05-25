"""abstract_data_loader.py — 数据加载器抽象接口（从 core/interfaces.py 迁移）"""
from abc import ABC, abstractmethod
from typing import Iterator


class AbstractDataLoader(ABC):
    """
    数据加载器抽象基类（迭代器协议）。

    所有数据源（图片目录、视频文件、摄像头流）均须继承此类，
    并保证 __next__ 产出以下稳定帧字典结构：
    {
        "frame_id":  int,          # 帧序号，从 0 开始
        "source":    str,          # 来源路径或 'camera:<device_id>'
        "raw":       np.ndarray,   # BGR 原始图像（HWC, uint8）
        "timestamp": float,        # Unix 时间戳（秒）
    }

    约束：
    - 禁止在此层引入任何模型推理或训练逻辑。
    - 所有参数（路径、尺寸等）均须通过 ConfigManager 从 config.yaml 读取。
    """

    @abstractmethod
    def __iter__(self) -> "Iterator[dict]":
        """返回迭代器自身。"""
        ...

    @abstractmethod
    def __next__(self) -> "dict":
        """产出下一帧。Raises StopIteration 当数据源耗尽。"""
        ...

    @abstractmethod
    def __len__(self) -> int:
        """返回总帧数。无限流（摄像头）返回 -1。"""
        ...

    @abstractmethod
    def release(self) -> None:
        """释放底层资源（文件句柄、VideoCapture 等）。"""
        ...

    def __enter__(self) -> "AbstractDataLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.release()
        return False
