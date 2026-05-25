#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件串口通信协议标准 (Serial Communication Standards)
职责：定义与外部硬件（如串口屏、口袋机）通信的标准接口。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import time

class AbstractSerialDevice(ABC):
    """
    硬件串口设备抽象基类。
    """

    @abstractmethod
    def connect(self, port: str, baudrate: int = 115200) -> bool:
        """建立串口连接"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接"""
        pass

    @abstractmethod
    def send_data(self, data: bytes) -> bool:
        """发送原始字节数据"""
        pass

    @abstractmethod
    def send_prediction_results(self, results: List[Dict[str, Any]]) -> None:
        """
        发送 YOLO 检测结果。
        输入参数 results 必须是已解耦的纯 Python 字典列表。
        """
        pass

class DWINSerialProtocol(AbstractSerialDevice):
    """
    DWIN 串口屏标准协议实现。
    """
    
    def __init__(self):
        self.serial_inst = None
        self.connected = False

    def connect(self, port: str, baudrate: int = 115200) -> bool:
        if port is None:
            print("🚨 错误: 串口端口不可为 None。")
            return False
        try:
            import serial
            self.serial_inst = serial.Serial(port, baudrate, timeout=0.1)
            self.connected = self.serial_inst.is_open
            return self.connected
        except ImportError:
            print("🚨 错误: 未安装 pyserial 库。")
            return False
        except Exception as e:
            print(f"🚨 连接串口失败: {e}")
            return False

    def disconnect(self) -> None:
        if self.serial_inst and self.serial_inst.is_open:
            self.serial_inst.close()
        self.connected = False

    def send_data(self, data: bytes) -> bool:
        if not self.connected:
            return False
        try:
            self.serial_inst.write(data)
            return True
        except Exception:
            return False

    def send_prediction_results(self, results: List[Dict[str, Any]]) -> None:
        """
        将检测结果打包为 DWIN 指令格式。
        示例协议：0x5A 0xA5 [长度] [指令] [数据...]
        """
        if not self.connected or not results:
            return
            
        # 仅发送置信度最高的目标以降低总线负载
        top_result = results[0]
        bbox = top_result.get("bbox", [])
        if not bbox or len(bbox) != 4:
            raise ValueError("非法的 bbox 数据")
            
        class_id = top_result.get("class_id", 0)
        if class_id < 0 or class_id > 65535:
            raise OverflowError("class_id 溢出，必须在 0 - 65535 范围内")
        
        # 简化的数据包构造 (示例)
        # 固定写入 VP 地址 0x1000：[X, Y, W, H, ID]
        data_packet = bytearray([0x5A, 0xA5, 0x0B, 0x82, 0x10, 0x00])
        x, y, x2, y2 = map(int, bbox)
        
        if any(v < 0 or v > 65535 for v in [x, y]):
            raise OverflowError("坐标越界，超出了 uint16 (0-65535) 的限制")
            
        data_packet.extend(x.to_bytes(2, 'big'))
        data_packet.extend(y.to_bytes(2, 'big'))
        data_packet.extend(class_id.to_bytes(2, 'big'))
        
        success = self.send_data(bytes(data_packet))
        if not success:
            raise RuntimeError("串口发送数据失败")
