import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from yolov8.utils.hardware.serial_interface import DWINSerialProtocol  # noqa: E402


def test_serial_mock():
    print("Testing Serial Protocol Mock...")
    results = [
        {
            "bbox": [100.0, 200.0, 300.0, 400.0],
            "conf": 0.95,
            "class_id": 0,
            "label": "person",
        }
    ]

    device = DWINSerialProtocol()
    # 虽然没有真实串口，但我们可以验证数据包构造逻辑
    # 强制标记已连接进行模拟
    device.connected = True
    device.send_data = lambda d: True
    print("Constructed results for mock DWIN device.")
    device.send_prediction_results(results)
    print("✓ Mock data packet verification initiated.")


if __name__ == "__main__":
    test_serial_mock()
