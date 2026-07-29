"""Command-line device detection entrypoint."""

from yolov8.utils.device import detect_device


def main() -> int:
    device_type, recommended_config = detect_device()
    print(f"device={device_type}")
    print(f"recommended_config={recommended_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
