"""Real-time camera preview used by gesture plugin settings."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QVBoxLayout,
)


class _CameraPreviewWorker(QThread):
    frame_ready = Signal(QImage)
    failed = Signal(str)

    def __init__(
        self,
        camera_index: int,
        frame_width: int,
        frame_height: int,
        frame_interval_ms: int,
        max_read_failures: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._frame_interval_ms = frame_interval_ms
        self._max_read_failures = max_read_failures
        self._running = False
        self._capture = None

    def run(self) -> None:
        try:
            import cv2

            self._capture = cv2.VideoCapture(self._camera_index)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._frame_width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
            if not self._capture.isOpened():
                raise RuntimeError(f"无法打开摄像头 {self._camera_index}")
            self._running = True
            failures = 0
            while self._running and not self.isInterruptionRequested():
                ok, frame = self._capture.read()
                if not ok:
                    failures += 1
                    if failures >= self._max_read_failures:
                        raise RuntimeError("摄像头连续读取失败")
                    self.msleep(self._frame_interval_ms)
                    continue
                failures = 0
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image)
                self.msleep(self._frame_interval_ms)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
        finally:
            self._running = False
            if self._capture is not None:
                self._capture.release()
            self._capture = None

    def stop(self) -> None:
        self._running = False
        self.requestInterruption()
        if self._capture is not None:
            self._capture.release()


class GestureCameraPreviewDialog(QDialog):
    """Startable and stoppable real-time camera preview dialog."""

    def __init__(self, camera_index: int, preview_config: dict, parent=None) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._preview_config = dict(preview_config)
        self._worker: _CameraPreviewWorker | None = None
        self._retired_worker: _CameraPreviewWorker | None = None
        self.setWindowTitle(f"手势摄像头预览 · 设备 {camera_index}")
        self.resize(
            int(self._required("dialog_width")),
            int(self._required("dialog_height")),
        )
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        self._preview = QLabel("等待摄像头画面")
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setMinimumSize(
            int(self._required("minimum_width")),
            int(self._required("minimum_height")),
        )
        self._preview.setStyleSheet("background: #05070D; border: 1px solid #1A2035; color: #8B949E;")
        root.addWidget(self._preview, 1)

        controls = QHBoxLayout()
        self._status = QLabel("未启动")
        controls.addWidget(self._status)
        controls.addStretch()
        self._start_btn = QPushButton("启动预览")
        self._start_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self._start_btn.clicked.connect(self.start_preview)
        controls.addWidget(self._start_btn)
        self._stop_btn = QPushButton("停止预览")
        self._stop_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
        self._stop_btn.clicked.connect(self.stop_preview)
        controls.addWidget(self._stop_btn)
        root.addLayout(controls)
        self._sync_buttons(False)

    def start_preview(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._dispose_retired_worker()
        self._worker = _CameraPreviewWorker(
            camera_index=self._camera_index,
            frame_width=int(self._required("frame_width")),
            frame_height=int(self._required("frame_height")),
            frame_interval_ms=int(self._required("frame_interval_ms")),
            max_read_failures=int(self._required("max_read_failures")),
            parent=self,
        )
        self._worker.frame_ready.connect(self._show_frame)
        self._worker.failed.connect(self._show_error)
        self._worker.finished.connect(self._preview_finished)
        self._status.setText("正在连接...")
        self._sync_buttons(True)
        self._worker.start()

    def stop_preview(self) -> bool:
        if self._worker is None:
            return True
        self._worker.stop()
        if not self._worker.wait(int(self._required("stop_timeout_ms"))):
            self._status.setText("摄像头正在停止，请稍候")
            return False
        return True

    def _show_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image).scaled(
            self._preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview.setPixmap(pixmap)
        self._status.setText("预览中")

    def _show_error(self, message: str) -> None:
        self._preview.setPixmap(QPixmap())
        self._preview.setText(message)
        self._status.setText("预览失败")

    def _preview_finished(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait()
        self._worker = None
        self._retired_worker = worker
        if self._status.text() != "预览失败":
            self._status.setText("已停止")
        self._sync_buttons(False)

    def _dispose_retired_worker(self) -> None:
        worker = self._retired_worker
        self._retired_worker = None
        if worker is not None:
            worker.setParent(None)

    def _sync_buttons(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)

    def _required(self, key: str):
        value = self._preview_config.get(key)
        if value is None:
            raise ValueError(f"缺少手势预览配置项: {key}")
        return value

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.start_preview()

    def closeEvent(self, event) -> None:
        if not self.stop_preview():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["GestureCameraPreviewDialog"]
