from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton, QWidget

from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout, ResponsiveSplitter


def _button(text: str, width: int) -> QPushButton:
    button = QPushButton(text)
    button.setMinimumWidth(width)
    return button


def test_responsive_flow_layout_wraps_complete_controls_without_overlap(qtbot):
    host = QWidget()
    layout = ResponsiveFlowLayout(host, horizontal_spacing=8, vertical_spacing=6)
    buttons = [_button(text, 120) for text in ("刷新页面", "生成报告", "打开详情")]
    for button in buttons:
        layout.addWidget(button)
    qtbot.addWidget(host)
    host.resize(260, 140)
    host.show()
    qtbot.wait(20)

    assert buttons[0].geometry().top() == buttons[1].geometry().top()
    assert buttons[2].geometry().top() > buttons[0].geometry().bottom()
    assert all(button.width() >= button.minimumWidth() for button in buttons)
    assert not any(
        left.geometry().intersects(right.geometry())
        for index, left in enumerate(buttons)
        for right in buttons[index + 1 :]
    )


def test_responsive_flow_layout_reports_height_for_available_width(qtbot):
    host = QWidget()
    layout = ResponsiveFlowLayout(host)
    for text in ("动作一", "动作二", "动作三"):
        layout.addWidget(_button(text, 100))
    qtbot.addWidget(host)

    assert layout.heightForWidth(210) > layout.heightForWidth(330)


def test_responsive_flow_layout_accepts_box_layout_stretch_argument(qtbot):
    host = QWidget()
    layout = ResponsiveFlowLayout(host)
    button = _button("兼容旧操作栏", 120)

    layout.addWidget(button, 1)
    qtbot.addWidget(host)
    host.resize(200, 80)
    host.show()
    qtbot.wait(20)

    assert layout.count() == 1
    assert button.isVisible()


def test_responsive_splitter_stacks_only_when_panels_do_not_fit(qtbot):
    splitter = ResponsiveSplitter()
    left = QWidget()
    right = QWidget()
    left.setMinimumWidth(320)
    right.setMinimumWidth(300)
    splitter.addWidget(left)
    splitter.addWidget(right)
    qtbot.addWidget(splitter)

    splitter.resize(800, 300)
    splitter.show()
    qtbot.wait(20)
    assert splitter.orientation() == Qt.Orientation.Horizontal

    splitter.resize(560, 500)
    qtbot.wait(20)
    assert splitter.orientation() == Qt.Orientation.Vertical
