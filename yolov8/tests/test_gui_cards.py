import sys
import os
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QGridLayout, QFrame
)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor

# 为了测试能够直接运行，我们将部分涉及 svg 的逻辑抽离，直接用基于 Emoji/文本的占位符+精致样式
# 我们重点展示毛玻璃效果和色彩搭配

class QuickStartPreview(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Quick Start - Aurora Redesign Preview")
        self.resize(1000, 600)
        
        # 模拟主窗口 Aurora 渐变背景
        self.setStyleSheet("""
            QuickStartPreview {
                background-color: #0d1117; /* 深底色，实际中会被 window.py 的背景覆盖 */
            }
        """)
        
        # 使用 QFrame 作为直接的渐变容器，模拟中心区域
        self.bg_frame = QFrame(self)
        self.bg_layout = QVBoxLayout(self.bg_frame)
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(self.bg_frame)
        
        self.bg_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, 
                                            stop:0 #070B14, stop:0.5 #130A1E, stop:1 #0A1520);
            }
        """)
        
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(60, 60, 60, 60)
        layout.setSpacing(30)
        self.bg_layout.addLayout(layout)

        # 标题区域
        header_layout = QVBoxLayout()
        header_layout.setSpacing(8)
        
        title = QLabel("YOLOv8 控制中心")
        title.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 28px;
                font-weight: bold;
                letter-spacing: 2px;
                background-color: transparent;
            }
        """)
        header_layout.addWidget(title, alignment=Qt.AlignCenter)
        
        subtitle = QLabel("系统核心就绪 ｜ GPU 加速已启用 ｜ 模块安全防护生效")
        subtitle.setStyleSheet("""
            QLabel {
                color: #00E5A0; /* Aurora Teal */
                font-size: 13px;
                font-family: Consolas, monospace;
                background-color: transparent;
                padding-bottom: 20px;
            }
        """)
        header_layout.addWidget(subtitle, alignment=Qt.AlignCenter)
        layout.addLayout(header_layout)

        # 卡片网格
        grid_widget = QWidget()
        grid_widget.setStyleSheet("background: transparent;")
        grid = QGridLayout(grid_widget)
        grid.setSpacing(30)
        grid.setContentsMargins(0, 0, 0, 0)

        cards = [
            ("📸", "图像检测", "加载本地图片或目录进行目标分析", "Ctrl+I"),
            ("🎬", "视频分析", "对本地视频文件逐帧检测与追踪", "Ctrl+V"),
            ("📡", "实时推流", "连接本地摄像头或网络 RTSP 流", "Ctrl+S"),
            ("⚡", "批量推理", "高性能并发处理大规模媒体文件", "Ctrl+B"),
            ("🧠", "模型训练", "使用自定义数据集微调 YOLOv8", "Ctrl+T"),
            ("📊", "效能评估", "在验证集上计算 mAP、Recall", "Ctrl+E"),
        ]

        for i, (icon, title, desc, shortcut) in enumerate(cards):
            card = self.create_glass_card(icon, title, desc, shortcut)
            row, col = i // 3, i % 3
            grid.addWidget(card, row, col)

        layout.addWidget(grid_widget)
        layout.addStretch()

    def create_glass_card(self, icon_str, title_str, desc_str, shortcut_str):
        card = QPushButton()
        card.setFixedSize(260, 190)
        card.setCursor(Qt.PointingHandCursor)
        
        # Aurora Glassmorphism QSS
        card.setStyleSheet("""
            QPushButton {
                background-color: rgba(20, 25, 45, 0.45);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-top: 1px solid rgba(255, 255, 255, 0.15);
                border-left: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 16px;
                text-align: left;
            }
            QPushButton:hover {
                background-color: rgba(30, 40, 70, 0.65);
                border: 1px solid rgba(0, 229, 160, 0.5); /* Teal accent border */
                margin-top: -4px; /* Slight lift effect */
                margin-bottom: 4px;
            }
            QPushButton:pressed {
                background-color: rgba(20, 30, 50, 0.8);
                margin-top: 2px;
                margin-bottom: -2px;
                border: 1px solid rgba(124, 58, 237, 0.5); /* Purple accent on press */
            }
        """)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        # Icon and shortcut row
        top_row = QHBoxLayout()
        icon_label = QLabel(icon_str)
        icon_label.setStyleSheet("""
            QLabel {
                font-size: 32px;
                background-color: rgba(0, 229, 160, 0.1);
                color: #00E5A0;
                border-radius: 12px;
                padding: 10px;
                border: 1px solid rgba(0, 229, 160, 0.2);
            }
        """)
        top_row.addWidget(icon_label)
        top_row.addStretch()
        
        short_lbl = QLabel(shortcut_str)
        short_lbl.setStyleSheet("""
            QLabel {
                color: rgba(255, 255, 255, 0.4);
                font-size: 11px;
                font-family: Consolas;
                background-color: rgba(0, 0, 0, 0.3);
                border-radius: 6px;
                padding: 4px 8px;
                border: 1px solid rgba(255, 255, 255, 0.05);
            }
        """)
        top_row.addWidget(short_lbl, alignment=Qt.AlignTop)
        layout.addLayout(top_row)
        
        layout.addStretch()

        # Title
        title_lbl = QLabel(title_str)
        title_lbl.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 18px;
                font-weight: bold;
                background: transparent;
            }
        """)
        layout.addWidget(title_lbl)

        # Description
        desc_lbl = QLabel(desc_str)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("""
            QLabel {
                color: rgba(255, 255, 255, 0.6);
                font-size: 12px;
                line-height: 1.4;
                background: transparent;
            }
        """)
        layout.addWidget(desc_lbl)

        return card

def generate_preview():
    app = QApplication(sys.argv)
    window = QuickStartPreview()
    window.show()
    
    # Let it render, then grab window
    QApplication.processEvents()
    pixmap = window.grab()
    pixmap.save('preview_aurora_cards.png', 'PNG')
    print("Preview saved to preview_aurora_cards.png")
    
    # Close immediately
    window.close()

if __name__ == "__main__":
    generate_preview()
