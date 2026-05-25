#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 GUI 包 — Modular Command Center 风格

模块结构：
  gui/
    main_window/ — 主窗口骨架与布局编排
    widgets/      — 独立的可复用功能卡片控件
    dialogs/      — 模态对话框
    core/         — 后台 QThread 推理线程
    utils/        — 工具类（对话框工厂、QSS 加载器）
    styles/       — QSS 样式表资源
"""
