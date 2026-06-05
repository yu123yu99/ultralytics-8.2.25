@echo off
title YOLO 视觉中枢 — 一键启动器
echo 🚀 正在使用专属 Conda 环境启动 YOLO 视觉中枢...
set PYTHONPATH=%~dp0
"D:\Anaconda3\envs\yolov8_paddle_cu118\python.exe" -m yolov8.gui.main
pause
