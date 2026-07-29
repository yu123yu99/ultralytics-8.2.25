@echo off
setlocal
title YOLO Vision Center
set "PYTHONPATH=%~dp0"
set "PYTHON_EXE=%YOLOV8_PYTHON%"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

"%PYTHON_EXE%" -c "import PySide6, yolov8.gui.main"
if errorlevel 1 (
    echo [ERROR] GUI dependencies are unavailable. Set YOLOV8_PYTHON or activate the project environment.
    endlocal
    exit /b 1
)

if /I "%~1"=="--check" (
    echo [OK] GUI Python environment check passed.
    endlocal
    exit /b 0
)

echo Starting YOLO Vision Center...
"%PYTHON_EXE%" -m yolov8.gui.main
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
endlocal & exit /b %EXIT_CODE%
