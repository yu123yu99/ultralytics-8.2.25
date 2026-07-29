#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 边缘部署运行脚本（增强版）
模型格式: .onnx
模型文件: model.onnx
功能：
- 自动检查并安装依赖
- 设备特定参数优化
- 详细的错误处理和故障排查
"""
import os
import logging
import sys
import subprocess
import platform
from pathlib import Path

logger = logging.getLogger(__name__)

# 添加当前目录到Python路径
script_dir = os.path.dirname(os.path.abspath(__file__))
package_dir = os.path.dirname(script_dir)

YOLO = None
cv2 = None
np = None
device_info = None


def ensure_package_path():
    if package_dir not in sys.path:
        sys.path.insert(0, package_dir)


def check_and_install_dependencies():
    """检查并安装必要的依赖包"""
    required_packages = {
        'ultralytics': 'ultralytics',
        'cv2': 'opencv-python',
        'numpy': 'numpy'
    }
    
    missing_packages = []
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"[OK] {package_name} 已安装")
        except ImportError:
            print(f"⚠️  {package_name} 未安装")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n检测到 {len(missing_packages)} 个缺失的依赖包")
        print("正在尝试自动安装...")
        
        for package in missing_packages:
            try:
                print(f"安装 {package}...")
                subprocess.check_call(  # noqa: S603 - active Python and declared package
                    [sys.executable, "-m", "pip", "install", package],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                print(f"[OK] {package} 安装成功")
            except Exception as e:
                print(f"❌ {package} 安装失败: {e}")
                print(f"   请手动安装: pip install {package}")
                return False
        
        # 重新检查
        for module_name, package_name in required_packages.items():
            try:
                __import__(module_name)
            except ImportError:
                print(f"❌ {package_name} 安装后仍无法导入")
                return False
    
    return True


def detect_device_type():
    """检测设备类型（用于参数优化）"""
    device_info = {
        'type': 'unknown',
        'description': '未知设备',
        'recommended_imgsz': 640,
        'recommended_conf': 0.25
    }
    
    # 检测Jetson
    if os.path.exists('/etc/nv_tegra_release'):
        device_info['type'] = 'jetson'
        device_info['description'] = 'NVIDIA Jetson设备'
        device_info['recommended_imgsz'] = 512
        device_info['recommended_conf'] = 0.5
        return device_info
    
    # 检测树莓派
    try:
        with open('/proc/cpuinfo', 'r') as f:
            cpuinfo = f.read().lower()
            if 'raspberry pi' in cpuinfo or 'broadcom' in cpuinfo:
                device_info['type'] = 'raspberry'
                device_info['description'] = '树莓派设备'
                device_info['recommended_imgsz'] = 416
                device_info['recommended_conf'] = 0.6
                return device_info
    except Exception as exc:
        # 设备检测失败，继续使用默认值（不影响主流程）
        logger.warning("Device-specific detection failed; using generic defaults: %s", exc)
    
    # 检测ARM架构
    machine = platform.machine().lower()
    if machine.startswith('arm'):
        device_info['type'] = 'arm'
        device_info['description'] = 'ARM设备'
        device_info['recommended_imgsz'] = 480
        device_info['recommended_conf'] = 0.5
        return device_info
    
    # 默认CPU设备
    device_info['type'] = 'cpu'
    device_info['description'] = 'CPU设备'
    return device_info


def get_device_info():
    """延迟检测设备类型，避免模块导入阶段产生副作用。"""
    global device_info
    if device_info is None:
        device_info = detect_device_type()
    return device_info


def _ensure_runtime_imports():
    """延迟导入运行时依赖，供 main() 或直接调用 run_inference() 使用。"""
    global YOLO, cv2, np
    if YOLO is not None and cv2 is not None and np is not None:
        return
    ensure_package_path()
    try:
        from ultralytics import YOLO as _YOLO
        import cv2 as _cv2
        import numpy as _np
    except ImportError as e:
        print(f"\n❌ 错误: 导入模块失败: {e}")
        print("   请确保已安装所有依赖: pip install -r requirements.txt")
        sys.exit(1)
    YOLO = _YOLO
    cv2 = _cv2
    np = _np


def prepare_runtime():
    """执行部署脚本运行前的显式准备工作。"""
    print("=" * 60)
    print("YOLOv8 边缘部署工具 - 依赖检查")
    print("=" * 60)
    if not check_and_install_dependencies():
        print("\n❌ 依赖检查失败，请手动安装依赖后重试")
        print("   安装命令: pip install -r requirements.txt")
        sys.exit(1)

    info = get_device_info()
    print(f"\n检测到设备: {info['description']}")
    print(f"推荐参数: 图像尺寸={info['recommended_imgsz']}, 置信度={info['recommended_conf']}")
    _ensure_runtime_imports()
    return info


def run_inference(model_path, video_source='0'):
    """
    运行推理（增强版：支持设备特定参数和错误处理）
    
    Args:
        model_path: 模型文件路径
        video_source: 视频源（'0'表示摄像头，或视频文件路径）
    """
    print("\n" + "=" * 60)
    print("开始推理")
    print("=" * 60)
    _ensure_runtime_imports()
    info = get_device_info()
    
    # 加载ONNX模型
    try:
        # 检查ONNX Runtime依赖
        try:
            import onnxruntime
            print(f"[OK] ONNX Runtime版本: {onnxruntime.__version__}")
        except ImportError:
            print("⚠️  警告: 未检测到 onnxruntime，尝试安装...")
            import subprocess
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "onnxruntime"], 
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("[OK] onnxruntime 安装成功")
                import onnxruntime
            except Exception as e:
                # 自动安装失败，记录错误并退出
                print(f"❌ 自动安装失败: {e}")
                print("请手动安装: pip install onnxruntime")
                print("   对于ARM设备，可能需要: pip install onnxruntime-gpu 或 onnxruntime-arm")
                sys.exit(1)
        
        # 尝试使用YOLO的ONNX支持（推荐方式）
        model = YOLO(model_path)
        print(f"[OK] 成功加载ONNX模型: {model_path}")
    except Exception as e:
        print("❌ 错误: 加载ONNX模型失败")
        print(f"   详细错误: {e}")
        print("\n故障排查指南:")
        print("  1. 检查模型文件是否完整: ls -lh " + model_path)
        print("  2. 检查ONNX Runtime版本兼容性")
        print("  3. 对于ARM设备，尝试安装特定版本:")
        print("     - 树莓派: pip install onnxruntime-arm")
        print("     - Jetson: pip install onnxruntime-gpu")
        print("  4. 验证模型格式: python -c 'import onnx; onnx.checker.check_model(\'" + model_path + "\')'")
        sys.exit(1)
    # 使用设备检测的默认参数（已在detect_device_type()中设置）
    
    # 从配置读取推理参数（优先使用设备推荐参数）
    conf_threshold = info.get('recommended_conf', 0.25)
    imgsz = info.get('recommended_imgsz', 640)
    
    config_path = Path(package_dir) / 'configs' / 'config.yaml'
    if config_path.exists():
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
                dep_config = cfg.get('deployment', {})
                inference_config = dep_config.get('inference', {})
                conf_threshold = inference_config.get('conf', conf_threshold)
                imgsz = inference_config.get('imgsz', imgsz)
                print(f"[OK] 从配置文件读取参数: conf={conf_threshold}, imgsz={imgsz}")
        except Exception as e:
            print(f"⚠️  配置文件读取失败，使用设备推荐参数: {e}")
    
    print(f"使用参数: 置信度={conf_threshold}, 图像尺寸={imgsz}")
    
    # 打开视频源
    print(f"\n打开视频源: {video_source}")
    capture_source = int(video_source) if str(video_source).isdigit() else video_source
    cap = cv2.VideoCapture(capture_source)
    
    if not cap.isOpened():
        print(f"❌ 无法打开视频源: {video_source}")
        print("\n故障排查指南:")
        if video_source == '0':
            print("  摄像头问题:")
            print("    1. 检查摄像头是否连接: ls /dev/video*")
            print("    2. 检查摄像头权限: sudo usermod -a -G video $USER")
            print("    3. 尝试其他设备号: 0, 1, 2...")
        else:
            print("  视频文件问题:")
            print("    1. 检查文件路径是否正确")
            print("    2. 检查文件格式是否支持（mp4, avi, mkv等）")
            print("    3. 检查文件是否损坏")
            print("    4. 尝试使用绝对路径")
        return False
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] 视频源信息: {width}x{height} @ {fps:.2f}fps")
    
    print("\n开始推理，按 'q' 退出，按 's' 保存当前帧")
    print("=" * 60)
    
    frame_count = 0
    fps_counter = 0
    import time
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n视频流结束")
                break
            
            frame_count += 1
            
            # 执行推理
            try:
                results = model(frame, conf=conf_threshold, imgsz=imgsz, verbose=False)
                annotated_frame = results[0].plot()
                
                # 计算FPS
                fps_counter += 1
                if fps_counter % 30 == 0:
                    elapsed = time.time() - start_time
                    current_fps = fps_counter / elapsed if elapsed > 0 else 0
                    print(f"处理帧数: {frame_count}, 平均FPS: {current_fps:.2f}")
                
                # 显示结果
                cv2.imshow('YOLOv8 推理', annotated_frame)
                
                # 键盘控制
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n用户退出")
                    break
                elif key == ord('s'):
                    screenshot_path = (Path(package_dir) / f"screenshot_{frame_count}.jpg")
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"[OK] 截图已保存: {screenshot_path}")
                    
            except Exception as e:
                print(f"\n⚠️  推理错误（帧 {frame_count}）: {e}")
                print("   继续处理下一帧...")
                continue
                
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"\n❌ 运行时错误: {e}")
        print("\n故障排查指南:")
        print("  1. 检查模型文件是否完整")
        print("  2. 检查内存是否充足")
        print("  3. 尝试降低图像尺寸或置信度阈值")
        return False
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        print("\n" + "=" * 60)
        print(f"推理完成: 总帧数={frame_count}, 平均FPS={avg_fps:.2f}")
        print("=" * 60)
    
    return True


def main():
    """主函数（增强版：包含设备检测和参数优化）"""
    info = prepare_runtime()
    # 根据实际模型文件名加载
    model_filename = "model.onnx"
    model_path = Path(package_dir) / "models" / model_filename

    if not os.path.exists(model_path):
        print(f"\n❌ 模型文件不存在: {model_path}")
        print("\n故障排查指南:")
        print("  1. 检查部署包中的 models 目录")
        print("  2. 确认模型文件名是否正确")
        print(f"  3. 检查文件权限: ls -l {model_path}")
        return
    
    print("\n" + "=" * 60)
    print("YOLOv8 边缘部署工具")
    print("=" * 60)
    print(f"设备类型: {info['description']}")
    print(f"模型文件: {model_filename}")
    print(f"推荐参数: 图像尺寸={info['recommended_imgsz']}, 置信度={info['recommended_conf']}")
    print("=" * 60)
    print("\n请选择操作:")
    print("  1. 启动摄像头推理")
    print("  2. 视频文件推理")
    print("  3. 图像文件推理")
    print("  4. 性能测试")
    print("  5. 退出")

    choice = input("\n请输入选项 (1-5): ").strip()

    if choice == "1":
        print("\n启动摄像头推理...")
        run_inference(model_path, '0')
    elif choice == "2":
        video_path = input("\n请输入视频文件路径: ").strip()
        if not os.path.exists(video_path):
            print(f"\n❌ 错误: 视频文件不存在: {video_path}")
            print("   请检查路径是否正确")
            return
        print("\n启动视频文件推理...")
        run_inference(model_path, video_path)
    elif choice == "3":
        image_path = input("\n请输入图像文件路径: ").strip()
        if not os.path.exists(image_path):
            print(f"\n❌ 错误: 图像文件不存在: {image_path}")
            return
        print("\n处理图像文件...")
        try:
            model = YOLO(model_path)
            results = model(image_path, conf=info['recommended_conf'],
                          imgsz=info['recommended_imgsz'])
            output_path = (Path(package_dir) / f"result_{os.path.basename(image_path)}")
            results[0].save(output_path)
            print(f"[OK] 结果已保存: {output_path}")
        except Exception as e:
            print(f"\n❌ 处理失败: {e}")
    elif choice == "4":
        print("\n开始性能测试...")
        print("这将运行10次推理并计算平均FPS")
        try:
            import numpy as np
            test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            model = YOLO(model_path)
            
            import time
            times = []
            for i in range(10):
                start = time.time()
                _ = model(test_image, conf=info['recommended_conf'],
                         imgsz=info['recommended_imgsz'], verbose=False)
                times.append(time.time() - start)
                print(f"  测试 {i+1}/10: {times[-1]*1000:.2f}ms")
            
            avg_time = np.mean(times)
            avg_fps = 1.0 / avg_time if avg_time > 0 else 0
            print("\n性能测试结果:")
            print(f"  平均推理时间: {avg_time*1000:.2f}ms")
            print(f"  平均FPS: {avg_fps:.2f}")
        except Exception as e:
            print(f"\n❌ 性能测试失败: {e}")
    elif choice == "5":
        print("\n退出程序")
    else:
        print("\n❌ 无效选择，请输入 1-5")


if __name__ == "__main__":
    main()
