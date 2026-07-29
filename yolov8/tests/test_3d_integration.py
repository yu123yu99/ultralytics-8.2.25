#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D功能集成测试脚本 (重构版)
Test script for 3D features integration

测试所有重构后的3D功能（Radar3DPage, Radar3DTracker, 越界语音联动）的集成与运作
"""

import sys
import os
from importlib import import_module
from unittest.mock import MagicMock

# 确保项目根目录在 python path 中
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def test_imports():
    """测试所有3D核心组件导入"""
    print("=" * 60)
    print("测试3D核心组件导入...")
    print("=" * 60)
    
    results = {}
    
    # 1. 测试单目深度估计
    try:
        module = import_module("yolov8.vision.depth_learning")
        assert module.MonocularDepthEstimator is not None
        results['MonocularDepthEstimator'] = '✅'
    except Exception as e:
        results['MonocularDepthEstimator'] = f'❌ {str(e)[:50]}'
        
    # 2. 测试时空滤波器
    try:
        module = import_module("yolov8.vision.radar_filter")
        assert module.Radar3DTracker is not None
        assert module.Radar3DKalmanFilter is not None
        results['Radar3DTracker'] = '✅'
    except Exception as e:
        results['Radar3DTracker'] = f'❌ {str(e)[:50]}'
        
    # 3. 测试全息俯视雷达与交互
    try:
        module = import_module("yolov8.vision.rendering")
        assert module.OpenGLRadarWidget is not None
        assert module.ParticleSystem is not None
        assert module.CameraController is not None
        results['Rendering (OpenGL)'] = '✅'
    except Exception as e:
        results['Rendering (OpenGL)'] = f'❌ {str(e)[:50]}'
        
    # 4. 测试 3D 孪生雷达 GUI 主页面
    try:
        module = import_module("yolov8.gui.widgets.radar_3d_page")
        assert module.Radar3DPage is not None
        results['Radar3DPage'] = '✅'
    except Exception as e:
        results['Radar3DPage'] = f'❌ {str(e)[:50]}'
        
    # 5. 测试 TTS 插件
    try:
        module = import_module("yolov8.plugins.tts")
        assert module.TTSPlugin is not None
        results['TTSPlugin'] = '✅'
    except Exception as e:
        results['TTSPlugin'] = f'❌ {str(e)[:50]}'

    # 打印结果
    print("\n导入测试结果:")
    print("-" * 60)
    for name, status in results.items():
        print(f"{name:30s} {status}")
    print("-" * 60)
    
    success = sum(1 for v in results.values() if v == '✅')
    total = len(results)
    print(f"\n成功: {success}/{total} ({success/total*100:.1f}%)")
    
    return success == total


def test_tracker():
    """测试 3D 坐标卡尔曼滤波器与追踪器"""
    print("\n" + "=" * 60)
    print("测试 3D 卡尔曼滤波器与追踪器...")
    print("=" * 60)
    
    try:
        from yolov8.vision.radar_filter import Radar3DTracker
        from yolov8.gui.widgets.radar_3d_page import _DummyCfg
        
        cfg = _DummyCfg()
        tracker = Radar3DTracker(cfg)
        
        # 1. 模拟第一帧检测结果（只有单个目标）
        detections_f1 = [
            {"track_id": 1, "class_name": "Person", "position_3d": {"x_m": 1.0, "y_m": 0.0, "z_m": 5.0}},
        ]
        tracked_f1 = tracker.update(detections_f1)
        print(f"第1帧: 输入1个目标 -> 追踪到 {len(tracked_f1)} 个目标")
        assert len(tracked_f1) == 1
        assert tracked_f1[0]["track_id"] == 1
        
        # 2. 模拟第二帧检测结果（加入一点点运动和测量噪声）
        detections_f2 = [
            {"track_id": 1, "class_name": "Person", "position_3d": {"x_m": 1.1, "y_m": 0.0, "z_m": 4.9}},
        ]
        tracked_f2 = tracker.update(detections_f2)
        print(f"第2帧: 输入1个目标 -> 追踪到 {len(tracked_f2)} 个目标")
        
        # 验证卡尔曼滤波器起到了平滑作用
        z_smooth = tracked_f2[0]["position_3d"]["z_m"]
        print(f"平滑后的 Z 轴坐标: {z_smooth:.4f}m (原测量值为 4.9m)")
        assert abs(z_smooth - 5.0) < 0.2
        
        # 3. 模拟第三帧目标丢失，验证“余晖”机制补齐 (当age > 0且小于3时补齐并标记为 is_interpolated)
        tracked_f3 = tracker.update([])
        print(f"第3帧 (目标丢失): 追踪到 {len(tracked_f3)} 个目标 (应有1个余晖目标)")
        assert len(tracked_f3) == 1
        assert tracked_f3[0].get("is_interpolated") is True
        
        print("✅ 3D卡尔曼追踪器测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 3D卡尔曼追踪器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gui_components():
    """测试 3D 雷达孪生 GUI 组件"""
    print("\n" + "=" * 60)
    print("测试 3D 雷达孪生 GUI 组件...")
    print("=" * 60)
    
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
            
        from yolov8.gui.widgets.radar_3d_page import Radar3DPage
        page = Radar3DPage()
        print("✅ Radar3DPage 页面实例化成功")
        
        # 验证页面包含核心子控件（例如 Canvas）
        assert hasattr(page, "_depth_canvas")
        assert hasattr(page, "_radar_canvas")
        print("✅ 深度与雷达画布子控件存在验证成功")
        
        # 清理线程
        page.close()
        return True
        
    except Exception as e:
        print(f"❌ GUI组件测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration():
    """测试 3D 检测 + 时空滤波 + 越界警报 TTS 端到端联动集成"""
    print("\n" + "=" * 60)
    print("测试 3D 端到端集成与越界 TTS 联动...")
    print("=" * 60)
    
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
            
        from yolov8.gui.widgets.radar_3d_page import Radar3DPage
        
        page = Radar3DPage()
        # Mock TTS 引擎与视觉黑匣子以便断言其调用
        page._tts = MagicMock()
        page._blackbox = MagicMock()
        
        # 1. 目标在 5.0m，不触发报警
        dets_far = [
            {"track_id": 1, "class_name": "Person", "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 5.0}},
        ]
        page._on_dets_3d(dets_far)
        page._tts.speak.assert_not_called()
        page._blackbox.trigger_save.assert_not_called()
        print("✅ 目标在远距离未触发越界 TTS 报警和录影存档")
        
        # 2. 目标进入越界危险区 2.5m（警报阈值为 3.0m），触发 TTS 报警和录影
        dets_near = [
            {"track_id": 1, "class_name": "Person", "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 2.5}},
        ]
        page._on_dets_3d(dets_near)
        page._tts.speak.assert_called_once()
        page._blackbox.trigger_save.assert_called_once_with(reason="danger_Person_near")
        print(f"✅ 目标越界成功触发报警和黑匣子异常录制，播报内容: {page._tts.speak.call_args[0][0]}")
        page._tts.speak.reset_mock()
        
        # 3. 冷却时间内继续检测，被拦截
        page._on_dets_3d(dets_near)
        page._tts.speak.assert_not_called()
        # 确认在此冷却期间，黑匣子也不会被再次触发
        assert page._blackbox.trigger_save.call_count == 1
        print("✅ 越界报警与黑匣子录像的冷却过滤机制验证成功")
        
        page.close()
        return True
        
    except Exception as e:
        print(f"❌ 端到端集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_extrinsics():
    """测试相机外参 3D 物理世界坐标投影转换"""
    print("\n" + "=" * 60)
    print("测试相机外参 3D 物理世界坐标投影转换...")
    print("=" * 60)
    
    try:
        from yolov8.vision.depth_utils import pixel_to_3d
        from yolov8.gui.widgets.radar_3d_page import _DummyCfg
        
        # 1. 模拟没有外参（退化为相机坐标系）的情况
        cfg_none = _DummyCfg()
        cfg_none.update({
            "vision.camera.fx": 1000.0,
            "vision.camera.fy": 1000.0,
            "vision.camera.cx": 500.0,
            "vision.camera.cy": 500.0,
            "vision.camera.height_m": 0.0,
            "vision.camera.pitch_degrees": 0.0,
            "vision.camera.yaw_degrees": 0.0,
        })
        
        # u=500, v=500, depth=10m
        pos_none = pixel_to_3d(500, 500, 10.0, cfg_none)
        print(f"无外参转换结果 (u=500, v=500, depth=10m): {pos_none}")
        assert pos_none["x_m"] == 0.0
        assert pos_none["y_m"] == 0.0
        assert pos_none["z_m"] == 10.0
        
        # 2. 模拟有相机挂高和下俯视角的情况
        # 挂高 2.0m, 下俯 30.0 度
        cfg_ext = _DummyCfg()
        cfg_ext.update({
            "vision.camera.fx": 1000.0,
            "vision.camera.fy": 1000.0,
            "vision.camera.cx": 500.0,
            "vision.camera.cy": 500.0,
            "vision.camera.height_m": 2.0,
            "vision.camera.pitch_degrees": 30.0,
            "vision.camera.yaw_degrees": 0.0,
        })
        
        pos_ext = pixel_to_3d(500, 500, 10.0, cfg_ext)
        print(f"有外参转换结果 (挂高2.0m, 俯仰30°, u=500, v=500, depth=10m): {pos_ext}")
        # 在 30 度俯视下：
        # zc = 10m, yc = 0m, xc = 0m
        # z_w = zc * cos(30) - yc * sin(30) = 10 * 0.866 = 8.66m
        # y_w = height_m - (zc * sin(30) + yc * cos(30)) = 2.0 - (10 * 0.5 + 0) = -3.0m
        # x_w = 0m
        assert abs(pos_ext["z_m"] - 8.66) < 0.1
        assert abs(pos_ext["y_m"] - (-3.0)) < 0.1
        assert pos_ext["x_m"] == 0.0
        print("✅ 俯仰角外参世界坐标反投影测试通过")
        
        # 3. 模拟左右偏航的情况
        # 挂高 2.0m, 下俯 30.0 度, 偏航 45.0 度
        cfg_yaw = _DummyCfg()
        cfg_yaw.update({
            "vision.camera.fx": 1000.0,
            "vision.camera.fy": 1000.0,
            "vision.camera.cx": 500.0,
            "vision.camera.cy": 500.0,
            "vision.camera.height_m": 2.0,
            "vision.camera.pitch_degrees": 30.0,
            "vision.camera.yaw_degrees": 45.0,
        })
        pos_yaw = pixel_to_3d(500, 500, 10.0, cfg_yaw)
        print(f"有偏航外参转换结果 (偏航45°, u=500, v=500, depth=10m): {pos_yaw}")
        # x_w = z_temp * sin(45) = 8.66 * 0.7071 = 6.12m
        # z_w = z_temp * cos(45) = 8.66 * 0.7071 = 6.12m
        assert abs(pos_yaw["x_m"] - 6.12) < 0.1
        assert abs(pos_yaw["z_m"] - 6.12) < 0.1
        print("✅ 偏航角外参世界坐标反投影测试通过")
        
        return True
    except Exception as e:
        print(f"❌ 相机外参反投影测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("3D功能全面集成测试")
    print("=" * 60)
    
    results = []
    
    results.append(("导入测试", test_imports()))
    results.append(("卡尔曼追踪器测试", test_tracker()))
    results.append(("外参物理坐标反投影测试", test_extrinsics()))
    results.append(("GUI组件实例化测试", test_gui_components()))
    results.append(("端到端联动集成测试", test_integration()))
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{name:25s} {status}")
        
    success = sum(1 for _, p in results if p)
    total = len(results)
    
    print("-" * 60)
    print(f"总计: {success}/{total} 通过 ({success/total*100:.1f}%)")
    print("=" * 60)
    
    return success == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
