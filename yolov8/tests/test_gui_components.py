#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI组件自动化测试脚本
验证所有新增GUI组件是否正常工作
"""

import sys
from importlib import import_module
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def test_imports():
    """测试所有导入是否正常"""
    print("=" * 60)
    print("1. 测试模块导入...")
    print("=" * 60)

    tests = []

    # 测试配置编辑器
    try:
        module = import_module("yolov8.gui.widgets.config_editor")
        assert module.ConfigEditorWidget is not None

        print("✅ ConfigEditorWidget 导入成功")
        tests.append(("ConfigEditorWidget", True, None))
    except Exception as e:
        print(f"❌ ConfigEditorWidget 导入失败: {e}")
        tests.append(("ConfigEditorWidget", False, str(e)))

    # 测试优化工具
    try:
        module = import_module("yolov8.gui.widgets.optimization_tools")
        assert module.OptimizationToolsWidget is not None

        print("✅ OptimizationToolsWidget 导入成功")
        tests.append(("OptimizationToolsWidget", True, None))
    except Exception as e:
        print(f"❌ OptimizationToolsWidget 导入失败: {e}")
        tests.append(("OptimizationToolsWidget", False, str(e)))

    # 测试UI Builder
    try:
        module = import_module("yolov8.gui.main_window.ui_builder")
        assert module.UIBuilder is not None

        print("✅ UIBuilder 导入成功")
        tests.append(("UIBuilder", True, None))
    except Exception as e:
        print(f"❌ UIBuilder 导入失败: {e}")
        tests.append(("UIBuilder", False, str(e)))

    return tests


def test_widget_creation():
    """测试组件创建"""
    print("\n" + "=" * 60)
    print("2. 测试组件创建...")
    print("=" * 60)

    tests = []

    try:
        from PySide6.QtWidgets import QApplication
        from yolov8.gui.widgets.config_editor import ConfigEditorWidget

        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        # 创建配置编辑器
        widget = ConfigEditorWidget()
        print("✅ ConfigEditorWidget 创建成功")
        tests.append(("ConfigEditorWidget创建", True, None))

        # 检查关键组件
        assert hasattr(widget, "mixed_precision_cb"), "缺少混合精度复选框"
        assert hasattr(widget, "backend_combo"), "缺少后端选择框"
        assert hasattr(widget, "save_btn"), "缺少保存按钮"
        print("  ✓ 关键UI组件完整")

    except Exception as e:
        print(f"❌ ConfigEditorWidget 创建失败: {e}")
        tests.append(("ConfigEditorWidget创建", False, str(e)))

    try:
        from yolov8.gui.widgets.optimization_tools import OptimizationToolsWidget

        # 创建优化工具
        widget = OptimizationToolsWidget()
        print("✅ OptimizationToolsWidget 创建成功")
        tests.append(("OptimizationToolsWidget创建", True, None))

        # 检查关键组件
        assert hasattr(widget, "pruning_btn"), "缺少剪枝按钮"
        assert hasattr(widget, "quant_btn"), "缺少量化按钮"
        assert hasattr(widget, "progress_bar"), "缺少进度条"
        print("  ✓ 关键UI组件完整")

    except Exception as e:
        print(f"❌ OptimizationToolsWidget 创建失败: {e}")
        tests.append(("OptimizationToolsWidget创建", False, str(e)))

    return tests


def test_dependencies():
    """测试依赖库"""
    print("\n" + "=" * 60)
    print("3. 测试依赖库...")
    print("=" * 60)

    tests = []

    deps = [
        ("PySide6", "PySide6.QtWidgets"),
        ("PyYAML", "yaml"),
        ("PyTorch", "torch"),
    ]

    for name, module in deps:
        try:
            __import__(module)
            print(f"✅ {name} 已安装")
            tests.append((name, True, None))
        except ImportError:
            print(f"❌ {name} 未安装")
            tests.append((name, False, "未安装"))

    return tests


def test_config_file():
    """测试配置文件"""
    print("\n" + "=" * 60)
    print("4. 测试配置文件...")
    print("=" * 60)

    tests = []

    config_path = Path("config.yaml")
    if not config_path.exists():
        config_path = Path("config.example.yaml")

    if config_path.exists():
        print(f"✅ 配置文件存在: {config_path}")
        tests.append(("配置文件", True, None))

        try:
            import yaml

            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            assert isinstance(config, dict), "配置文件顶层必须是映射"
            print("✅ 配置文件格式正确")
            tests.append(("配置格式", True, None))
        except Exception as e:
            print(f"❌ 配置文件格式错误: {e}")
            tests.append(("配置格式", False, str(e)))
    else:
        print("❌ 配置文件不存在")
        tests.append(("配置文件", False, "不存在"))

    return tests


def generate_report(all_tests):
    """生成测试报告"""
    print("\n" + "=" * 60)
    print("测试报告")
    print("=" * 60)

    total = len(all_tests)
    passed = sum(1 for _, success, _ in all_tests if success)
    failed = total - passed

    print(f"\n总测试数: {total}")
    print(f"✅ 通过: {passed}")
    print(f"❌ 失败: {failed}")
    print(f"成功率: {passed / total * 100:.1f}%")

    if failed > 0:
        print("\n失败的测试:")
        for name, success, error in all_tests:
            if not success:
                print(f"  ❌ {name}: {error}")

    return failed == 0


def main():
    """主测试函数"""
    print("🧪 开始GUI组件自动化测试")
    print("=" * 60)

    all_tests = []

    # 1. 测试导入
    all_tests.extend(test_imports())

    # 2. 测试依赖
    all_tests.extend(test_dependencies())

    # 3. 测试配置文件
    all_tests.extend(test_config_file())

    # 4. 测试组件创建（如果依赖都OK）
    if all(success for _, success, _ in all_tests):
        all_tests.extend(test_widget_creation())
    else:
        print("\n⚠️ 跳过组件创建测试（因为依赖测试失败）")

    # 生成报告
    success = generate_report(all_tests)

    if success:
        print("\n🎉 所有测试通过！GUI组件可以正常使用")
        print("\n💡 运行GUI:")
        print("   python main.py")
    else:
        print("\n⚠️ 部分测试失败，请检查错误信息")
        print("\n💡 常见问题修复:")
        print("   1. 安装依赖: pip install PySide6 PyYAML")
        print("   2. 创建配置: cp config.example.yaml config.yaml")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
