#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI快捷键功能验证脚本

验证快捷键设置对话框整合后的功能
"""

from pathlib import Path
import sys

def verify_gui_shortcut_integration():
    """验证GUI快捷键整合"""
    print("="*60)
    print("GUI快捷键设置整合验证")
    print("="*60)
    
    project_root = Path(__file__).parent.parent
    
    results = {
        'file_cleanup': False,
        'enhanced_exists': False,
        'references_updated': False,
        'import_test': False
    }
    
    # 1. 验证冗余文件已删除
    print("\n[1] 检查冗余文件删除...")
    old_dialog = project_root / 'yolov8' / 'gui' / 'dialogs' / 'shortcut_settings_dialog.py'
    if not old_dialog.exists():
        print("✅ 冗余文件已删除: shortcut_settings_dialog.py")
        results['file_cleanup'] = True
    else:
        print("❌ 冗余文件仍存在")
    
    # 2. 验证增强版文件存在
    print("\n[2] 检查增强版对话框...")
    enhanced_dialog = project_root / 'yolov8' / 'gui' / 'dialogs' / 'shortcut_settings_dialog_enhanced.py'
    if enhanced_dialog.exists():
        size = enhanced_dialog.stat().st_size
        lines = len(enhanced_dialog.read_text(encoding='utf-8').splitlines())
        print(f"✅ 增强版文件存在: {lines}行, {size}字节")
        results['enhanced_exists'] = True
    else:
        print("❌ 增强版文件缺失")
    
    # 3. 验证引用已更新
    print("\n[3] 检查引用更新...")
    window_file = project_root / 'yolov8' / 'gui' / 'main_window' / 'window.py'
    settings_file = project_root / 'yolov8' / 'gui' / 'dialogs' / 'settings_center_dialog.py'
    
    updated_count = 0
    if window_file.exists():
        content = window_file.read_text(encoding='utf-8')
        if 'shortcut_settings_dialog_enhanced' in content:
            print("✅ window.py 引用已更新")
            updated_count += 1
        else:
            print("⚠️  window.py 引用未更新")
    
    if settings_file.exists():
        content = settings_file.read_text(encoding='utf-8')
        if 'shortcut_settings_dialog_enhanced' in content:
            print("✅ settings_center_dialog.py 引用已更新")
            updated_count += 1
        else:
            print("⚠️  settings_center_dialog.py 引用未更新")
    
    if updated_count >= 2:
        results['references_updated'] = True
    
    # 4. 测试导入
    print("\n[4] 测试模块导入...")
    try:
        sys.path.insert(0, str(project_root))
        from yolov8.gui.dialogs.shortcut_settings_dialog_enhanced import ShortcutSettingsDialogEnhanced
        print("✅ 增强版对话框导入成功")
        print(f"   类名: {ShortcutSettingsDialogEnhanced.__name__}")
        results['import_test'] = True
    except Exception as e:
        print(f"❌ 导入失败: {e}")
    
    # 总结
    print("\n" + "="*60)
    print("验证结果总结")
    print("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check, result in results.items():
        status = "✅" if result else "❌"
        print(f"{status} {check}")
    
    print(f"\n通过: {passed}/{total}")
    
    if passed == total:
        print("\n✅ GUI整合验证全部通过！")
        print("\n后续步骤:")
        print("1. 启动GUI: python main.py")
        print("2. 打开 设置 → 快捷键设置")
        print("3. 验证增强版功能:")
        print("   - 搜索框可用")
        print("   - 多标签布局")
        print("   - 导入/导出按钮")
        print("   - 冲突检测")
        return 0
    else:
        print("\n⚠️  部分验证未通过")
        return 1


if __name__ == '__main__':
    sys.exit(verify_gui_shortcut_integration())
