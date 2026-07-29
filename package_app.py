#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 视觉中枢 自动打包发布脚本
"""
import os
import sys
import shutil
import subprocess
from importlib import import_module

def check_pyinstaller():
    try:
        import_module("PyInstaller")
        print("PyInstaller 已安装。")
        return True
    except ImportError:
        print("未检测到 PyInstaller，正在尝试自动安装...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
            print("PyInstaller 安装成功。")
            return True
        except Exception as e:
            print(f"安装 PyInstaller 失败: {e}，请手动执行 pip install pyinstaller")
            return False

def package():
    if not check_pyinstaller():
        sys.exit(1)

    print("开始打包 YOLO 视觉中枢 GUI 应用程序...")

    # 定义路径
    entry_point = os.path.abspath("yolov8/gui/main.py")
    dist_dir = os.path.abspath("dist")
    build_dir = os.path.abspath("build")

    # 清理历史打包产物
    if os.path.exists(dist_dir):
        print(f"清理旧的 dist 目录: {dist_dir}")
        shutil.rmtree(dist_dir)
    if os.path.exists(build_dir):
        print(f"清理旧的 build 目录: {build_dir}")
        shutil.rmtree(build_dir)

    # PyInstaller 命令行参数
    # --onedir: 文件夹打包，利于快速加载与灵活修改配置文件
    # --noconsole: 运行时隐藏 CMD 窗口
    # --name: 应用程序输出名称
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--noconsole",
        "--name=YOLO_Vision_Center",
        f"--paths={os.path.abspath('.')}",
    ]

    hidden_imports = [
        "yolov8.utils.ops_asset",
        "yolov8.utils.ops_inbox",
        "yolov8.utils.ops_policy",
        "yolov8.utils.ops_governance_acceptance",
        "yolov8.utils.ops_governance_delivery",
        "yolov8.utils.ops_governance_field_delivery",
        "yolov8.utils.ops_governance_runtime",
        "yolov8.utils.ops_governance",
        "yolov8.utils.ops_release_review",
        "yolov8.utils.ops_multi_site_effect",
        "yolov8.utils.ops_dataset_augmentation",
        "yolov8.utils.ops_governance_followups",
        "yolov8.utils.ops_feature_hub_compat",
        "yolov8.utils.ops_asset_ab",
        "yolov8.plugins.ocr_engine",
        "yolov8.plugins.anomaly_detector",
    ]

    # 动态搜集所有可能被延迟/按需加载的 yolov8 子模块，确保 PyInstaller 不会漏掉它们
    try:
        sys.path.insert(0, os.path.abspath("."))
        
        # 1. 搜集 yolov8.utils 中的延迟加载模块
        from yolov8.utils import _MODULE_REMAP
        for val in _MODULE_REMAP.values():
            if val not in hidden_imports:
                hidden_imports.append(val)
                
        # 2. 搜集 ops_feature_hub 动态代理的子模块
        from yolov8.utils.ops_feature_hub_compat_delegates import _DELEGATE_GROUPS
        for mod_name in _DELEGATE_GROUPS.keys():
            full_mod = f"yolov8.utils.{mod_name}"
            if full_mod not in hidden_imports:
                hidden_imports.append(full_mod)
                
        # 3. 收集整个 yolov8.governance 物理包下的所有业务模块，确保不漏掉治理子模块
        gov_dir = os.path.abspath("yolov8/governance")
        if os.path.exists(gov_dir):
            for f_name in os.listdir(gov_dir):
                if f_name.endswith(".py") and not f_name.startswith("__"):
                    mod_name = f_name[:-3]
                    full_gov_mod = f"yolov8.governance.{mod_name}"
                    if full_gov_mod not in hidden_imports:
                        hidden_imports.append(full_gov_mod)

        # 5. 收集整个 yolov8.apps 物理包下的所有业务模块，确保不漏掉解耦后的应用层组件
        apps_dir = os.path.abspath("yolov8/apps")
        if os.path.exists(apps_dir):
            for root_dir, _, files in os.walk(apps_dir):
                for f_name in files:
                    if f_name.endswith(".py") and not f_name.startswith("__"):
                        rel_path = os.path.relpath(os.path.join(root_dir, f_name), apps_dir)
                        mod_parts = os.path.splitext(rel_path)[0].replace(os.sep, ".")
                        full_apps_mod = f"yolov8.apps.{mod_parts}"
                        if full_apps_mod not in hidden_imports:
                            hidden_imports.append(full_apps_mod)

        # 6. 搜集 yolov8.core 中 _ATTRIBUTE_REMAP 的延迟加载源模块
        try:
            from yolov8.core import _ATTRIBUTE_REMAP
            for mod_path, _ in _ATTRIBUTE_REMAP.values():
                if mod_path not in hidden_imports:
                    hidden_imports.append(mod_path)
        except Exception as attr_err:
            print(f"[WARNING] 动态收集 yolov8.core 延迟导入失败: {attr_err}")

        # 7. 转换清洗：SysPathProxyImporter 运行时重定向拦截
        #    将所有 yolov8.utils.ops_governance_xxx 映射为物理存在的 yolov8.governance.ops_governance_xxx
        cleaned_hidden_imports = []
        for imp in hidden_imports:
            if imp.startswith("yolov8.utils.ops_governance"):
                imp = imp.replace("yolov8.utils.ops_governance", "yolov8.governance.ops_governance")
            if imp not in cleaned_hidden_imports:
                cleaned_hidden_imports.append(imp)
        hidden_imports = cleaned_hidden_imports
        
        print(f"动态收集完成，共加载 {len(hidden_imports)} 个隐藏导入子模块。")
    except Exception as e:
        print(f"[WARNING] 动态分析隐藏导入失败: {e}")

    for hi in hidden_imports:
        cmd.append(f"--hidden-import={hi}")

    cmd.append(entry_point)


    print(f"执行打包命令: {' '.join(cmd)}")
    try:
        subprocess.check_call(cmd)
        print("\nPyInstaller 编译生成成功！")
    except subprocess.CalledProcessError as e:
        print(f"\nPyInstaller 编译失败: {e}")
        sys.exit(1)

    # ── 拷贝配置文件 ──
    app_output_dir = os.path.join(dist_dir, "YOLO_Vision_Center")
    src_config = os.path.abspath("config.yaml")
    dest_config = os.path.join(app_output_dir, "config.yaml")

    if os.path.exists(src_config):
        print(f"正在拷贝外部配置文件 {src_config} -> {dest_config}")
        shutil.copy2(src_config, dest_config)
    else:
        print("未能在项目根目录找到 config.yaml，请注意手动补全！")

    # ── 拷贝 QSS 样式表 ──
    src_styles = os.path.abspath("yolov8/gui/styles")
    dest_styles = os.path.join(app_output_dir, "styles")
    if os.path.exists(src_styles):
        print(f"正在拷贝外置 QSS 样式表 {src_styles} -> {dest_styles}")
        if os.path.exists(dest_styles):
            shutil.rmtree(dest_styles)
        shutil.copytree(src_styles, dest_styles)
    else:
        print("[WARNING] 未能在项目根目录找到 yolov8/gui/styles！")

    # ── 校验打包产物 ──
    exe_name = "YOLO_Vision_Center.exe" if sys.platform == "win32" else "YOLO_Vision_Center"
    exe_path = os.path.join(app_output_dir, exe_name)

    if os.path.exists(exe_path) and os.path.exists(dest_config):
        print("\n========= 打包自检成功 =========")
        print(f"1. 独立可执行程序路径: {exe_path}")
        print(f"2. 配置文件位置: {dest_config}")
        print("\n[SUCCESS] 阶段四打包发布校验通过，程序已准备就绪！")
    else:
        print("\n[FAIL] 打包不完整，缺少关键的 exe 文件或配置文件！")
        sys.exit(1)

if __name__ == "__main__":
    package()
