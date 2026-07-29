#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置向导
交互式配置 Ultralytics YOLOv8 环境
"""

import os
import sys
from pathlib import Path
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def print_header(text):
    """打印标题"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)


def print_step(step, text):
    """打印步骤"""
    print(f"\n[{step}] {text}")


def get_input(prompt, default=None, choices=None):
    """获取用户输入"""
    if default:
        prompt = f"{prompt} [{default}]"
    
    if choices:
        print(f"  可选项: {', '.join(choices)}")
    
    value = input(f"  {prompt}: ").strip()
    
    if not value and default:
        return default
    
    if choices and value not in choices:
        print(f"  ⚠️  无效选项，使用默认值: {default}")
        return default
    
    return value


def check_dependencies():
    """检查依赖"""
    print_step("1/5", "检查依赖")
    
    dependencies = {
        'torch': 'PyTorch',
        'PIL': 'Pillow',
        'transformers': 'Transformers',
        'click': 'Click'
    }
    
    missing = []
    
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name} (缺失)")
            missing.append(name)
    
    if missing:
        print(f"\n  ⚠️  缺少依赖: {', '.join(missing)}")
        install = get_input("是否安装缺失的依赖?", default="y", choices=["y", "n"])
        
        if install == "y":
            import subprocess
            for dep in missing:
                print(f"\n  安装 {dep}...")
                subprocess.run([sys.executable, "-m", "pip", "install", dep.lower()])
    else:
        print("\n  ✅ 所有依赖已安装")

    # P0: Windows 特殊依赖检查 (bitsandbytes)
    if sys.platform == "win32":
        try:
            __import__("bitsandbytes")
            print("  ✅ bitsandbytes (Windows 已就绪)")
        except ImportError:
            print("\n  ⚠️  检测到 Windows 环境且缺少 bitsandbytes (VLM 本地推理必需)")
            print("  提示: 官方 bitsandbytes 不直接支持 Windows，建议安装由社区维护的二进制版本。")
            install_bnb = get_input("是否尝试安装 bitsandbytes-windows?", default="y", choices=["y", "n"])
            if install_bnb == "y":
                import subprocess
                print("\n  正在安装 bitsandbytes-windows...")
                subprocess.run([sys.executable, "-m", "pip", "install", "bitsandbytes-windows"])
                print("  ✅ 安装尝试完成。如果仍报错，请确保已安装 Visual C++ Build Tools。")


def configure_vlm_backend():
    """配置 VLM 后端"""
    print_step("2/5", "配置 VLM 后端")
    
    print("\n  可用的 VLM 后端:")
    print("    1. MiniCPM-V (本地，需要下载模型)")
    print("    2. LLaVA (本地，需要下载模型)")
    print("    3. Claude (API，需要 API 密钥)")
    print("    4. Gemini (API，需要 API 密钥)")
    print("    5. OpenAI (API，需要 API 密钥)")
    print("    6. Mock (测试用)")
    
    backend = get_input(
        "选择默认后端",
        default="1",
        choices=["1", "2", "3", "4", "5", "6"]
    )
    
    backend_map = {
        "1": "minicpm",
        "2": "llava",
        "3": "claude",
        "4": "gemini",
        "5": "openai",
        "6": "mock"
    }
    
    backend_name = backend_map[backend]
    
    config = {"default_backend": backend_name}
    
    # 配置本地模型
    if backend_name in ["minicpm", "llava"]:
        model_path = get_input(
            f"输入 {backend_name.upper()} 模型路径",
            default=f"models/{backend_name}"
        )
        config["model_path"] = model_path
        
        # 检查模型是否存在
        if not Path(model_path).exists():
            print(f"\n  ⚠️  模型路径不存在: {model_path}")
            download = get_input("是否下载模型?", default="y", choices=["y", "n"])
            
            if download == "y":
                print("\n  请运行以下命令下载模型:")
                print(f"    python tools/download_vlm_models.py --model {backend_name}")
    
    # 配置 API 密钥
    elif backend_name in ["claude", "gemini", "openai"]:
        api_key_env = {
            "claude": "ANTHROPIC_API_KEY",
            "gemini": "GOOGLE_API_KEY",
            "openai": "OPENAI_API_KEY"
        }
        
        env_var = api_key_env[backend_name]
        
        if os.getenv(env_var):
            print(f"\n  ✅ 已检测到 {env_var}")
        else:
            print(f"\n  ⚠️  未检测到 {env_var}")
            api_key = get_input(f"输入 {backend_name.upper()} API 密钥 (留空跳过)")
            
            if api_key:
                # 保存到 .env 文件
                env_file = project_root / ".env"
                with open(env_file, "a") as f:
                    f.write(f"\n{env_var}={api_key}\n")
                print("  ✅ API 密钥已保存到 .env 文件")
    
    return config


def configure_performance():
    """配置性能选项"""
    print_step("3/5", "配置性能选项")
    
    config = {}
    
    # 批处理大小
    batch_size = get_input("批处理大小", default="8")
    config["batch_size"] = int(batch_size)
    
    # 缓存
    use_cache = get_input("启用缓存?", default="y", choices=["y", "n"])
    config["use_cache"] = (use_cache == "y")
    
    if config["use_cache"]:
        cache_dir = get_input("缓存目录", default=".cache/vlm")
        config["cache_dir"] = cache_dir
    
    # 量化
    use_quantization = get_input("启用模型量化?", default="n", choices=["y", "n"])
    config["use_quantization"] = (use_quantization == "y")
    
    if config["use_quantization"]:
        quant_bits = get_input("量化位数", default="8", choices=["4", "8"])
        config["quantization_bits"] = int(quant_bits)
    
    # 预热
    warmup = get_input("启用模型预热?", default="y", choices=["y", "n"])
    config["warmup_on_init"] = (warmup == "y")
    
    return config


def configure_output():
    """配置输出选项"""
    print_step("4/5", "配置输出选项")
    
    config = {}
    
    # 输出目录
    output_dir = get_input("默认输出目录", default="outputs")
    config["output_dir"] = output_dir
    
    # 创建目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 日志级别
    log_level = get_input(
        "日志级别",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    config["log_level"] = log_level
    
    return config


def save_config(config):
    """保存配置"""
    print_step("5/5", "保存配置")
    
    config_file = project_root / "config" / "user_config.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"\n  ✅ 配置已保存到: {config_file}")


def run_setup_wizard():
    """运行配置向导"""
    print_header("🚀 Ultralytics YOLOv8 配置向导")
    
    print("\n欢迎使用 Ultralytics YOLOv8!")
    print("本向导将帮助您配置 YOLOv8 环境。\n")
    
    # 检查依赖
    check_dependencies()
    
    # 配置 VLM 后端
    vlm_config = configure_vlm_backend()
    
    # 配置性能
    perf_config = configure_performance()
    
    # 配置输出
    output_config = configure_output()
    
    # 合并配置
    config = {
        "vlm": vlm_config,
        "performance": perf_config,
        "output": output_config
    }
    
    # 保存配置
    save_config(config)
    
    # 完成
    print_header("✅ 配置完成")
    
    print("\n下一步:")
    print("  1. 如果选择了本地模型，请下载模型")
    print("  2. 运行示例: python examples/vlm_examples.py")
    print("  3. 使用 CLI: python -m yolov8.cli vlm analyze image.jpg")
    print("\n感谢使用 Ultralytics YOLOv8!\n")


if __name__ == "__main__":
    run_setup_wizard()
