# 测试依赖安装脚本

"""
安装项目测试所需的依赖包
"""

import subprocess
import sys

def install_test_dependencies():
    """安装测试依赖"""
    
    dependencies = [
        'pytest>=7.0.0',
        'pytest-cov>=4.0.0',
        'scikit-learn>=1.0.0',  # 用于主动学习的K-means聚类
        'watchdog>=2.0.0',       # 用于配置热重载的文件监听
    ]
    
    print("=" * 60)
    print("开始安装测试依赖...")
    print("=" * 60)
    
    for dep in dependencies:
        print(f"\n正在安装: {dep}")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", dep],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            print(f"✅ {dep} 安装成功")
        except subprocess.CalledProcessError as e:
            print(f"❌ {dep} 安装失败: {e}")
            return False
    
    print("\n" + "=" * 60)
    print("所有测试依赖安装完成！")
    print("=" * 60)
    
    # 验证安装
    print("\n验证已安装的包:")
    subprocess.call([sys.executable, "-m", "pip", "list"])
    
    return True

if __name__ == '__main__':
    success = install_test_dependencies()
    sys.exit(0 if success else 1)
