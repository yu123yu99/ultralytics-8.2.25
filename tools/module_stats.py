#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块性能监控工具
用于分析和优化模块加载性能
"""

def print_module_stats():
    """打印模块加载统计信息"""
    try:
        from yolov8.utils import get_module_load_stats
        
        stats = get_module_load_stats()
        
        if not stats:
            print("📊 暂无模块加载统计数据")
            return
        
        print("\n" + "="*60)
        print("📊 模块加载性能统计")
        print("="*60)
        print(f"{'模块名':<30} {'使用次数':<10} {'总时间(ms)':<12} {'平均时间(ms)':<12}")
        print("-"*60)
        
        for name, data in stats.items():
            print(f"{name:<30} {data['count']:<10} {data['total_time_ms']:<12.2f} {data['avg_time_ms']:<12.2f}")
        
        print("="*60)
        print(f"总计: {len(stats)} 个模块")
        print()
        
    except Exception as e:
        print(f"❌ 获取统计信息失败: {e}")


def save_stats():
    """保存模块统计信息到磁盘"""
    try:
        from yolov8.utils import save_module_cache
        save_module_cache()
        print("✅ 统计信息已保存到 ~/.yolov8/cache/module_stats.json")
    except Exception as e:
        print(f"❌ 保存失败: {e}")


def load_stats():
    """从磁盘加载模块统计信息"""
    try:
        from yolov8.utils import load_module_cache
        stats = load_module_cache()
        
        if not stats:
            print("📊 暂无历史统计数据")
            return
        
        print("\n" + "="*60)
        print("📊 历史模块加载统计")
        print("="*60)
        print(f"{'模块名':<30} {'使用次数':<10} {'总时间(ms)':<12} {'平均时间(ms)':<12}")
        print("-"*60)
        
        for name, data in stats.items():
            print(f"{name:<30} {data['count']:<10} {data['total_time_ms']:<12.2f} {data['avg_time_ms']:<12.2f}")
        
        print("="*60)
        print(f"总计: {len(stats)} 个模块")
        print()
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法:")
        print("  python module_stats.py show   - 显示当前会话统计")
        print("  python module_stats.py save   - 保存统计到磁盘")
        print("  python module_stats.py load   - 加载历史统计")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "show":
        print_module_stats()
    elif command == "save":
        save_stats()
    elif command == "load":
        load_stats()
    else:
        print(f"❌ 未知命令: {command}")
        sys.exit(1)
