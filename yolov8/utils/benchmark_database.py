#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准数据库系统
存储、检索和对比历史性能数据
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import statistics


class BenchmarkDatabase:
    """性能基准数据库"""
    
    def __init__(self, cfg=None, db_path: Optional[Path] = None):
        """
        初始化数据库
        
        Args:
            cfg: 全局 ConfigManager 实例
            db_path: 数据库文件路径，默认依赖 cfg 参数
        """
        if db_path is None and isinstance(cfg, (str, os.PathLike, Path)):
            db_path = Path(cfg)
            cfg = None

        self.cfg = cfg if hasattr(cfg, "get") else None
        if db_path is None:
            if self.cfg:
                base_dir = self.cfg.get("paths.root", str(Path(__file__).parent.parent.parent))
            else:
                base_dir = str(Path(__file__).parent.parent.parent)
            db_path = Path(base_dir) / "benchmarks.db"
        
        self.db_path = db_path
        self.conn = None
        import threading
        # 🔴 [并发控制]: 给定一把大库互斥锁以防 AutoML 疯狂调用压崩它
        self._lock = threading.Lock()
        self._init_database()
    
    def _init_database(self):
        """初始化数据库表"""
        with self._lock:
            # 🔴 [并发控制]: 添加 check_same_thread=False 让该单例在多个 FastAPI 协程/线程里能被安全持用
            # 添加 timeout=15 给予内部重试机制而不是一秒抛出 Database is locked
            self.conn = sqlite3.connect(
                str(self.db_path), 
                check_same_thread=False,
                timeout=15.0
            )
            cursor = self.conn.cursor()
            
            # 创建基准测试表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    module TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    git_commit TEXT,
                    hardware_info TEXT,
                    additional_info TEXT
                )
            ''')
            
            # 创建基准阈值表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS thresholds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    module TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    min_value REAL,
                    max_value REAL,
                    target_value REAL,
                    UNIQUE(category, module, metric_name)
                )
            ''')
            
            self.conn.commit()
    
    def add_benchmark(
        self,
        category: str,
        module: str,
        metric_name: str,
        metric_value: float,
        unit: str,
        git_commit: Optional[str] = None,
        hardware_info: Optional[Dict] = None,
        additional_info: Optional[Dict] = None
    ) -> int:
        """
        添加基准测试数据
        """
        timestamp = datetime.now().isoformat()
        hw_info_json = json.dumps(hardware_info) if hardware_info else None
        add_info_json = json.dumps(additional_info) if additional_info else None
        
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO benchmarks (
                    category, module, metric_name, metric_value, unit,
                    timestamp, git_commit, hardware_info, additional_info
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                category, module, metric_name, metric_value, unit,
                timestamp, git_commit, hw_info_json, add_info_json
            ))
            
            self.conn.commit()
            return cursor.lastrowid
    
    def get_benchmarks(
        self,
        category: Optional[str] = None,
        module: Optional[str] = None,
        metric_name: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        查询基准测试数据
        """
        with self._lock:
            cursor = self.conn.cursor()
            
            query = "SELECT * FROM benchmarks WHERE 1=1"
            params = []
            
            if category:
                query += " AND category = ?"
                params.append(category)
            if module:
                query += " AND module = ?"
                params.append(module)
            if metric_name:
                query += " AND metric_name = ?"
                params.append(metric_name)
            
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            columns = [desc[0] for desc in cursor.description]
            results = []
            for row in rows:
                record = dict(zip(columns, row, strict=True))
                # 解析JSON字段
                if record.get('hardware_info'):
                    record['hardware_info'] = json.loads(record['hardware_info'])
                if record.get('additional_info'):
                    record['additional_info'] = json.loads(record['additional_info'])
                results.append(record)
            
            return results
    
    def get_statistics(
        self,
        category: str,
        module: str,
        metric_name: str,
        days: int = 30
    ) -> Dict[str, float]:
        """
        获取指标统计信息
        """
        with self._lock:
            cursor = self.conn.cursor()
            
            # 计算时间范围
            from_date = (datetime.now() - __import__('datetime').timedelta(days=days)).isoformat()
            
            cursor.execute('''
                SELECT metric_value FROM benchmarks
                WHERE category = ? AND module = ? AND metric_name = ?
                AND timestamp >= ?
            ''', (category, module, metric_name, from_date))
            
            values = [row[0] for row in cursor.fetchall()]
            
            if not values:
                return {}
            
            return {
                'mean': statistics.mean(values),
                'min': min(values),
                'max': max(values),
                'stddev': statistics.stdev(values) if len(values) > 1 else 0,
                'count': len(values)
            }
    
    def set_threshold(
        self,
        category: str,
        module: str,
        metric_name: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        target_value: Optional[float] = None
    ):
        """
        设置性能阈值
        """
        with self._lock:
            cursor = self.conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO thresholds (
                    category, module, metric_name, min_value, max_value, target_value
                ) VALUES (?, ?, ?, ?, ?, ?)
            ''', (category, module, metric_name, min_value, max_value, target_value))
            
            self.conn.commit()
    
    def check_regression(
        self,
        category: str,
        module: str,
        metric_name: str,
        current_value: float
    ) -> Dict[str, Any]:
        """
        检查性能回归
        
        Args:
            category: 类别
            module: 模块
            metric_name: 指标名称
            current_value: 当前值
        
        Returns:
            回归检查结果
        """
        cursor = self.conn.cursor()
        
        # 获取阈值
        cursor.execute('''
            SELECT min_value, max_value, target_value FROM thresholds
            WHERE category = ? AND module = ? AND metric_name = ?
        ''', (category, module, metric_name))
        
        threshold = cursor.fetchone()
        
        # 获取历史统计
        stats = self.get_statistics(category, module, metric_name, days=30)
        
        result = {
            'current_value': current_value,
            'passed': True,
            'warnings': [],
            'errors': []
        }
        
        if threshold:
            min_val, max_val, target_val = threshold
            
            if min_val is not None and current_value < min_val:
                result['passed'] = False
                result['errors'].append(f"值 {current_value} 低于最小阈值 {min_val}")
            
            if max_val is not None and current_value > max_val:
                result['passed'] = False
                result['errors'].append(f"值 {current_value} 超过最大阈值 {max_val}")
            
            if target_val is not None:
                deviation = abs(current_value - target_val) / target_val
                max_deviation = float(self.cfg.get("benchmark.max_deviation_ratio", 0.1)) if self.cfg else 0.1
                if deviation > max_deviation:  # 允许偏差
                    result['warnings'].append(f"值偏离目标 {target_val} 超过 {max_deviation*100}%")
        
        if stats:
            # 检查是否偏离历史平均值
            if 'mean' in stats and 'stddev' in stats:
                z_score = abs(current_value - stats['mean']) / (stats['stddev'] + 1e-10)
                max_z_score = float(self.cfg.get("benchmark.max_z_score", 2.0)) if self.cfg else 2.0
                if z_score > max_z_score:  # 超过许可标准差
                    result['warnings'].append(f"值偏离历史平均值 {stats['mean']:.2f} 超过 {max_z_score} 个标准差")
        
        result['statistics'] = stats
        result['threshold'] = threshold
        
        return result
    
    def export_to_json(self, output_path: Path, category: Optional[str] = None):
        """
        导出数据为JSON
        
        Args:
            output_path: 输出文件路径
            category: 类别过滤
        """
        benchmarks = self.get_benchmarks(category=category, limit=10000)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(benchmarks, f, indent=2, ensure_ascii=False)
    
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()
        return False


# 使用示例
if __name__ == '__main__':
    # 创建数据库实例
    with BenchmarkDatabase() as db:
        # 添加推理基准
        db.add_benchmark(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            metric_value=145.3,
            unit='frames/sec',
            hardware_info={'gpu': 'RTX 3090', 'cpu': 'i9-12900K'}
        )
        
        # 设置阈值
        db.set_threshold(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            min_value=100,
            target_value=150
        )
        
        # 检查回归
        result = db.check_regression(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            current_value=145.3
        )
        
        print(f"回归检查结果: {result}")
        
        # 查询统计
        stats = db.get_statistics(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            days=30
        )
        
        print(f"统计信息: {stats}")
