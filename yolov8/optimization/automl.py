#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型自动调参（AutoML）模块
自动搜索最优超参数，支持网格搜索、随机搜索、贝叶斯优化
"""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import json

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False


class AutoMLTuner:
    """
    自动调参器
    使用多种策略搜索最优超参数
    """
    
    def __init__(
        self,
        cfg=None,
        model_path: str = None,
        data_config: str = None,
        search_strategy: str = 'grid',  # 'grid', 'random', 'bayesian'
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化自动调参器
        
        Args:
            cfg: 全局 ConfigManager
            model_path: 模型路径
            data_config: 数据集配置文件路径
            search_strategy: 搜索策略 ('grid', 'random', 'bayesian')
            logger: 日志记录器
        """
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics未安装，无法使用AutoML功能")
        
        self.model_path = model_path
        self.data_config = data_config
        self.search_strategy = search_strategy
        self.logger = logger or logging.getLogger(__name__)
        self.cfg = cfg
        
        # 搜索结果
        self.search_results: List[Dict[str, Any]] = []
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: float = 0.0
        
        # ✅ 增强：早停机制，支持自适应外部配置管理
        self.early_stopping_enabled = True
        self.early_stopping_patience = int(self.cfg.get("automl.early_stopping_patience", 5)) if self.cfg else 5
        self.early_stopping_min_delta = float(self.cfg.get("automl.early_stopping_min_delta", 0.001)) if self.cfg else 0.001
        self.no_improvement_count = 0
        
        # ✅ 新增：AutoML统计
        self._total_trials = 0
        self._successful_trials = 0
        self._failed_trials = 0
        self._total_search_time = 0.0
        self._search_start_time = None
    
    def define_search_space(self) -> Dict[str, List[Any]]:
        """
        定义搜索空间
        
        Returns:
            搜索空间字典
        """
        return {
            'lr0': [0.0001, 0.0005, 0.001, 0.005, 0.01],
            'batch': [8, 16, 32, 64],
            'epochs': [50, 100, 200],
            'momentum': [0.8, 0.9, 0.95],
            'weight_decay': [0.0001, 0.0005, 0.001]
        }
    
    def grid_search(
        self,
        max_trials: int = 20,
        epochs_per_trial: int = 50
    ) -> Dict[str, Any]:
        """
        网格搜索
        
        Args:
            max_trials: 最大试验次数
            epochs_per_trial: 每次试验的训练轮数
            
        Returns:
            最佳参数和结果
        """
        self.logger.info("开始网格搜索...")
        
        self._search_start_time = time.time()
        search_space = self.define_search_space()
        trials = 0
        
        # 简化版网格搜索（只搜索关键参数）
        for lr0 in search_space['lr0'][:3]:  # 限制搜索范围
            for batch in search_space['batch'][:2]:
                if trials >= max_trials:
                    break
                
                params = {
                    'lr0': lr0,
                    'batch': batch,
                    'epochs': epochs_per_trial
                }
                
                try:
                    score = self._evaluate_params(params)
                    self._successful_trials += 1
                except Exception as e:
                    self.logger.error(f"试验失败: {e}")
                    score = 0.0
                    self._failed_trials += 1
                
                self._total_trials += 1
                
                self.search_results.append({
                    'params': params,
                    'score': score,
                    'trial': trials + 1
                })
                
                # ✅ 增强：早停检查
                improved = False
                if score > self.best_score + self.early_stopping_min_delta:
                    self.best_score = score
                    self.best_params = params
                    self.no_improvement_count = 0
                    improved = True
                else:
                    self.no_improvement_count += 1
                
                trials += 1
                self.logger.info(f"试验 {trials}/{max_trials}: lr0={lr0}, batch={batch}, score={score:.4f}, 改进: {improved}")
                
                # ✅ 增强：早停判断
                if self.early_stopping_enabled and self.no_improvement_count >= self.early_stopping_patience:
                    self.logger.info(f"早停触发: 连续 {self.early_stopping_patience} 次无改进")
                    break
        
        # ✅ 新增：更新搜索时间
        if self._search_start_time:
            self._total_search_time += time.time() - self._search_start_time
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'total_trials': trials,
            'results': self.search_results
        }
    
    def bayesian_search(
        self,
        n_calls: int = 10,
        epochs_per_trial: int = 50
    ) -> Dict[str, Any]:
        """
        贝叶斯优化搜索
        
        Args:
            n_calls: 调用次数
            epochs_per_trial: 每次试验的训练轮数
            
        Returns:
            最佳参数和结果
        """
        if not SKOPT_AVAILABLE:
            self.logger.warning("scikit-optimize未安装，回退到网格搜索")
            return self.grid_search(max_trials=n_calls, epochs_per_trial=epochs_per_trial)
        
        self.logger.info("开始贝叶斯优化搜索...")
        
        # 定义搜索空间
        dimensions = [
            Real(0.0001, 0.01, name='lr0'),
            Integer(8, 64, name='batch'),
            Real(0.8, 0.95, name='momentum'),
            Real(0.0001, 0.001, name='weight_decay')
        ]
        
        @use_named_args(dimensions=dimensions)
        def objective(**params):
            params['epochs'] = epochs_per_trial
            score = self._evaluate_params(params)
            return -score  # 最小化负分数（即最大化分数）
        
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=n_calls,
            random_state=42
        )
        
        # 提取最佳参数
        best_params = {
            'lr0': result.x[0],
            'batch': int(result.x[1]),
            'momentum': result.x[2],
            'weight_decay': result.x[3],
            'epochs': epochs_per_trial
        }
        
        self.best_params = best_params
        self.best_score = -result.fun
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'total_trials': n_calls,
            'results': self.search_results
        }
    
    def _evaluate_params(self, params: Dict[str, Any]) -> float:
        """
        评估参数组合
        
        Args:
            params: 参数字典
            
        Returns:
            评估分数（mAP@0.5）
        """
        try:
            model = YOLO(self.model_path)
            
            # 训练模型
            results = model.train(
                data=self.data_config,
                epochs=params.get('epochs', 50),
                batch=params.get('batch', 16),
                lr0=params.get('lr0', 0.001),
                momentum=params.get('momentum', 0.937),
                weight_decay=params.get('weight_decay', 0.0005),
                verbose=False,
                plots=False
            )
            
            # 获取mAP@0.5作为分数
            if results and hasattr(results, 'results_dict'):
                metrics = results.results_dict
                score = metrics.get('metrics/mAP50(B)', 0.0)
            else:
                score = 0.0
            
            return float(score)
        
        except Exception as e:
            self.logger.error(f"评估参数失败: {e}")
            self._failed_trials += 1
            return 0.0
    
    def export_search_results(
        self,
        output_path: str,
        format: str = 'json'
    ) -> bool:
        """
        导出搜索结果（增强版：新增功能）
        
        Args:
            output_path: 输出文件路径
            format: 导出格式 ('json', 'csv', 'txt')
            
        Returns:
            是否成功
        """
        try:
            from pathlib import Path
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if format.lower() == 'json':
                import json
                export_data = {
                    'best_params': self.best_params,
                    'best_score': self.best_score,
                    'search_strategy': self.search_strategy,
                    'total_trials': len(self.search_results),
                    'results': self.search_results
                }
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(export_data, f, ensure_ascii=False, indent=2, default=str)
            
            elif format.lower() == 'csv':
                import csv
                with open(output_path, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Trial', 'Score'] + list(self.best_params.keys()) if self.best_params else [])
                    for result in self.search_results:
                        row = [result.get('trial', 0), result.get('score', 0)]
                        if 'params' in result:
                            row.extend([result['params'].get(k, '') for k in (self.best_params.keys() if self.best_params else [])])
                        writer.writerow(row)
            
            elif format.lower() == 'txt':
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 60 + "\n")
                    f.write("AutoML搜索结果\n")
                    f.write("=" * 60 + "\n\n")
                    f.write(f"搜索策略: {self.search_strategy}\n")
                    f.write(f"总试验数: {len(self.search_results)}\n")
                    f.write(f"最佳分数: {self.best_score:.4f}\n\n")
                    f.write("最佳参数:\n")
                    if self.best_params:
                        for key, value in self.best_params.items():
                            f.write(f"  {key}: {value}\n")
                    f.write("\n所有结果:\n")
                    for result in self.search_results:
                        f.write(f"试验 {result.get('trial', 0)}: 分数={result.get('score', 0):.4f}\n")
            
            else:
                self.logger.warning(f"不支持的导出格式: {format}")
                return False
            
            self.logger.info(f"✓ 搜索结果已导出到: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"导出搜索结果失败: {e}")
            return False
    
    def apply_best_params_to_config(self, config_path: str) -> bool:
        """
        可读性回填 (Human-Readable Refactoring)
        将最优参数写回 config.yaml，保留原有注释，并添加 AutoML 专属注释。
        """
        if not self.best_params:
            self.logger.warning("没有可更新的最佳参数")
            return False
            
        import datetime
        date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        comment_suffix = f" # AutoML Optimized: mAP={self.best_score:.4f} at {date_str}"
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            out_lines = []
            # 简化版正则回填：按行探测和替换
            for line in lines:
                modified = False
                for key, val in self.best_params.items():
                    strip_line = line.lstrip()
                    if strip_line.startswith(f"{key}:") and not strip_line.startswith("#"):
                        indent = len(line) - len(strip_line)
                        out_lines.append(f"{' ' * indent}{key}: {val}{comment_suffix}\n")
                        modified = True
                        break
                if not modified:
                    out_lines.append(line)
                    
            with open(config_path, 'w', encoding='utf-8') as f:
                f.writelines(out_lines)
                
            self.logger.info(f"✓ 可读性回填完成，已更新 {config_path}")
            return True
        except Exception as e:
            self.logger.error(f"回填配置失败: {e}")
            return False

    def search(
        self,
        max_trials: int = 20,
        epochs_per_trial: int = 50
    ) -> Dict[str, Any]:
        """
        执行自动调参
        
        Args:
            max_trials: 最大试验次数
            epochs_per_trial: 每次试验的训练轮数
            
        Returns:
            最佳参数和结果
        """
        if self.search_strategy == 'bayesian':
            return self.bayesian_search(n_calls=max_trials, epochs_per_trial=epochs_per_trial)
        elif self.search_strategy == 'random':
            # 随机搜索（简化版，使用网格搜索代替）
            return self.grid_search(max_trials=max_trials, epochs_per_trial=epochs_per_trial)
        else:
            return self.grid_search(max_trials=max_trials, epochs_per_trial=epochs_per_trial)
    
    def generate_report(self) -> str:
        """
        生成调参报告
        
        Returns:
            报告文本
        """
        lines = []
        lines.append("=" * 60)
        lines.append("自动调参报告")
        lines.append("=" * 60)
        lines.append(f"搜索策略: {self.search_strategy}")
        lines.append(f"总试验次数: {len(self.search_results)}")
        lines.append("")
        
        if self.best_params:
            lines.append("最佳参数:")
            for key, value in self.best_params.items():
                lines.append(f"  {key}: {value}")
            lines.append(f"最佳分数 (mAP@0.5): {self.best_score:.4f}")
            lines.append("")
        
        # 显示前5个最佳结果
        if self.search_results:
            sorted_results = sorted(self.search_results, key=lambda x: x['score'], reverse=True)
            lines.append("前5个最佳结果:")
            for i, result in enumerate(sorted_results[:5], 1):
                lines.append(f"  {i}. Score: {result['score']:.4f}")
                for key, value in result['params'].items():
                    lines.append(f"     {key}: {value}")
                lines.append("")
        
        return "\n".join(lines)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取AutoML调参统计信息（增强版：新增功能）
        
        Returns:
            统计字典
        """
        stats = {
            'total_trials': self._total_trials,
            'successful_trials': self._successful_trials,
            'failed_trials': self._failed_trials,
            'success_rate': self._successful_trials / self._total_trials if self._total_trials > 0 else 0.0,
            'total_search_time': self._total_search_time,
            'average_trial_time': self._total_search_time / self._total_trials if self._total_trials > 0 else 0.0,
            'best_score': self.best_score,
            'search_strategy': self.search_strategy,
            'early_stopping_triggered': self.no_improvement_count >= self.early_stopping_patience if self.early_stopping_enabled else False
        }
        return stats
    
    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_trials = 0
        self._successful_trials = 0
        self._failed_trials = 0
        self._total_search_time = 0.0
        self._search_start_time = None
        self.no_improvement_count = 0
    
    def cleanup(self):
        """清理资源（增强版：新增功能）"""
        # 清理搜索结果（可选，保留最佳结果）
        # self.search_results.clear()
        pass
    
    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        self.cleanup()
        return False


def create_automl_tuner(
    config: dict = None,
    cfg = None,
    model_path: str = None,
    data_config: str = None,
    search_strategy: str = 'grid',
    logger: Optional[logging.Logger] = None
) -> AutoMLTuner:
    """
    创建自动调参器实例
    
    Args:
        config: 旧风格参数字典(兼容)
        cfg: 全局 ConfigManager
        model_path: 模型路径
        data_config: 数据集配置文件
        search_strategy: 搜索策略
        logger: 日志记录器
        
    Returns:
        AutoMLTuner实例
    """
    if config:
        model_path = config.get("model_path", model_path)
        data_config = config.get("data_config", data_config)
        search_strategy = config.get("search_strategy", search_strategy)
        
    return AutoMLTuner(cfg, model_path, data_config, search_strategy, logger)
