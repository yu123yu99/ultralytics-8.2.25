#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型A/B测试框架
支持多模型并行测试、流量分配、性能对比、自动切换
"""

import time
import logging
import threading
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
from datetime import datetime
import json
from pathlib import Path


class TestStatus(Enum):
    """测试状态"""

    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ModelVariant:
    """模型变体"""

    model_id: str
    model_path: str
    weight: float = 0.5  # 流量权重（0-1）
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestMetrics:
    """测试指标"""

    model_id: str
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_inference_time: float = 0.0
    avg_confidence: float = 0.0
    total_detections: int = 0
    error_rate: float = 0.0

    # 性能指标
    p50_inference_time: float = 0.0
    p95_inference_time: float = 0.0
    p99_inference_time: float = 0.0

    # 时间序列数据
    inference_times: deque = field(default_factory=lambda: deque(maxlen=1000))
    confidences: deque = field(default_factory=lambda: deque(maxlen=1000))
    timestamps: deque = field(default_factory=lambda: deque(maxlen=1000))


@dataclass
class ABTestConfig:
    """A/B测试配置"""

    test_id: str
    model_variants: List[ModelVariant]
    duration: Optional[float] = None  # 测试持续时间（秒），None表示无限
    min_requests: int = 100  # 最小请求数（达到后可以结束）
    success_metric: str = "avg_inference_time"  # 成功指标
    success_threshold: float = 0.1  # 成功阈值（相对改进）
    auto_switch: bool = True  # 是否自动切换到最佳模型


class ModelABTester:
    """
    模型A/B测试器
    支持多模型并行测试和流量分配
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化A/B测试器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        # 测试配置
        self.tests: Dict[str, ABTestConfig] = {}
        self.test_status: Dict[str, TestStatus] = {}

        # 测试指标
        self.test_metrics: Dict[str, Dict[str, TestMetrics]] = {}  # {test_id: {model_id: TestMetrics}}

        # 模型实例缓存
        self.model_instances: Dict[str, Any] = {}

        # 测试线程
        self.test_threads: Dict[str, threading.Thread] = {}
        self.running = False

        # 统计信息
        self._total_tests = 0
        self._completed_tests = 0
        self._auto_switches = 0

    def create_test(
        self,
        test_id: str,
        model_variants: List[ModelVariant],
        duration: Optional[float] = None,
        min_requests: int = 100,
        success_metric: str = "avg_inference_time",
        success_threshold: float = 0.1,
        auto_switch: bool = True,
    ) -> bool:
        """
        创建A/B测试

        Args:
            test_id: 测试ID
            model_variants: 模型变体列表
            duration: 测试持续时间（秒）
            min_requests: 最小请求数
            success_metric: 成功指标
            success_threshold: 成功阈值
            auto_switch: 是否自动切换

        Returns:
            是否成功创建
        """
        try:
            # 验证模型变体
            if len(model_variants) < 2:
                self.logger.error("A/B测试至少需要2个模型变体")
                return False

            # 验证权重总和
            total_weight = sum(v.weight for v in model_variants)
            if abs(total_weight - 1.0) > 0.01:
                self.logger.warning(f"权重总和不为1.0 ({total_weight})，将自动归一化")
                for variant in model_variants:
                    variant.weight /= total_weight

            # 创建测试配置
            config = ABTestConfig(
                test_id=test_id,
                model_variants=model_variants,
                duration=duration,
                min_requests=min_requests,
                success_metric=success_metric,
                success_threshold=success_threshold,
                auto_switch=auto_switch,
            )

            self.tests[test_id] = config
            self.test_status[test_id] = TestStatus.PAUSED

            # 初始化指标
            self.test_metrics[test_id] = {}
            for variant in model_variants:
                self.test_metrics[test_id][variant.model_id] = TestMetrics(model_id=variant.model_id)

            # 加载模型
            self._load_models(model_variants)

            self.logger.info(f"A/B测试已创建: {test_id} ({len(model_variants)} 个模型)")
            return True

        except Exception as e:
            self.logger.error(f"创建A/B测试失败: {e}")
            return False

    def _load_models(self, model_variants: List[ModelVariant]):
        """加载模型"""
        try:
            from ultralytics import YOLO

            for variant in model_variants:
                if variant.model_id not in self.model_instances:
                    model = YOLO(variant.model_path)
                    self.model_instances[variant.model_id] = model
                    self.logger.info(f"模型已加载: {variant.model_id} ({variant.model_path})")
        except Exception as e:
            self.logger.error(f"加载模型失败: {e}")

    def start_test(self, test_id: str) -> bool:
        """
        启动测试

        Args:
            test_id: 测试ID

        Returns:
            是否成功启动
        """
        if test_id not in self.tests:
            self.logger.error(f"测试不存在: {test_id}")
            return False

        if self.test_status[test_id] == TestStatus.RUNNING:
            self.logger.warning(f"测试已在运行: {test_id}")
            return False

        self.test_status[test_id] = TestStatus.RUNNING
        self._total_tests += 1

        # 启动测试线程
        thread = threading.Thread(target=self._run_test, args=(test_id,), daemon=True)
        thread.start()
        self.test_threads[test_id] = thread

        self.logger.info(f"A/B测试已启动: {test_id}")
        return True

    def _run_test(self, test_id: str):
        """运行测试（后台线程）"""
        config = self.tests[test_id]
        start_time = time.time()

        try:
            while self.test_status[test_id] == TestStatus.RUNNING:
                # 检查是否达到最小请求数
                total_requests = sum(m.total_requests for m in self.test_metrics[test_id].values())

                if total_requests >= config.min_requests:
                    # 检查是否达到持续时间
                    if config.duration:
                        elapsed = time.time() - start_time
                        if elapsed >= config.duration:
                            self.logger.info(f"测试达到持续时间，结束: {test_id}")
                            break

                    # 检查是否可以自动切换
                    if config.auto_switch:
                        best_model = self._find_best_model(test_id, config)
                        if best_model:
                            self.logger.info(f"最佳模型: {best_model.model_id}")
                            # 这里可以触发模型切换逻辑

                time.sleep(1.0)  # 每秒检查一次

            self.test_status[test_id] = TestStatus.COMPLETED
            self._completed_tests += 1

            # 生成测试报告
            self._generate_report(test_id)

        except Exception as e:
            self.logger.error(f"测试运行失败: {e}")
            self.test_status[test_id] = TestStatus.FAILED

    def predict(self, test_id: str, image_data: Any, conf: float = 0.25, iou: float = 0.45) -> Dict[str, Any]:
        """
        使用A/B测试进行预测

        Args:
            test_id: 测试ID
            image_data: 图像数据
            conf: 置信度阈值
            iou: IoU阈值

        Returns:
            预测结果
        """
        if test_id not in self.tests:
            raise ValueError(f"测试不存在: {test_id}")

        if self.test_status[test_id] != TestStatus.RUNNING:
            raise ValueError(f"测试未运行: {test_id}")

        # 根据权重选择模型
        variant = self._select_model_by_weight(test_id)
        if not variant:
            raise ValueError(f"无法选择模型变体: {test_id}")

        # 执行预测
        start_time = time.time()
        try:
            model = self.model_instances[variant.model_id]
            results = model.predict(image_data, conf=conf, iou=iou, verbose=False)

            inference_time = time.time() - start_time

            # 更新指标
            self._update_metrics(test_id, variant.model_id, inference_time, results)

            return {
                "model_id": variant.model_id,
                "results": results,
                "inference_time": inference_time,
                "test_id": test_id,
            }

        except Exception as e:
            self.logger.error(f"预测失败: {e}")
            # 更新失败指标
            metrics = self.test_metrics[test_id][variant.model_id]
            metrics.total_requests += 1
            metrics.failed_requests += 1
            metrics.error_rate = metrics.failed_requests / metrics.total_requests
            raise

    def _select_model_by_weight(self, test_id: str) -> Optional[ModelVariant]:
        """根据权重选择模型"""
        import random

        config = self.tests[test_id]
        rand = random.random()

        cumulative = 0.0
        for variant in config.model_variants:
            cumulative += variant.weight
            if rand <= cumulative:
                return variant

        return config.model_variants[0]  # 默认返回第一个

    def _update_metrics(self, test_id: str, model_id: str, inference_time: float, results: Any):
        """更新指标"""
        metrics = self.test_metrics[test_id][model_id]

        metrics.total_requests += 1
        metrics.successful_requests += 1

        # 更新推理时间
        metrics.inference_times.append(inference_time)
        metrics.timestamps.append(time.time())

        # 计算平均推理时间
        if metrics.inference_times:
            metrics.avg_inference_time = sum(metrics.inference_times) / len(metrics.inference_times)

            # 计算百分位数
            sorted_times = sorted(metrics.inference_times)
            n = len(sorted_times)
            if n > 0:
                metrics.p50_inference_time = sorted_times[int(n * 0.5)]
                metrics.p95_inference_time = sorted_times[int(n * 0.95)] if n > 1 else sorted_times[0]
                metrics.p99_inference_time = sorted_times[int(n * 0.99)] if n > 1 else sorted_times[0]

        # 更新置信度和检测数
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                confidences = [float(box.conf[0]) for box in result.boxes]
                if confidences:
                    metrics.confidences.extend(confidences)
                    metrics.avg_confidence = sum(metrics.confidences) / len(metrics.confidences)
                    metrics.total_detections += len(confidences)

    def _find_best_model(self, test_id: str, config: ABTestConfig) -> Optional[ModelVariant]:
        """找到最佳模型"""
        metrics_dict = self.test_metrics[test_id]

        if not metrics_dict:
            return None

        # 根据成功指标选择最佳模型
        best_value = None
        best_model_id = None

        for model_id, metrics in metrics_dict.items():
            if metrics.total_requests < config.min_requests:
                continue

            # 获取指标值
            if config.success_metric == "avg_inference_time":
                value = metrics.avg_inference_time
                # 越小越好
                if best_value is None or value < best_value:
                    best_value = value
                    best_model_id = model_id
            elif config.success_metric == "avg_confidence":
                value = metrics.avg_confidence
                # 越大越好
                if best_value is None or value > best_value:
                    best_value = value
                    best_model_id = model_id
            elif config.success_metric == "error_rate":
                value = metrics.error_rate
                # 越小越好
                if best_value is None or value < best_value:
                    best_value = value
                    best_model_id = model_id

        if best_model_id:
            for variant in config.model_variants:
                if variant.model_id == best_model_id:
                    return variant

        return None

    def stop_test(self, test_id: str) -> bool:
        """停止测试"""
        if test_id not in self.tests:
            return False

        self.test_status[test_id] = TestStatus.PAUSED
        self.logger.info(f"测试已停止: {test_id}")
        return True

    def get_test_metrics(self, test_id: str) -> Optional[Dict[str, Any]]:
        """获取测试指标"""
        if test_id not in self.test_metrics:
            return None

        metrics_dict = {}
        for model_id, metrics in self.test_metrics[test_id].items():
            metrics_dict[model_id] = {
                "total_requests": metrics.total_requests,
                "successful_requests": metrics.successful_requests,
                "failed_requests": metrics.failed_requests,
                "avg_inference_time": metrics.avg_inference_time,
                "avg_confidence": metrics.avg_confidence,
                "total_detections": metrics.total_detections,
                "error_rate": metrics.error_rate,
                "p50_inference_time": metrics.p50_inference_time,
                "p95_inference_time": metrics.p95_inference_time,
                "p99_inference_time": metrics.p99_inference_time,
            }

        return metrics_dict

    def _generate_report(self, test_id: str):
        """生成测试报告"""
        try:
            config = self.tests[test_id]
            metrics = self.get_test_metrics(test_id)

            report = {
                "test_id": test_id,
                "status": self.test_status[test_id].value,
                "config": {
                    "model_variants": [
                        {"model_id": v.model_id, "model_path": v.model_path, "weight": v.weight}
                        for v in config.model_variants
                    ],
                    "duration": config.duration,
                    "min_requests": config.min_requests,
                    "success_metric": config.success_metric,
                },
                "metrics": metrics,
                "timestamp": datetime.now().isoformat(),
            }

            # 保存报告
            try:
                from yolov8.utils.path import get_path_helper
                base = get_path_helper().base_dir
            except ImportError:
                base = Path(".")
            report_dir = base / "runs/ab_tests"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / f"{test_id}_{int(time.time())}.json"

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            self.logger.info(f"测试报告已保存: {report_path}")

        except Exception as e:
            self.logger.error(f"生成测试报告失败: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_tests": self._total_tests,
            "completed_tests": self._completed_tests,
            "auto_switches": self._auto_switches,
            "active_tests": sum(1 for status in self.test_status.values() if status == TestStatus.RUNNING),
        }


def create_ab_tester(logger: Optional[logging.Logger] = None) -> ModelABTester:
    """创建A/B测试器实例"""
    return ModelABTester(logger=logger)


@dataclass
class ABTestResult:
    """A/B测试结果"""

    winner: str  # 获胜模型ID或路径
    confidence: float  # 置信度 (0-1)
    test_id: str  # 测试ID
    metrics: Dict[str, Any] = field(default_factory=dict)  # 详细指标
    evaluation_criteria: str = "speed"  # 使用的评判标准


class ModelABTesting:
    """
    ModelABTesting - 兼容性包装类
    提供与旧代码兼容的接口
    """

    def __init__(self, logger: Optional[logging.Logger] = None, test_data: Optional[List[str]] = None):
        """
        初始化A/B测试

        Args:
            logger: 日志记录器
            test_data: 测试数据列表（图像路径）
        """
        self.logger = logger or logging.getLogger(__name__)
        self.test_data = test_data or []
        self.tester = ModelABTester(logger=self.logger)
        self._current_test_id: Optional[str] = None

    def run_ab_test(
        self,
        model_a_path: str,
        model_b_path: str,
        test_images: Optional[List[str]] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        evaluation_criteria: str = "speed",
    ) -> ABTestResult:
        """
        运行A/B测试

        Args:
            model_a_path: 模型A路径
            model_b_path: 模型B路径
            test_images: 测试图像列表（如果为None，使用self.test_data）
            conf: 置信度阈值
            iou: IoU阈值
            evaluation_criteria: 评判标准，可选值：
                - "speed": 速度优先（推理时间越短越好）
                - "accuracy": 准确度优先（平均置信度越高越好）
                - "comprehensive": 综合评分（综合考虑速度和准确度）

        Returns:
            ABTestResult对象
        """
        # 使用提供的test_images或self.test_data
        images = test_images or self.test_data

        if not images:
            raise ValueError("没有提供测试图像")

        # 验证模型路径
        if not Path(model_a_path).exists():
            raise FileNotFoundError(f"模型A不存在: {model_a_path}")
        if not Path(model_b_path).exists():
            raise FileNotFoundError(f"模型B不存在: {model_b_path}")

        # 创建测试ID
        test_id = f"ab_test_{int(time.time())}"
        self._current_test_id = test_id

        # 创建模型变体
        model_a_id = "model_a"
        model_b_id = "model_b"

        variants = [
            ModelVariant(model_id=model_a_id, model_path=model_a_path, weight=0.5),
            ModelVariant(model_id=model_b_id, model_path=model_b_path, weight=0.5),
        ]

        # 创建测试
        if not self.tester.create_test(
            test_id=test_id,
            model_variants=variants,
            min_requests=min(len(images), 10),  # 至少10个请求
            auto_switch=False,  # 不自动切换，只对比
        ):
            raise RuntimeError("创建A/B测试失败")

        # 启动测试
        if not self.tester.start_test(test_id):
            raise RuntimeError("启动A/B测试失败")

        # 运行测试：对每张图像进行预测
        self.logger.info(f"开始A/B测试，共 {len(images)} 张图像")

        # 直接加载模型进行测试（不使用权重选择）
        from ultralytics import YOLO

        model_a = YOLO(model_a_path)
        model_b = YOLO(model_b_path)

        for i, image_path in enumerate(images):
            if not Path(image_path).exists():
                self.logger.warning(f"图像不存在，跳过: {image_path}")
                continue

            try:
                # 使用模型A预测
                start_time_a = time.time()
                results_a = model_a.predict(image_path, conf=conf, iou=iou, verbose=False)
                inference_time_a = time.time() - start_time_a

                # 更新模型A的指标
                metrics_a = self.tester.test_metrics[test_id][model_a_id]
                metrics_a.total_requests += 1
                metrics_a.successful_requests += 1
                metrics_a.inference_times.append(inference_time_a)
                metrics_a.timestamps.append(time.time())

                if metrics_a.inference_times:
                    metrics_a.avg_inference_time = sum(metrics_a.inference_times) / len(metrics_a.inference_times)

                if results_a and len(results_a) > 0:
                    result = results_a[0]
                    if result.boxes is not None:
                        confidences = [float(box.conf[0]) for box in result.boxes]
                        if confidences:
                            metrics_a.confidences.extend(confidences)
                            metrics_a.avg_confidence = sum(metrics_a.confidences) / len(metrics_a.confidences)
                            metrics_a.total_detections += len(confidences)

                # 使用模型B预测
                start_time_b = time.time()
                results_b = model_b.predict(image_path, conf=conf, iou=iou, verbose=False)
                inference_time_b = time.time() - start_time_b

                # 更新模型B的指标
                metrics_b = self.tester.test_metrics[test_id][model_b_id]
                metrics_b.total_requests += 1
                metrics_b.successful_requests += 1
                metrics_b.inference_times.append(inference_time_b)
                metrics_b.timestamps.append(time.time())

                if metrics_b.inference_times:
                    metrics_b.avg_inference_time = sum(metrics_b.inference_times) / len(metrics_b.inference_times)

                if results_b and len(results_b) > 0:
                    result = results_b[0]
                    if result.boxes is not None:
                        confidences = [float(box.conf[0]) for box in result.boxes]
                        if confidences:
                            metrics_b.confidences.extend(confidences)
                            metrics_b.avg_confidence = sum(metrics_b.confidences) / len(metrics_b.confidences)
                            metrics_b.total_detections += len(confidences)

            except Exception as e:
                self.logger.error(f"处理图像失败 {image_path}: {e}")
                continue

        # 停止测试
        self.tester.stop_test(test_id)

        # 获取指标
        metrics = self.tester.get_test_metrics(test_id)

        if not metrics:
            raise RuntimeError("无法获取测试指标")

        # 比较两个模型的性能
        metrics_a = metrics.get(model_a_id, {})
        metrics_b = metrics.get(model_b_id, {})

        # 获取各项指标
        avg_time_a = metrics_a.get("avg_inference_time", float("inf"))
        avg_time_b = metrics_b.get("avg_inference_time", float("inf"))
        conf_a = metrics_a.get("avg_confidence", 0.0)
        conf_b = metrics_b.get("avg_confidence", 0.0)

        # 根据评判标准选择获胜者
        if evaluation_criteria == "speed":
            # 速度优先：推理时间越短越好
            if avg_time_a < avg_time_b:
                winner = model_a_path
                confidence = 1.0 - (avg_time_a / avg_time_b) if avg_time_b > 0 else 0.5
            elif avg_time_b < avg_time_a:
                winner = model_b_path
                confidence = 1.0 - (avg_time_b / avg_time_a) if avg_time_a > 0 else 0.5
            else:
                # 如果时间相同，比较置信度
                if conf_a > conf_b:
                    winner = model_a_path
                    confidence = (conf_a - conf_b) / max(conf_a, 1.0)
                else:
                    winner = model_b_path
                    confidence = (conf_b - conf_a) / max(conf_b, 1.0)

        elif evaluation_criteria == "accuracy":
            # 准确度优先：平均置信度越高越好
            if conf_a > conf_b:
                winner = model_a_path
                confidence = (conf_a - conf_b) / max(conf_a, 1.0)
            elif conf_b > conf_a:
                winner = model_b_path
                confidence = (conf_b - conf_a) / max(conf_b, 1.0)
            else:
                # 如果置信度相同，比较推理时间（时间越短越好）
                if avg_time_a < avg_time_b:
                    winner = model_a_path
                    confidence = 1.0 - (avg_time_a / avg_time_b) if avg_time_b > 0 else 0.5
                else:
                    winner = model_b_path
                    confidence = 1.0 - (avg_time_b / avg_time_a) if avg_time_a > 0 else 0.5

        elif evaluation_criteria == "comprehensive":
            # 综合评分：综合考虑速度和准确度
            # 归一化推理时间（越小越好，转换为越大越好）
            max_time = max(avg_time_a, avg_time_b)
            if max_time > 0:
                score_a_speed = 1.0 - (avg_time_a / max_time)
                score_b_speed = 1.0 - (avg_time_b / max_time)
            else:
                score_a_speed = 0.5
                score_b_speed = 0.5

            # 归一化置信度（越大越好）
            max_conf = max(conf_a, conf_b)
            if max_conf > 0:
                score_a_conf = conf_a / max_conf
                score_b_conf = conf_b / max_conf
            else:
                score_a_conf = 0.5
                score_b_conf = 0.5

            # 综合评分：速度权重0.4，准确度权重0.6
            score_a = 0.4 * score_a_speed + 0.6 * score_a_conf
            score_b = 0.4 * score_b_speed + 0.6 * score_b_conf

            if score_a > score_b:
                winner = model_a_path
                confidence = (score_a - score_b) / max(score_a, 1.0)
            elif score_b > score_a:
                winner = model_b_path
                confidence = (score_b - score_a) / max(score_b, 1.0)
            else:
                # 如果综合评分相同，默认选择模型A
                winner = model_a_path
                confidence = 0.0

        else:
            # 默认使用速度优先
            if avg_time_a < avg_time_b:
                winner = model_a_path
                confidence = 1.0 - (avg_time_a / avg_time_b) if avg_time_b > 0 else 0.5
            else:
                winner = model_b_path
                confidence = 1.0 - (avg_time_b / avg_time_a) if avg_time_a > 0 else 0.5

        confidence = max(0.0, min(1.0, confidence))  # 限制在0-1之间

        return ABTestResult(
            winner=winner,
            confidence=confidence,
            test_id=test_id,
            metrics={"model_a": metrics_a, "model_b": metrics_b},
            evaluation_criteria=evaluation_criteria,
        )
